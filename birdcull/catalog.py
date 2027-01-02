"""Thread-safe photo catalog, zero-copy import, fast thumbnails, and safe Recycle Bin cleanup."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import sqlite3
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .grouping import scene_feature
from .location import infer_region_from_coords
from .models import Photo
from .raw_io import read_image, read_metadata, signature


class Library:
    """Thread-safe SQLite-backed photo catalog storing only references and cached previews."""

    def __init__(self, cache: Path):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir = self.cache / 'thumbs'
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = self.cache / 'catalog.sqlite3'
        self._lock = threading.RLock()
        self.records: dict[str, dict] = {}
        with self._lock, closing(self._connect(init_wal=True)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS photos (signature TEXT PRIMARY KEY, data TEXT NOT NULL)')
            self.records = {
                sig: json.loads(data)
                for sig, data in db.execute('SELECT signature, data FROM photos')
            }

    def _connect(self, *, init_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(self.catalog, timeout=30.0)
        try:
            conn.execute('PRAGMA busy_timeout=15000')
            if init_wal:
                conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=NORMAL')
        except sqlite3.DatabaseError:
            pass
        return conn

    def has_record(self, sig: str) -> bool:
        """Thread-safe membership check against the in-memory catalog index."""
        with self._lock:
            return sig in self.records

    def save_dicts(self, updated: dict[str, dict]) -> None:
        """Persist pre-serialized ``{signature: record_dict}`` snapshots safely from any thread."""
        if not updated:
            return
        with self._lock:
            changed = {
                sig: data for sig, data in updated.items()
                if self.records.get(sig) != data
            }
            if not changed:
                return
            with closing(self._connect()) as db, db:
                db.executemany(
                    'INSERT OR REPLACE INTO photos VALUES (?, ?)',
                    [(sig, json.dumps(data, ensure_ascii=False)) for sig, data in changed.items()],
                )
            self.records.update(changed)

    def save(self, photos: list[Photo]) -> None:
        if not photos:
            return
        self.save_dicts({p.signature: p.to_dict() for p in photos})

    def save_user_edits(self, edits: list[tuple[str, str, str, float, dict]]) -> None:
        """Persist lightweight user edits ``(sig, mark, group, exposure_ev, fallback_dict)`` off the GUI thread.

        Merges only user-edited fields into ``self.records`` so concurrent background
        recognition results (``birds``, ``score``, etc.) are never clobbered.
        """
        if not edits:
            return
        with self._lock:
            changed: dict[str, dict] = {}
            for sig, mark_val, group_val, ev_val, fallback in edits:
                # An empty fallback means the record existed when queued. A
                # subsequent forget() must not be undone by a late edit.
                if sig not in self.records and not fallback:
                    continue
                base = dict(self.records.get(sig) or fallback)
                if (
                    sig in self.records
                    and base.get('mark') == mark_val
                    and base.get('group') == group_val
                    and float(base.get('exposure_ev', 0.0) or 0.0) == float(ev_val)
                ):
                    continue
                base['mark'] = mark_val
                base['group'] = group_val
                base['exposure_ev'] = float(ev_val)
                changed[sig] = base
            if not changed:
                return
            with closing(self._connect()) as db, db:
                db.executemany(
                    'INSERT OR REPLACE INTO photos VALUES (?, ?)',
                    [(sig, json.dumps(data, ensure_ascii=False)) for sig, data in changed.items()],
                )
            self.records.update(changed)

    def save_analysis_fields(self, photo: Photo) -> None:
        """Persist only recognition/focus fields for ``photo`` safely from a worker thread.

        Preserves any live user ``mark``, ``group``, or ``exposure_ev`` edits already
        recorded in ``self.records`` so background streaming never clobbers live culling
        and never blocks the Qt GUI thread with SQLite disk I/O.
        """
        incoming = photo.to_dict()
        analysis_keys = (
            'birds',
            'ai_status',
            'location',
            'decode_source',
            'width',
            'height',
            'sharpness',
            'exposure',
            'score',
            'focus_status',
            'score_source',
        )
        with self._lock:
            merged = dict(self.records.get(photo.signature) or incoming)
            for k in analysis_keys:
                merged[k] = incoming[k]
            with closing(self._connect()) as db, db:
                db.execute(
                    'INSERT OR REPLACE INTO photos VALUES (?, ?)',
                    (photo.signature, json.dumps(merged, ensure_ascii=False)),
                )
            self.records[photo.signature] = merged

    def forget(self, signatures, remove_cache_files: bool = True) -> None:
        sig_list = list(signatures)
        if not sig_list:
            return
        files_to_clean: list[Path] = []
        with self._lock:
            with closing(self._connect()) as db, db:
                db.executemany('DELETE FROM photos WHERE signature = ?', [(sig,) for sig in sig_list])
            for sig in sig_list:
                rec = self.records.pop(sig, None)
                if remove_cache_files and isinstance(rec, dict):
                    for key in ('preview', 'thumb'):
                        raw_p = rec.get(key)
                        if raw_p:
                            files_to_clean.append(Path(raw_p))
        for fpath in files_to_clean:
            try:
                resolved = fpath.resolve()
                if resolved.is_relative_to(self.cache.resolve()) and resolved.is_file():
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass

    def load_existing(self) -> list[Photo]:
        """Restore only the record matching the file currently at each path."""
        with self._lock:
            snapshot = list(self.records.values())
        photos: list[Photo] = []
        seen_paths: set[str] = set()
        for rec in snapshot:
            try:
                photo = Photo.from_dict(rec)
                if not photo.path or photo.path in seen_paths:
                    continue
                orig = Path(photo.path)
                prev = Path(photo.preview) if photo.preview else None
                if orig.is_file() and signature(orig) == photo.signature and prev is not None and prev.is_file():
                    # Ensure fast thumbnail exists or backfill lazily
                    if not photo.thumb or not Path(photo.thumb).is_file():
                        thumb_path = self.thumbs_dir / (photo.signature + '.jpg')
                        if thumb_path.is_file():
                            photo.thumb = str(thumb_path)
                    seen_paths.add(photo.path)
                    photos.append(photo)
            except Exception:
                continue
        return photos

    def _ensure_thumb(self, image: Image.Image, sig: str) -> str:
        thumb_path = self.thumbs_dir / (sig + '.jpg')
        if not thumb_path.is_file():
            thumb = image.copy()
            try:
                thumb.thumbnail((320, 240), Image.Resampling.BILINEAR)
                thumb.save(thumb_path, quality=82)
            finally:
                thumb.close()
        return str(thumb_path)

    def import_one(self, path: Path) -> Photo:
        """Import a single photo by reference (never copies or alters the original file)."""
        path = Path(path)
        sig = signature(path)
        with self._lock:
            cached = self.records.get(sig)
        if cached and cached.get('preview') and Path(cached['preview']).is_file():
            photo = Photo.from_dict(cached)
            # Migrate old whole-frame scores safely
            if '整图' in photo.score_source or '预览估计' in photo.score_source:
                photo.sharpness = photo.exposure = photo.score = 0.0
                photo.focus_status = '待评估'
                photo.score_source = '需重新分析主体焦点（旧整图评分已停用）'
            # Backfill preview dimensions and fast thumbnail if missing
            if not photo.preview_width or not photo.preview_height or not photo.thumb or not Path(photo.thumb).is_file():
                try:
                    with Image.open(photo.preview) as im:
                        photo.preview_width, photo.preview_height = im.size
                        photo.thumb = self._ensure_thumb(im, sig)
                except OSError:
                    pass
            return photo

        image = read_image(path, full=False)
        try:
            orig_w, orig_h = image.info.get('orig_size', image.size)
            decode_source = image.info.get('decode_source', '')
            image.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
            pw, ph = image.size
            preview = self.cache / (sig + '.jpg')
            image.save(preview, quality=92)
            thumb = self._ensure_thumb(image, sig)
            feat = scene_feature(image)
        finally:
            image.close()

        timestamp, time_source, camera, exif = read_metadata(path)
        location: dict = {}
        gps_lat, gps_lon = exif.get('gps_lat'), exif.get('gps_lon')
        if isinstance(gps_lat, (int, float)) and isinstance(gps_lon, (int, float)):
            location = {
                'region': exif.get('gps_region') or infer_region_from_coords(gps_lat, gps_lon),
                'place': '',
                'lat': gps_lat,
                'lon': gps_lon,
                'country_code': '',
                'source': 'EXIF GPS',
            }

        return Photo(
            path=str(path.resolve()),
            signature=sig,
            preview=str(preview),
            thumb=thumb,
            timestamp=timestamp,
            time_source=time_source,
            camera=camera,
            width=int(orig_w),
            height=int(orig_h),
            preview_width=int(pw),
            preview_height=int(ph),
            feature=feat,
            sharpness=0.0,
            exposure=0.0,
            score=0.0,
            location=location,
            decode_source=decode_source,
            exif=exif,
        )


DRIVE_REMOVABLE = 2


def is_removable_path(path: str | Path, *, _drive_type_getter: Callable[[str], int] | None = None) -> bool:
    """Return True when ``path`` resides on a removable drive (e.g. SD card reader / USB flash drive).

    On Windows, uses ``kernel32.GetDriveTypeW`` and treats ``DRIVE_REMOVABLE (2)`` as removable
    because Windows provides no Recycle Bin on removable media by default (``SHFileOperation`` with
    ``FOF_ALLOWUNDO | FOF_NOCONFIRMATION`` would silently permanently delete original files).
    """
    raw = str(path or '').strip()
    if not raw:
        return False

    if _drive_type_getter is not None:
        drive_root = ''
        if len(raw) >= 2 and raw[1] == ':' and raw[0].isalpha():
            drive_root = f'{raw[0].upper()}:\\'
        else:
            p = Path(raw)
            drive_root = (p.drive + '\\') if p.drive else str(p.anchor or '/')
        try:
            return int(_drive_type_getter(drive_root)) == DRIVE_REMOVABLE
        except Exception:
            return False

    if sys.platform == 'win32':
        try:
            p = Path(raw)
            drive = p.drive
            if not drive:
                drive = p.resolve().drive
            if not drive:
                return False
            root = drive + ('\\' if not drive.endswith('\\') else '')
            from ctypes import wintypes

            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
            k32.GetDriveTypeW.restype = wintypes.UINT
            return int(k32.GetDriveTypeW(root)) == DRIVE_REMOVABLE
        except Exception:
            return False

    if sys.platform == 'darwin':
        try:
            resolved = Path(raw).resolve()
            parts = resolved.parts
            if len(parts) >= 3 and parts[0] == '/' and parts[1] == 'Volumes':
                vol_root = Path('/Volumes') / parts[2]
                return os.stat(vol_root).st_dev != os.stat('/').st_dev
        except OSError:
            return False

    return False


def trash_photos(
    photos: list[Photo],
    trash: Callable | None = None,
    *,
    allow_removable: bool = False,
    removable_check: Callable[[str | Path], bool] | None = None,
) -> tuple[list[Photo], list[str]]:
    """Safely move verified rejected original files to the OS Recycle Bin / Trash.

    Never calls ``unlink()``; if a file was modified since import, resides on a
    removable SD card / USB drive (where Windows has no Recycle Bin and would
    silently permanently delete it), or trash fails, it is left untouched and
    reported in ``errors``.
    """
    if trash is None:
        from send2trash import send2trash
        trash = send2trash

    is_removable = removable_check or is_removable_path
    removed: list[Photo] = []
    errors: list[str] = []
    for p in photos:
        if p.mark != 'reject':
            continue
        try:
            path = Path(p.path)
            if path.is_symlink() or not path.exists() or signature(path) != p.signature:
                raise RuntimeError('文件已变化或不存在，请重新导入并复核')
            if not allow_removable and is_removable(path):
                raise RuntimeError(
                    '位于可移动磁盘 / SD 卡（Windows 默认无回收站，直接删除会静默永久丢失且可能影响相机数据库），'
                    '已自动拦截；请改用「导出已保留原片」复制到本地硬盘'
                )
            trash(str(path))  # Never unlink; if recycling fails the file stays in place.
            removed.append(p)
        except Exception as exc:
            errors.append(f'{Path(p.path).name}: {exc}')
    return removed, errors


def export_picked_photos(
    photos: list[Photo],
    destination: str | Path,
    *,
    progress: Callable[[int, int, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    chunk_size: int = 1024 * 1024,
) -> dict[str, Any]:
    """Safely copy all ``mark == 'pick'`` original files into ``destination`` without altering sources.

    - Streams in 1 MB chunks to a temporary ``.birdcull_part`` file, verifies exact byte length,
      copies timestamps (``shutil.copystat``), and atomically replaces the final filename so an
      SD card disconnect or user cancel never leaves half-written corrupt RAW files behind.
    - Automatically skips files already present at ``destination`` with matching size & mtime
      (within 2.5s tolerance for FAT32/exFAT granularity) for fast resumable exports.
    - Disambiguates distinct filename collisions instead of overwriting existing files.
    """
    targets = [p for p in photos if p.mark == 'pick']
    dest_dir = Path(destination).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    exported: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    cancelled = False
    total = max(1, len(targets))

    for idx, photo in enumerate(targets):
        if is_cancelled is not None and is_cancelled():
            cancelled = True
            break
        src = Path(photo.path)
        name = src.name
        if progress is not None:
            progress(idx, total, f'导出已保留原片 {idx + 1}/{len(targets)} · {name}')
        try:
            if src.is_symlink() or not src.is_file():
                raise FileNotFoundError('原文件不存在或已拔出存储卡')
            src_stat = src.stat()
            src_resolved = src.resolve()

            # Check existing destination file for smart resume or collision-safe naming
            candidate = dest_dir / name
            if candidate.exists():
                if candidate.resolve() == src_resolved:
                    skipped.append(str(candidate))
                    continue
                dst_stat = candidate.stat()
                if dst_stat.st_size == src_stat.st_size and abs(dst_stat.st_mtime - src_stat.st_mtime) <= 2.5:
                    skipped.append(str(candidate))
                    continue
                stem = src.stem
                suffix = src.suffix
                suffix_n = 1
                while True:
                    alt = dest_dir / f'{stem}_{suffix_n}{suffix}'
                    if not alt.exists():
                        candidate = alt
                        break
                    alt_stat = alt.stat()
                    if alt_stat.st_size == src_stat.st_size and abs(alt_stat.st_mtime - src_stat.st_mtime) <= 2.5:
                        skipped.append(str(alt))
                        candidate = None  # type: ignore[assignment]
                        break
                    suffix_n += 1
                if candidate is None:
                    continue

            tmp_path = dest_dir / f'.{candidate.name}.birdcull_part'
            copied = 0
            aborted = False
            try:
                with src.open('rb') as fin, tmp_path.open('wb') as fout:
                    while True:
                        if is_cancelled is not None and is_cancelled():
                            aborted = True
                            break
                        buf = fin.read(chunk_size)
                        if not buf:
                            break
                        fout.write(buf)
                        copied += len(buf)
                if aborted:
                    cancelled = True
                    tmp_path.unlink(missing_ok=True)
                    break
                if copied != src_stat.st_size:
                    raise IOError(f'复制字节数不完整（预期 {src_stat.st_size}，实际 {copied}），请检查存储卡连接')
                try:
                    shutil.copystat(src, tmp_path)
                except OSError:
                    pass
                tmp_path.replace(candidate)
                exported.append(str(candidate))
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        except Exception as exc:
            errors.append(f'{name}: {exc}')

    if progress is not None:
        progress(
            len(exported) + len(skipped),
            total,
            '导出已停止' if cancelled else f'导出完成：新增 {len(exported)} 张，已存在跳过 {len(skipped)} 张',
        )
    return {
        'exported': exported,
        'skipped': skipped,
        'errors': errors,
        'cancelled': cancelled,
        'destination': str(dest_dir),
    }

