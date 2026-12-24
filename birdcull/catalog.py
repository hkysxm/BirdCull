"""Thread-safe photo catalog, zero-copy import, fast thumbnails, and safe Recycle Bin cleanup."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Callable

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


def trash_photos(photos: list[Photo], trash: Callable | None = None) -> tuple[list[Photo], list[str]]:
    """Safely move verified rejected original files to the OS Recycle Bin / Trash.

    Never calls ``unlink()``; if a file was modified since import or trash fails,
    it is left untouched and reported in ``errors``.
    """
    if trash is None:
        from send2trash import send2trash
        trash = send2trash

    removed: list[Photo] = []
    errors: list[str] = []
    for p in photos:
        if p.mark != 'reject':
            continue
        try:
            path = Path(p.path)
            if path.is_symlink() or not path.exists() or signature(path) != p.signature:
                raise RuntimeError('文件已变化或不存在，请重新导入并复核')
            trash(str(path))  # Never unlink; if recycling fails the file stays in place.
            removed.append(p)
        except Exception as exc:
            errors.append(f'{Path(p.path).name}: {exc}')
    return removed, errors
