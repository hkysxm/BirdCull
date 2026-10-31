from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFilter

RAW = {'.arw', '.cr2', '.cr3', '.nef', '.nrw', '.raf', '.rw2', '.orf', '.dng', '.pef', '.srw'}
SUPPORTED = RAW | {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


@dataclass
class Photo:
    path: str
    signature: str
    preview: str
    timestamp: float
    time_source: str
    camera: str
    width: int
    height: int
    feature: list[float]
    sharpness: float
    exposure: float
    score: float
    group: str = ''
    mark: str = ''
    birds: list[dict] = field(default_factory=list)
    ai_status: str = '未分析'
    score_source: str = '待识别鸟主体（不使用整图评分）'
    location: dict = field(default_factory=dict)
    decode_source: str = ''


def signature(path: Path) -> str:
    st = path.stat()
    return hashlib.sha256(f'{path.resolve()}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()


def _read_image(path: Path, full: bool = False) -> Image.Image:
    if path.suffix.lower() in RAW:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            if not full:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as im:
                            return ImageOps.exif_transpose(im).convert('RGB')
                    return Image.fromarray(thumb.data).convert('RGB')
                except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
                    pass
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                                  output_bps=8, half_size=not full, user_flip=0)
            image = Image.fromarray(rgb)
            sizes = raw.sizes
            div = 1 if full else 2
            cw, ch = getattr(sizes, 'crop_width', 0), getattr(sizes, 'crop_height', 0)
            cl, ct = getattr(sizes, 'crop_left_margin', 0), getattr(sizes, 'crop_top_margin', 0)
            if cw and ch and 0 <= cl < sizes.width and 0 <= ct < sizes.height:
                bounds = (cl//div, ct//div, (cl+cw)//div, (ct+ch)//div)
                if bounds[2] <= image.width and bounds[3] <= image.height:
                    image = image.crop(bounds)
            rotation = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}
            if sizes.flip in rotation: image = image.transpose(rotation[sizes.flip])
            return image
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def embedded_preview(path):
    """Read only bounded JPEG ranges declared by the RAW TIFF metadata."""
    import exifread
    candidates = []
    with path.open('rb') as fh:
        tags = exifread.process_file(fh, details=False)
        size = path.stat().st_size
        for key, tag in tags.items():
            if not key.endswith(' JPEGInterchangeFormat'):
                continue
            length = tags.get(key + 'Length')
            try:
                offset, count = int(tag.values[0]), int(length.values[0])
                if offset >= 0 and 0 < count <= 64*1024*1024 and offset+count <= size:
                    candidates.append((count, offset))
            except (AttributeError, TypeError, ValueError, IndexError):
                continue
        # Full-size embedded JPEG first, then smaller previews.
        for count, offset in sorted(candidates, reverse=True):
            try:
                fh.seek(offset)
                with Image.open(io.BytesIO(fh.read(count))) as im:
                    im.load()
                    result = ImageOps.exif_transpose(im).convert('RGB')
                result.info['decode_source'] = '相机内嵌 JPEG（当前库不支持此 RAW 压缩格式）'
                return result
            except (OSError, ValueError):
                continue
    raise RuntimeError('RAW 解码不支持，且没有可读的内嵌 JPEG')


def read_image(path: Path, full: bool = False) -> Image.Image:
    if path.suffix.lower() in RAW:
        import rawpy
        try:
            image = _read_image(path, full)
            image.info['decode_source'] = 'RAW 完整解码' if full else 'RAW 预览'
            return image
        except rawpy.LibRawFileUnsupportedError:
            return embedded_preview(path)
    image = _read_image(path, full)
    image.info['decode_source'] = '原始图片'
    return image


def metadata(path: Path) -> tuple[float, str, str]:
    import exifread
    tags = {}
    try:
        with path.open('rb') as fh:
            tags = exifread.process_file(fh, details=False)
        dt = str(tags.get('EXIF DateTimeOriginal', tags.get('Image DateTime', '')))
        stamp = datetime.strptime(dt, '%Y:%m:%d %H:%M:%S').timestamp()
        sub = str(tags.get('EXIF SubSecTimeOriginal', '0')).strip()
        if sub.isdigit():
            stamp += float('0.' + sub)
        source = 'EXIF 拍摄时间'
    except Exception:
        stamp, source = path.stat().st_mtime, '文件修改时间（缺少 EXIF）'
    camera = '|'.join(str(tags.get(k, '')) for k in
                      ('Image Model', 'EXIF BodySerialNumber', 'EXIF LensModel', 'EXIF FocalLength'))
    return stamp, source, camera


def scene_feature(image: Image.Image) -> list[float]:
    # A coarse spatial colour descriptor preserves the background across moving birds.
    small = np.asarray(image.resize((12, 8), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return small.ravel().tolist()


def scene_distance(a: list[float], b: list[float]) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def quality(image: Image.Image) -> tuple[float, float, float]:
    sample = image.copy()
    sample.thumbnail((1400, 1400))
    g = np.asarray(sample.convert('L'), dtype=np.float32)
    if min(g.shape) < 5:
        return 0., 0., 0.
    lap = (4*g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
           - g[1:-1, :-2] - g[1:-1, 2:])
    # Heuristic, not an eye-focus or aesthetic classifier. Noise can inflate this value.
    sharp = float(np.var(lap))
    clipped = float(np.mean((g < 5) | (g > 250)))
    exposure = max(0., 100 * (1 - clipped))
    detail = min(100., 100 * math.log1p(sharp) / math.log1p(3500))
    return sharp, exposure, round(.85 * detail + .15 * exposure, 1)


class Library:
    def __init__(self, cache: Path):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.catalog = cache / 'catalog.sqlite3'
        self.records: dict[str, dict] = {}
        with closing(sqlite3.connect(self.catalog)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS photos (signature TEXT PRIMARY KEY, data TEXT NOT NULL)')
            self.records = {sig: json.loads(data) for sig, data in db.execute('SELECT signature, data FROM photos')}

    def save(self, photos: list[Photo]):
        updated = {p.signature: asdict(p) for p in photos}
        with closing(sqlite3.connect(self.catalog)) as db, db:
            db.executemany('INSERT OR REPLACE INTO photos VALUES (?, ?)',
                [(sig, json.dumps(data, ensure_ascii=False)) for sig, data in updated.items()])
        self.records.update(updated)

    def forget(self, signatures):
        with closing(sqlite3.connect(self.catalog)) as db, db:
            db.executemany('DELETE FROM photos WHERE signature = ?', [(sig,) for sig in signatures])
        for sig in signatures:
            self.records.pop(sig, None)

    def import_one(self, path: Path) -> Photo:
        sig = signature(path)
        cached = self.records.get(sig)
        if cached and Path(cached['preview']).exists():
            photo = Photo(**cached)
            if '整图' in photo.score_source or '预览估计' in photo.score_source:
                photo.sharpness = photo.exposure = photo.score = 0.
                photo.score_source = '需重新识别鸟主体（旧评分已停用）'
            return photo
        image = read_image(path)
        width, height = image.size
        decode_source = image.info.get('decode_source', '')
        image.thumbnail((2560, 2560))
        preview = self.cache / (sig + '.jpg')
        image.save(preview, quality=92)
        timestamp, source, camera = metadata(path)
        sharp, exposure, score = 0., 0., 0.
        return Photo(str(path.resolve()), sig, str(preview), timestamp, source,
                     camera, width, height, scene_feature(image), sharp, exposure, score, decode_source=decode_source)


def group_photos(photos: list[Photo], gap: float = 1200., threshold: float = .09):
    groups: list[dict] = []
    for photo in sorted(photos, key=lambda p: (p.timestamp, p.path)):
        groups = [g for g in groups if photo.timestamp - g['last'] <= gap]
        candidates = []
        for group in reversed(groups):
            if photo.timestamp - group['last'] > gap:
                continue
            anchor = group['anchor']
            if photo.camera != anchor.camera:
                continue
            distance = scene_distance(photo.feature, anchor.feature)
            if distance <= threshold:
                candidates.append((distance, group))
        if candidates:
            group = min(candidates, key=lambda x: x[0])[1]
        else:
            group = {'id': photo.signature[:12], 'last': photo.timestamp, 'anchor': photo}
            groups.append(group)
        photo.group = group['id']
        group['last'] = photo.timestamp


def discover(root: Path):
    for path in sorted(root.rglob('*')):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUPPORTED:
            yield path


def trash_photos(photos: list[Photo], trash: Callable | None = None) -> tuple[list[Photo], list[str]]:
    if trash is None:
        from send2trash import send2trash
        trash = send2trash
    removed, errors = [], []
    for p in photos:
        if p.mark != 'reject':
            continue
        try:
            path = Path(p.path)
            if path.is_symlink() or signature(path) != p.signature:
                raise RuntimeError('文件已变化，请重新导入并复核')
            trash(str(path))  # Never unlink; if recycling fails the file stays in place.
            removed.append(p)
        except Exception as exc:
            errors.append(f'{Path(p.path).name}: {exc}')
    return removed, errors


def subject_quality(image, polygon=None):
    """Measure interior bird detail, excluding background and mask boundaries.

    Scores are heuristic detail estimates, not camera AF metadata or an eye detector.
    """
    sample = image.copy()
    sample.thumbnail((1400, 1400))
    mask = Image.new('L', image.size, 0)
    if polygon:
        ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon], fill=255)
    else:
        # Custom box-only models: avoid much of the background near box edges.
        w, h = image.size
        ImageDraw.Draw(mask).ellipse((w*.12, h*.12, w*.88, h*.88), fill=255)
    mask = mask.resize(sample.size, Image.Resampling.NEAREST).filter(ImageFilter.MinFilter(5))
    active = np.asarray(mask)[1:-1, 1:-1] > 0
    if min(sample.size) < 16 or active.sum() < 64:
        return 0., 0., 0., '主体有效像素不足，无法评估'
    # Mild smoothing limits sensor noise inflation; compare like-for-like bursts.
    g = np.asarray(sample.convert('L').filter(ImageFilter.GaussianBlur(.6)), dtype=np.float32)
    lap = 4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
    sharp = float(np.var(lap[active]))
    pixels = g[1:-1,1:-1][active]
    exposure = float(100 * (1-np.mean((pixels < 5) | (pixels > 250))))
    score = round(min(100., 100*math.log1p(sharp)/math.log1p(1800)), 1)
    status = '主体细节较弱 / 疑似虚焦' if score < 35 else '主体细节一般' if score < 65 else '主体细节较清晰'
    return sharp, exposure, score, status
