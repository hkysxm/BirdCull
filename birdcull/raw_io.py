"""Zero-copy RAW/image decoding, EXIF/GPS metadata, and Sony A7R6 compatibility.

Original photo files are always opened read-only and never modified or copied.
"""
from __future__ import annotations

import hashlib
import io
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .location import infer_region_from_coords

# LibRaw (rawpy) postprocess/demosaic on Windows is not guaranteed re-entrant across concurrent threads.
_RAWPY_LOCK = threading.RLock()

RAW_EXTENSIONS = {
    '.arw', '.cr2', '.cr3', '.nef', '.nrw', '.raf', '.rw2',
    '.orf', '.dng', '.pef', '.srw', '.rwl', '.iiq', '.3fr',
}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS

# Keep legacy names available
RAW = RAW_EXTENSIONS
SUPPORTED = SUPPORTED_EXTENSIONS

_EXIF_ORIENTATION_OPS = {
    2: (Image.Transpose.FLIP_LEFT_RIGHT,),
    3: (Image.Transpose.ROTATE_180,),
    4: (Image.Transpose.FLIP_TOP_BOTTOM,),
    5: (Image.Transpose.TRANSPOSE,),
    6: (Image.Transpose.ROTATE_270,),
    7: (Image.Transpose.TRANSVERSE,),
    8: (Image.Transpose.ROTATE_90,),
}

_LIBRAW_FLIP_OPS = {
    3: Image.Transpose.ROTATE_180,
    5: Image.Transpose.ROTATE_90,
    6: Image.Transpose.ROTATE_270,
}


def signature(path: Path) -> str:
    """Fast file identity signature based on resolved path, byte size, and mtime_ns."""
    st = path.stat()
    return hashlib.sha256(f'{path.resolve()}|{st.st_size}|{st.st_mtime_ns}'.encode('utf-8')).hexdigest()


def _apply_exif_orientation(image: Image.Image, orientation: int | None) -> Image.Image:
    if not orientation or orientation == 1:
        return image
    ops = _EXIF_ORIENTATION_OPS.get(int(orientation))
    if not ops:
        return image
    out = image
    for op in ops:
        out = out.transpose(op)
    return out


def _apply_libraw_flip(image: Image.Image, flip: int | None) -> Image.Image:
    if flip in _LIBRAW_FLIP_OPS:
        return image.transpose(_LIBRAW_FLIP_OPS[flip])
    return image


def _has_internal_exif_orientation(im: Image.Image) -> bool:
    try:
        exif = im.getexif()
        val = exif.get(274)  # EXIF Orientation tag ID
        return isinstance(val, int) and val in (1, 2, 3, 4, 5, 6, 7, 8)
    except Exception:
        return False


def _read_outer_orientation(tags: dict[str, Any]) -> int | None:
    tag = tags.get('Image Orientation')
    if tag is None:
        return None
    try:
        values = getattr(tag, 'values', None)
        if values and isinstance(values[0], int):
            return int(values[0])
    except Exception:
        pass
    text = str(tag).lower()
    if '90 cw' in text:
        return 6
    if '90 ccw' in text or '270 cw' in text:
        return 8
    if '180' in text:
        return 3
    return None


def _true_raw_size(sizes: Any) -> tuple[int, int]:
    cw = int(getattr(sizes, 'crop_width', 0) or 0)
    ch = int(getattr(sizes, 'crop_height', 0) or 0)
    if cw > 0 and ch > 0:
        w, h = cw, ch
    else:
        w = int(getattr(sizes, 'iwidth', 0) or getattr(sizes, 'width', 0) or 0)
        h = int(getattr(sizes, 'iheight', 0) or getattr(sizes, 'height', 0) or 0)
    flip = int(getattr(sizes, 'flip', 0) or 0)
    if flip in (5, 6):
        return h, w
    return w, h


def embedded_preview(path: Path, min_edge: int = 0) -> Image.Image:
    """Read bounded embedded JPEG previews declared by RAW TIFF metadata.

    Handles Sony A7R6 Compressed / Compressed HQ ARW files (where current stable
    LibRaw 0.22.x does not natively decode the compressed sensor payload yet) by
    extracting the camera's full-size embedded JPEG and applying the outer TIFF
    ``Image Orientation`` tag when the inner JPEG lacks orientation metadata.
    """
    import exifread

    candidates: list[tuple[int, int]] = []
    outer_orientation: int | None = None
    with path.open('rb') as fh:
        tags = exifread.process_file(fh, details=False)
        outer_orientation = _read_outer_orientation(tags)
        file_size = path.stat().st_size

        for key, tag in tags.items():
            if not key.endswith(' JPEGInterchangeFormat'):
                continue
            length_tag = tags.get(key + 'Length')
            if length_tag is None:
                continue
            try:
                offset = int(tag.values[0])
                count = int(length_tag.values[0])
                if offset >= 0 and 0 < count <= 64 * 1024 * 1024 and offset + count <= file_size:
                    candidates.append((count, offset))
            except (AttributeError, TypeError, ValueError, IndexError):
                continue

        # Try largest embedded JPEG first (e.g. 9984x6656 on Sony A7R6).
        for count, offset in sorted(candidates, reverse=True):
            try:
                fh.seek(offset)
                raw_bytes = fh.read(count)
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.load()
                    has_inner = _has_internal_exif_orientation(im)
                    if has_inner:
                        result = ImageOps.exif_transpose(im).convert('RGB')
                    else:
                        result = _apply_exif_orientation(im.convert('RGB'), outer_orientation)
                if min_edge and max(result.size) < min_edge:
                    result.close()
                    continue
                result.info['decode_source'] = '相机内嵌 JPEG（全尺寸 · 当前 LibRaw 暂不支持此 RAW 压缩格式）'
                result.info['orig_size'] = result.size
                return result
            except (OSError, ValueError):
                continue

    raise RuntimeError('RAW 解码不支持，且没有可读的相机内嵌 JPEG')


def _extract_camera_thumb(raw: Any, flip: int) -> Image.Image | None:
    """Extract the camera's own embedded JPEG/BITMAP preview from an already-open rawpy handle."""
    import rawpy

    try:
        thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            with Image.open(io.BytesIO(thumb.data)) as im:
                im.load()
                has_inner = _has_internal_exif_orientation(im)
                return ImageOps.exif_transpose(im).convert('RGB') if has_inner else _apply_libraw_flip(im.convert('RGB'), flip)
        if thumb.format == rawpy.ThumbFormat.BITMAP:
            return _apply_libraw_flip(Image.fromarray(thumb.data).convert('RGB'), flip)
    except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, OSError, ValueError):
        return None
    return None


def _decode_raw_native(
    path: Path,
    full: bool = False,
    *,
    match_preview: Path | str | Image.Image | bool | None = None,
) -> Image.Image:
    with _RAWPY_LOCK:
        if match_preview is None:
            return _decode_raw_native_unlocked(path, full=full)
        return _decode_raw_native_unlocked(path, full=full, match_preview=match_preview)


def _decode_raw_native_unlocked(
    path: Path,
    full: bool = False,
    *,
    match_preview: Path | str | Image.Image | bool | None = None,
) -> Image.Image:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        sizes = raw.sizes
        orig_w, orig_h = _true_raw_size(sizes)
        flip = int(getattr(sizes, 'flip', 0) or 0)

        if not full:
            img = _extract_camera_thumb(raw, flip)
            if img is not None:
                # Avoid tiny 160px/640px thumbnails when a larger display preview is needed
                if max(img.size) >= 1200:
                    img.info['decode_source'] = 'RAW 内嵌预览'
                    img.info['orig_size'] = (orig_w or img.width, orig_h or img.height)
                    return img
                img.close()

        use_tone_match = bool(full and match_preview)
        div = 1 if full else 2
        cw = int(getattr(sizes, 'crop_width', 0) or 0)
        ch = int(getattr(sizes, 'crop_height', 0) or 0)
        cl = int(getattr(sizes, 'crop_left_margin', 0) or 0)
        ct = int(getattr(sizes, 'crop_top_margin', 0) or 0)

        if use_tone_match:
            from .exposure import apply_lut16_rgb, build_base_curve_lut16, build_preview_matched_lut16

            rgb16 = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                half_size=False,
                user_flip=0,
            )
            try:
                view16 = rgb16
                if cw > 0 and ch > 0 and 0 <= cl < sizes.width and 0 <= ct < sizes.height:
                    x0, y0, x1, y1 = cl, ct, cl + cw, ct + ch
                    if x1 <= rgb16.shape[1] and y1 <= rgb16.shape[0] and x1 > x0 and y1 > y0:
                        view16 = rgb16[y0:y1, x0:x1]

                ref_im: Image.Image | None = None
                owns_ref = False
                if isinstance(match_preview, Image.Image):
                    ref_im = match_preview
                elif isinstance(match_preview, (str, Path)):
                    ref_path = Path(match_preview)
                    if ref_path.is_file():
                        try:
                            with Image.open(ref_path) as opened:
                                ref_im = opened.convert('RGB')
                                owns_ref = True
                        except OSError:
                            ref_im = None
                if ref_im is None:
                    ref_im = _extract_camera_thumb(raw, flip)
                    owns_ref = ref_im is not None

                try:
                    if ref_im is not None:
                        lut16, est_ev = build_preview_matched_lut16(view16, ref_im)
                        decode_label = 'RAW 16-bit 机内亮度匹配'
                    else:
                        lut16 = build_base_curve_lut16()
                        est_ev = 0.55
                        decode_label = 'RAW 16-bit 基础曲线'
                finally:
                    if owns_ref and ref_im is not None:
                        ref_im.close()

                rgb8 = apply_lut16_rgb(view16, lut16)
                del view16
            finally:
                del rgb16

            image = Image.fromarray(rgb8)
            del rgb8
            flipped = _apply_libraw_flip(image, flip)
            if flipped is not image:
                image.close()
                image = flipped
            image.info['decode_source'] = decode_label
            image.info['orig_size'] = (orig_w or image.width, orig_h or image.height)
            image.info['tone_matched'] = True
            image.info['tone_midtone_ev'] = est_ev
            return image

        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8,
            half_size=not full,
            user_flip=0,
        )
        image = Image.fromarray(rgb)
        del rgb
        if cw > 0 and ch > 0 and 0 <= cl < sizes.width and 0 <= ct < sizes.height:
            bounds = (cl // div, ct // div, (cl + cw) // div, (ct + ch) // div)
            if bounds[2] <= image.width and bounds[3] <= image.height and bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                cropped = image.crop(bounds)
                image.close()
                image = cropped
        flipped = _apply_libraw_flip(image, flip)
        if flipped is not image:
            image.close()
            image = flipped
        image.info['decode_source'] = 'RAW 原生完整解码' if full else 'RAW 半尺寸解码预览'
        image.info['orig_size'] = (orig_w or image.width, orig_h or image.height)
        return image


def read_image(
    path: Path,
    full: bool = False,
    *,
    match_preview: Path | str | Image.Image | bool | None = None,
) -> Image.Image:
    """Decode a RAW or standard image file without modifying the source file.

    When ``full=True`` and ``match_preview`` is provided/truthy on a RAW file, uses a 16-bit
    LibRaw decode with a smooth monotonic tone curve aligned to the camera's own embedded
    preview (falling back to a gentle photographic base curve if no preview exists).
    Focus analysis callers omit ``match_preview`` to keep raw linear-calibrated pixels untouched.

    Sets ``image.info['decode_source']`` and ``image.info['orig_size']``.
    """
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        import rawpy

        fallback_errors = tuple(
            err for err in (
                getattr(rawpy, 'LibRawFileUnsupportedError', None),
                getattr(rawpy, 'LibRawNotImplementedError', None),
                getattr(rawpy, 'LibRawDataError', None),
            )
            if err is not None
        )
        try:
            if match_preview is None:
                return _decode_raw_native(path, full=full)
            return _decode_raw_native(path, full=full, match_preview=match_preview)
        except fallback_errors:
            return embedded_preview(path)

    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert('RGB')
    image.info['decode_source'] = '原始图片'
    image.info['orig_size'] = image.size
    return image


def _ratio_to_float(val: Any) -> float | None:
    try:
        if hasattr(val, 'num') and hasattr(val, 'den'):
            return float(val.num) / float(val.den) if val.den else None
        if isinstance(val, (int, float)):
            return float(val)
        text = str(val).strip()
        if '/' in text:
            num, den = text.split('/', 1)
            d = float(den)
            return float(num) / d if d else None
        return float(text)
    except Exception:
        return None


def _parse_gps_coord(coord_tag: Any, ref_tag: Any) -> float | None:
    if coord_tag is None or ref_tag is None:
        return None
    try:
        vals = coord_tag.values
        if len(vals) < 3:
            return None
        d = _ratio_to_float(vals[0])
        m = _ratio_to_float(vals[1])
        s = _ratio_to_float(vals[2])
        if d is None or m is None or s is None:
            return None
        deg = d + m / 60.0 + s / 3600.0
        ref = str(ref_tag).strip().upper()
        if ref in ('S', 'W'):
            deg = -deg
        if -180.0 <= deg <= 180.0:
            return round(deg, 6)
    except Exception:
        pass
    return None


def read_metadata(path: Path) -> tuple[float, str, str, dict[str, Any]]:
    """Read EXIF capture timestamp, camera signature, exposure specs, GPS, and camera AF point."""
    import exifread
    from .af_point import extract_camera_af_point

    path = Path(path)
    tags: dict[str, Any] = {}
    try:
        with path.open('rb') as fh:
            tags = exifread.process_file(fh, details=True)
    except Exception:
        try:
            with path.open('rb') as fh:
                tags = exifread.process_file(fh, details=False)
        except Exception:
            tags = {}

    # Timestamp with NUL-safe subsecond handling
    try:
        dt_raw = str(tags.get('EXIF DateTimeOriginal', tags.get('Image DateTime', ''))).strip('\x00 ').strip()
        stamp = datetime.strptime(dt_raw, '%Y:%m:%d %H:%M:%S').timestamp()
        sub = str(tags.get('EXIF SubSecTimeOriginal', '')).strip('\x00 ').strip()
        if sub.isdigit():
            stamp += float('0.' + sub)
        time_source = 'EXIF 拍摄时间'
    except Exception:
        stamp = path.stat().st_mtime
        time_source = '文件修改时间（缺少 EXIF）'

    model = str(tags.get('Image Model', '')).strip('\x00 ').strip()
    serial = str(tags.get('EXIF BodySerialNumber', '')).strip('\x00 ').strip()
    lens = str(tags.get('EXIF LensModel', '')).strip('\x00 ').strip()
    focal_tag = tags.get('EXIF FocalLength')
    focal_mm = None
    if focal_tag is not None:
        vals = getattr(focal_tag, 'values', None)
        focal_mm = _ratio_to_float(vals[0] if vals else focal_tag)

    iso_tag = tags.get('EXIF ISOSpeedRatings') or tags.get('EXIF PhotographicSensitivity')
    iso = str(iso_tag).strip('\x00 ').strip() if iso_tag else ''
    shutter = str(tags.get('EXIF ExposureTime', '')).strip('\x00 ').strip()
    fnum_tag = tags.get('EXIF FNumber')
    fnum = None
    if fnum_tag is not None:
        vals = getattr(fnum_tag, 'values', None)
        fnum = _ratio_to_float(vals[0] if vals else fnum_tag)

    gps_lat = _parse_gps_coord(tags.get('GPS GPSLatitude'), tags.get('GPS GPSLatitudeRef'))
    gps_lon = _parse_gps_coord(tags.get('GPS GPSLongitude'), tags.get('GPS GPSLongitudeRef'))

    orientation = _read_outer_orientation(tags)
    af_point = extract_camera_af_point(path, tags=tags, orientation=orientation)

    camera = '|'.join((model, serial, lens, f'{focal_mm:.0f}mm' if focal_mm else str(focal_tag or '')))

    exif_summary: dict[str, Any] = {
        'body': model,
        'serial': serial,
        'lens': lens,
        'focal_mm': round(focal_mm, 1) if focal_mm is not None else None,
        'iso': iso,
        'shutter': shutter,
        'aperture': f'f/{fnum:.1f}' if fnum is not None else '',
        'gps_lat': gps_lat,
        'gps_lon': gps_lon,
        'af_point': af_point,
    }
    if gps_lat is not None and gps_lon is not None:
        exif_summary['gps_region'] = infer_region_from_coords(gps_lat, gps_lon)

    return stamp, time_source, camera, exif_summary


def metadata(path: Path) -> tuple[float, str, str]:
    """Legacy 3-tuple wrapper over ``read_metadata``."""
    stamp, source, camera, _ = read_metadata(path)
    return stamp, source, camera


_IGNORED_DISCOVER_DIRS = {
    'system volume information',
    '$recycle.bin',
    'avf_info',
    'private',
    '.trashes',
    '.spotlight-v100',
    '.fseventsd',
    '__macosx',
}


def discover(root: Path):
    """Recursively yield supported non-symlink photo files sorted by path.

    Safely skips unreadable system directories (e.g. ``System Volume Information``,
    ``$RECYCLE.BIN``, camera ``AVF_INFO`` / ``PRIVATE``) and macOS AppleDouble
    (``._*``) hidden sidecar files commonly found on SD cards.
    """
    import os

    base = Path(root)
    if not base.exists():
        return
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base, topdown=True, onerror=lambda _err: None, followlinks=False):
        dirnames[:] = [
            d for d in dirnames
            if d and not d.startswith('.') and d.lower() not in _IGNORED_DISCOVER_DIRS
        ]
        parent = Path(dirpath)
        for fname in filenames:
            if not fname or fname.startswith('.') or fname.startswith('._'):
                continue
            p = parent / fname
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.is_symlink() and p.is_file():
                found.append(p)
    found.sort()
    yield from found

