"""Camera shooting autofocus (AF) point extraction from EXIF & MakerNotes.

Supports two tiers automatically:
1. Pure Python (zero external dependencies) via ExifRead:
   - Sony MakerNote ``0x2027`` (``FocusLocation`` = ``[ref_w, ref_h, x, y]``)
     and ``0x2037`` (``FocusFrameSize`` = ``[w, h]``) — covers Sony A7R6, A7RV,
     A1, A9 III, A7 IV, A6700, etc.
   - Fujifilm MakerNote ``0x1023`` (``FocusPixel`` = ``[x, y]``).
   - Standard EXIF ``SubjectArea`` (``0x9214``) / ``SubjectLocation`` (``0xa214``).
2. Automatic reuse of system-installed ``exiftool`` (when present on ``PATH``):
   - Extends AF point extraction to Canon (EOS R5/R6/R3/R7), Nikon (Z8/Z9/D850),
     OM System / Olympus, and Panasonic cameras automatically.

All returned coordinates are normalized to ``[0.0, 1.0]`` in the final upright
(EXIF-orientation-corrected) display coordinate system!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any


def transform_normalized_point(
    u: float,
    v: float,
    orientation: int | None,
    fw: float = 0.0,
    fh: float = 0.0,
) -> tuple[float, float, float, float]:
    """Transform sensor-space normalized ``(u, v, fw, fh)`` through EXIF Orientation (1-8)."""
    ori = int(orientation or 1)
    if ori == 2:
        return 1.0 - u, v, fw, fh
    if ori == 3:
        return 1.0 - u, 1.0 - v, fw, fh
    if ori == 4:
        return u, 1.0 - v, fw, fh
    if ori == 5:
        return v, u, fh, fw
    if ori == 6:  # 90 deg CW
        return 1.0 - v, u, fh, fw
    if ori == 7:
        return 1.0 - v, 1.0 - u, fh, fw
    if ori == 8:  # 90 deg CCW
        return v, 1.0 - u, fh, fw
    return u, v, fw, fh


def _int_list(val: Any) -> list[int]:
    if val is None:
        return []
    values = getattr(val, 'values', val)
    if isinstance(values, (list, tuple)):
        out = []
        for item in values:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                pass
        return out
    text = str(values).strip()
    if not text:
        return []
    return [int(m) for m in re.findall(r'-?\d+', text)]


def _extract_from_exifread_tags(tags: dict[str, Any], orientation: int | None) -> dict[str, Any] | None:
    """Parse Sony, Fujifilm, or standard EXIF AF location tags from an ExifRead tag dict."""
    # 1. Sony MakerNote FocusLocation (0x2027) -> [ref_w, ref_h, x, y]
    sony_loc_tag = (
        tags.get('MakerNote FocusLocation')
        or tags.get('MakerNote Tag 0x2027')
        or tags.get('Sony FocusLocation')
    )
    if sony_loc_tag is not None:
        nums = _int_list(sony_loc_tag)
        if len(nums) >= 4 and nums[0] > 0 and nums[1] > 0:
            ref_w, ref_h, fx, fy = float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])
            if 0.0 <= fx <= ref_w and 0.0 <= fy <= ref_h:
                u, v = fx / ref_w, fy / ref_h
                fw, fh = 0.0, 0.0
                frame_tag = tags.get('MakerNote FocusFrameSize') or tags.get('MakerNote Tag 0x2037')
                fnums = _int_list(frame_tag)
                if len(fnums) >= 2 and fnums[0] > 0 and fnums[1] > 0:
                    fw = min(0.5, fnums[0] / ref_w)
                    fh = min(0.5, fnums[1] / ref_h)
                tu, tv, tfw, tfh = transform_normalized_point(u, v, orientation, fw, fh)
                return {
                    'u': round(tu, 5),
                    'v': round(tv, 5),
                    'w': round(tfw or 0.06, 5),
                    'h': round(tfh or 0.06, 5),
                    'source': 'Sony 相机拍摄对焦点 (FocusLocation)',
                }

    # Reference EXIF dimensions for pixel-based tags
    ref_w_list = _int_list(tags.get('EXIF ExifImageWidth') or tags.get('Image ImageWidth'))
    ref_h_list = _int_list(tags.get('EXIF ExifImageLength') or tags.get('Image ImageLength'))
    ref_w = float(ref_w_list[0]) if ref_w_list and ref_w_list[0] > 0 else 0.0
    ref_h = float(ref_h_list[0]) if ref_h_list and ref_h_list[0] > 0 else 0.0

    # 2. Fujifilm MakerNote FocusPixel (0x1023) -> [x, y]
    fuji_tag = tags.get('MakerNote FocusPixel') or tags.get('MakerNote Tag 0x1023')
    if fuji_tag is not None and ref_w > 0 and ref_h > 0:
        nums = _int_list(fuji_tag)
        if len(nums) >= 2 and 0 <= nums[0] <= ref_w and 0 <= nums[1] <= ref_h:
            tu, tv, tfw, tfh = transform_normalized_point(nums[0] / ref_w, nums[1] / ref_h, orientation, 0.06, 0.06)
            return {
                'u': round(tu, 5),
                'v': round(tv, 5),
                'w': round(tfw, 5),
                'h': round(tfh, 5),
                'source': 'Fujifilm 相机拍摄对焦点 (FocusPixel)',
            }

    # 3. Standard EXIF SubjectArea (0x9214) or SubjectLocation (0xa214)
    subj_tag = tags.get('EXIF SubjectArea') or tags.get('EXIF SubjectLocation')
    if subj_tag is not None and ref_w > 0 and ref_h > 0:
        nums = _int_list(subj_tag)
        if len(nums) >= 2 and 0 <= nums[0] <= ref_w and 0 <= nums[1] <= ref_h:
            u, v = nums[0] / ref_w, nums[1] / ref_h
            if len(nums) >= 4 and nums[2] > 0 and nums[3] > 0:
                fw, fh = min(0.8, nums[2] / ref_w), min(0.8, nums[3] / ref_h)
            elif len(nums) == 3 and nums[2] > 0:
                fw, fh = min(0.8, nums[2] / ref_w), min(0.8, nums[2] / ref_h)
            else:
                fw, fh = 0.06, 0.06
            tu, tv, tfw, tfh = transform_normalized_point(u, v, orientation, fw, fh)
            return {
                'u': round(tu, 5),
                'v': round(tv, 5),
                'w': round(tfw, 5),
                'h': round(tfh, 5),
                'source': 'EXIF SubjectArea 拍摄焦点',
            }

    return None


_EXIFTOOL_CACHE_KEY: tuple[Any, str] | None = None
_EXIFTOOL_EXE: str | None = None


def _find_exiftool() -> str | None:
    global _EXIFTOOL_CACHE_KEY, _EXIFTOOL_EXE
    key = (shutil.which, os.environ.get('PATH', ''))
    if _EXIFTOOL_CACHE_KEY != key:
        _EXIFTOOL_EXE = shutil.which('exiftool')
        _EXIFTOOL_CACHE_KEY = key
    return _EXIFTOOL_EXE


def _extract_via_system_exiftool(path: Path) -> dict[str, Any] | None:
    """If system ``exiftool`` is installed on PATH, use it for broad Canon/Nikon/Sony/Fuji AF support."""
    exe = _find_exiftool()
    if not exe:
        return None
    cmd = [
        exe, '-j', '-n',
        '-Orientation', '-ExifImageWidth', '-ExifImageHeight', '-ImageWidth', '-ImageHeight',
        '-FocusLocation', '-FocusFrameSize', '-FocusPixel',
        '-AFAreaXPosition', '-AFAreaYPosition', '-AFAreaWidth', '-AFAreaHeight',
        '-AFImageWidth', '-AFImageHeight',
        '-AFAreaXPositions', '-AFAreaYPositions', '-AFAreaWidths', '-AFAreaHeights', '-AFPointsInFocus',
        '-SubjectArea',
        str(path),
    ]
    try:
        run_kwargs: dict[str, Any] = {'capture_output': True, 'text': True, 'timeout': 4}
        no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if no_win:
            run_kwargs['creationflags'] = no_win
        proc = subprocess.run(cmd, **run_kwargs)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        items = json.loads(proc.stdout)
        if not items or not isinstance(items[0], dict):
            return None
        meta = items[0]
    except Exception:
        return None

    ori = int(meta.get('Orientation') or 1)
    img_w = float(meta.get('ExifImageWidth') or meta.get('ImageWidth') or 0)
    img_h = float(meta.get('ExifImageHeight') or meta.get('ImageHeight') or 0)

    # Sony FocusLocation
    fl = _int_list(meta.get('FocusLocation'))
    if len(fl) >= 4 and fl[0] > 0 and fl[1] > 0:
        u, v = fl[2] / float(fl[0]), fl[3] / float(fl[1])
        fs = _int_list(meta.get('FocusFrameSize'))
        fw = min(0.5, fs[0] / float(fl[0])) if len(fs) >= 2 and fs[0] > 0 else 0.06
        fh = min(0.5, fs[1] / float(fl[1])) if len(fs) >= 2 and fs[1] > 0 else 0.06
        tu, tv, tfw, tfh = transform_normalized_point(u, v, ori, fw, fh)
        return {'u': round(tu, 5), 'v': round(tv, 5), 'w': round(tfw, 5), 'h': round(tfh, 5), 'source': 'Sony 相机对焦点 (ExifTool)'}

    # Nikon AFInfo2
    af_w = float(meta.get('AFImageWidth') or 0)
    af_h = float(meta.get('AFImageHeight') or 0)
    if af_w > 0 and af_h > 0 and meta.get('AFAreaXPosition') is not None and meta.get('AFAreaYPosition') is not None:
        u = float(meta['AFAreaXPosition']) / af_w
        v = float(meta['AFAreaYPosition']) / af_h
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            fw = min(0.5, float(meta.get('AFAreaWidth') or 0) / af_w) or 0.06
            fh = min(0.5, float(meta.get('AFAreaHeight') or 0) / af_h) or 0.06
            tu, tv, tfw, tfh = transform_normalized_point(u, v, ori, fw, fh)
            return {'u': round(tu, 5), 'v': round(tv, 5), 'w': round(tfw, 5), 'h': round(tfh, 5), 'source': 'Nikon 相机对焦点 (ExifTool)'}

    # Canon AFPointsInFocus (origin at center, +X right, +Y up)
    if af_w > 0 and af_h > 0 and meta.get('AFPointsInFocus') is not None:
        idxs = _int_list(meta.get('AFPointsInFocus'))
        xs = _int_list(meta.get('AFAreaXPositions'))
        ys = _int_list(meta.get('AFAreaYPositions'))
        ws = _int_list(meta.get('AFAreaWidths'))
        hs = _int_list(meta.get('AFAreaHeights'))
        if idxs and xs and ys:
            i = idxs[0]
            if 0 <= i < len(xs) and i < len(ys):
                u = (xs[i] + af_w * 0.5) / af_w
                v = (af_h * 0.5 - ys[i]) / af_h
                if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                    fw = min(0.5, abs(ws[i]) / af_w) if i < len(ws) and ws[i] else 0.06
                    fh = min(0.5, abs(hs[i]) / af_h) if i < len(hs) and hs[i] else 0.06
                    tu, tv, tfw, tfh = transform_normalized_point(u, v, ori, fw, fh)
                    return {'u': round(tu, 5), 'v': round(tv, 5), 'w': round(tfw, 5), 'h': round(tfh, 5), 'source': 'Canon 相机对焦点 (ExifTool)'}

    # Fujifilm FocusPixel
    fp = _int_list(meta.get('FocusPixel'))
    if len(fp) >= 2 and img_w > 0 and img_h > 0:
        u, v = fp[0] / img_w, fp[1] / img_h
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            tu, tv, tfw, tfh = transform_normalized_point(u, v, ori, 0.06, 0.06)
            return {'u': round(tu, 5), 'v': round(tv, 5), 'w': round(tfw, 5), 'h': round(tfh, 5), 'source': 'Fujifilm 相机对焦点 (ExifTool)'}

    return None


def extract_camera_af_point(
    path: Path,
    tags: dict[str, Any] | None = None,
    orientation: int | None = None,
    allow_exiftool: bool = True,
) -> dict[str, Any] | None:
    """Extract normalized upright camera shooting AF point ``{u, v, w, h, source}`` if present."""
    import exifread

    if tags is None:
        try:
            with Path(path).open('rb') as fh:
                tags = exifread.process_file(fh, details=True)
        except Exception:
            tags = {}

    if orientation is None:
        ori_tag = tags.get('Image Orientation')
        if ori_tag is not None:
            vals = _int_list(ori_tag)
            orientation = vals[0] if vals else 1

    af = _extract_from_exifread_tags(tags, orientation)
    if af is not None:
        return af
    if allow_exiftool:
        return _extract_via_system_exiftool(Path(path))
    return None
