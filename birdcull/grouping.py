"""Two-stage burst and same-perch photo grouping.

Solves both real-world wildlife shooting patterns:
1. High-speed continuous burst / panning (飞版连拍): consecutive shots from the
   same camera body within ``burst_gap`` seconds (default 2.5s) are grouped
   together even as the background pans rapidly across sky/trees/water.
2. Repeated bursts from the same perch / hide (同机位多次连拍): separate bursts
   taken within ``gap`` seconds (default 20 min) using the same body and
   compatible focal length (within ±20% tolerance) with similar background
   layout are merged into one scene group without chaining drift.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .models import Photo


def scene_feature(image: Image.Image) -> list[float]:
    """Coarse 12x8 RGB background descriptor (robust to small moving birds)."""
    small = np.asarray(image.resize((12, 8), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return small.ravel().tolist()


def scene_distance(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _camera_parts(photo: Photo) -> tuple[str, str, float | None]:
    """Extract ``(body_key, lens_key, focal_mm)`` tolerating legacy pipe strings."""
    parts = (photo.camera or '').split('|')
    body = '|'.join(p.strip() for p in parts[:2])
    lens = parts[2].strip() if len(parts) > 2 else ''
    focal_mm = photo.exif.get('focal_mm') if isinstance(photo.exif, dict) else None
    if focal_mm is None and len(parts) > 3:
        raw = parts[3].strip().lower().removesuffix('mm').strip()
        try:
            if '/' in raw:
                n, d = raw.split('/', 1)
                focal_mm = float(n) / float(d) if float(d) else None
            elif raw:
                focal_mm = float(raw)
        except ValueError:
            focal_mm = None
    return body, lens, focal_mm


def _cameras_compatible(a: Photo, b: Photo, strict_focal: bool = False) -> bool:
    body_a, lens_a, focal_a = _camera_parts(a)
    body_b, lens_b, focal_b = _camera_parts(b)
    if body_a != body_b:
        return False
    if lens_a and lens_b and lens_a != lens_b:
        return False
    if focal_a is not None and focal_b is not None and focal_a > 0 and focal_b > 0:
        ratio = max(focal_a, focal_b) / min(focal_a, focal_b)
        max_ratio = 1.05 if strict_focal else 1.25
        if ratio > max_ratio:
            return False
    return True


def group_photos(
    photos: list[Photo],
    gap: float = 1200.0,
    threshold: float = 0.09,
    burst_gap: float = 0.65,
) -> None:
    """Assign ``photo.group`` in-place using two-stage burst + same-perch clustering."""
    if not photos:
        return

    ordered = sorted(photos, key=lambda p: (p.timestamp, p.path))

    # Stage 1: link high-speed continuous shutter bursts (e.g. 2-30 fps panning BIF)
    # where consecutive frames are <= burst_gap seconds apart from the same camera body.
    bursts: list[list[Photo]] = []
    for photo in ordered:
        if bursts:
            prev_burst = bursts[-1]
            prev_photo = prev_burst[-1]
            dt = photo.timestamp - prev_photo.timestamp
            if 0.0 <= dt <= burst_gap and _cameras_compatible(photo, prev_photo):
                prev_burst.append(photo)
                continue
        bursts.append([photo])

    # Stage 2: merge same-perch bursts across longer gap using anchor comparison (no drift!)
    groups: list[dict] = []
    for burst in bursts:
        b_start = burst[0].timestamp
        b_end = burst[-1].timestamp
        anchor_candidate = burst[0]

        groups = [g for g in groups if b_start - g['last'] <= gap]
        candidates: list[tuple[float, dict]] = []
        for group in reversed(groups):
            if b_start - group['last'] > gap:
                continue
            g_anchor: Photo = group['anchor']
            if not _cameras_compatible(anchor_candidate, g_anchor):
                continue
            dist = scene_distance(anchor_candidate.feature, g_anchor.feature)
            if dist <= threshold:
                candidates.append((dist, group))

        if candidates:
            target = min(candidates, key=lambda item: item[0])[1]
            target['last'] = max(target['last'], b_end)
        else:
            target = {
                'id': anchor_candidate.signature[:12],
                'last': b_end,
                'anchor': anchor_candidate,
            }
            groups.append(target)

        for photo in burst:
            photo.group = target['id']
