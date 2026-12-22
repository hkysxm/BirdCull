"""Two-stage burst and same-perch photo grouping.

Solves both real-world wildlife shooting patterns:
1. High-speed continuous burst / panning (飞版连拍): consecutive shots from the
   same camera body within ``burst_gap`` seconds (default 0.65s) are grouped
   together even as the background pans rapidly across sky/trees/water.
2. Repeated bursts from the same perch / hide (同机位多次连拍): separate bursts
   taken within ``gap`` seconds (default 20 min) using the same body and
   compatible focal length (within ±20% tolerance) with similar background
   layout are merged into one scene group without chaining drift.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image

from .models import Photo

CameraParts = tuple[str, str, float | None]


def scene_feature(image: Image.Image) -> list[float]:
    """Coarse 12x8 RGB background descriptor (robust to small moving birds)."""
    small = np.asarray(image.resize((12, 8), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return small.ravel().tolist()


def scene_distance(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _camera_parts(photo: Photo) -> CameraParts:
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


def _cameras_compatible(a: CameraParts, b: CameraParts) -> bool:
    body_a, lens_a, focal_a = a
    body_b, lens_b, focal_b = b
    if body_a != body_b:
        return False
    if lens_a and lens_b and lens_a != lens_b:
        return False
    if focal_a is not None and focal_b is not None and focal_a > 0 and focal_b > 0:
        ratio = max(focal_a, focal_b) / min(focal_a, focal_b)
        if ratio > 1.25:
            return False
    return True


def group_photos(
    photos: list[Photo],
    gap: float = 1200.0,
    threshold: float = 0.09,
    burst_gap: float = 0.65,
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> None:
    """Assign ``photo.group`` in-place using two-stage burst + same-perch clustering."""
    if not photos:
        return

    ordered = sorted(photos, key=lambda p: (p.timestamp, p.path))

    # Stage 1: link high-speed continuous shutter bursts (e.g. 2-30 fps panning BIF)
    # where consecutive frames are <= burst_gap seconds apart from the same camera body.
    cameras: list[CameraParts] = []
    bursts: list[list[Photo]] = []
    previous = None
    for photo in ordered:
        camera = _camera_parts(photo)
        if (
            previous is not None
            and photo.timestamp - bursts[-1][-1].timestamp <= burst_gap
            and _cameras_compatible(camera, previous)
        ):
            bursts[-1].append(photo)
        else:
            bursts.append([photo])
            cameras.append(camera)
        previous = camera

    # Stage 2: merge same-perch bursts across longer gap using anchor comparison (no drift!)
    anchors = [burst[0] for burst in bursts]
    last = [burst[-1].timestamp for burst in bursts]
    # Convert descriptors once. Only materialize distances to the active anchors,
    # never an N x N distance matrix. Legacy catalogs can have missing features.
    lengths = np.array([len(p.feature) for p in anchors])
    matrix = np.zeros((len(anchors), lengths.max()), dtype=np.float32)
    for i, p in enumerate(anchors):
        matrix[i, :lengths[i]] = p.feature

    active: list[int] = []
    for i, burst in enumerate(bursts):
        if is_cancelled and is_cancelled():
            raise InterruptedError('分组已取消')
        start = anchors[i].timestamp
        active = [j for j in active if start - last[j] <= gap]
        # Preserve the newest-anchor tie break and compare to the original anchor.
        candidates = [j for j in reversed(active) if _cameras_compatible(cameras[i], cameras[j])]
        target = i
        if candidates:
            size = lengths[i]
            if size:
                delta = matrix[candidates, :size]
                delta -= matrix[i, :size]
                distances = np.abs(delta, out=delta).mean(axis=1)
                distances[lengths[candidates] != size] = 1.0
            else:
                distances = np.ones(len(candidates), dtype=np.float32)
            distances[~np.isfinite(distances)] = np.inf
            best = int(distances.argmin())
            if float(distances[best]) <= threshold:
                target = candidates[best]
        if target == i:
            active.append(i)
        else:
            last[target] = last[i]
        for photo in burst:
            photo.group = anchors[target].signature[:12]
