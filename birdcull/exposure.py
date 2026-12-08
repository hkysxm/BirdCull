"""Fast non-destructive preview exposure adjustment (never modifies original files)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

MIN_EV = -3.0
MAX_EV = 3.0


def clamp_ev(ev: float) -> float:
    return round(min(MAX_EV, max(MIN_EV, float(ev))), 2)


@lru_cache(maxsize=128)
def _exposure_lut_tuple(ev_hundredths: int) -> tuple[int, ...]:
    """Precompute a smooth 256-entry sRGB -> linear -> 2^EV -> soft-knee -> sRGB LUT."""
    ev = ev_hundredths / 100.0
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    linear = np.power(x, 2.2)
    gain = float(2.0 ** ev)
    scaled = linear * gain
    # Gentle filmic highlight roll-off above 0.85 when brightening so white plumage keeps detail
    if ev > 0.0:
        knee = 0.85
        over = scaled > knee
        scaled = np.where(
            over,
            knee + (1.0 - knee) * np.tanh((scaled - knee) / (1.0 - knee)),
            scaled,
        )
    scaled = np.clip(scaled, 0.0, 1.0)
    out = np.round(np.power(scaled, 1.0 / 2.2) * 255.0).astype(np.uint8)
    return tuple(int(v) for v in out)


def apply_exposure_ev(image: Image.Image, ev: float) -> Image.Image:
    """Return a preview-adjusted RGB copy using a fast 256-entry LUT (originals untouched)."""
    ev = clamp_ev(ev)
    converted = image.mode != 'RGB'
    rgb = image.convert('RGB') if converted else image
    try:
        if abs(ev) < 1e-3:
            return rgb.copy()
        lut = list(_exposure_lut_tuple(int(round(ev * 100))))
        # Apply identical exposure curve across R, G, B channels via C-speed PIL point()
        return rgb.point(lut * 3)
    finally:
        if converted:
            rgb.close()
