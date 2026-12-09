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


def _pchip_eval(xk: list[float] | np.ndarray, yk: list[float] | np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Evaluate a C1-smooth monotone cubic Hermite (Fritsch-Carlson PCHIP) curve without SciPy."""
    x = np.asarray(xk, dtype=np.float64)
    y = np.asarray(yk, dtype=np.float64)
    n = len(x)
    if n < 2:
        return np.asarray(x_eval, dtype=np.float64).copy()
    h = np.diff(x)
    delta = np.diff(y) / np.maximum(h, 1e-9)
    m = np.zeros(n, dtype=np.float64)
    if n == 2:
        m[:] = delta[0]
    else:
        for i in range(1, n - 1):
            if delta[i - 1] * delta[i] > 0.0:
                w1 = 2.0 * h[i] + h[i - 1]
                w2 = h[i] + 2.0 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        m0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / max(1e-9, h[0] + h[1])
        if m0 * delta[0] <= 0.0:
            m[0] = 0.0
        else:
            m[0] = float(np.clip(m0, -3.0 * abs(delta[0]), 3.0 * abs(delta[0])))
        mn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / max(1e-9, h[-1] + h[-2])
        if mn * delta[-1] <= 0.0:
            m[-1] = 0.0
        else:
            m[-1] = float(np.clip(mn, -3.0 * abs(delta[-1]), 3.0 * abs(delta[-1])))

    idx = np.clip(np.searchsorted(x, x_eval, side='right') - 1, 0, n - 2)
    t = (x_eval - x[idx]) / np.maximum(h[idx], 1e-9)
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y[idx]
        + (t3 - 2.0 * t2 + t) * h[idx] * m[idx]
        + (-2.0 * t3 + 3.0 * t2) * y[idx + 1]
        + (t3 - t2) * h[idx] * m[idx + 1]
    )


@lru_cache(maxsize=4)
def build_base_curve_lut16(midtone_ev: float = 0.55) -> np.ndarray:
    """Fallback gentle photographic base curve (16-bit -> 8-bit) when a RAW has no embedded preview.

    Lifts linear midtones by ~+0.55 EV with a smooth filmic highlight shoulder so white plumage
    never clips while restoring standard camera contrast over raw linear-calibrated LibRaw output.
    """
    x = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
    linear = np.power(x, 2.2)
    gain = float(2.0 ** float(midtone_ev))
    scaled = linear * gain
    knee = 0.78
    over = scaled > knee
    scaled = np.where(
        over,
        knee + (1.0 - knee) * np.tanh((scaled - knee) / (1.0 - knee)),
        scaled,
    )
    scaled = np.clip(scaled, 0.0, 1.0)
    lut = np.round(np.power(scaled, 1.0 / 2.2) * 255.0).astype(np.uint8)
    lut[0] = 0
    lut[-1] = 255
    lut.setflags(write=False)
    return lut


def _sample_luma_01(arr: np.ndarray, *, max_value: float) -> np.ndarray:
    """Extract Rec.709 sRGB luminance in [0, 1] from a small RGB sample array (trimming 2% border)."""
    h, w = arr.shape[:2]
    if h >= 32 and w >= 32:
        bh = max(1, h // 50)
        bw = max(1, w // 50)
        arr = arr[bh : h - bh, bw : w - bw]
    rgb = arr.astype(np.float32) * np.float32(1.0 / max_value)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def build_preview_matched_lut16(
    rgb16: np.ndarray,
    preview_image: Image.Image,
    *,
    min_ev: float = -0.6,
    max_ev: float = 2.5,
) -> tuple[np.ndarray, float]:
    """Fit a smooth, strictly monotone 16-bit -> 8-bit tone LUT matching a RAW decode to its camera preview.

    Aligns shadows, midtones, and highlights across brands (Sony DRO, Nikon ADL, Canon ALO, Fuji DR)
    with bounded per-knot gain so dark high-ISO noise never explodes and bright plumage keeps detail.
    Returns ``(lut16_uint8, estimated_midtone_ev)``.
    """
    h, w = rgb16.shape[:2]
    ref_rgb = preview_image if preview_image.mode == 'RGB' else preview_image.convert('RGB')
    owns_ref = ref_rgb is not preview_image
    try:
        ref_arr = np.asarray(ref_rgb)
        rh, rw = ref_arr.shape[:2]
        ref_step = max(1, max(rh, rw) // 256)
        ref_sub = ref_arr[::ref_step, ::ref_step, :3]
        y_ref = _sample_luma_01(ref_sub, max_value=255.0).ravel()
    finally:
        if owns_ref:
            ref_rgb.close()

    step = max(1, max(h, w) // 256)
    # When RAW is >=2x larger than the camera preview (e.g. 61MP RAW vs 1616px thumb),
    # average each 2x2 Bayer quad to match the preview's lower pixel-level ISO noise variance.
    if max(h, w) >= 2 * max(rh, rw) and h >= 4 and w >= 4 and step >= 2:
        h_e = (h // 2) * 2
        w_e = (w // 2) * 2
        s00 = rgb16[0:h_e:step, 0:w_e:step, :3].astype(np.float32)
        s01 = rgb16[0:h_e:step, 1:w_e:step, :3].astype(np.float32)
        s10 = rgb16[1:h_e:step, 0:w_e:step, :3].astype(np.float32)
        s11 = rgb16[1:h_e:step, 1:w_e:step, :3].astype(np.float32)
        mh = min(s00.shape[0], s01.shape[0], s10.shape[0], s11.shape[0])
        mw = min(s00.shape[1], s01.shape[1], s10.shape[1], s11.shape[1])
        raw_sub = 0.25 * (s00[:mh, :mw] + s01[:mh, :mw] + s10[:mh, :mw] + s11[:mh, :mw])
    else:
        raw_sub = rgb16[::step, ::step, :3]
    y_raw = _sample_luma_01(raw_sub, max_value=65535.0).ravel()

    if y_raw.size < 16 or y_ref.size < 16:
        return build_base_curve_lut16(), 0.55

    qs = (2.0, 10.0, 25.0, 50.0, 75.0, 90.0, 98.0)
    rx = np.percentile(y_raw, qs).astype(np.float64)
    ry = np.percentile(y_ref, qs).astype(np.float64)

    # Pitch-black / lens-cap frame: keep clean identity so black noise is never amplified
    if float(rx[-1]) < 0.015:
        ident = ((np.arange(65536, dtype=np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
        return ident, 0.0

    # Clamp effective gain in linear exposure space: y_srgb in [rx * 2^(min_ev/2.2), rx * 2^(max_ev/2.2)]
    min_mul = float(2.0 ** (min_ev / 2.2))
    max_mul = float(2.0 ** (max_ev / 2.2))
    ty = np.clip(ry, rx * min_mul, np.minimum(0.995, rx * max_mul))

    # Estimate midtone exposure shift for informative status display
    med_raw = max(1e-4, float(rx[3]))
    med_tgt = max(1e-4, float(ty[3]))
    est_ev = float(np.clip(2.2 * np.log2(med_tgt / med_raw), min_ev, max_ev))

    # Already closely matched -> skip curve warping
    if float(np.max(np.abs(ty - rx))) < 0.012:
        ident = ((np.arange(65536, dtype=np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
        return ident, 0.0

    # Collect interior knots inside [0.015, 0.975], merging overly close x values cleanly
    xs: list[float] = [0.0]
    ys: list[float] = [0.0]
    for xi, yi in zip(rx, ty):
        xf = float(xi)
        yf = float(yi)
        if 0.015 <= xf <= 0.975:
            if len(xs) > 1 and (xf - xs[-1]) < 0.018:
                xs[-1] = 0.5 * (xs[-1] + xf)
                ys[-1] = 0.5 * (ys[-1] + yf)
            else:
                xs.append(xf)
                ys.append(yf)
    xs.append(1.0)
    ys.append(1.0)

    if len(xs) <= 2:
        ident = ((np.arange(65536, dtype=np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
        return ident, 0.0

    # Enforce strict monotonicity and gentle slope bounds [0.12, 3.0] to prevent posterization/inversions
    for i in range(1, len(xs) - 1):
        dx = xs[i] - xs[i - 1]
        ys[i] = max(ys[i - 1] + 0.12 * dx, min(ys[i], ys[i - 1] + 3.0 * dx, 0.995))
    for i in range(len(xs) - 2, 0, -1):
        dx = xs[i + 1] - xs[i]
        ys[i] = min(ys[i + 1] - 0.12 * dx, max(ys[i], ys[i + 1] - 3.0 * dx, 0.005))
    for i in range(1, len(xs) - 1):
        ys[i] = max(ys[i - 1] + 1e-4, min(ys[i], ys[i + 1] - 1e-4))

    x_grid = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
    y_grid = _pchip_eval(xs, ys, x_grid)
    lut = np.round(np.clip(y_grid, 0.0, 1.0) * 255.0).astype(np.uint8)
    lut[0] = 0
    lut[-1] = 255
    return lut, round(est_ev, 2)


def apply_lut16_rgb(rgb16: np.ndarray, lut16: np.ndarray, *, chunk_rows: int = 256) -> np.ndarray:
    """Apply a 65,536-entry uint8 LUT to an HxWx3 uint16 RGB array in L2-cache-friendly row chunks."""
    out = np.empty(rgb16.shape, dtype=np.uint8)
    rows = rgb16.shape[0]
    step = max(16, int(chunk_rows))
    for y in range(0, rows, step):
        out[y : y + step] = lut16[rgb16[y : y + step]]
    return out

