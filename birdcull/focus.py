"""Subject-specific focus precision & sharpness assessment (bird + non-bird photos).

Key optical principles (v2.8 Dual-Regime ISO-Adaptive Crete + Tangential Cross-Correlation):
1. Evaluates subjects at native 1:1 pixel resolution (up to 2400px crop) without
   global downscaling that erases critical focus differences on 45-61MP bodies.
2. Dual-regime ISO-adaptive architecture (driven by EXIF ISO + multi-scale empirical noise):
   - **Low-ISO Precision Channel** (ISO <= 1600 & clean SNR): fine-scale Crete (2007)
     two-scale re-blur (``sigma=0.45`` vs ``sigma=2.2``) preserving 1-pixel feather barbs
     and tight distinction between tack-sharp vs slight focus miss.
   - **High-ISO Anti-Noise Channel** (ISO >= 6400 or heavy sensor/Bayer/NR grain; smoothly
     blended across ISO 1600–6400): selection-bias-free 4-orientation tangential gradient
     cross-correlation (``sigma=0.70`` vs ``sigma=2.4`` at symmetric 4px/6px lag) with
     Parseval 2D-integral energy ratios. Cancels white shot noise, dark-shadow Poisson noise,
     Bayer demosaic correlation, and clumpy camera-NR blotches in expectation — so dim forest
     ISO 6400–25600 sharp RAW/JPEGs are never crushed while OOF noisy/clumpy shots stay low.
3. Evaluates camera AF point and surrounding background ring with the exact same ISO regime
   for apples-to-apples back/front-focus miss detection and camera AF linkage.
4. Applies proportional segmentation-polygon boundary erosion (3% of short side)
   to strip YOLO11-seg mask-edge bleed onto sharp perches/reeds.
5. Supports class-agnostic salient focus-region detection for non-bird photos.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _parse_iso_value(iso: Any) -> float | None:
    """Parse EXIF ISO value (int, float, or string like '12800' / 'ISO 6400') into numeric ISO."""
    if iso is None or isinstance(iso, bool):
        return None
    if isinstance(iso, (int, float)):
        val = float(iso)
        return val if math.isfinite(val) and val > 0 else None
    text = str(iso).strip()
    if not text:
        return None
    match = re.search(r'(\d+(?:\.\d+)?)', text)
    if not match:
        return None
    try:
        val = float(match.group(1))
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def _grad_sq(g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute squared symmetrized adjacent-pixel Crete (2007) gradients ``(gx^2, gy^2, gx^2+gy^2)``.

    Unlike 2-pixel central differences ``0.5*(g[x+1]-g[x-1])`` which have a zero
    null at Nyquist (period-2 1-pixel feather barbs/fine barred plumage),
    symmetrized 1-pixel differences preserve full response on both ramps/edges
    and fine 1-pixel micro-detail.
    """
    c = g[1:-1, 1:-1]
    gx = 0.5 * (np.abs(g[1:-1, 2:] - c) + np.abs(c - g[1:-1, :-2]))
    gy = 0.5 * (np.abs(g[2:, 1:-1] - c) + np.abs(c - g[:-2, 1:-1]))
    gx_sq = gx * gx
    gy_sq = gy * gy
    return gx_sq, gy_sq, gx_sq + gy_sq


def _signed_grad(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed central gradients ``(dx, dy)`` for unbiased tangential cross-correlation."""
    dx = 0.5 * (g[1:-1, 2:] - g[1:-1, :-2])
    dy = 0.5 * (g[2:, 1:-1] - g[:-2, 1:-1])
    return dx, dy


def _fixed_tangent_energy(dx: np.ndarray, dy: np.ndarray, d: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Selection-bias-free 4-orientation tangential cross-correlation energy at symmetric lag ``+/-d``.

    For each fixed edge orientation (horizontal, vertical, +/-45 deg), multiplies the normal
    gradient at ``p + d*tangent`` with ``p - d*tangent`` (separation ``2*d`` px).
    Because no orientation is chosen per-pixel from noise, uncorrelated sensor/Bayer/NR noise
    has identically zero expected energy while real coherent edges retain full signal energy.
    """
    h, w = dx.shape
    if h <= 2 * d or w <= 2 * d:
        z = np.zeros((h, w), dtype=np.float32)
        return z, z, z
    sl = (slice(d, h - d), slice(d, w - d))
    dd = max(1, int(round(d * 0.75)))
    inv_s2 = 0.70710678

    ey = np.zeros((h, w), dtype=np.float32)
    ey[sl] = dy[d : h - d, 2 * d : w] * dy[d : h - d, 0 : w - 2 * d]

    ex = np.zeros((h, w), dtype=np.float32)
    ex[sl] = dx[2 * d : h, d : w - d] * dx[0 : h - 2 * d, d : w - d]

    g2 = (dx + dy) * inv_s2
    e2 = np.zeros((h, w), dtype=np.float32)
    e2[sl] = g2[d - dd : h - d - dd, d + dd : w - d + dd] * g2[d + dd : h - d + dd, d - dd : w - d - dd]

    g3 = (dx - dy) * inv_s2
    e3 = np.zeros((h, w), dtype=np.float32)
    e3[sl] = g3[d + dd : h - d + dd, d + dd : w - d + dd] * g3[d - dd : h - d - dd, d - dd : w - d - dd]

    return 0.5 * (ex + ey + e2 + e3), ex, ey


def _estimate_noise_sigma(
    gray_raw: np.ndarray,
    m2_sq: np.ndarray,
    active: np.ndarray | None = None,
) -> float:
    """Unbiased structure-masked Immerkaer (1996) sensor luma noise estimator.

    Masks out edge/detail pixels using coarse gradient magnitude ``m2_sq``
    (bottom 45% smoothest pixels inside ``active``) before taking the full
    half-normal MAD (median * 1.4826 / 6.0), avoiding the 43% bias of truncating
    ``|resid|`` directly.
    """
    if gray_raw.shape[0] < 7 or gray_raw.shape[1] < 7:
        return 0.0
    resid = (
        gray_raw[:-2, :-2] - 2.0 * gray_raw[:-2, 1:-1] + gray_raw[:-2, 2:]
        - 2.0 * gray_raw[1:-1, :-2] + 4.0 * gray_raw[1:-1, 1:-1] - 2.0 * gray_raw[1:-1, 2:]
        + gray_raw[2:, :-2] - 2.0 * gray_raw[2:, 1:-1] + gray_raw[2:, 2:]
    )
    abs_r = np.abs(resid)
    if active is not None and int(active.sum()) >= 64:
        r_vals = abs_r[active]
        m2_vals = m2_sq[active]
    else:
        r_vals = abs_r.ravel()
        m2_vals = m2_sq.ravel()
    if r_vals.size < 16:
        return 0.0
    smooth_thr = float(np.percentile(m2_vals, 45))
    smooth_r = r_vals[m2_vals <= smooth_thr]
    if smooth_r.size < 16:
        smooth_r = r_vals
    return float(np.median(smooth_r) * 1.4826 / 6.0)


def _compute_focus_maps(sample: Image.Image, active: np.ndarray) -> dict[str, Any]:
    """Build two-scale noise-calibrated Crete re-blur gradient maps strictly calibrated on ``active``."""
    gray_im = sample.convert('L')
    gray_raw = np.asarray(gray_im, dtype=np.float32)

    # Mild Bayer/demosaic-safe scale (0.45) vs optical re-blur reference (2.2)
    g1 = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(0.45)), dtype=np.float32)
    g2 = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32)
    gx1_sq, gy1_sq, m1_sq = _grad_sq(g1)
    gx2_sq, gy2_sq, m2_sq = _grad_sq(g2)

    raw_sigma = _estimate_noise_sigma(gray_raw, m2_sq, active)
    # Real photographic sensor luma noise stays <= ~22 gray levels (even at ISO 51200);
    # capping prevents non-photographic full-scale white-static or period-2 textures from being zeroed.
    noise_floor = min(raw_sigma, 22.0)

    a_m1_sq = m1_sq[active]
    a_m2_sq = m2_sq[active]
    q_thr = float(np.percentile(a_m2_sq, 35)) if a_m2_sq.size else 0.0
    q_mask = a_m2_sq <= q_thr
    if int(q_mask.sum()) >= 24:
        # Median of adjacent-gradient magnitude on white noise ~= 1.15 * sigma_grad
        emp_s1 = math.sqrt(float(np.median(a_m1_sq[q_mask]))) / 1.15
        emp_s2 = math.sqrt(float(np.median(a_m2_sq[q_mask]))) / 1.15
    else:
        emp_s1, emp_s2 = 0.0, 0.0

    if raw_sigma > 26.0:
        s1_noise = min(0.75 * noise_floor, 14.0)
        s2_noise = min(0.10 * noise_floor, 2.2)
    else:
        # Taking max of analytical white-noise propagation (m1_med ~= 0.97*sigma on adjacent diff)
        # and empirical quiet-zone floor suppresses both raw Gaussian sensor noise and clumpy JPEG NR.
        s1_noise = max(0.88 * noise_floor, min(emp_s1, 18.0))
        s2_noise = max(0.09 * noise_floor, min(emp_s2, 3.2))

    s1_t2 = (2.55 * s1_noise) ** 2
    s2_t2 = (2.7 * s2_noise) ** 2
    ax1_t2 = (2.1 * s1_noise) ** 2
    ax2_t2 = (2.2 * s2_noise) ** 2

    r1 = np.sqrt(np.maximum(0.0, m1_sq - s1_t2))
    r2 = np.sqrt(np.maximum(0.0, m2_sq - s2_t2))
    rx1 = np.sqrt(np.maximum(0.0, gx1_sq - ax1_t2))
    rx2 = np.sqrt(np.maximum(0.0, gx2_sq - ax2_t2))
    ry1 = np.sqrt(np.maximum(0.0, gy1_sq - ax1_t2))
    ry2 = np.sqrt(np.maximum(0.0, gy2_sq - ax2_t2))

    edge_m2_t2 = max(1.4, 3.4 * s2_noise) ** 2
    edge_m1_t2 = max(6.0, 5.8 * s1_noise) ** 2
    real_edge = (m2_sq > edge_m2_t2) | (m1_sq > edge_m1_t2)
    diff = np.maximum(0.0, r1 - r2)
    detail_energy = np.where(real_edge, diff * diff, 0.0)

    return {
        'gray_im': gray_im,
        'gray_raw': gray_raw,
        'r1': r1,
        'r2': r2,
        'rx1': rx1,
        'rx2': rx2,
        'ry1': ry1,
        'ry2': ry2,
        'gx2_abs': np.sqrt(gx2_sq),
        'gy2_abs': np.sqrt(gy2_sq),
        'm2_sq': m2_sq,
        'real_edge': real_edge,
        'detail_energy': detail_energy,
        'noise_floor': raw_sigma,
        's1_noise': s1_noise,
        's2_noise': s2_noise,
    }


def _compute_high_iso_maps(gray_im: Image.Image, active: np.ndarray) -> dict[str, Any]:
    """Build unbiased high-ISO tangential cross-correlation maps (``sigma=0.70`` vs ``sigma=2.4``)."""
    ga = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(0.70)), dtype=np.float32)
    gb = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(2.4)), dtype=np.float32)
    dxa, dya = _signed_grad(ga)
    dxb, dyb = _signed_grad(gb)

    ea2, exa2, eya2 = _fixed_tangent_energy(dxa, dya, d=2)
    eb2, exb2, eyb2 = _fixed_tangent_energy(dxb, dyb, d=2)
    ea3, exa3, eya3 = _fixed_tangent_energy(dxa, dya, d=3)
    eb3, exb3, eyb3 = _fixed_tangent_energy(dxb, dyb, d=3)

    ma2 = dxa * dxa + dya * dya
    mb2 = dxb * dxb + dyb * dyb
    mb2_act = mb2[active]
    ma2_act = ma2[active]
    if mb2_act.size >= 64:
        q_b_thr = float(np.percentile(mb2_act, 50))
        q_a_thr = float(np.percentile(ma2_act, 65))
        q_mask = active & (mb2 <= q_b_thr) & (ma2 <= q_a_thr)
        if int(q_mask.sum()) < 64:
            q_mask = active
    else:
        q_mask = active

    def _neg_mad(arr: np.ndarray) -> float:
        v = arr[q_mask]
        neg = v[v < 0.0]
        if neg.size < 24:
            return 0.0
        return float(np.median(np.abs(neg)) * 1.4826)

    std_ea2 = _neg_mad(ea2)
    std_ea3 = _neg_mad(ea3)
    std_eb3 = _neg_mad(eb3)
    is_clumpy = std_eb3 > max(0.30, 0.055 * max(1.0, std_ea3))

    # Quiet-zone self-energy baseline (used strictly on cross-correlation-verified high-SNR curved eyes)
    q_self_mask = active & (mb2 <= float(np.percentile(mb2_act, 40))) if mb2_act.size >= 40 else active
    q_ma = float(np.mean(ma2[q_self_mask])) if np.any(q_self_mask) else 0.0
    q_mb = float(np.mean(mb2[q_self_mask])) if np.any(q_self_mask) else 0.0

    return {
        'ea2': ea2,
        'eb2': eb2,
        'exa2': exa2,
        'eya2': eya2,
        'exb2': exb2,
        'eyb2': eyb2,
        'ea3': ea3,
        'eb3': eb3,
        'exa3': exa3,
        'eya3': eya3,
        'exb3': exb3,
        'eyb3': eyb3,
        'ma2': ma2,
        'mb2': mb2,
        'std_ea2': std_ea2,
        'std_ea3': std_ea3,
        'std_eb3': std_eb3,
        'is_clumpy': is_clumpy,
        'q_ma': q_ma,
        'q_mb': q_mb,
    }


def _s_energy(e_fine: float, e_coarse: float) -> float:
    """Exact Parseval 2D-integral edge acutance ratio ``1 - E_coarse / E_fine``."""
    if e_fine <= 1e-3:
        return 0.0
    return max(0.0, 1.0 - max(0.0, e_coarse) / e_fine)


def _score_high_iso_tile(
    hmaps: dict[str, Any],
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    sub_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Score a masked tile using the High-ISO unbiased tangential cross-correlation model."""
    n_sub = int(sub_mask.sum())
    if n_sub < 24:
        return 0.0, 0.0, 0.0

    is_clumpy = bool(hmaps['is_clumpy'])
    if is_clumpy:
        m_ea = float(np.mean(hmaps['ea3'][y0:y1, x0:x1][sub_mask]))
        m_eb = float(np.mean(hmaps['eb3'][y0:y1, x0:x1][sub_mask]))
        pxa = float(np.mean(hmaps['exa3'][y0:y1, x0:x1][sub_mask]))
        pya = float(np.mean(hmaps['eya3'][y0:y1, x0:x1][sub_mask]))
        pxb = float(np.mean(hmaps['exb3'][y0:y1, x0:x1][sub_mask]))
        pyb = float(np.mean(hmaps['eyb3'][y0:y1, x0:x1][sub_mask]))
        eff_n = max(2.0, n_sub / 64.0)
        fl = max(0.9, 3.6 * float(hmaps['std_ea3']) / math.sqrt(eff_n))
    else:
        m_ea = float(np.mean(hmaps['ea2'][y0:y1, x0:x1][sub_mask]))
        m_eb = float(np.mean(hmaps['eb2'][y0:y1, x0:x1][sub_mask]))
        pxa = float(np.mean(hmaps['exa2'][y0:y1, x0:x1][sub_mask]))
        pya = float(np.mean(hmaps['eya2'][y0:y1, x0:x1][sub_mask]))
        pxb = float(np.mean(hmaps['exb2'][y0:y1, x0:x1][sub_mask]))
        pyb = float(np.mean(hmaps['eyb2'][y0:y1, x0:x1][sub_mask]))
        eff_n = max(4.0, n_sub / 10.0)
        fl = max(0.7, 3.0 * float(hmaps['std_ea2']) / math.sqrt(eff_n))

    se = max(0.0, m_eb) + 0.35 * max(0.0, m_ea)
    det_e = max(0.0, m_ea)
    if m_ea <= fl * 0.55:
        return 0.0, se, det_e

    s_iso = _s_energy(m_ea, m_eb)
    # On small curved sharp eyes/catchlights (high SNR excess, non-clumpy), lag-2 4px chord
    # slightly attenuates tight curves; self-energy excess recovers exact eye sharpness safely
    # because the tile already passed the unbiased cross-correlation gate (m_ea > fl).
    if not is_clumpy and m_ea > fl:
        q_ma = float(hmaps['q_ma'])
        q_mb = float(hmaps['q_mb'])
        n_ma = float(np.mean(hmaps['ma2'][y0:y1, x0:x1][sub_mask])) - q_ma
        if n_ma > max(15.0, 1.8 * q_ma):
            n_mb = max(0.0, float(np.mean(hmaps['mb2'][y0:y1, x0:x1][sub_mask])) - q_mb)
            s_self = _s_energy(n_ma, n_mb)
            if s_self > s_iso:
                s_iso = s_self

    s_dir = s_iso
    eb_gate = max(0.6, 2.0 * float(hmaps['std_eb3']))
    if pxb > eb_gate and pyb > eb_gate and min(pxb, pyb) >= 0.25 * max(pxb, pyb):
        sx = _s_energy(pxa, pxb) if pxa > fl * 0.2 else 0.0
        sy = _s_energy(pya, pyb) if pya > fl * 0.2 else 0.0
        s_dir = 0.55 * s_iso + 0.45 * min(sx, sy)

    sig_ratio = m_ea / max(0.4, fl)
    sig_gate = min(1.0, max(0.0, (sig_ratio - 0.60) / 1.45))
    abs_gate = min(1.0, math.sqrt(max(0.0, m_ea)) / 1.4)
    s_eff = max(0.0, s_dir - 0.21)
    acut = 100.0 * (1.0 - math.exp(-4.5 * (s_eff ** 1.50)))
    return float(min(100.0, max(0.0, sig_gate * abs_gate * acut))), se, det_e


def _score_high_iso_patches(
    hmaps: dict[str, Any],
    active: np.ndarray,
    scale: float = 1.0,
    min_cov: float = 0.38,
) -> tuple[float, float, list[float], float]:
    """Evaluate local patches inside ``active`` using the High-ISO unbiased channel."""
    mh, mw = active.shape
    patch = max(24, min(64, min(mw, mh) // 5))
    stride = max(12, patch // 2)
    candidates: list[tuple[float, float, float, float, float]] = []

    for y0 in range(0, max(1, mh - patch + 1), stride):
        y1 = min(mh, y0 + patch)
        for x0 in range(0, max(1, mw - patch + 1), stride):
            x1 = min(mw, x0 + patch)
            sub_m = active[y0:y1, x0:x1]
            if sub_m.size and float(sub_m.mean()) >= min_cov:
                sc, se, de = _score_high_iso_tile(hmaps, y0, y1, x0, x1, sub_m)
                cx = ((x0 + x1) * 0.5 + 1.0) / scale
                cy = ((y0 + y1) * 0.5 + 1.0) / scale
                candidates.append((sc, se, de, cx, cy))

    if not candidates:
        sc, _se, de = _score_high_iso_tile(hmaps, 0, mh, 0, mw, active)
        return sc, de, [round(mw * 0.5 / scale, 1), round(mh * 0.5 / scale, 1)], sc

    max_se = max(c[1] for c in candidates)
    prominent = [c for c in candidates if c[1] >= max(0.5, 0.10 * max_se)] or candidates
    prominent.sort(key=lambda c: c[0], reverse=True)

    top = prominent[: min(3, len(prominent))]
    if len(top) >= 2 and top[0][0] > top[1][0] + 16.0:
        # Preserve isolated tack-sharp eye on a shallow-DoF soft body
        weights = [1.0, 0.25, 0.10][: len(top)]
    else:
        weights = [0.6 ** i for i in range(len(top))]
    w_sum = sum(weights)
    peak_score = sum(c[0] * w for c, w in zip(top, weights)) / w_sum
    peak_det = sum(c[2] * w for c, w in zip(top, weights)) / w_sum
    peak_point = [round(top[0][3], 1), round(top[0][4], 1)]

    # Global 1D panning motion-blur penalty across noise-free X vs Y cross-correlated energies
    g_xb = max(0.0, float(np.mean(hmaps['exb2'][active])))
    g_yb = max(0.0, float(np.mean(hmaps['eyb2'][active])))
    if g_xb > 0.35 and g_yb > 0.35 and min(g_xb, g_yb) >= 0.12 * max(g_xb, g_yb):
        g_xa = max(0.0, float(np.mean(hmaps['exa2'][active])))
        g_ya = max(0.0, float(np.mean(hmaps['eya2'][active])))
        gsx = _s_energy(g_xa, g_xb) if g_xa > 0.2 else 0.0
        gsy = _s_energy(g_ya, g_yb) if g_ya > 0.2 else 0.0
        hi_ax, lo_ax = max(gsx, gsy), min(gsx, gsy)
        if hi_ax > 0.65 and lo_ax < 0.31 and (hi_ax - lo_ax) > 0.44:
            peak_score *= max(0.45, 1.0 - 1.4 * ((hi_ax - lo_ax) - 0.32))

    body_score = float(np.mean([c[0] for c in prominent]))
    return float(peak_score), float(peak_det), peak_point, body_score


def _resolve_focus_regime(iso_val: float | None, low_maps: dict[str, Any]) -> tuple[float, str]:
    """Compute smooth high-ISO channel blend weight ``w in [0, 1]`` from EXIF ISO + multi-scale noise."""
    raw_sig = float(low_maps['noise_floor'])
    s1_n = float(low_maps['s1_noise'])
    s2_n = float(low_maps['s2_noise'])

    # Non-photographic full-scale static textures (raw_sig > 26) are never real camera high-ISO noise
    if raw_sig > 26.0 and iso_val is None:
        return 0.0, 'low_iso'

    # Only trust quiet-zone s1_n (Bayer demosaic correlation is ~2.2-2.7x raw_sig) when real sensor
    # noise (raw_sig >= 2.1) or clumpy camera NR (raw_sig >= 0.40 & s2_n >= 0.75) is present;
    # capping at 3.0 * raw_sig prevents clean low-ISO JPEG dense textures/feathers from falsely triggering high-ISO.
    if raw_sig > 26.0:
        eff_noise = 0.0
    elif raw_sig >= 2.1:
        eff_noise = max(raw_sig, min(s1_n, 3.0 * raw_sig), 4.0 * s2_n)
    elif raw_sig >= 0.40 and s2_n >= 0.75:
        eff_noise = max(raw_sig, 4.0 * s2_n)
    else:
        eff_noise = raw_sig

    iso_w = 0.0
    if iso_val is not None:
        if iso_val >= 6400.0:
            iso_w = 1.0
        elif iso_val > 1600.0:
            iso_w = math.log2(iso_val / 1600.0) / 2.0
        # If an ISO 6400+ photo was already cleanly AI-denoised (e.g. DxO PureRAW), stay mostly low-ISO
        if iso_w > 0.0 and eff_noise < 0.85 and s1_n < 1.8:
            iso_w *= 0.25

    noise_w = min(1.0, max(0.0, (eff_noise - 2.3) / 3.2))
    hi_w = max(iso_w, noise_w)
    if hi_w <= 0.01:
        return 0.0, 'low_iso'
    if hi_w >= 0.70:
        return hi_w, 'high_iso'
    return hi_w, 'hybrid_iso'


def _axis_acutance(r1_v: np.ndarray, r2_v: np.ndarray) -> float:
    """Compute directional Crete re-blur ratio on the strongest 40% ridge along one axis."""
    if r1_v.size == 0 or float(np.sum(r1_v)) <= 1e-3:
        return 0.0
    thr = float(np.percentile(r1_v, 60))
    keep = r1_v >= thr
    s_d = float(np.sum(r1_v[keep]))
    if s_d <= 1e-3:
        return 0.0
    return float(np.sum(np.maximum(0.0, r1_v[keep] - r2_v[keep])) / s_d)


def _score_tile(
    maps: dict[str, Any],
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    sub_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Score a masked tile ``[y0:y1, x0:x1]`` -> ``(score_0_100, struct_energy, detail_energy)``."""
    if not np.any(sub_mask):
        return 0.0, 0.0, 0.0

    m2_sq_tile = maps['m2_sq'][y0:y1, x0:x1]
    det_tile = maps['detail_energy'][y0:y1, x0:x1]
    det_e = float(np.mean(det_tile[sub_mask]))
    struct_e = float(np.mean(m2_sq_tile[sub_mask])) + 0.35 * det_e

    edge_m = sub_mask & maps['real_edge'][y0:y1, x0:x1]
    if int(edge_m.sum()) < 8:
        return 0.0, struct_e, det_e

    r1_v = maps['r1'][y0:y1, x0:x1][edge_m]
    r2_v = maps['r2'][y0:y1, x0:x1][edge_m]
    ridge_thr = float(np.percentile(r1_v, 65))
    keep = r1_v >= ridge_thr
    r1_k = r1_v[keep]
    r2_k = r2_v[keep]
    sum_r1 = float(np.sum(r1_k))
    if sum_r1 <= 1e-3:
        return 0.0, struct_e, det_e

    s_iso = float(np.sum(np.maximum(0.0, r1_k - r2_k)) / sum_r1)

    # Gate directional check on coarse 2D structure (gx2, gy2) so 1D panning motion blur
    # cannot evade penalties by wiping out fine gradients along the motion axis.
    ex2 = float(np.sum(maps['gx2_abs'][y0:y1, x0:x1][edge_m]))
    ey2 = float(np.sum(maps['gy2_abs'][y0:y1, x0:x1][edge_m]))
    if min(ex2, ey2) >= 0.15 * max(ex2, ey2):
        sx = _axis_acutance(maps['rx1'][y0:y1, x0:x1][edge_m], maps['rx2'][y0:y1, x0:x1][edge_m])
        sy = _axis_acutance(maps['ry1'][y0:y1, x0:x1][edge_m], maps['ry2'][y0:y1, x0:x1][edge_m])
        s_dir = 0.50 * s_iso + 0.50 * min(sx, sy)
    else:
        s_dir = s_iso

    s_eff = max(0.0, s_dir - 0.14)
    acutance = 100.0 * (1.0 - math.exp(-3.45 * (s_eff ** 1.32)))
    det_score = 100.0 * (1.0 - math.exp(-math.log1p(det_e) / 4.8))
    ridge_str = float(np.mean(r1_k))
    snr_gate = min(1.0, ridge_str / max(4.2, 2.2 * maps['s1_noise'] + 2.8))
    comb = snr_gate * (0.85 * acutance + 0.15 * det_score)
    return float(min(100.0, max(0.0, comb))), struct_e, det_e


def _score_subject_patches(
    maps: dict[str, Any],
    active: np.ndarray,
    scale: float = 1.0,
    min_cov: float = 0.40,
) -> tuple[float, float, list[float], float]:
    """Evaluate local patches inside ``active`` and lock onto the sharpest prominent features.

    Returns ``(peak_score, peak_detail_energy, peak_point_xy, body_score)``.
    """
    mh, mw = active.shape
    patch = max(16, min(96, min(mw, mh) // 4))
    stride = max(8, patch // 2)
    candidates: list[tuple[float, float, float, float, float]] = []

    for y0 in range(0, max(1, mh - patch + 1), stride):
        y1 = min(mh, y0 + patch)
        for x0 in range(0, max(1, mw - patch + 1), stride):
            x1 = min(mw, x0 + patch)
            sub_m = active[y0:y1, x0:x1]
            if sub_m.size and float(sub_m.mean()) >= min_cov:
                sc, se, de = _score_tile(maps, y0, y1, x0, x1, sub_m)
                cx = ((x0 + x1) * 0.5 + 1.0) / scale
                cy = ((y0 + y1) * 0.5 + 1.0) / scale
                candidates.append((sc, se, de, cx, cy))

    if not candidates:
        sc, _se, de = _score_tile(maps, 0, mh, 0, mw, active)
        return sc, de, [round(mw * 0.5 / scale, 1), round(mh * 0.5 / scale, 1)], sc

    # Filter to structurally prominent patches so faint noise ripples never beat real bird detail
    max_se = max(c[1] for c in candidates)
    prominent = [c for c in candidates if c[1] >= max(1.0, 0.15 * max_se)] or candidates
    prominent.sort(key=lambda c: c[0], reverse=True)

    # Decay-weighted top 1-3 patches preserve tack-sharp eye scores even with shallow DoF body bokeh
    top = prominent[: min(3, len(prominent))]
    weights = [0.6 ** i for i in range(len(top))]
    w_sum = sum(weights)
    peak_score = sum(c[0] * w for c, w in zip(top, weights)) / w_sum
    peak_det = sum(c[2] * w for c, w in zip(top, weights)) / w_sum
    peak_point = [round(top[0][3], 1), round(top[0][4], 1)]

    # Global 1D motion-blur anisotropy penalty across all real subject edges
    g_edge = active & maps['real_edge']
    if int(g_edge.sum()) >= 32:
        ex2 = float(np.sum(maps['gx2_abs'][g_edge]))
        ey2 = float(np.sum(maps['gy2_abs'][g_edge]))
        if min(ex2, ey2) >= 0.15 * max(ex2, ey2):
            gsx = _axis_acutance(maps['rx1'][g_edge], maps['rx2'][g_edge])
            gsy = _axis_acutance(maps['ry1'][g_edge], maps['ry2'][g_edge])
            hi_ax, lo_ax = max(gsx, gsy), min(gsx, gsy)
            if hi_ax > 0.35 and (hi_ax - lo_ax) > 0.16:
                aniso_factor = max(0.55, 1.0 - 1.4 * ((hi_ax - lo_ax) - 0.14))
                peak_score *= aniso_factor

    body_score = float(np.mean([c[0] for c in prominent]))
    return float(peak_score), float(peak_det), peak_point, body_score


def assess_subject_focus(
    image: Image.Image,
    polygon: list[list[float]] | list[tuple[float, float]] | None = None,
    context_image: Image.Image | None = None,
    context_box: tuple[int, int, int, int] | None = None,
    af_point_local: tuple[float, float] | None = None,
    af_fusion: str = 'camera_af',
    iso: int | float | str | None = None,
) -> dict[str, Any]:
    """Evaluate focus precision, local peak sharpness, noise floor, and bokeh contrast.

    Automatically blends the Low-ISO precision Crete re-blur channel and the High-ISO
    unbiased tangential cross-correlation channel based on EXIF ``iso`` and empirical
    multi-scale noise/NR grain estimation.
    """
    iso_val = _parse_iso_value(iso)
    w, h = image.size
    if min(w, h) < 16:
        return {
            'sharpness': 0.0,
            'peak_sharpness': 0.0,
            'noise_floor': 0.0,
            'bg_contrast': 1.0,
            'exposure': 0.0,
            'score': 0.0,
            'focus_status': '主体像素不足，无法评估',
            'focus_point': None,
            'used_camera_af': False,
            'af_fusion_state': 'insufficient',
            'focus_regime': 'low_iso',
            'iso_used': int(round(iso_val)) if iso_val is not None else None,
        }

    # Preserve native 1:1 micro-contrast up to 2400px; for giant close-ups (>2400px),
    # cap gently at 2400px so 1:1 eye texture stays sharp and fast.
    scale = 1.0
    if max(w, h) > 2400:
        scale = 2400.0 / max(w, h)
        sample = image.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.BICUBIC)
    else:
        sample = image

    sw, sh = sample.size
    mask = Image.new('L', (sw, sh), 0)
    min_dim = min(sw, sh)
    if polygon and len(polygon) >= 3:
        scaled_poly = [(float(px) * scale, float(py) * scale) for px, py in polygon]
        ImageDraw.Draw(mask).polygon(scaled_poly, fill=255)
        # Proportional erosion (~3% of short side, odd 1..17) strips YOLO11-seg's upscaled
        # 160x160 mask-edge bleed onto razor-sharp reeds/twigs behind blurry birds.
        erode_size = max(1, min(17, int(round(min_dim * 0.03)) | 1))
        if erode_size > 1:
            eroded = mask.filter(ImageFilter.MinFilter(erode_size))
            if np.count_nonzero(np.asarray(eroded)[1:-1, 1:-1] > 0) >= 64:
                mask = eroded
    else:
        # Box-only fallback already has an 11% inward margin on all four sides.
        ImageDraw.Draw(mask).ellipse((sw * 0.11, sh * 0.11, sw * 0.89, sh * 0.89), fill=255)

    active = np.asarray(mask)[1:-1, 1:-1] > 0
    if int(active.sum()) < 24:
        return {
            'sharpness': 0.0,
            'peak_sharpness': 0.0,
            'noise_floor': 0.0,
            'bg_contrast': 1.0,
            'exposure': 0.0,
            'score': 0.0,
            'focus_status': '主体有效像素不足，无法评估',
            'focus_point': None,
            'used_camera_af': False,
            'af_fusion_state': 'insufficient',
            'focus_regime': 'low_iso',
            'iso_used': int(round(iso_val)) if iso_val is not None else None,
        }

    maps = _compute_focus_maps(sample, active)
    noise_floor = float(maps['noise_floor'])
    body_energy = float(np.mean(maps['detail_energy'][active]))
    low_peak, low_energy, low_point, low_body = _score_subject_patches(maps, active, scale=scale)

    hi_w, focus_regime = _resolve_focus_regime(iso_val, maps)
    hmaps: dict[str, Any] | None = None
    eff_hi_w = 0.0
    if hi_w > 0.01:
        hmaps = _compute_high_iso_maps(maps['gray_im'], active)
        hi_peak, hi_energy, hi_point, hi_body = _score_high_iso_patches(hmaps, active, scale=scale)
        if hmaps['is_clumpy'] and low_peak < 68.0:
            eff_hi_w = max(hi_w, 0.95)
            focus_regime = 'high_iso'
        else:
            eff_hi_w = hi_w
        # When Low-ISO Crete unambiguously locks >= 68 AFTER its strict 2.55*s1_noise suppression,
        # the edges have extreme SNR (>5x above noise, e.g. sharp eye catchlights or fine barred textures);
        # preserve that 1px sharp lock (OOF clumpy NR stays << 68, so noise can never pass this guard).
        if low_peak >= 68.0 and low_peak > hi_peak:
            hi_peak_eff = low_peak
            hi_body_eff = max(hi_body, low_body)
            hi_energy_eff = max(hi_energy, low_energy)
            hi_point_eff = low_point
        else:
            hi_peak_eff = hi_peak
            hi_body_eff = hi_body
            hi_energy_eff = hi_energy
            hi_point_eff = hi_point
        peak_score = (1.0 - eff_hi_w) * low_peak + eff_hi_w * hi_peak_eff
        peak_energy = (1.0 - eff_hi_w) * low_energy + eff_hi_w * hi_energy_eff
        body_score = (1.0 - eff_hi_w) * low_body + eff_hi_w * hi_body_eff
        detected_peak_point = hi_point_eff if eff_hi_w >= 0.5 else low_point
        if eff_hi_w >= 0.5 and not (low_peak >= 68.0 and low_peak > hi_peak):
            body_energy = max(0.0, float(np.mean(hmaps['ea3' if hmaps['is_clumpy'] else 'ea2'][active])))
    else:
        peak_score, peak_energy, detected_peak_point, body_score = low_peak, low_energy, low_point, low_body

    peak_point = list(detected_peak_point)

    # Evaluate sharpness at camera shooting AF point using the exact same ISO regime
    mh, mw = active.shape
    used_camera_af = False
    af_score: float | None = None
    af_energy: float | None = None
    af_pt_coords: list[float] | None = None
    if af_point_local is not None:
        ax_s = float(af_point_local[0]) * scale - 1.0
        ay_s = float(af_point_local[1]) * scale - 1.0
        if 0.0 <= ax_s < mw and 0.0 <= ay_s < mh:
            rad = max(14, min(64, int(min(mw, mh) * 0.14)))
            x0, x1 = max(0, int(ax_s - rad)), min(mw, int(ax_s + rad))
            y0, y1 = max(0, int(ay_s - rad)), min(mh, int(ay_s + rad))
            sub_m = active[y0:y1, x0:x1]
            if int(sub_m.sum()) >= 24:
                def _eval_af_box(by0: int, by1: int, bx0: int, bx1: int, bm: np.ndarray) -> tuple[float, float]:
                    lsc, _lse, lde = _score_tile(maps, by0, by1, bx0, bx1, bm)
                    if hmaps is not None and eff_hi_w > 0.01:
                        hsc, _hse, hde = _score_high_iso_tile(hmaps, by0, by1, bx0, bx1, bm)
                        return (1.0 - eff_hi_w) * lsc + eff_hi_w * hsc, (1.0 - eff_hi_w) * lde + eff_hi_w * hde
                    return lsc, lde

                # Score whole AF window and best sub-quadrant (handles eyes inside larger AF boxes)
                af_sc, af_de = _eval_af_box(y0, y1, x0, x1, sub_m)
                if (y1 - y0) >= 40 and (x1 - x0) >= 40:
                    my, mx = (y0 + y1) // 2, (x0 + x1) // 2
                    for qy0, qy1 in ((y0, my), (my, y1)):
                        for qx0, qx1 in ((x0, mx), (mx, x1)):
                            qm = active[qy0:qy1, qx0:qx1]
                            if int(qm.sum()) >= 24:
                                qsc, qde = _eval_af_box(qy0, qy1, qx0, qx1, qm)
                                if qsc > af_sc:
                                    af_sc, af_de = qsc, qde
                af_score = af_sc
                af_energy = af_de
                used_camera_af = True
                af_pt_coords = [round(float(af_point_local[0]), 1), round(float(af_point_local[1]), 1)]

    af_fusion_state = 'detected_only'
    if af_score is not None and af_energy is not None and af_pt_coords is not None:
        if af_fusion == 'linked':
            if af_score >= peak_score - 14.0 or (peak_score > 0.0 and af_score >= 0.80 * peak_score):
                # Camera AF point and AI-detected subject peak confirm each other!
                raw_score = 0.50 * af_score + 0.42 * peak_score + 0.08 * body_score
                eff_peak_score = max(af_score, peak_score)
                eff_peak_energy = max(af_energy, peak_energy)
                peak_point = af_pt_coords
                af_fusion_state = 'linked_confirmed'
            elif peak_score > af_score + 18.0 and peak_score >= 35.0:
                # Subject has a much sharper eye/head plane than lagged AF box -> trust detected eye peak!
                raw_score = 0.08 * af_score + 0.86 * peak_score + 0.06 * body_score
                eff_peak_score = peak_score
                eff_peak_energy = peak_energy
                peak_point = detected_peak_point
                af_fusion_state = 'linked_peak_refined'
            else:
                raw_score = 0.38 * af_score + 0.54 * peak_score + 0.08 * body_score
                eff_peak_score = 0.40 * af_score + 0.60 * peak_score
                eff_peak_energy = 0.40 * af_energy + 0.60 * peak_energy
                peak_point = detected_peak_point
                af_fusion_state = 'linked_balanced'
        else:
            raw_score = 0.65 * af_score + 0.25 * peak_score + 0.10 * body_score
            eff_peak_score = af_score
            eff_peak_energy = af_energy
            peak_point = af_pt_coords
            af_fusion_state = 'camera_af_direct'
    else:
        raw_score = 0.90 * peak_score + 0.10 * body_score
        eff_peak_score = peak_score
        eff_peak_energy = peak_energy

    # Apples-to-apples background ring sharpness comparison (same ISO regime!)
    bg_contrast = 1.0
    bg_score = 0.0
    if context_image is not None and context_box is not None:
        bx1, by1, bx2, by2 = context_box
        pad_x = max(16, int((bx2 - bx1) * 0.28))
        pad_y = max(16, int((by2 - by1) * 0.28))
        rx1 = max(0, bx1 - pad_x)
        ry1 = max(0, by1 - pad_y)
        rx2 = min(context_image.width, bx2 + pad_x)
        ry2 = min(context_image.height, by2 + pad_y)
        if rx2 - rx1 > (bx2 - bx1) + 12 and ry2 - ry1 > (by2 - by1) + 12:
            ring_crop = context_image.crop((rx1, ry1, rx2, ry2))
            try:
                if scale < 1.0:
                    ring_crop = ring_crop.resize(
                        (max(24, int(round(ring_crop.width * scale))), max(24, int(round(ring_crop.height * scale)))),
                        Image.Resampling.BICUBIC,
                    )
                rw, rh = ring_crop.size
                if rw >= 16 and rh >= 16:
                    ring_mask = np.ones((rh - 2, rw - 2), dtype=bool)
                    ix1 = max(0, int(round((bx1 - rx1) * scale)) - 1)
                    iy1 = max(0, int(round((by1 - ry1) * scale)) - 1)
                    ix2 = min(rw - 2, int(round((bx2 - rx1) * scale)) + 1)
                    iy2 = min(rh - 2, int(round((by2 - ry1) * scale)) + 1)
                    ring_mask[iy1:iy2, ix1:ix2] = False
                    if int(ring_mask.sum()) >= 64:
                        ring_maps = _compute_focus_maps(ring_crop, ring_mask)
                        bg_low, _bg_det, _bg_pt, _bg_body = _score_subject_patches(
                            ring_maps, ring_mask, scale=scale, min_cov=0.25
                        )
                        if eff_hi_w > 0.01:
                            ring_hmaps = _compute_high_iso_maps(ring_maps['gray_im'], ring_mask)
                            bg_hi, _bhd, _bhp, _bhb = _score_high_iso_patches(
                                ring_hmaps, ring_mask, scale=scale, min_cov=0.25
                            )
                            bg_score = (1.0 - eff_hi_w) * bg_low + eff_hi_w * bg_hi
                        else:
                            bg_score = bg_low
                        bg_contrast = round((eff_peak_score + 8.0) / (bg_score + 8.0), 2)
            finally:
                ring_crop.close()

    pixels = maps['gray_raw'][1:-1, 1:-1][active]
    clipped = float(np.mean((pixels < 5.0) | (pixels > 250.0)))
    exposure = round(max(0.0, 100.0 * (1.0 - clipped)), 1)

    focus_miss = bg_score >= 58.0 and bg_score > raw_score + 18.0 and bg_contrast < 0.55 and raw_score < 60.0
    if focus_miss:
        raw_score *= 0.78

    score = round(min(100.0, max(0.0, raw_score)), 1)
    if focus_miss:
        status = '疑似跑焦（背景较主体更清晰）'
    elif score >= 68.0:
        status = '合焦清晰'
    elif score >= 45.0:
        status = '基本合焦'
    elif score >= 26.0:
        status = '疑似虚焦'
    else:
        status = '严重虚焦'

    return {
        'sharpness': round(body_energy, 1),
        'peak_sharpness': round(eff_peak_energy, 1),
        'noise_floor': round(noise_floor, 2),
        'bg_contrast': bg_contrast,
        'exposure': exposure,
        'score': score,
        'focus_status': status,
        'focus_point': peak_point,
        'used_camera_af': used_camera_af,
        'af_fusion_state': af_fusion_state,
        'focus_regime': focus_regime,
        'iso_used': int(round(iso_val)) if iso_val is not None else None,
    }


def subject_quality(image: Image.Image, polygon=None) -> tuple[float, float, float, str]:
    """Compatibility wrapper returning ``(sharpness, exposure, score, focus_status)``."""
    res = assess_subject_focus(image, polygon=polygon)
    return res['sharpness'], res['exposure'], res['score'], res['focus_status']


def quality(image: Image.Image) -> tuple[float, float, float]:
    """Whole-frame reference sharpness/exposure metric (used only for explicit tests)."""
    res = assess_subject_focus(image, polygon=None)
    score = round(0.85 * res['score'] + 0.15 * res['exposure'], 1)
    return res['sharpness'], res['exposure'], score


def detect_salient_subject_region(image: Image.Image) -> dict[str, Any] | None:
    """Class-agnostic focus-plane & salient foreground subject finder for non-bird photos.

    Instead of averaging blurry bokeh across the whole image, locates the
    contiguous sharpest foreground region (portraits, insects, flowers, pets,
    products, architecture) using noise-calibrated Crete detail energy and
    returns a subject box in ``image`` coordinates.
    Returns ``None`` only if the image is too small.
    """
    w, h = image.size
    if min(w, h) < 64:
        return None

    # Analyze on a working resolution ~640px wide for fast block-wise focus map
    work_scale = min(1.0, 640.0 / max(w, h))
    ww, wh = max(32, int(round(w * work_scale))), max(32, int(round(h * work_scale)))
    small = image.resize((ww, wh), Image.Resampling.BILINEAR) if work_scale < 1.0 else image

    full_active = np.ones((wh - 2, ww - 2), dtype=bool)
    maps = _compute_focus_maps(small, full_active)
    energy = maps['detail_energy']

    # Divide into a 16x16 grid of blocks
    grid = 16
    bh = max(2, energy.shape[0] // grid)
    bw = max(2, energy.shape[1] // grid)
    gh = energy.shape[0] // bh
    gw = energy.shape[1] // bw
    if gh < 3 or gw < 3:
        return None

    trimmed = energy[: gh * bh, : gw * bw]
    blocks = trimmed.reshape(gh, bh, gw, bw).mean(axis=(1, 3))

    # Gentle center/rule-of-thirds composition prior (never hides off-center sharp subjects)
    yy, xx = np.mgrid[0:gh, 0:gw]
    cy = (yy + 0.5) / gh - 0.5
    cx = (xx + 0.5) / gw - 0.5
    prior = 0.78 + 0.22 * np.exp(-2.2 * (cx * cx + cy * cy))
    weighted = blocks * prior

    max_val = float(weighted.max())
    if max_val < 2.5:
        # Uniformly blurry or flat image: evaluate central 50% subject zone honestly
        return {
            'box': [w * 0.25, h * 0.25, w * 0.75, h * 0.75],
            'confidence': 0.35,
            'category': 'salient',
            'category_label': '通用前景焦点区（画面整体较柔）',
        }

    # Find connected component around the peak focus cell above 28% of peak energy
    py, px = np.unravel_index(int(np.argmax(weighted)), weighted.shape)
    thresh = max(2.0, max_val * 0.28)
    active = weighted >= thresh

    visited = np.zeros_like(active, dtype=bool)
    stack = [(int(py), int(px))]
    visited[py, px] = True
    cells: list[tuple[int, int]] = []
    while stack:
        cy_i, cx_i = stack.pop()
        cells.append((cy_i, cx_i))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = cy_i + dy, cx_i + dx
                if 0 <= ny < gh and 0 <= nx < gw and not visited[ny, nx] and active[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

    ys = [c[0] for c in cells]
    xs = [c[1] for c in cells]
    # Add a small margin so the full focused subject is enclosed
    x1 = max(0.0, (min(xs) - 0.4) * bw / work_scale)
    y1 = max(0.0, (min(ys) - 0.4) * bh / work_scale)
    x2 = min(float(w), (max(xs) + 1.4) * bw / work_scale)
    y2 = min(float(h), (max(ys) + 1.4) * bh / work_scale)

    # Ensure minimum sensible box size (at least 12% of smaller dimension)
    min_box = min(w, h) * 0.12
    if (x2 - x1) < min_box:
        mid = (x1 + x2) * 0.5
        x1, x2 = max(0.0, mid - min_box * 0.5), min(float(w), mid + min_box * 0.5)
    if (y2 - y1) < min_box:
        mid = (y1 + y2) * 0.5
        y1, y2 = max(0.0, mid - min_box * 0.5), min(float(h), mid + min_box * 0.5)

    return {
        'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        'confidence': round(min(0.95, 0.5 + 0.45 * min(1.0, max_val / 120.0)), 2),
        'category': 'salient',
        'category_label': '通用前景焦点区',
    }


def aggregate_subject_scores(subjects: list[dict[str, Any]], policy: str = 'primary') -> dict[str, Any]:
    """Aggregate per-subject focus metrics into a photo-level summary.

    Policies:
    - ``'primary'`` (default): hero subject weighted by size & confidence so a
      distant out-of-focus background bird does not penalize a tack-sharp hero.
    - ``'min'``: strictest weakest-subject score (useful for multi-bird portraits).
    - ``'max'``: sharpest single subject in frame.
    """
    if not subjects:
        return {'sharpness': 0.0, 'exposure': 0.0, 'score': 0.0, 'focus_status': '待评估'}

    if policy == 'min':
        chosen = min(subjects, key=lambda s: s.get('score', 0.0))
    elif policy == 'max':
        chosen = max(subjects, key=lambda s: s.get('score', 0.0))
    else:
        af_targets = [s for s in subjects if s.get('is_camera_af_target') or s.get('used_camera_af')]
        if af_targets:
            chosen = max(af_targets, key=lambda s: float(s.get('score', 0.0)))
        else:
            def hero_weight(s: dict[str, Any]) -> float:
                box = s.get('box', [0, 0, 1, 1])
                area_val = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                conf = float(s.get('confidence', 0.5))
                score_val = float(s.get('score', 0.0))
                return math.sqrt(area_val) * (0.5 + conf) * (0.4 + score_val / 100.0)

            chosen = max(subjects, key=hero_weight)

    return {
        'sharpness': float(chosen.get('sharpness', 0.0)),
        'exposure': float(chosen.get('exposure', 0.0)),
        'score': float(chosen.get('score', 0.0)),
        'focus_status': str(chosen.get('focus_status', '待评估')),
    }
