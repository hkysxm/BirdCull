"""Subject-specific focus precision & sharpness assessment (bird + non-bird photos).

Key upgrades over naive whole-frame Laplacian variance:
1. Evaluates subjects at native 1:1 pixel resolution (no 1400px downscaling that
   erases critical focus differences on 45-61MP bodies).
2. Estimates sensor noise floor (Immerkaer residual MAD) so high-ISO grain does
   not masquerade as sharp focus.
3. Computes local peak-focus sharpness inside the subject mask (naturally locking
   onto bird eye/head/feather micro-detail rather than diluting across smooth
   body/out-of-focus wings) and returns the peak focus coordinate.
4. Compares subject sharpness against surrounding background ring to detect
   back-focus / front-focus misses.
5. Supports class-agnostic salient focus-region detection for normal non-bird
   photos (portraits, pets, insects, flowers, architecture, etc.).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _modified_laplacian_and_tenengrad(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Sum-of-Modified-Laplacian (SML), Sobel Tenengrad energy, and noise sigma."""
    # Mild 3x3 Gaussian-like smoothing reduces 1-pixel Bayer/demosaic sparkle while
    # preserving true optical focus edges at 1:1 resolution.
    g = gray.astype(np.float32, copy=False)
    if g.shape[0] < 7 or g.shape[1] < 7:
        zeros = np.zeros_like(g)
        return zeros, zeros, 0.0

    # Immerkaer (1996) fast 3x3 noise estimator kernel [[1,-2,1],[-2,4,-2],[1,-2,1]]
    resid = (
        g[:-2, :-2] - 2.0 * g[:-2, 1:-1] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 4.0 * g[1:-1, 1:-1] - 2.0 * g[1:-1, 2:]
        + g[2:, :-2] - 2.0 * g[2:, 1:-1] + g[2:, 2:]
    )
    # Robust noise estimate using median absolute deviation on bottom 50% quiet pixels
    abs_resid = np.abs(resid)
    quiet = abs_resid[abs_resid <= np.percentile(abs_resid, 60)]
    noise_sigma = float(np.median(quiet) * 1.4826 / 6.0) if quiet.size else 0.0

    # Modified Laplacian: |2I - I_left - I_right| + |2I - I_up - I_down|
    ml = (
        np.abs(2.0 * g[1:-1, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
        + np.abs(2.0 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1])
    )
    # Sobel gradient magnitude squared (Tenengrad)
    gx = (
        -g[:-2, :-2] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 2.0 * g[1:-1, 2:]
        - g[2:, :-2] + g[2:, 2:]
    ) * 0.25
    gy = (
        -g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:]
        + g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]
    ) * 0.25
    tenengrad = gx * gx + gy * gy
    return ml, tenengrad, noise_sigma


def _energy_to_score(energy: float, ref: float = 1400.0) -> float:
    if energy <= 0.0 or not math.isfinite(energy):
        return 0.0
    return float(min(100.0, 100.0 * math.log1p(energy) / math.log1p(ref)))


def assess_subject_focus(
    image: Image.Image,
    polygon: list[list[float]] | list[tuple[float, float]] | None = None,
    context_image: Image.Image | None = None,
    context_box: tuple[int, int, int, int] | None = None,
    af_point_local: tuple[float, float] | None = None,
    af_fusion: str = 'camera_af',
) -> dict[str, Any]:
    """Evaluate focus precision, local peak sharpness, noise floor, and bokeh contrast.

    Parameters
    ----------
    image:
        Full-resolution crop of the subject.
    polygon:
        Optional segmentation mask polygon in ``image`` coordinates.
    context_image / context_box:
        Optional larger image + ``(x1, y1, x2, y2)`` coordinates of ``image``
        inside ``context_image`` so a surrounding background ring can be compared
        against the subject for front/back-focus miss detection.
    af_point_local:
        Optional camera shooting AF coordinate ``(ax, ay)`` in ``image`` coordinates.
    af_fusion:
        ``'linked'`` (smart fusion between AI-detected peak sharpness and camera AF
        so confirmed locks reinforce each other while AF box lag never penalizes a
        tack-sharp eye) or ``'camera_af'`` (direct camera AF priority).
    """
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
    if polygon and len(polygon) >= 3:
        scaled_poly = [(float(px) * scale, float(py) * scale) for px, py in polygon]
        ImageDraw.Draw(mask).polygon(scaled_poly, fill=255)
    else:
        # Box-only fallback: inner 78% ellipse avoids background corners.
        ImageDraw.Draw(mask).ellipse((sw * 0.11, sh * 0.11, sw * 0.89, sh * 0.89), fill=255)

    # Adaptive boundary erosion so thin/small birds are never erased by a fixed 5px filter
    min_dim = min(sw, sh)
    erode_size = 1 if min_dim < 48 else (3 if min_dim < 180 else 5)
    if erode_size > 1:
        eroded = mask.filter(ImageFilter.MinFilter(erode_size))
        if np.count_nonzero(np.asarray(eroded)[1:-1, 1:-1] > 0) >= 64:
            mask = eroded

    active = np.asarray(mask)[1:-1, 1:-1] > 0
    if int(active.sum()) < 48:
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
            }

    gray_im = sample.convert('L')
    gray_raw = np.asarray(gray_im, dtype=np.float32)
    gray_smooth = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(0.5)), dtype=np.float32)

    ml, tenengrad, noise_sigma = _modified_laplacian_and_tenengrad(gray_smooth)
    _, _, raw_noise_sigma = _modified_laplacian_and_tenengrad(gray_raw)
    noise_floor = max(noise_sigma, raw_noise_sigma * 0.7)

    noise_var = noise_floor * noise_floor
    combined_map = np.maximum(0.0, 0.55 * (ml * ml) + 0.45 * tenengrad - 3.2 * noise_var)

    body_energy = float(np.mean(combined_map[active]))

    mh, mw = combined_map.shape
    patch = max(12, min(48, min(mw, mh) // 5))
    stride = max(6, patch // 2)
    patch_scores: list[tuple[float, float, float]] = []
    for y0 in range(0, max(1, mh - patch + 1), stride):
        y1 = min(mh, y0 + patch)
        for x0 in range(0, max(1, mw - patch + 1), stride):
            x1 = min(mw, x0 + patch)
            sub_mask = active[y0:y1, x0:x1]
            cov = float(sub_mask.mean()) if sub_mask.size else 0.0
            if cov >= 0.45:
                sub_vals = combined_map[y0:y1, x0:x1][sub_mask]
                p_energy = float(np.mean(sub_vals))
                cx = (x0 + x1) * 0.5 + 1.0
                cy = (y0 + y1) * 0.5 + 1.0
                patch_scores.append((p_energy, cx / scale, cy / scale))

    if patch_scores:
        patch_scores.sort(key=lambda t: t[0], reverse=True)
        top_k = max(1, int(math.ceil(len(patch_scores) * 0.15)))
        peak_energy = float(np.mean([p[0] for p in patch_scores[:top_k]]))
        detected_peak_point = [round(patch_scores[0][1], 1), round(patch_scores[0][2], 1)]
    else:
        peak_energy = body_energy
        detected_peak_point = [round(w * 0.5, 1), round(h * 0.5, 1)]

    peak_point = list(detected_peak_point)

    # Measure sharpness at camera shooting AF point when available inside the subject
    used_camera_af = False
    af_energy = None
    af_pt_coords = None
    if af_point_local is not None:
        ax_s = float(af_point_local[0]) * scale - 1.0
        ay_s = float(af_point_local[1]) * scale - 1.0
        if 0.0 <= ax_s < mw and 0.0 <= ay_s < mh:
            rad = max(10, min(64, int(min(mw, mh) * 0.14)))
            x0, x1 = max(0, int(ax_s - rad)), min(mw, int(ax_s + rad))
            y0, y1 = max(0, int(ay_s - rad)), min(mh, int(ay_s + rad))
            sub_m = active[y0:y1, x0:x1]
            if int(sub_m.sum()) >= 24:
                af_vals = combined_map[y0:y1, x0:x1][sub_m]
                # Use upper-half mean in the AF box to evaluate actual edge crispness at AF point
                af_energy = float(np.mean(np.sort(af_vals)[len(af_vals) // 2 :]))
                used_camera_af = True
                af_pt_coords = [round(float(af_point_local[0]), 1), round(float(af_point_local[1]), 1)]

    peak_score = _energy_to_score(peak_energy, ref=2400.0)
    body_score = _energy_to_score(body_energy, ref=1200.0)
    af_fusion_state = 'detected_only'
    if af_energy is not None and af_pt_coords is not None:
        af_score = _energy_to_score(af_energy, ref=2200.0)
        if af_fusion == 'linked':
            if af_energy >= 0.70 * max(peak_energy, 1.0):
                # Camera AF point and AI-detected subject peak confirm each other!
                raw_score = 0.45 * af_score + 0.40 * peak_score + 0.15 * body_score
                eff_peak = max(af_energy, peak_energy)
                peak_point = af_pt_coords
                af_fusion_state = 'linked_confirmed'
            elif peak_energy > af_energy * 1.45:
                # Subject has a much sharper eye/head plane than lagged AF box -> trust detected eye peak!
                raw_score = 0.15 * af_score + 0.70 * peak_score + 0.15 * body_score
                eff_peak = peak_energy
                peak_point = detected_peak_point
                af_fusion_state = 'linked_peak_refined'
            else:
                raw_score = 0.35 * af_score + 0.50 * peak_score + 0.15 * body_score
                eff_peak = 0.40 * af_energy + 0.60 * peak_energy
                peak_point = detected_peak_point
                af_fusion_state = 'linked_balanced'
        else:
            raw_score = 0.55 * af_score + 0.30 * peak_score + 0.15 * body_score
            eff_peak = af_energy
            peak_point = af_pt_coords
            af_fusion_state = 'camera_af_direct'
    else:
        raw_score = 0.65 * peak_score + 0.35 * body_score
        eff_peak = peak_energy

    # Background ring sharpness contrast (detect back/front focus miss!)
    bg_contrast = 1.0
    bg_energy = 0.0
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
                rg = np.asarray(ring_crop.convert('L').filter(ImageFilter.GaussianBlur(0.5)), dtype=np.float32)
                rml, rten, rnoise = _modified_laplacian_and_tenengrad(rg)
                rmap = np.maximum(0.0, 0.55 * (rml * rml) + 0.45 * rten - 3.2 * rnoise * rnoise)
                ix1 = max(0, int(round((bx1 - rx1) * scale)) - 1)
                iy1 = max(0, int(round((by1 - ry1) * scale)) - 1)
                ix2 = min(rmap.shape[1], int(round((bx2 - rx1) * scale)) + 1)
                iy2 = min(rmap.shape[0], int(round((by2 - ry1) * scale)) + 1)
                ring_mask = np.ones(rmap.shape, dtype=bool)
                ring_mask[iy1:iy2, ix1:ix2] = False
                if int(ring_mask.sum()) >= 64:
                    bg_energy = float(np.percentile(rmap[ring_mask], 85))
                    bg_contrast = round((eff_peak + 10.0) / (bg_energy + 10.0), 2)
            finally:
                ring_crop.close()

    pixels = gray_raw[1:-1, 1:-1][active]
    clipped = float(np.mean((pixels < 5.0) | (pixels > 250.0)))
    exposure = round(max(0.0, 100.0 * (1.0 - clipped)), 1)

    focus_miss = bg_energy > 120.0 and bg_contrast < 0.45 and peak_score < 62.0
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
        'peak_sharpness': round(eff_peak, 1),
        'noise_floor': round(noise_floor, 2),
        'bg_contrast': bg_contrast,
        'exposure': exposure,
        'score': score,
        'focus_status': status,
        'focus_point': peak_point,
        'used_camera_af': used_camera_af,
        'af_fusion_state': af_fusion_state,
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
    products, architecture) and returns a subject box in ``image`` coordinates.
    Returns ``None`` only if the image is too small.
    """
    w, h = image.size
    if min(w, h) < 64:
        return None

    # Analyze on a working resolution ~640px wide for fast block-wise focus map
    work_scale = min(1.0, 640.0 / max(w, h))
    ww, wh = max(32, int(round(w * work_scale))), max(32, int(round(h * work_scale)))
    small = image.resize((ww, wh), Image.Resampling.BILINEAR) if work_scale < 1.0 else image
    gray = np.asarray(small.convert('L').filter(ImageFilter.GaussianBlur(0.5)), dtype=np.float32)

    ml, tenengrad, noise_sigma = _modified_laplacian_and_tenengrad(gray)
    energy = np.maximum(0.0, 0.55 * (ml * ml) + 0.45 * tenengrad - 3.0 * noise_sigma * noise_sigma)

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
    if max_val < 12.0:
        # Uniformly blurry or flat image: evaluate central 50% subject zone honestly
        return {
            'box': [w * 0.25, h * 0.25, w * 0.75, h * 0.75],
            'confidence': 0.35,
            'category': 'salient',
            'category_label': '通用前景焦点区（画面整体较柔）',
        }

    # Find connected component around the peak focus cell above 30% of peak energy
    py, px = np.unravel_index(int(np.argmax(weighted)), weighted.shape)
    thresh = max(10.0, max_val * 0.28)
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
    # Add a small 0.5-cell margin so the full focused subject is enclosed
    x1 = max(0.0, (min(xs) - 0.4) * bw / work_scale)
    y1 = max(0.0, (min(ys) - 0.4) * bh / work_scale)
    x2 = min(float(w), (max(xs) + 1.4) * bw / work_scale)
    y2 = min(float(h), (max(ys) + 1.4) * bh / work_scale)

    # Ensure minimum sensible box size (at least 10% of smaller dimension)
    min_box = min(w, h) * 0.12
    if (x2 - x1) < min_box:
        mid = (x1 + x2) * 0.5
        x1, x2 = max(0.0, mid - min_box * 0.5), min(float(w), mid + min_box * 0.5)
    if (y2 - y1) < min_box:
        mid = (y1 + y2) * 0.5
        y1, y2 = max(0.0, mid - min_box * 0.5), min(float(h), mid + min_box * 0.5)

    return {
        'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        'confidence': round(min(0.95, 0.5 + 0.45 * min(1.0, max_val / 800.0)), 2),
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
