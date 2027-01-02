"""Multi-bird & general-subject detection, pluggable BirdID classifiers, and focus evaluation."""
from __future__ import annotations

import importlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .bioclip import apply_local_first_ordering, rerank_zeroshot_from_cache
from .ebird import fetch_ebird_local_species
from .focus import aggregate_subject_scores, assess_subject_focus, detect_salient_subject_region
from .location import location_to_dongniao_area, location_to_realm, location_to_species_realm, normalize_location
from .models import DEFAULT_CLASSIFIER, DEFAULT_DETECTOR, Photo, model_spec
from .raw_io import read_image
from .taxonomy import bilingual, is_species_in_realm

# Localized Chinese labels for common COCO non-bird subjects detected by YOLO11-seg
COCO_ZH_LABELS: dict[str, str] = {
    'person': '人物',
    'cat': '猫',
    'dog': '狗',
    'horse': '马',
    'sheep': '羊',
    'cow': '牛',
    'elephant': '大象',
    'bear': '熊',
    'zebra': '斑马',
    'giraffe': '长颈鹿',
    'bicycle': '自行车',
    'car': '汽车',
    'motorcycle': '摩托车',
    'airplane': '飞机',
    'bus': '公交车',
    'train': '火车',
    'truck': '卡车',
    'boat': '船只',
    'potted plant': '盆栽/植物',
    'kite': '风筝',
    'sports ball': '球类',
    'teddy bear': '玩偶',
    'vase': '花瓶',
    'bottle': '瓶子',
    'cup': '杯子',
    'chair': '椅子',
    'bench': '长椅',
    'backpack': '背包',
    'umbrella': '雨伞',
    'handbag': '手提包',
    'book': '书籍',
    'clock': '时钟',
}


def choose_device(torch) -> str:
    if torch.cuda.is_available():
        return 'cuda:0'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def _ultralytics_cfg_keys() -> set[str]:
    """Return valid Ultralytics config keys from the installed ultralytics package."""
    for mod_name in ('ultralytics.utils', 'ultralytics.cfg'):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        cfg_dict = getattr(mod, 'DEFAULT_CFG_DICT', None)
        if isinstance(cfg_dict, dict) and cfg_dict:
            return set(cfg_dict.keys())
        cfg_keys = getattr(mod, 'DEFAULT_CFG_KEYS', None)
        if cfg_keys is not None:
            keys = set(cfg_keys)
            if keys:
                return keys
    return set()


def _yolo_precision_kwargs(device: str, cfg_keys: set[str] | None = None) -> dict[str, Any]:
    """Build version-safe Ultralytics ``predict()`` precision kwargs without deprecation warnings.

    - On CPU / MPS, omit precision kwargs completely so Ultralytics uses FP32 without
      emitting ``WARNING 'half' is deprecated and will be removed in the future. Use 'quantize' instead.``
    - On CUDA, use ``quantize=16`` on Ultralytics versions supporting ``quantize`` (8.4+),
      and fall back to ``half=True`` only on legacy Ultralytics 8.3.x installs.
    """
    if not str(device or '').lower().startswith('cuda'):
        return {}
    keys = _ultralytics_cfg_keys() if cfg_keys is None else set(cfg_keys)
    if 'quantize' in keys:
        return {'quantize': 16}
    if 'half' in keys:
        return {'half': True}
    return {'quantize': 16}


def area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def intersection(a, b) -> float:
    return (
        max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
        * max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    )


def iou(a, b) -> float:
    inter = intersection(a, b)
    return inter / max(1.0, area(a) + area(b) - inter)


def simplify_polygon(points: list[list[float]], max_points: int = 48) -> list[list[float]]:
    """Keep polygon storage compact while preserving mask accuracy."""
    if len(points) <= max_points:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in points]
    step = len(points) / float(max_points)
    return [
        [round(float(points[int(i * step)][0]), 1), round(float(points[int(i * step)][1]), 1)]
        for i in range(max_points)
    ]


def deduplicate(boxes: list[dict[str, Any]], threshold: float = 0.45) -> list[dict[str, Any]]:
    """Remove contained tile fragments and apply class-aware NMS."""
    # Remove contained tile fragments even if their confidence exceeds the parent.
    filtered = [
        box
        for box in boxes
        if not any(
            box.get('category', 'bird') == other.get('category', 'bird')
            and area(box['box']) < 0.5 * area(other['box'])
            and intersection(box['box'], other['box']) / max(1.0, area(box['box'])) > 0.9
            for other in boxes
            if other is not box
        )
    ]
    result: list[dict[str, Any]] = []
    for box in sorted(filtered, key=lambda b: float(b['confidence']), reverse=True):
        if all(
            box.get('category', 'bird') != old.get('category', 'bird') or iou(box['box'], old['box']) < threshold
            for old in result
        ):
            result.append(box)
    return result


def filter_boxes(
    boxes: list[dict[str, Any]],
    size: tuple[int, int],
    min_area: float = 0.0003,
) -> list[dict[str, Any]]:
    w, h = size
    valid: list[dict[str, Any]] = []
    for item in boxes:
        a, b, c, d = item['box']
        if not all(math.isfinite(float(v)) for v in (a, b, c, d, item['confidence'])):
            continue
        clamped = [max(0.0, float(a)), max(0.0, float(b)), min(float(w), float(c)), min(float(h), float(d))]
        ca, cb, cc, cd = clamped
        if min(cc - ca, cd - cb) < 16.0 or area(clamped) < w * h * min_area:
            continue
        if max(cc - ca, cd - cb) / max(1.0, min(cc - ca, cd - cb)) > 12.0:
            continue
        valid.append({**item, 'box': clamped})
    return deduplicate(valid)


def _decide_species_label(
    candidates: list[dict[str, Any]],
    *,
    has_location: bool = False,
) -> str:
    """Format clear species title for both calibrated supervised and zero-shot models.

    When a shooting location is active (``has_location=True``) and the top prediction
    is NOT a local species (``regional_boost`` is False), it is ALWAYS flagged as
    ``疑似：...（非本地）`` so overseas lookalikes never masquerade as confident local IDs.
    Manually selected species (``manual_selected=True``) are displayed cleanly as chosen.
    """
    if not candidates:
        return '待确认 / Uncertain'
    top = candidates[0]
    if top.get('manual_selected'):
        return str(top.get('name') or '未知 / Unknown')

    conf = float(top.get('confidence', 0.0))
    non_local_mass = 0.0
    if has_location and top.get('regional_boost'):
        # Compare local #1 against the next LOCAL candidate (not demoted non-local suspect entries)
        other_locals = [float(c.get('confidence', 0.0)) for c in candidates[1:] if c.get('regional_boost')]
        second_conf = other_locals[0] if other_locals else 0.0
        non_local_mass = sum(
            float(c.get('confidence', 0.0))
            for c in candidates[1:]
            if not c.get('regional_boost') or c.get('non_local_suspect')
        )
    else:
        second_conf = float(candidates[1].get('confidence', 0.0)) if len(candidates) > 1 else 0.0

    # When demoted non-local suspects absorb most raw softmax mass, evaluate local #1 within
    # the remaining local probability mass so local #1 is preserved instead of turning into 待确认.
    if has_location and top.get('regional_boost') and non_local_mass > 0.0:
        local_avail = max(conf, 1.0 - min(0.99, non_local_mass))
        eval_conf = min(1.0, conf / local_avail) if local_avail > 1e-6 else conf
        eval_second = min(1.0, second_conf / local_avail) if local_avail > 1e-6 else second_conf
        margin = eval_conf - eval_second
    else:
        eval_conf = conf
        margin = conf - second_conf
    has_sci = bool(top.get('scientific'))
    is_non_local = bool(has_location and not top.get('regional_boost'))

    if top.get('score_type') == 'zeroshot' or top.get('uncalibrated'):
        if is_non_local:
            if conf >= 0.18 and (has_sci or top.get('name_zh')):
                return f'疑似：{top["name"]}（非本地）'
            return '待确认 / Uncertain'
        # Zero-shot BioCLIP over ~11,170 global bird species: a 40%+ softmax peak
        # with clear margin over #2 is a strong visual match.
        if eval_conf >= 0.42 and margin >= 0.14 and has_sci:
            return top['name']
        if (eval_conf >= 0.18 or (has_location and top.get('regional_boost') and non_local_mass > conf and conf >= 0.01)) and has_sci:
            return f'疑似：{top["name"]}'
        return '待确认 / Uncertain'

    # Supervised / BirdTrace / API providers
    if is_non_local:
        if conf >= 0.25 and (has_sci or top.get('name_zh')):
            return f'疑似：{top["name"]}（非本地）'
        return '待确认 / Uncertain'
    if eval_conf >= 0.60 and margin >= 0.15 and (has_sci or top.get('name_zh')):
        return top['name']
    if (eval_conf >= 0.30 or (has_location and top.get('regional_boost') and non_local_mass > conf and conf >= 0.01)) and (has_sci or top.get('name_zh')):
        return f'疑似：{top["name"]}'
    return '待确认 / Uncertain'


def _encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f'----BirdCullBoundary{int(time.time() * 1000)}'
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f'--{boundary}\r\n'.encode('utf-8'))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode('utf-8'))
    for k, (fname, data, mime) in files.items():
        chunks.append(f'--{boundary}\r\n'.encode('utf-8'))
        chunks.append(
            f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
            f'Content-Type: {mime}\r\n\r\n'.encode('utf-8')
        )
        chunks.append(data)
        chunks.append(b'\r\n')
    chunks.append(f'--{boundary}--\r\n'.encode('utf-8'))
    return b''.join(chunks), f'multipart/form-data; boundary={boundary}'


def _image_to_jpeg_bytes(image: Image.Image, max_bytes: int = 1_800_000, max_edge: int = 1600) -> bytes:
    work = image.convert('RGB')
    if max(work.size) > max_edge:
        work = work.copy()
        work.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    for quality in (90, 82, 72, 60):
        buf = io.BytesIO()
        work.save(buf, format='JPEG', quality=quality)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data
    return data


class DongniaoAPIProvider:
    """Client for HHOLOVE 懂鸟 BirdID API v2 (https://ai.open.hhodata.com/api/v2/dongniao)."""

    BASE_URL = 'https://ai.open.hhodata.com/api/v2/dongniao'

    def __init__(self, api_key: str, endpoint: str = '', timeout: float = 15.0):
        self.api_key = api_key.strip()
        if not self.api_key:
            raise ValueError('使用懂鸟 BirdID API 请先在设置中填写有效的 api_key。')
        self.endpoint = endpoint.strip() or self.BASE_URL
        self.timeout = timeout

    def _post(self, body: bytes, content_type: str) -> Any:
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                'api_key': self.api_key,
                'Content-Type': content_type,
                'User-Agent': 'BirdCull/2.0',
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def classify(self, crop: Image.Image, location: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        jpeg = _image_to_jpeg_bytes(crop, max_bytes=1_850_000, max_edge=1600)
        area_code = location_to_dongniao_area(location)
        fields = {'upload': '1', 'class': 'B'}
        if area_code and area_code != 'WORLD':
            fields['area'] = area_code
        body, ctype = _encode_multipart(fields, {'image': ('bird.jpg', jpeg, 'image/jpeg')})
        submit = self._post(body, ctype)
        if not isinstance(submit, list) or len(submit) < 2 or submit[0] != 1000:
            raise RuntimeError(f'懂鸟 API 提交失败：{submit}')
        result_id = str(submit[1])

        # Poll up to 8 times for asynchronous result
        for _ in range(8):
            time.sleep(0.8)
            poll_body, poll_ctype = _encode_multipart({'resultid': result_id}, {})
            res = self._post(poll_body, poll_ctype)
            if not isinstance(res, list) or len(res) < 2:
                raise RuntimeError(f'懂鸟 API 返回格式异常：{res}')
            code, payload = res[0], res[1]
            if code == 1001:
                continue
            if code in (1008, 1010, 1011):
                return []
            if code != 1000:
                raise RuntimeError(f'懂鸟 API 错误 ({code})：{payload}')
            candidates: list[dict[str, Any]] = []
            if isinstance(payload, list):
                for entry in payload:
                    if not isinstance(entry, dict):
                        continue
                    rows = entry.get('list', [])
                    if not isinstance(rows, list):
                        continue
                    for row in rows:
                        if not isinstance(row, list) or len(row) < 2:
                            continue
                        try:
                            conf = float(row[0])
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if not math.isfinite(conf):
                            continue
                        if conf > 1.0:
                            conf = conf / 100.0
                        info = bilingual(str(row[1]))
                        candidates.append({**info, 'confidence': min(1.0, max(0.0, conf)), 'score_type': 'api'})
                        if len(candidates) == 3:
                            break
                    if candidates:
                        break
            return candidates[:3]
        raise RuntimeError('懂鸟 API 轮询超时，请稍后重试。')


class CustomBirdIDAPIProvider:
    """Extensible HTTP BirdID provider for custom / self-hosted bird classification endpoints.

    Sends ``POST`` multipart/form-data with ``image`` (JPEG) and optional ``region``,
    ``lat``, ``lon`` fields, plus ``Authorization: Bearer <api_key>`` if configured.
    Accepts JSON responses containing ``candidates`` (or top-level list) of objects with
    ``scientific`` / ``name_en`` / ``name_zh`` / ``label`` and ``confidence`` / ``score``.
    """

    def __init__(self, endpoint: str, api_key: str = '', timeout: float = 15.0):
        self.endpoint = endpoint.strip()
        if not self.endpoint or not self.endpoint.startswith(('http://', 'https://')):
            raise ValueError('请在设置中填写有效的自定义 BirdID HTTP 接口地址（http:// 或 https://）。')
        self.api_key = api_key.strip()
        self.timeout = timeout

    def classify(self, crop: Image.Image, location: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        jpeg = _image_to_jpeg_bytes(crop)
        fields: dict[str, str] = {}
        if isinstance(location, dict):
            if location.get('region'):
                fields['region'] = str(location['region'])
            if location.get('lat') is not None:
                fields['lat'] = str(location['lat'])
            if location.get('lon') is not None:
                fields['lon'] = str(location['lon'])
        body, ctype = _encode_multipart(fields, {'image': ('bird.jpg', jpeg, 'image/jpeg')})
        headers = {'Content-Type': ctype, 'User-Agent': 'BirdCull/2.0'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
            headers['X-API-Key'] = self.api_key
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode('utf-8'))

        raw_list = payload.get('candidates', payload.get('results', [])) if isinstance(payload, dict) else payload
        out: list[dict[str, Any]] = []
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                value = item.get('confidence')
                if value is None or value == '':
                    value = item.get('score')
                try:
                    conf = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if not math.isfinite(conf):
                    continue
                if conf > 1.0:
                    conf /= 100.0
                label = item.get('scientific') or item.get('name_en') or item.get('label') or item.get('name') or ''
                info = bilingual(str(label))
                if item.get('name_zh'):
                    info['name_zh'] = str(item['name_zh'])
                    info['name'] = f'{info["name_zh"]} / {info["name_en"]}'
                out.append({**info, 'confidence': min(1.0, max(0.0, conf)), 'score_type': 'api'})
                if len(out) == 3:
                    break
        return out


class TimmClassifier:
    """High-accuracy timm supervised classifier (e.g. EVA-02 Large iNat21)."""

    def __init__(self, device: str, reference: str):
        import timm
        import torch

        self.torch = torch
        self.device = device
        model_name = reference if reference.startswith('hf-hub:') else f'hf-hub:timm/{reference}'
        self.model = timm.create_model(model_name, pretrained=True).to(device).eval()
        data_cfg = timm.data.resolve_model_data_config(self.model)
        self.transform = timm.data.create_transform(**data_cfg, is_training=False)
        cfg = getattr(self.model, 'pretrained_cfg', {}) or {}
        self.label_names = cfg.get('label_names') or cfg.get('label_descriptions') or []
        if isinstance(self.label_names, dict):
            self.label_names = [self.label_names.get(str(i), self.label_names.get(i, str(i))) for i in range(len(self.label_names))]

    def classify(self, crop: Image.Image, top_k: int = 3) -> list[dict[str, Any]]:
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            probs = self.model(tensor).softmax(dim=-1)[0]
            values, indices = probs.topk(min(top_k, probs.shape[0]))
        results: list[dict[str, Any]] = []
        for v, idx in zip(values.cpu().tolist(), indices.cpu().tolist()):
            raw_label = self.label_names[int(idx)] if int(idx) < len(self.label_names) else f'class_{idx}'
            # iNat21 labels are often "00123_Animalia_Chordata_Aves_..._Genus_species"
            parts = str(raw_label).split('_')
            if len(parts) >= 2 and parts[-2][0:1].isupper():
                clean_label = f'{parts[-2]} {parts[-1]}'
            else:
                clean_label = str(raw_label)
            info = bilingual(clean_label)
            results.append({**info, 'confidence': float(v), 'score_type': 'supervised'})
        return results


def _camera_af_in_preview(photo: Photo, pw: int, ph: int) -> dict[str, Any] | None:
    """Convert normalized EXIF/MakerNote camera AF point to preview pixel coordinates."""
    exif = photo.exif if isinstance(photo.exif, dict) else {}
    af = exif.get('af_point')
    if not isinstance(af, dict):
        return None
    try:
        u = float(af['u'])
        v = float(af['v'])
        fw = float(af.get('w', 0.06) or 0.06)
        fh = float(af.get('h', 0.06) or 0.06)
    except (KeyError, TypeError, ValueError):
        return None
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None

    ax = u * pw
    ay = v * ph
    # Guarantee a reasonable analysis window around the camera's AF point for 1:1 focus checks
    half_w = max(pw * 0.055, fw * pw * 0.55, 24.0)
    half_h = max(ph * 0.055, fh * ph * 0.55, 24.0)
    x1 = max(0.0, ax - half_w)
    y1 = max(0.0, ay - half_h)
    x2 = min(float(pw), ax + half_w)
    y2 = min(float(ph), ay + half_h)
    if x2 - x1 < 8.0 or y2 - y1 < 8.0:
        return None
    return {
        'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        'point': (ax, ay),
        'source': str(af.get('source') or '相机拍摄对焦点'),
    }


def analyze_non_bird_focus(
    photo: Photo,
    full_image: Image.Image | None = None,
    use_camera_af: bool = False,
) -> None:
    """Evaluate focus on a normal (non-bird) photo without requiring AI models.

    Defaults to class-agnostic salient foreground detection (excluding bokeh backgrounds).
    When ``use_camera_af=True`` and the photo embeds a camera shooting AF point
    (Sony/Fujifilm/EXIF/ExifTool), evaluates 1:1 sharpness directly around that AF point
    as a fallback/optional alternative.
    """
    with Image.open(photo.preview) as prev_im:
        preview = prev_im.convert('RGB')
    try:
        af_info = _camera_af_in_preview(photo, preview.width, preview.height) if use_camera_af else None
        if af_info is not None:
            region = {
                'box': af_info['box'],
                'confidence': 1.0,
                'category': 'camera_af',
                'category_label': '相机拍摄对焦点（备选）',
            }
        else:
            region = detect_salient_subject_region(preview)
            if region is None:
                photo.birds = []
                photo.sharpness = photo.exposure = photo.score = 0.0
                photo.focus_status = '无法评估'
                photo.score_source = '画面尺寸过小，无法评估焦点'
                photo.ai_status = '通用测焦 · 画面过小'
                return

        owns_full = full_image is None
        full = read_image(Path(photo.path), full=True) if owns_full else full_image
        try:
            sx = full.width / float(preview.width)
            sy = full.height / float(preview.height)
            photo.decode_source = full.info.get('decode_source', photo.decode_source)
            photo.width, photo.height = full.width, full.height
            a, b, c, d = region['box']
            bounds = (
                max(0, int(a * sx)),
                max(0, int(b * sy)),
                min(full.width, math.ceil(c * sx)),
                min(full.height, math.ceil(d * sy)),
            )
            af_local = None
            if af_info is not None:
                ax, ay = af_info['point']
                af_local = (
                    min(float(bounds[2] - bounds[0] - 1), max(0.0, ax * sx - bounds[0])),
                    min(float(bounds[3] - bounds[1] - 1), max(0.0, ay * sy - bounds[1])),
                )
            crop = full.crop(bounds)
            photo_iso = photo.exif.get('iso') if isinstance(photo.exif, dict) else None
            try:
                metrics = assess_subject_focus(
                    crop,
                    polygon=None,
                    context_image=full,
                    context_box=bounds,
                    af_point_local=af_local,
                    iso=photo_iso,
                )
            finally:
                crop.close()
        finally:
            if owns_full:
                full.close()

        fp = metrics.get('focus_point')
        preview_fp = (
            [round((bounds[0] + fp[0]) / sx, 1), round((bounds[1] + fp[1]) / sy, 1)]
            if fp
            else None
        )
        used_af = bool(af_info is not None and metrics.get('used_camera_af'))
        iso_tag = ' · 高ISO抗噪' if metrics.get('focus_regime') == 'high_iso' else ''
        subject = {
            'box': region['box'],
            'confidence': region['confidence'],
            'category': 'camera_af' if used_af else 'salient',
            'category_label': region['category_label'],
            'species': '相机对焦点' if used_af else region['category_label'],
            'candidates': [],
            **metrics,
            'focus_point': preview_fp,
            'is_camera_af_target': used_af,
            'af_source': af_info['source'] if af_info else '',
            'focus_method': (
                f'备选 · 原图 1:1 · {af_info["source"]}{iso_tag}'
                if used_af and af_info
                else f'通用前景焦点区（非鸟类普通照片）{iso_tag}'
            ),
        }
        photo.birds = [subject]
        photo.sharpness = metrics['sharpness']
        photo.exposure = metrics['exposure']
        photo.score = metrics['score']
        photo.focus_status = metrics['focus_status']
        src_prefix = '内嵌 JPEG' if '内嵌' in photo.decode_source else '原图 1:1'
        if used_af and af_info:
            photo.score_source = f'{src_prefix} · 备选：{af_info["source"]}{iso_tag}'
            photo.ai_status = f'相机对焦点测焦 · {metrics["focus_status"]}'
        else:
            photo.score_source = f'{src_prefix} · 通用前景主体焦点评估（非鸟类）{iso_tag}'
            photo.ai_status = f'通用主体测焦 · {metrics["focus_status"]}'
    finally:
        preview.close()


def _rerank_supervised_candidates(
    candidates: list[dict[str, Any]],
    location: dict[str, Any] | None,
    use_regional_prior: bool,
    local_species: set[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Apply strong local-first species-level regional prior (eBird or IOC v15.2) to supervised candidates."""
    if not candidates:
        return []
    realm = location_to_species_realm(location)
    if not use_regional_prior or (not local_species and not realm):
        return candidates[:top_k]

    boosted: list[dict[str, Any]] = []
    source = 'eBird' if local_species else 'IOC'
    factor = 4.5 if local_species else 3.2
    raw_sum = sum(max(0.0, float(c.get('confidence', 0.0))) for c in candidates)
    residual = max(0.0, 1.0 - raw_sum)
    weighted_sum = residual
    for c in candidates:
        sci = str(c.get('scientific') or '').strip()
        is_local = (
            (sci.casefold() in local_species)
            if local_species
            else is_species_in_realm(sci, realm)
        )
        raw_conf = max(0.0, float(c.get('confidence', 0.0)))
        weighted = raw_conf * (factor if is_local else 1.0)
        weighted_sum += weighted
        boosted.append({
            **c,
            '_weighted': weighted,
            'regional_boost': bool(is_local),
            'regional_source': source if is_local else '',
        })
    denom = max(1e-6, weighted_sum)
    for item in boosted:
        item['confidence'] = float(min(1.0, max(0.0, item['_weighted'] / denom)))
        item.pop('_weighted', None)
    return apply_local_first_ordering(boosted, has_location=True, top_k=top_k)


def _refresh_candidate_local_flags(
    cands: list[dict[str, Any]],
    *,
    realm: str,
    local_cf: set[str] | None,
    use_regional_prior: bool,
) -> None:
    source = 'eBird' if (use_regional_prior and local_cf) else ('IOC' if (use_regional_prior and realm) else '')
    for c in cands:
        if not isinstance(c, dict):
            continue
        sci = str(c.get('scientific') or '').strip()
        if use_regional_prior and local_cf:
            is_local = sci.casefold() in local_cf
        elif use_regional_prior and realm:
            is_local = is_species_in_realm(sci, realm)
        else:
            is_local = False
        c['regional_boost'] = bool(is_local)
        c['regional_source'] = source if is_local else ''


def rerank_photo_for_location(
    photo: Photo,
    location: dict[str, Any] | None,
    use_regional_prior: bool = True,
    local_species: set[str] | None = None,
    top_k: int = 5,
) -> dict[str, int]:
    """Update ``photo.location`` and instantaneously re-rank already-recognized birds without running AI models.

    - Birds with ``raw_logits_cache`` (BioCLIP / BirdTrace) or ``raw_candidates`` (supervised) are
      re-ranked with strong local-first regional prior math in < 1 ms on CPU.
    - Non-local (疑似) species are NEVER ranked #1 and appear AFTER local species unless ALL local
      candidates are < 1%.
    - User-confirmed manual species overrides (``manual_species=True``) are preserved while still
      refreshing local ``★本地`` badges.
    - Legacy/API birds that only have top-K ``candidates`` have their ``regional_boost`` /
      ``regional_source`` tags, ordering, and non-local ``疑似`` label refreshed immediately.
    """
    norm_loc = normalize_location(location)
    photo.location = dict(location) if isinstance(location, dict) else norm_loc
    realm = location_to_species_realm(norm_loc)
    local_cf = {s.casefold() for s in local_species} if local_species else None
    has_location = bool(use_regional_prior and (realm or local_cf))

    reranked = 0
    legacy_updated = 0
    for subj in photo.birds:
        if not isinstance(subj, dict) or subj.get('category', 'bird') != 'bird':
            continue
        # Respect user's manual species choice; only update local/non-local badges!
        if subj.get('manual_species'):
            cands = subj.get('candidates')
            if isinstance(cands, list) and cands:
                _refresh_candidate_local_flags(
                    cands, realm=realm, local_cf=local_cf, use_regional_prior=use_regional_prior
                )
            continue

        raw_logits = subj.get('raw_logits_cache')
        if isinstance(raw_logits, dict) and raw_logits.get('entries'):
            new_cands = rerank_zeroshot_from_cache(
                raw_logits,
                realm=realm,
                use_regional_prior=use_regional_prior,
                local_species=local_cf,
                top_k=top_k,
            )
            if new_cands:
                subj['candidates'] = new_cands
                subj['species'] = _decide_species_label(new_cands, has_location=has_location)
                reranked += 1
                continue

        raw_sup = subj.get('raw_candidates')
        if isinstance(raw_sup, list) and raw_sup:
            # Reset regional flags cleanly before re-ranking
            clean_sup = [
                {**c, 'regional_boost': False, 'regional_source': ''}
                for c in raw_sup
                if isinstance(c, dict)
            ]
            new_cands = _rerank_supervised_candidates(
                clean_sup,
                norm_loc,
                use_regional_prior=use_regional_prior,
                local_species=local_cf,
                top_k=top_k,
            )
            if new_cands:
                subj['candidates'] = new_cands
                subj['species'] = _decide_species_label(new_cands, has_location=has_location)
                reranked += 1
                continue

        cands = subj.get('candidates')
        if isinstance(cands, list) and cands:
            _refresh_candidate_local_flags(
                cands, realm=realm, local_cf=local_cf, use_regional_prior=use_regional_prior
            )
            reordered = apply_local_first_ordering(
                cands, has_location=has_location, top_k=max(top_k, len(cands))
            )
            subj['candidates'] = reordered
            subj['species'] = _decide_species_label(reordered, has_location=has_location)
            legacy_updated += 1

    return {'reranked': reranked, 'legacy_updated': legacy_updated}


def _prepare_classifier_crop(
    full: Image.Image,
    bounds: tuple[int, int, int, int],
    pad_ratio: float = 0.18,
) -> Image.Image:
    """Create a square, context-preserving bird crop so OpenCLIP's CenterCrop never cuts off heads/bills/legs."""
    x1, y1, x2, y2 = bounds
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    side = max(bw, bh)
    target_side = max(48, int(round(side * (1.0 + 2.0 * pad_ratio))))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    sx1 = int(round(cx - target_side * 0.5))
    sy1 = int(round(cy - target_side * 0.5))
    sx2 = sx1 + target_side
    sy2 = sy1 + target_side

    # Clamp intersection to full image bounds
    ix1 = max(0, sx1)
    iy1 = max(0, sy1)
    ix2 = min(full.width, sx2)
    iy2 = min(full.height, sy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return full.crop((max(0, x1), max(0, y1), min(full.width, x2), min(full.height, y2)))

    crop = full.crop((ix1, iy1, ix2, iy2))
    # If square stays completely inside the frame, return directly!
    if sx1 == ix1 and sy1 == iy1 and sx2 == ix2 and sy2 == iy2:
        return crop

    # Near frame edges: letterbox-pad gently with the crop's average color to keep exact 1:1 aspect
    try:
        from PIL import ImageStat

        means = ImageStat.Stat(crop.resize((8, 8), Image.Resampling.BILINEAR)).mean
        fill = (int(means[0]), int(means[1]), int(means[2]))
    except Exception:
        fill = (64, 64, 64)

    canvas = Image.new('RGB', (target_side, target_side), fill)
    canvas.paste(crop, (ix1 - sx1, iy1 - sy1))
    crop.close()
    return canvas


DEFAULT_FOCUS_MODE = 'detected'

FOCUS_MODES: list[tuple[str, str]] = [
    ('视觉识别焦点（默认 · AI 识别主体局部峰值锐度）', 'detected'),
    ('智能联动焦点（识别主体与相机拍摄焦点协同）', 'linked'),
    ('相机拍摄焦点优先（优先按相机 EXIF / MakerNote 对焦点）', 'camera_af'),
]

FOCUS_MODE_SHORT: dict[str, str] = {
    'detected': '视觉识别焦点',
    'linked': '智能联动焦点',
    'camera_af': '相机拍摄焦点优先',
}


def normalize_focus_mode(mode: str | None = None, legacy_use_camera_af: bool | None = None) -> str:
    val = str(mode or '').strip().lower()
    aliases = {
        'linked': 'linked',
        'detected_prefer': 'linked',
        'hybrid': 'linked',
        'detected': 'detected',
        'detected_only': 'detected',
        'camera_af': 'camera_af',
        'camera_af_prefer': 'camera_af',
    }
    if val in aliases:
        return aliases[val]
    if legacy_use_camera_af is True:
        return 'camera_af'
    if legacy_use_camera_af is False:
        return 'detected'
    return DEFAULT_FOCUS_MODE


class BirdAnalysisEngine:
    """Local GPU / BirdID API multi-bird & general-subject analysis pipeline."""

    def __init__(
        self,
        detector: str = DEFAULT_DETECTOR,
        classifier: str = DEFAULT_CLASSIFIER,
        min_area: float = 0.0003,
        cache: str | Path | None = None,
        detect_non_bird: bool = True,
        use_regional_prior: bool = True,
        multi_bird_policy: str = 'primary',
        focus_mode: str | None = None,
        use_camera_af: bool | None = None,
        api_config: dict[str, Any] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
        load_classifier: bool = True,
        is_cancelled: Callable[[], bool] | None = None,
    ):
        from concurrent.futures import ThreadPoolExecutor

        import torch
        from ultralytics import YOLO

        t0 = time.monotonic()

        # Leave CPU headroom for the Qt GUI thread so recognition never triggers OS "Not Responding".
        # Configure at most once per process to avoid Windows OpenMP runtime re-init issues.
        if not getattr(BirdAnalysisEngine, '_torch_threads_configured', False):
            BirdAnalysisEngine._torch_threads_configured = True
            try:
                cpu_n = os.cpu_count() or 4
                torch.set_num_threads(max(1, cpu_n - 2))
            except Exception:
                pass

        self.torch = torch
        self.device = choose_device(torch)
        self.min_area = min_area
        self.detect_non_bird = detect_non_bird
        self.use_regional_prior = use_regional_prior
        self.multi_bird_policy = multi_bird_policy
        self.focus_mode = normalize_focus_mode(focus_mode, legacy_use_camera_af=use_camera_af)
        self.use_camera_af = self.focus_mode in ('linked', 'camera_af')
        self.api_config = api_config or {}
        if is_cancelled and is_cancelled():
            raise InterruptedError('已取消模型加载')

        self.bioclip = None
        self.birdtrace = None
        self.timm_model = None
        self.api_provider = None
        self.processor = None
        self.classifier_model = None
        self._ebird_mem_cache: dict[str, set[str] | None] = {}

        self.classifier_id = classifier
        kind, reference = model_spec(classifier)
        self.classifier_kind = kind
        self.classifier_reference = reference
        self.cache_dir = Path(cache) if cache else (Path.home() / '.cache' / 'birdcull' / 'bioclip')
        self.cache_root = self.cache_dir.parent
        self.classifier_loaded = False
        self.classifier_load_mode = ''

        if load_classifier:
            # Overlap lightweight YOLO loading with heavier species classifier loading to shave cold-start seconds
            with ThreadPoolExecutor(max_workers=1) as pool:
                det_future = pool.submit(YOLO, detector)
                try:
                    self.ensure_classifier_loaded(progress=progress, is_cancelled=is_cancelled)
                finally:
                    # Wait for YOLO thread cleanly even on cancel/error so no orphan thread touches cache
                    try:
                        self.detector = det_future.result()
                    except Exception:
                        if not (is_cancelled and is_cancelled()):
                            raise
                        self.detector = None
        else:
            self.detector = YOLO(detector)

        self.class_names = {int(k): str(v) for k, v in self.detector.names.items()}
        self.bird_classes = [k for k, v in self.class_names.items() if v.lower() == 'bird']
        if not self.bird_classes:
            raise ValueError('检测模型需要包含名为 bird 的类别')
        self.load_seconds = round(time.monotonic() - t0, 2)

    def ensure_classifier_loaded(
        self,
        progress: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Load the configured species classifier once (in-place upgrade from focus-only mode)."""
        if self.classifier_loaded:
            return
        if is_cancelled and is_cancelled():
            raise InterruptedError('已取消模型加载')
        kind = self.classifier_kind
        reference = self.classifier_reference
        cache_dir = self.cache_dir

        if kind == 'openclip':
            from .bioclip import BioCLIPClassifier

            self.bioclip = BioCLIPClassifier(
                self.device,
                cache_dir,
                model_id=self.classifier_id,
                progress=progress,
                is_cancelled=is_cancelled,
            )
            self.classifier_load_mode = str(getattr(self.bioclip, 'load_mode', 'standard') or 'standard')
        elif kind == 'birdtrace':
            from .birdtrace import BirdTraceClassifier

            model_cache = cache_dir.parent / 'huggingface' / 'hub'
            self.birdtrace = BirdTraceClassifier(
                self.device, cache_dir=model_cache, model_id=reference, progress=progress
            )
            self.classifier_load_mode = (
                'onnx_opt_cache' if getattr(self.birdtrace, 'used_opt_cache', False) else 'onnx'
            )
        elif kind == 'timm':
            self.timm_model = TimmClassifier(self.device, reference)
            self.classifier_load_mode = 'timm'
        elif kind == 'api':
            if reference == 'dongniao':
                self.api_provider = DongniaoAPIProvider(
                    api_key=str(self.api_config.get('dongniao_api_key', '')),
                    endpoint=str(self.api_config.get('dongniao_endpoint', '')),
                )
            else:
                self.api_provider = CustomBirdIDAPIProvider(
                    endpoint=str(self.api_config.get('custom_endpoint', '')),
                    api_key=str(self.api_config.get('custom_api_key', '')),
                )
            self.classifier_load_mode = 'api'
        else:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            model_cache = str(cache_dir.parent / 'huggingface' / 'hub')
            is_local_dir = Path(reference).is_dir()
            try:
                self.processor = AutoImageProcessor.from_pretrained(
                    reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=True
                )
                self.classifier_model = (
                    AutoModelForImageClassification.from_pretrained(
                        reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=True
                    )
                    .to(self.device)
                    .eval()
                )
            except Exception:
                if is_local_dir:
                    raise
                self.processor = AutoImageProcessor.from_pretrained(
                    reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=False
                )
                self.classifier_model = (
                    AutoModelForImageClassification.from_pretrained(
                        reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=False
                    )
                    .to(self.device)
                    .eval()
                )
            self.classifier_load_mode = 'transformers'
        self.classifier_loaded = True

    def update_options(
        self,
        *,
        min_area: float | None = None,
        detect_non_bird: bool | None = None,
        use_regional_prior: bool | None = None,
        multi_bird_policy: str | None = None,
        focus_mode: str | None = None,
        api_config: dict[str, Any] | None = None,
    ) -> None:
        """Update lightweight analysis parameters in-place without reloading AI model weights."""
        if min_area is not None:
            self.min_area = float(min_area)
        if detect_non_bird is not None:
            self.detect_non_bird = bool(detect_non_bird)
        if use_regional_prior is not None:
            self.use_regional_prior = bool(use_regional_prior)
        if multi_bird_policy is not None:
            self.multi_bird_policy = str(multi_bird_policy)
        if focus_mode is not None:
            self.focus_mode = normalize_focus_mode(focus_mode)
            self.use_camera_af = self.focus_mode in ('linked', 'camera_af')
        if api_config is not None:
            old_ebird = str((self.api_config or {}).get('ebird_api_key', '')).strip()
            new_cfg = dict(api_config)
            new_ebird = str(new_cfg.get('ebird_api_key', '')).strip()
            self.api_config = new_cfg
            if old_ebird != new_ebird and hasattr(self, '_ebird_mem_cache'):
                self._ebird_mem_cache.clear()

    def _effective_focus_mode(self, override: str | None = None) -> str:
        if override:
            return normalize_focus_mode(override)
        raw_mode = getattr(self, 'focus_mode', None)
        if raw_mode is not None:
            return normalize_focus_mode(raw_mode)
        legacy = getattr(self, 'use_camera_af', None)
        return normalize_focus_mode(None, legacy_use_camera_af=legacy)

    def _resolve_ebird_species(self, location: dict[str, Any] | None, obs_date=None) -> set[str] | None:
        from datetime import date as _date, datetime as _datetime

        if not getattr(self, 'use_regional_prior', True):
            return None
        api_cfg = getattr(self, 'api_config', None) or {}
        token = str(api_cfg.get('ebird_api_key', '') or '').strip()
        if not token or not isinstance(location, dict):
            return None
        lat = location.get('lat')
        lon = location.get('lon')
        parsed_date: _date | None = None
        if isinstance(obs_date, _datetime):
            parsed_date = obs_date.date()
        elif isinstance(obs_date, _date):
            parsed_date = obs_date
        date_tag = (
            parsed_date.isoformat()
            if (parsed_date is not None and (_date.today() - parsed_date).days > 30)
            else ''
        )
        key = (
            f'{round(float(lat), 2) if isinstance(lat, (int, float)) else ""}|'
            f'{round(float(lon), 2) if isinstance(lon, (int, float)) else ""}|'
            f'{location.get("country_code", "")}|{location.get("region", "")}|{date_tag}'
        )
        mem = getattr(self, '_ebird_mem_cache', None)
        if mem is None:
            mem = {}
            self._ebird_mem_cache = mem
        if key not in mem:
            mem[key] = fetch_ebird_local_species(
                token,
                location,
                cache_dir=getattr(self, 'cache_root', None),
                obs_date=parsed_date,
            )
        return mem[key]

    def _tile_regions(self, w: int, h: int) -> list[tuple[int, int, int, int]]:
        regions = [(0, 0, w, h)]
        if max(w, h) > 1400:
            # 50% overlap (step = 640 on 1280 tile) prevents dropping medium birds on seams!
            tile = 1280
            step = 640
            xs = sorted(set(list(range(0, max(1, w - tile), step)) + [max(0, w - tile)]))
            ys = sorted(set(list(range(0, max(1, h - tile), step)) + [max(0, h - tile)]))
            regions += [(x, y, min(w, x + tile), min(h, y + tile)) for y in ys for x in xs]
        return regions

    def predict_boxes(
        self,
        image: Image.Image,
        classes: list[int] | None = None,
        conf: float = 0.35,
    ) -> list[dict[str, Any]]:
        w, h = image.size
        regions = self._tile_regions(w, h)
        crops = [image if r == (0, 0, w, h) else image.crop(r) for r in regions]
        try:
            # Single batched GPU call across all tiles!
            precision_kwargs = _yolo_precision_kwargs(self.device)
            results = self.detector.predict(
                crops,
                classes=classes,
                conf=conf,
                imgsz=960,
                device=self.device,
                verbose=False,
                **precision_kwargs,
            )
        finally:
            for idx, c_im in enumerate(crops):
                if idx > 0:
                    c_im.close()

        boxes: list[dict[str, Any]] = []
        for (x, y, right, bottom), result in zip(regions, results):
            if result.boxes is None or len(result.boxes) == 0:
                continue
            polygons = result.masks.xy if result.masks is not None else None
            xyxy_list = result.boxes.xyxy.cpu().tolist()
            conf_list = result.boxes.conf.cpu().tolist()
            cls_list = result.boxes.cls.cpu().tolist()
            is_tile = (x, y, right, bottom) != (0, 0, w, h)

            for i, (box, score_c, cls_id) in enumerate(zip(xyxy_list, conf_list, cls_list)):
                a, b, c, d = box
                # Skip fragments truncated at internal tile edges
                if is_tile and (
                    (x > 0 and a < 3)
                    or (y > 0 and b < 3)
                    or (right < w and c > right - x - 3)
                    or (bottom < h and d > bottom - y - 3)
                ):
                    continue
                cls_int = int(cls_id)
                cls_name = self.class_names.get(cls_int, f'obj_{cls_int}').lower()
                is_bird = cls_int in self.bird_classes
                category = 'bird' if is_bird else ('person' if cls_name == 'person' else 'object')
                cat_label = '鸟类' if is_bird else COCO_ZH_LABELS.get(cls_name, cls_name.title())
                entry: dict[str, Any] = {
                    'box': [a + x, b + y, c + x, d + y],
                    'confidence': float(score_c),
                    'category': category,
                    'category_label': cat_label,
                }
                if polygons is not None and i < len(polygons) and len(polygons[i]) >= 3:
                    entry['polygon'] = simplify_polygon(
                        [[float(px + x), float(py + y)] for px, py in polygons[i]]
                    )
                boxes.append(entry)

        del results
        return filter_boxes(boxes, image.size, self.min_area)

    def classify_with_cache(
        self,
        crop: Image.Image,
        location: dict[str, Any] | None = None,
        obs_date=None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]] | None]:
        """Classify a bird crop and also return compact location-independent visual scores for future reranking."""
        if not getattr(self, 'classifier_loaded', True) and hasattr(self, 'ensure_classifier_loaded'):
            self.ensure_classifier_loaded()
        local_species = self._resolve_ebird_species(location, obs_date=obs_date)
        if getattr(self, 'bioclip', None) is not None:
            realm = location_to_species_realm(location)
            if hasattr(self.bioclip, 'classify_with_cache'):
                cands, raw_cache = self.bioclip.classify_with_cache(
                    crop,
                    realm=realm,
                    use_regional_prior=self.use_regional_prior,
                    local_species=local_species,
                    top_k=5,
                )
                return cands, raw_cache, None
            cands = self.bioclip.classify(
                crop,
                realm=realm,
                use_regional_prior=self.use_regional_prior,
                local_species=local_species,
                top_k=5,
            )
            return cands, None, None
        if getattr(self, 'birdtrace', None) is not None:
            realm = location_to_species_realm(location)
            cands, raw_cache = self.birdtrace.classify_with_cache(
                crop,
                realm=realm,
                use_regional_prior=self.use_regional_prior,
                local_species=local_species,
                top_k=5,
            )
            return cands, raw_cache, None
        if getattr(self, 'timm_model', None) is not None:
            raw = self.timm_model.classify(crop, top_k=24)
            cands = _rerank_supervised_candidates(
                raw, location, self.use_regional_prior, local_species=local_species, top_k=5
            )
            return cands, None, raw
        if getattr(self, 'api_provider', None) is not None:
            cands = self.api_provider.classify(crop, location=location)
            realm = location_to_species_realm(location)
            local_cf = {s.casefold() for s in local_species} if local_species else None
            _refresh_candidate_local_flags(
                cands, realm=realm, local_cf=local_cf, use_regional_prior=self.use_regional_prior
            )
            has_loc = bool(self.use_regional_prior and (realm or local_cf))
            cands = apply_local_first_ordering(cands, has_location=has_loc, top_k=max(5, len(cands)))
            return cands, None, None

        assert self.processor is not None and self.classifier_model is not None
        inputs = self.processor(images=crop, return_tensors='pt').to(self.device)
        try:
            with self.torch.inference_mode():
                probs = self.classifier_model(**inputs).logits.softmax(dim=-1)[0]
                values, indices = probs.topk(min(24, probs.shape[0]))
                val_list = values.cpu().tolist()
                idx_list = indices.cpu().tolist()
                del probs, values, indices
        finally:
            del inputs
        raw = [
            {
                **bilingual(self.classifier_model.config.id2label[int(i)]),
                'confidence': float(v),
                'score_type': 'supervised',
            }
            for v, i in zip(val_list, idx_list)
        ]
        cands = _rerank_supervised_candidates(
            raw, location, self.use_regional_prior, local_species=local_species, top_k=5
        )
        return cands, None, raw

    def classify(
        self,
        crop: Image.Image,
        location: dict[str, Any] | None = None,
        obs_date=None,
    ) -> list[dict[str, Any]]:
        cands, _, _ = self.classify_with_cache(crop, location=location, obs_date=obs_date)
        return cands

    def identify_image(
        self,
        image: Image.Image,
        location: dict[str, Any] | None = None,
        obs_date=None,
        sub_progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Detect and classify bird species directly from an in-memory PIL image (e.g. screen snip).

        Falls back to classifying the entire snipped region when the user tightly crops a single
        bird and YOLO returns zero bounding boxes. Populates ``raw_logits_cache`` / ``raw_candidates``
        so subsequent shooting location or date changes re-rank instantaneously without re-running AI.
        """
        def _check_cancel() -> None:
            if is_cancelled is not None and is_cancelled():
                raise InterruptedError('任务已取消')

        def _tick(frac: float, stage: str) -> None:
            _check_cancel()
            if sub_progress is not None:
                sub_progress(max(0.0, min(1.0, frac)), stage)

        _check_cancel()
        if not getattr(self, 'classifier_loaded', True) and hasattr(self, 'ensure_classifier_loaded'):
            _tick(0.05, '加载鸟种识别模型…')
            self.ensure_classifier_loaded(is_cancelled=is_cancelled)

        owns_rgb = image.mode != 'RGB'
        rgb = image.convert('RGB') if owns_rgb else image
        try:
            _tick(0.15, '检测截图中的鸟类主体…')
            bird_classes = getattr(self, 'bird_classes', None)
            if bird_classes is not None:
                raw_boxes = self.predict_boxes(rgb, classes=bird_classes, conf=0.25)
            else:
                raw_boxes = self.predict_boxes(rgb)
            boxes = [b for b in raw_boxes if isinstance(b, dict) and b.get('category', 'bird') == 'bird']
            _check_cancel()

            if not boxes:
                boxes = [
                    {
                        'box': [0.0, 0.0, float(rgb.width), float(rgb.height)],
                        'confidence': 1.0,
                        'category': 'bird',
                        'category_label': '框选区域',
                        'whole_crop_fallback': True,
                    }
                ]

            norm_loc = normalize_location(location)
            realm = location_to_species_realm(norm_loc)
            ebird_species = self._resolve_ebird_species(norm_loc, obs_date=obs_date)
            has_location = bool(
                getattr(self, 'use_regional_prior', True) and (realm or bool(ebird_species))
            )
            custom_classify_override = (
                type(self).classify is not BirdAnalysisEngine.classify
                or (hasattr(self, '__dict__') and 'classify' in self.__dict__)
            )

            total = max(1, len(boxes))
            for idx, subj in enumerate(boxes):
                _check_cancel()
                _tick(0.30 + 0.65 * (idx / total), f'辨识鸟种 {idx + 1}/{total}…')
                a, b, c, d = subj['box']
                bounds = (
                    max(0, int(a)),
                    max(0, int(b)),
                    min(rgb.width, math.ceil(c)),
                    min(rgb.height, math.ceil(d)),
                )
                pad_ratio = 0.03 if subj.get('whole_crop_fallback') else 0.18
                cls_crop = _prepare_classifier_crop(rgb, bounds, pad_ratio=pad_ratio)
                try:
                    if custom_classify_override:
                        candidates = self.classify(cls_crop, location=norm_loc)
                        raw_logits_cache, raw_sup = None, None
                    else:
                        candidates, raw_logits_cache, raw_sup = self.classify_with_cache(
                            cls_crop, location=norm_loc, obs_date=obs_date
                        )
                finally:
                    cls_crop.close()
                subj['candidates'] = candidates
                subj['species'] = _decide_species_label(candidates, has_location=has_location)
                subj.pop('manual_species', None)
                if raw_logits_cache is not None:
                    subj['raw_logits_cache'] = raw_logits_cache
                if raw_sup is not None:
                    subj['raw_candidates'] = raw_sup

            _tick(1.0, '识别完成')
            return boxes
        finally:
            if owns_rgb:
                rgb.close()


    def analyze(
        self,
        photo: Photo,
        sub_progress: Callable[[float, str], None] | None = None,
        focus_mode: str | None = None,
        classify_species: bool = True,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        def _check_cancel() -> None:
            if is_cancelled is not None and is_cancelled():
                raise InterruptedError('任务已取消')

        def _tick(frac: float, stage: str) -> None:
            _check_cancel()
            if sub_progress is not None:
                sub_progress(max(0.0, min(1.0, frac)), stage)

        _check_cancel()
        mode = self._effective_focus_mode(focus_mode)
        use_af_inside = mode in ('linked', 'camera_af')
        allow_af_fallback = mode in ('linked', 'camera_af')
        af_fusion = 'linked' if mode == 'linked' else 'camera_af'
        prev_birds = [
            dict(b)
            for b in (photo.birds or [])
            if isinstance(b, dict) and b.get('category', 'bird') == 'bird' and b.get('box')
        ]

        with Image.open(photo.preview) as preview_file:
            image = preview_file.convert('RGB')
        try:
            _tick(0.08, '检测主体…')
            af_info = _camera_af_in_preview(photo, image.width, image.height) if allow_af_fallback else None

            # 1. Bird detection first
            bird_classes = getattr(self, 'bird_classes', None)
            if bird_classes is not None:
                boxes = self.predict_boxes(image, classes=bird_classes, conf=0.35)
            else:
                boxes = self.predict_boxes(image)
            mode_label = '鸟类'
            _check_cancel()

            # 2. If no bird found & non-bird mode enabled, detect general foreground subjects!
            if not boxes and getattr(self, 'detect_non_bird', False):
                _tick(0.22, '检测非鸟主体…')
                if bird_classes is not None:
                    general = self.predict_boxes(image, classes=None, conf=0.35)
                else:
                    general = []
                if general:
                    general.sort(key=lambda s: area(s['box']) * (0.4 + s['confidence']), reverse=True)
                    boxes = general[:3]
                    mode_label = '非鸟主体'
                else:
                    _tick(0.45, '相机对焦点 / 前景测焦…')
                    analyze_non_bird_focus(photo, use_camera_af=allow_af_fallback)
                    _tick(1.0, '完成')
                    return

            # 3. No detected bird/subject: in linked / camera_af mode, fall back to camera shooting AF point
            if not boxes and allow_af_fallback and af_info is not None:
                _tick(0.45, '未检出主体，联动回退相机拍摄对焦点测焦…')
                analyze_non_bird_focus(photo, use_camera_af=True)
                _tick(1.0, '完成')
                return

            if not boxes:
                photo.birds = []
                photo.sharpness = photo.exposure = photo.score = 0.0
                photo.focus_status = '未检出主体'
                photo.score_source = '未检测到鸟主体（不使用整图评分；可切换联动焦点或开启非鸟类主体测焦）'
                tag = '仅测焦 · 未检测到鸟' if not classify_species else '未检测到鸟'
                photo.ai_status = f'{self.device} · {tag} · 待人工复核'
                _tick(1.0, '完成')
                return

            # In 'linked' and 'camera_af' modes, locate which detected subject contains the camera AF point
            af_target_idx = -1
            if use_af_inside and af_info is not None:
                ax, ay = af_info['point']
                best_dist = float('inf')
                for idx, subj in enumerate(boxes):
                    a, b, c, d = subj['box']
                    mx = max(8.0, (c - a) * 0.08)
                    my = max(8.0, (d - b) * 0.08)
                    if (a - mx) <= ax <= (c + mx) and (b - my) <= ay <= (d + my):
                        dist = math.hypot((a + c) * 0.5 - ax, (b + d) * 0.5 - ay)
                        if dist < best_dist:
                            best_dist = dist
                            af_target_idx = idx

            # In explicit 'camera_af' mode, if camera AF lies outside all detected boxes,
            # also evaluate the camera AF area directly so it drives primary focus scoring
            # while still retaining species classification on detected birds.
            if mode == 'camera_af' and af_info is not None and af_target_idx == -1:
                boxes.append(
                    {
                        'box': af_info['box'],
                        'confidence': 1.0,
                        'category': 'camera_af',
                        'category_label': '相机拍摄对焦点',
                    }
                )
                af_target_idx = len(boxes) - 1

            _tick(0.32, '解码原图 1:1…')
            full = read_image(Path(photo.path), full=True)
            any_camera_af_used = False
            any_linked_refined = False
            any_high_iso_focus = False
            photo_iso = photo.exif.get('iso') if isinstance(photo.exif, dict) else None
            custom_classify_override = (
                type(self).classify is not BirdAnalysisEngine.classify
                or (hasattr(self, '__dict__') and 'classify' in self.__dict__)
            )
            photo_realm = location_to_species_realm(photo.location)
            has_location = bool(
                getattr(self, 'use_regional_prior', True)
                and (photo_realm or bool(self._resolve_ebird_species(photo.location)))
            )
            try:
                sx = full.width / float(image.width)
                sy = full.height / float(image.height)
                photo.decode_source = full.info.get('decode_source', photo.decode_source)
                photo.width, photo.height = full.width, full.height

                total_boxes = max(1, len(boxes))
                for idx, subj in enumerate(boxes):
                    _check_cancel()
                    stage_verb = '测焦与识别主体' if classify_species else '极速测焦主体'
                    _tick(0.35 + 0.58 * (idx / total_boxes), f'{stage_verb} {idx + 1}/{total_boxes}…')
                    a, b, c, d = subj['box']
                    bounds = (
                        max(0, int(a * sx)),
                        max(0, int(b * sy)),
                        min(full.width, math.ceil(c * sx)),
                        min(full.height, math.ceil(d * sy)),
                    )
                    af_local = None
                    if use_af_inside and idx == af_target_idx and af_info is not None:
                        ax, ay = af_info['point']
                        af_local = (
                            min(float(max(0, bounds[2] - bounds[0] - 1)), max(0.0, ax * sx - bounds[0])),
                            min(float(max(0, bounds[3] - bounds[1] - 1)), max(0.0, ay * sy - bounds[1])),
                        )

                    focus_crop = full.crop(bounds)
                    try:
                        polygon = (
                            [[x * sx - bounds[0], y * sy - bounds[1]] for x, y in subj.get('polygon', [])]
                            or None
                        )
                        metrics = assess_subject_focus(
                            focus_crop,
                            polygon=polygon,
                            context_image=full,
                            context_box=bounds,
                            af_point_local=af_local,
                            af_fusion=af_fusion,
                            iso=photo_iso,
                        )
                    finally:
                        focus_crop.close()

                    fp = metrics.get('focus_point')
                    preview_fp = (
                        [round((bounds[0] + fp[0]) / sx, 1), round((bounds[1] + fp[1]) / sy, 1)]
                        if fp
                        else None
                    )
                    subj.update(metrics)
                    subj['focus_point'] = preview_fp
                    if metrics.get('focus_regime') == 'high_iso':
                        any_high_iso_focus = True
                    iso_tag = ' · 高ISO抗噪' if metrics.get('focus_regime') == 'high_iso' else ''
                    used_af_here = bool(
                        use_af_inside and idx == af_target_idx and af_info is not None and metrics.get('used_camera_af')
                    )
                    fusion_state = metrics.get('af_fusion_state', 'detected_only')
                    if used_af_here:
                        any_camera_af_used = True
                        subj['is_camera_af_target'] = True
                        subj['af_source'] = af_info['source']
                        if fusion_state == 'linked_confirmed':
                            subj['focus_method'] = f'智能联动（识别主体 + {af_info["source"]}吻合）{iso_tag}'
                        elif fusion_state == 'linked_peak_refined':
                            any_linked_refined = True
                            subj['focus_method'] = f'智能联动（主体眼部峰值修正 · 参考{af_info["source"]}）{iso_tag}'
                        elif fusion_state == 'linked_balanced':
                            subj['focus_method'] = f'智能联动（综合主体峰值与{af_info["source"]}）{iso_tag}'
                        else:
                            subj['focus_method'] = f'相机焦点优先 · 原图 1:1 · {af_info["source"]}{iso_tag}'
                    else:
                        subj['is_camera_af_target'] = False
                        subj['focus_method'] = (
                            f'原图分割掩膜·局部峰值锐度{iso_tag}' if polygon else f'原图主体区域·局部峰值锐度{iso_tag}'
                        )

                    # Species classification only for bird subjects when classify_species=True
                    if subj.get('category', 'bird') == 'bird':
                        if classify_species:
                            _check_cancel()
                            cls_crop = _prepare_classifier_crop(full, bounds, pad_ratio=0.18)
                            try:
                                if custom_classify_override:
                                    candidates = self.classify(cls_crop, location=photo.location)
                                    raw_logits_cache, raw_sup = None, None
                                else:
                                    candidates, raw_logits_cache, raw_sup = self.classify_with_cache(
                                        cls_crop, location=photo.location
                                    )
                            finally:
                                cls_crop.close()
                            subj['candidates'] = candidates
                            subj['species'] = _decide_species_label(candidates, has_location=has_location)
                            subj.pop('manual_species', None)
                            if raw_logits_cache is not None:
                                subj['raw_logits_cache'] = raw_logits_cache
                            if raw_sup is not None:
                                subj['raw_candidates'] = raw_sup
                        else:
                            # Fast focus-only mode: preserve any prior species ID on matching boxes!
                            matched_old = None
                            best_iou = 0.45
                            for old in prev_birds:
                                ov = iou(subj['box'], old['box'])
                                if ov >= best_iou and (old.get('candidates') or old.get('manual_species')):
                                    best_iou = ov
                                    matched_old = old
                            if matched_old is not None:
                                subj['candidates'] = list(matched_old.get('candidates', []))
                                subj['species'] = str(
                                    matched_old.get('species')
                                    or _decide_species_label(subj['candidates'], has_location=has_location)
                                )
                                if matched_old.get('manual_species'):
                                    subj['manual_species'] = True
                                if matched_old.get('raw_logits_cache'):
                                    subj['raw_logits_cache'] = matched_old['raw_logits_cache']
                                if matched_old.get('raw_candidates'):
                                    subj['raw_candidates'] = matched_old['raw_candidates']
                            else:
                                subj['candidates'] = []
                                subj['species'] = '鸟类（仅测焦，未辨种）'
                    elif subj.get('category') == 'camera_af':
                        subj['candidates'] = []
                        subj['species'] = '相机拍摄对焦点'
                    else:
                        subj['candidates'] = []
                        subj['species'] = f'非鸟主体：{subj.get("category_label", "前景主体")}'
            finally:
                full.close()

            _tick(0.96, '汇总评分…')
            photo.birds = boxes
            agg = aggregate_subject_scores(boxes, policy=self.multi_bird_policy)
            photo.sharpness = agg['sharpness']
            photo.exposure = agg['exposure']
            photo.score = agg['score']
            photo.focus_status = agg['focus_status']

            device_tag = 'BirdID API' if (classify_species and self.api_provider) else self.device
            mode_tag = FOCUS_MODE_SHORT.get(mode, '智能联动焦点')
            if any_camera_af_used:
                af_note = (
                    ' · 联动峰值修正' if any_linked_refined
                    else (' · 联动吻合' if mode == 'linked' else ' · 相机拍摄对焦点')
                )
            elif mode == 'linked' and af_info is not None:
                af_note = ' · 相机对焦点在主体外，已用识别焦点'
            else:
                af_note = ''
            iso_note = ' · 高ISO抗噪' if any_high_iso_focus else ''

            if mode_label == '鸟类':
                bird_n = photo.bird_count
                focus_only_tag = '仅测焦 · ' if not classify_species else ''
                photo.ai_status = f'{device_tag} · {focus_only_tag}检出 {bird_n} 只鸟 · {agg["focus_status"]}'
                policy_hint = {'primary': '主鸟优先', 'min': '多鸟取最低', 'max': '多鸟取最高'}.get(
                    self.multi_bird_policy, '主鸟优先'
                )
                src = '内嵌 JPEG' if '内嵌' in photo.decode_source else '原图 1:1'
                photo.score_source = f'{src} {mode_tag}（{policy_hint}{af_note}{iso_note}）'
            else:
                photo.ai_status = f'{device_tag} · 检出 {len(boxes)} 个非鸟主体 · {agg["focus_status"]}'
                src = '内嵌 JPEG' if '内嵌' in photo.decode_source else '原图 1:1'
                photo.score_source = f'{src} 非鸟主体 · {mode_tag}{af_note}{iso_note}'
            _tick(1.0, '完成')
        finally:
            image.close()


# Legacy alias
LocalBirdID = BirdAnalysisEngine
