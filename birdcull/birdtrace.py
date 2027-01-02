"""BirdTrace FastViT-MA36 (10,480 bird species) ONNX classifier with local-first prior & cached logits.

Model release: ``warden123/BirdTrace-FastViT-MA36-10K`` (CC BY-NC 4.0, non-commercial).
Verified inference contract from the release metadata:
- Input tensor ``image``: FP32 ``[1, 3, 384, 384]`` RGB in ``[0.0, 1.0]`` (ImageNet mean/std
  normalization is embedded inside ``model.onnx``; do NOT normalize externally).
- Output tensor ``visual_logits``: FP32 ``[1, 10480]`` raw logits.
- Labels: ``classes.json`` ordered list of ``{"index", "species_id", "species_name"}``
  (or ``config.json`` ``id2label`` fallback), mapped offline to Chinese + English + scientific
  names via :func:`birdcull.taxonomy.bilingual` (~99.9% species coverage).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .bioclip import apply_local_first_ordering, compute_regional_logit_boost
from .taxonomy import bilingual, is_species_in_realm

BIRDTRACE_DEFAULT_REPO = 'warden123/BirdTrace-FastViT-MA36-10K'
BIRDTRACE_INPUT_SIZE = 384


def _parse_birdtrace_classes(
    classes_path: Path | None,
    config_path: Path | None = None,
) -> list[dict[str, str]]:
    """Parse ``classes.json`` (or ``config.json`` ``id2label``) into ordered bilingual metadata."""
    raw_names: list[str] = []
    if classes_path is not None and classes_path.is_file():
        data = json.loads(classes_path.read_text('utf-8'))
        if isinstance(data, list) and data:
            ordered = sorted(
                (row for row in data if isinstance(row, dict)),
                key=lambda r: int(r.get('index', 0)),
            )
            raw_names = [str(row.get('species_name', '')).strip() for row in ordered]
        elif isinstance(data, dict):
            ordered_items = sorted(data.items(), key=lambda kv: int(kv[0]))
            raw_names = [str(v).strip() for _, v in ordered_items]
    elif config_path is not None and config_path.is_file():
        cfg = json.loads(config_path.read_text('utf-8'))
        id2label = cfg.get('id2label') or {}
        if isinstance(id2label, dict) and id2label:
            ordered_items = sorted(id2label.items(), key=lambda kv: int(kv[0]))
            raw_names = [str(v).strip() for _, v in ordered_items]

    if not raw_names:
        raise ValueError('BirdTrace 模型目录缺少有效的 classes.json 或 config.json 标签表。')

    parsed: list[dict[str, str]] = []
    for raw in raw_names:
        cleaned = raw.replace('_', ' ').strip()
        info = bilingual(cleaned)
        parsed.append({
            **info,
            'raw_label': cleaned,
        })
    return parsed


def preprocess_birdtrace_image(image: Image.Image, size: int = BIRDTRACE_INPUT_SIZE) -> np.ndarray:
    """Resize prepared square bird crop to ``[1, 3, 384, 384]`` float32 RGB in ``[0.0, 1.0]``.

    Note: ``model.onnx`` already embeds ImageNet mean/std normalization internally.
    """
    rgb = image if image.mode == 'RGB' else image.convert('RGB')
    owns_rgb = rgb is not image
    resized = None
    try:
        target = rgb
        if rgb.size != (size, size):
            resized = rgb.resize((size, size), Image.Resampling.BICUBIC)
            target = resized
        arr = np.asarray(target, dtype=np.float32) * (1.0 / 255.0)
        # HWC -> NCHW contiguous float32
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)
    finally:
        if resized is not None:
            resized.close()
        if owns_rgb:
            rgb.close()


def _select_onnx_providers(device: str = 'cpu', available: list[str] | None = None) -> list[str]:
    avail = list(available) if available is not None else []
    dev = str(device or '').lower()
    preferred: list[str] = []
    if dev.startswith('cuda') and 'CUDAExecutionProvider' in avail:
        preferred.append('CUDAExecutionProvider')
    elif dev == 'mps' and 'CoreMLExecutionProvider' in avail:
        preferred.append('CoreMLExecutionProvider')
    if 'DmlExecutionProvider' in avail and 'CUDAExecutionProvider' not in preferred:
        preferred.append('DmlExecutionProvider')
    if 'CPUExecutionProvider' in avail or not preferred:
        preferred.append('CPUExecutionProvider')
    return preferred


def _hf_download_offline_first(
    hf_hub_download,
    repo_id: str,
    filename: str,
    cache_dir: str | None,
) -> Path:
    """Resolve a HuggingFace file from local disk cache first before making any network call."""
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=cache_dir,
                local_files_only=True,
            )
        )
    except Exception:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir))


def _resolve_birdtrace_files(
    reference: str,
    cache_dir: Path | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[Path, Path | None, Path | None]:
    """Resolve ``(model_onnx, classes_json, config_json)`` from local directory or HuggingFace Hub."""
    ref = str(reference or BIRDTRACE_DEFAULT_REPO).strip()
    local_dir = Path(ref).expanduser()
    if local_dir.is_dir():
        onnx_path = local_dir / 'model.onnx'
        if not onnx_path.is_file():
            raise FileNotFoundError(f'本地 BirdTrace 目录缺少 model.onnx：{local_dir}')
        classes_path = local_dir / 'classes.json' if (local_dir / 'classes.json').is_file() else None
        config_path = local_dir / 'config.json' if (local_dir / 'config.json').is_file() else None
        return onnx_path, classes_path, config_path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError('下载 BirdTrace 模型需要 huggingface_hub（请安装完整的 AI 依赖包）。') from exc

    hub_cache = str(cache_dir) if cache_dir is not None else None
    if progress:
        progress(10, 100, f'正在读取 BirdTrace 标签表 ({ref})…')
    classes_path = _hf_download_offline_first(hf_hub_download, ref, 'classes.json', hub_cache)
    config_path: Path | None = None
    try:
        config_path = _hf_download_offline_first(hf_hub_download, ref, 'config.json', hub_cache)
    except Exception:
        config_path = None
    if progress:
        progress(40, 100, f'正在加载 BirdTrace ONNX 模型 ({ref}，约 220MB)…')
    onnx_path = _hf_download_offline_first(hf_hub_download, ref, 'model.onnx', hub_cache)
    if progress:
        progress(85, 100, '正在初始化 BirdTrace ONNX Runtime 推理引擎…')
    return onnx_path, classes_path, config_path


def _optimized_onnx_cache_path(
    onnx_path: Path,
    cache_dir: Path | None,
    ort_version: str,
    primary_provider: str,
) -> Path | None:
    if cache_dir is None:
        return None
    try:
        st = onnx_path.stat()
        key_src = f'{onnx_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{ort_version}|{primary_provider}'
        digest = hashlib.sha256(key_src.encode('utf-8')).hexdigest()[:16]
        opt_dir = Path(cache_dir) / 'birdtrace_opt'
        opt_dir.mkdir(parents=True, exist_ok=True)
        return opt_dir / f'opt_{digest}.onnx'
    except OSError:
        return None


class BirdTraceClassifier:
    """Fast 10,480-species supervised bird classifier backed by BirdTrace FastViT-MA36 ONNX."""

    def __init__(
        self,
        device: str = 'cpu',
        cache_dir: str | Path | None = None,
        model_id: str = BIRDTRACE_DEFAULT_REPO,
        progress: Callable[[int, int, str], None] | None = None,
    ):
        import time

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                '使用 BirdTrace FastViT-MA36 模型需要安装 onnxruntime。\n'
                '请运行：pip install onnxruntime（或重新运行启动脚本自动安装）'
            ) from exc

        t0 = time.monotonic()
        self.device = str(device or 'cpu')
        self.model_id = str(model_id or BIRDTRACE_DEFAULT_REPO).strip()
        hub_cache = Path(cache_dir) if cache_dir else None

        onnx_path, classes_path, config_path = _resolve_birdtrace_files(
            self.model_id, cache_dir=hub_cache, progress=progress
        )
        self.labels = _parse_birdtrace_classes(classes_path, config_path)
        self.input_size = BIRDTRACE_INPUT_SIZE
        if config_path is not None and config_path.is_file():
            try:
                cfg = json.loads(config_path.read_text('utf-8'))
                inp_sz = cfg.get('input_size')
                if isinstance(inp_sz, list) and len(inp_sz) == 3 and int(inp_sz[1]) > 0:
                    self.input_size = int(inp_sz[1])
            except (OSError, ValueError, TypeError):
                pass

        # Leave 1-2 CPU cores free so Qt GUI remains responsive during background inference
        cpu_budget = max(1, (os.cpu_count() or 4) - 2)

        def _make_opts(opt_level, save_path: Path | None = None):
            opts = ort.SessionOptions()
            opts.graph_optimization_level = opt_level
            try:
                opts.intra_op_num_threads = cpu_budget
                opts.inter_op_num_threads = 1
            except Exception:
                pass
            if save_path is not None:
                try:
                    opts.optimized_model_filepath = str(save_path)
                except Exception:
                    pass
            return opts

        providers = _select_onnx_providers(self.device, available=ort.get_available_providers())
        ort_ver = str(getattr(ort, '__version__', ''))
        opt_cache_path = _optimized_onnx_cache_path(onnx_path, hub_cache, ort_ver, providers[0])
        self.used_opt_cache = False
        self.session = None

        if opt_cache_path is not None and opt_cache_path.is_file() and opt_cache_path.stat().st_size > 0:
            try:
                fast_opts = _make_opts(ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
                self.session = ort.InferenceSession(
                    str(opt_cache_path), sess_options=fast_opts, providers=providers
                )
                self.used_opt_cache = True
            except Exception:
                self.session = None
                try:
                    opt_cache_path.unlink(missing_ok=True)
                except OSError:
                    pass

        if self.session is None:
            sess_opts = _make_opts(ort.GraphOptimizationLevel.ORT_ENABLE_ALL, save_path=opt_cache_path)
            try:
                self.session = ort.InferenceSession(
                    str(onnx_path), sess_options=sess_opts, providers=providers
                )
            except Exception:
                if opt_cache_path is not None:
                    try:
                        opt_cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                fallback_opts = _make_opts(ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
                self.session = ort.InferenceSession(
                    str(onnx_path), sess_options=fallback_opts, providers=['CPUExecutionProvider']
                )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = list(self.session.get_providers())
        self._realm_masks: dict[str, np.ndarray] = {}
        self.load_seconds = round(time.monotonic() - t0, 2)
        if progress:
            progress(100, 100, f'BirdTrace FastViT-MA36 就绪（{len(self.labels)} 鸟种 · {self.load_seconds:.1f}s）')

    def _get_realm_bias(self, realm: str) -> np.ndarray:
        if realm not in self._realm_masks:
            mask = np.array(
                [1.0 if is_species_in_realm(item.get('scientific', ''), realm) else 0.0 for item in self.labels],
                dtype=np.float32,
            )
            self._realm_masks[realm] = mask
        return self._realm_masks[realm]

    def _get_species_set_bias(self, local_species: set[str]) -> np.ndarray:
        local_cf = {s.casefold() for s in local_species}
        key = 'ebird:' + hashlib.sha256(','.join(sorted(local_cf)).encode('utf-8')).hexdigest()[:16]
        if key not in self._realm_masks:
            mask = np.array(
                [1.0 if item.get('scientific', '').casefold() in local_cf else 0.0 for item in self.labels],
                dtype=np.float32,
            )
            self._realm_masks[key] = mask
        return self._realm_masks[key]

    def classify_with_cache(
        self,
        image: Image.Image,
        realm: str = '',
        use_regional_prior: bool = True,
        local_species: set[str] | None = None,
        top_k: int = 5,
        cache_top_k: int = 64,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run BirdTrace ONNX once and return ``(top_k_candidates, raw_logits_cache)``."""
        inp = preprocess_birdtrace_image(image, size=self.input_size)
        raw_out = self.session.run([self.output_name], {self.input_name: inp})[0]
        raw_logits = np.asarray(raw_out, dtype=np.float32).reshape(-1)
        n_cls = min(len(self.labels), int(raw_logits.shape[0]))
        raw_logits = raw_logits[:n_cls]

        raw_std = float(np.std(raw_logits)) if n_cls > 1 else 0.0

        # Capture location-independent top-K raw logits + tail logsumexp for instant <1ms location reranking
        raw_k = min(int(cache_top_k), n_cls)
        if raw_k < n_cls:
            part_idx = np.argpartition(raw_logits, -raw_k)[-raw_k:]
            raw_top_idx = part_idx[np.argsort(raw_logits[part_idx])[::-1]]
            tail_mask = np.ones(n_cls, dtype=bool)
            tail_mask[raw_top_idx] = False
            tail_vals = raw_logits[tail_mask]
            tail_max = float(np.max(tail_vals))
            tail_lse: float | None = round(
                tail_max + float(np.log(np.sum(np.exp(tail_vals - tail_max)))),
                5,
            )
        else:
            raw_top_idx = np.argsort(raw_logits)[::-1]
            tail_lse = None

        raw_cache: dict[str, Any] = {
            'version': 1,
            'score_type': 'supervised',
            'uncalibrated': False,
            'raw_std': round(raw_std, 6),
            'tail_lse': tail_lse,
            'entries': [
                [
                    self.labels[int(i)].get('scientific') or self.labels[int(i)].get('raw_label', ''),
                    round(float(raw_logits[int(i)]), 5),
                ]
                for i in raw_top_idx
            ],
        }

        logits = raw_logits
        local_mask: np.ndarray | None = None
        regional_source = ''
        if use_regional_prior:
            boost, regional_source = compute_regional_logit_boost(
                raw_std,
                has_ebird=bool(local_species),
                has_realm=bool(realm),
            )
            if local_species and boost > 0.0:
                local_mask = self._get_species_set_bias(local_species)[:n_cls]
                logits = raw_logits + boost * local_mask
            elif realm and boost > 0.0:
                local_mask = self._get_realm_bias(realm)[:n_cls]
                logits = raw_logits + boost * local_mask

        # Numerically stable softmax
        max_l = float(np.max(logits))
        exps = np.exp(logits - max_l)
        probs = exps / float(np.sum(exps))

        pool_k = min(max(int(top_k) * 8, 48), n_cls)
        if pool_k < n_cls:
            top_part = np.argpartition(probs, -pool_k)[-pool_k:]
            top_indices = [int(i) for i in top_part[np.argsort(probs[top_part])[::-1]]]
        else:
            top_indices = [int(i) for i in np.argsort(probs)[::-1]]

        # Guarantee top local species are included in candidate pool even if outside top-48 overall
        if local_mask is not None:
            loc_probs = probs * local_mask
            loc_nz = np.flatnonzero(local_mask > 0.5)
            if loc_nz.size > 0:
                lk = min(int(top_k), int(loc_nz.size))
                sub = loc_probs[loc_nz]
                if lk < loc_nz.size:
                    lp = np.argpartition(sub, -lk)[-lk:]
                    best_loc_idx = loc_nz[lp[np.argsort(sub[lp])[::-1]]]
                else:
                    best_loc_idx = loc_nz[np.argsort(sub)[::-1]]
                seen_i = set(top_indices)
                for idx in best_loc_idx:
                    ii = int(idx)
                    if ii not in seen_i:
                        seen_i.add(ii)
                        top_indices.append(ii)

        pool: list[dict[str, Any]] = []
        for i in top_indices:
            info = self.labels[i]
            is_local = bool(local_mask is not None and local_mask[i] > 0.5)
            prob = float(probs[i])
            if not math.isfinite(prob):
                prob = 0.0
            pool.append({
                'name': info['name'],
                'name_en': info['name_en'],
                'name_zh': info['name_zh'],
                'scientific': info['scientific'],
                'confidence': float(min(1.0, max(0.0, prob))),
                'score_type': 'supervised',
                'uncalibrated': False,
                'regional_boost': is_local,
                'regional_source': regional_source if is_local else '',
            })
        has_loc = bool(use_regional_prior and (local_species or realm))
        results = apply_local_first_ordering(pool, has_location=has_loc, top_k=top_k)
        return results, raw_cache

    def classify(
        self,
        image: Image.Image,
        realm: str = '',
        use_regional_prior: bool = True,
        local_species: set[str] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        results, _ = self.classify_with_cache(
            image,
            realm=realm,
            use_regional_prior=use_regional_prior,
            local_species=local_species,
            top_k=top_k,
        )
        return results
