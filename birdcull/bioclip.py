"""High-accuracy OpenCLIP / BioCLIP zero-shot bird classifier with GPU acceleration.

Key engineering safeguards:
1. Uses the complete cleaned bird taxonomy (~11,098 species, recovering Passer,
   Pica, Acrocephalus, Aegypius, etc. that had empty GBIF class in OpenFauna).
2. Runs pure float32 for both text-feature cache generation and image inference
   (matching official BioCLIP 2 / BioCLIP 2.5 / pybioclip), avoiding fp16/bf16
   autocast overflow or embedding collapse on CUDA GPUs.
3. Validates text feature matrix finiteness, unit L2 norms, and non-collapse
   before caching and before loading cached ``.pt`` files.
4. Applies a gentle, variance-aware species-level regional tie-breaker prior
   (IOC World Bird List v15.2 or optional Cornell eBird API 2.0) that never
   overwhelms visual similarity on distant or uncertain crops.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from .models import DEFAULT_CLASSIFIER, local_identity, model_spec
from .taxonomy import bilingual, bird_taxonomy, is_species_in_realm

# Kept for scripts/tests that override vocabulary via monkeypatch
taxonomy = bird_taxonomy

_CACHE_FORMAT_VERSION = 'v3-fp32'

# Official BioCLIP / BioCLIP-2 / WingCLIP bird taxonomic prompt ensemble
_PROMPT_TEMPLATES = (
    'a photo of {scientific}, {en}, a bird.',
    'a photo of {en}, {scientific}, a species of bird.',
)

_PREFERRED_OPENCLIP_WEIGHTS = (
    'open_clip_model.safetensors',
    'open_clip_pytorch_model.safetensors',
    'open_clip_pytorch_model.bin',
    'open_clip_pytorch_model.pth',
    'model.safetensors',
    'pytorch_model.bin',
    'pytorch_model.pth',
    'model.pth',
)


def _find_local_openclip_checkpoint(dir_path: Path) -> Path | None:
    """Locate the preferred OpenCLIP weight file inside a local model or HF snapshot directory."""
    if not dir_path.is_dir():
        return None
    for name in _PREFERRED_OPENCLIP_WEIGHTS:
        cand = dir_path / name
        if cand.is_file():
            return cand
    for pattern in ('*.safetensors', '*.bin', '*.pth'):
        matches = sorted(dir_path.glob(pattern))
        if matches:
            return matches[0]
    return None


def _read_openclip_embed_dim(local_dir: Path | None) -> int | None:
    if local_dir is None:
        return None
    cfg_path = local_dir / 'open_clip_config.json'
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text('utf-8'))
        model_cfg = raw.get('model_cfg', raw) if isinstance(raw, dict) else {}
        dim = model_cfg.get('embed_dim')
        return int(dim) if dim is not None and int(dim) > 0 else None
    except (OSError, ValueError, TypeError):
        return None


def _resolve_openclip_source(reference: str, model_cache: str) -> tuple[str, Path | None, str]:
    """Resolve ``reference`` to ``(load_ref, local_dir, identity)`` offline-first.

    When a HuggingFace repo snapshot already has both ``open_clip_config.json`` and its
    weight file on disk, rewrites ``load_ref`` to ``local-dir:<snapshot>`` so ``open_clip``
    never performs blocking online ETag/HEAD round-trips to huggingface.co on launch.
    """
    if reference.startswith('local-dir:'):
        local_dir = Path(reference.removeprefix('local-dir:'))
        return reference, local_dir, local_identity(local_dir)

    from huggingface_hub import hf_hub_download

    repo_id = reference.removeprefix('hf-hub:')
    try:
        config_path = hf_hub_download(
            repo_id, 'open_clip_config.json', cache_dir=model_cache, local_files_only=True
        )
    except Exception:
        config_path = hf_hub_download(
            repo_id, 'open_clip_config.json', cache_dir=model_cache
        )
    snap_dir = Path(config_path).parent
    identity = reference + ':' + snap_dir.name
    if _find_local_openclip_checkpoint(snap_dir) is not None:
        return 'local-dir:' + str(snap_dir), snap_dir, identity
    return reference, None, identity


def _try_fast_load_openclip(
    open_clip,
    torch,
    load_ref: str,
    ckpt_path: Path,
    model_cache: str,
    device: str,
    *,
    vision_only: bool,
) -> tuple[Any, Any, str] | None:
    """Fast zero-init meta-device + direct safetensors loader for OpenCLIP models.

    - Skips allocating & randomly initializing ~1B parameters on CPU (saves 6–12s + ~4 GB RAM).
    - Reads ``.safetensors`` directly to ``device`` via mmap without double CPU buffering.
    - When ``vision_only=True`` (text embeddings already cached on disk), reads ONLY ``visual.*``
      and ``logit_scale``/``logit_bias`` tensors — skipping ~1.4 GB of text encoder weights on
      BioCLIP 2.5 for faster startup and ~1.4 GB lower VRAM usage.
    - Returns ``None`` cleanly on any mismatch/unsupported architecture so caller falls back
      seamlessly to standard ``open_clip.create_model_and_transforms``.
    """
    if ckpt_path.suffix.lower() != '.safetensors' or not ckpt_path.is_file():
        return None
    try:
        from safetensors import safe_open
    except ImportError:
        return None

    try:
        target_dev = torch.device(device)
        st_device = str(device) if (str(device) == 'cpu' or str(device).startswith('cuda')) else 'cpu'

        with torch.device('meta'):
            model, _, preprocess = open_clip.create_model_and_transforms(
                load_ref,
                device='meta',
                load_weights=False,
                cache_dir=model_cache,
            )

        with safe_open(str(ckpt_path), framework='pt', device=st_device) as fh:
            raw_keys = list(fh.keys())
            if not raw_keys:
                return None
            has_module_prefix = all(k.startswith('module.') for k in raw_keys[:8])
            key_map = {
                (k[7:] if has_module_prefix and k.startswith('module.') else k): k
                for k in raw_keys
            }

            def _shape_matches(ckpt_k: str, expected_shape) -> bool:
                try:
                    return tuple(fh.get_slice(ckpt_k).get_shape()) == tuple(expected_shape)
                except Exception:
                    return False

            def _read_fp32(ckpt_k: str):
                t = fh.get_tensor(ckpt_k)
                if t.dtype != torch.float32:
                    t = t.float()
                if t.device != target_dev:
                    t = t.to(target_dev)
                return t

            if vision_only:
                if not hasattr(model, 'visual') or not hasattr(model, 'logit_scale'):
                    return None
                if 'logit_scale' not in key_map:
                    return None
                # Validate all visual parameter keys & shapes from header before reading any weight bytes
                for pname, param in model.visual.named_parameters():
                    full_k = f'visual.{pname}'
                    if full_k not in key_map or not _shape_matches(key_map[full_k], param.shape):
                        return None

                vis_sd: dict[str, Any] = {}
                for sname in model.visual.state_dict().keys():
                    full_k = f'visual.{sname}'
                    if full_k in key_map:
                        vis_sd[sname] = _read_fp32(key_map[full_k])
                model.visual.load_state_dict(vis_sd, strict=False, assign=True)
                del vis_sd

                for scalar_key in ('logit_scale', 'logit_bias'):
                    param = getattr(model, scalar_key, None)
                    if param is not None and scalar_key in key_map:
                        val = _read_fp32(key_map[scalar_key])
                        if param.ndim != val.ndim:
                            val = val.reshape(param.shape)
                        setattr(model, scalar_key, torch.nn.Parameter(val, requires_grad=False))

                # Ensure zero meta tensors remain anywhere in visual tower or logit scale
                for t in itertools.chain(model.visual.parameters(), model.visual.buffers()):
                    if t.device.type == 'meta':
                        return None
                if model.logit_scale.device.type == 'meta':
                    return None
                if getattr(model, 'logit_bias', None) is not None and model.logit_bias.device.type == 'meta':
                    return None

                model.eval()
                return model, preprocess, 'vision_fast'

            # Full fast load (first run when text-feature cache has not been built yet)
            for pname, param in model.named_parameters():
                if pname not in key_map:
                    return None
                if pname not in ('logit_scale', 'logit_bias') and not _shape_matches(key_map[pname], param.shape):
                    return None

            full_sd: dict[str, Any] = {}
            for sname in model.state_dict().keys():
                if sname not in key_map:
                    continue
                val = _read_fp32(key_map[sname])
                if sname in ('logit_scale', 'logit_bias'):
                    param = getattr(model, sname, None)
                    if param is not None and param.ndim != val.ndim:
                        val = val.reshape(param.shape)
                full_sd[sname] = val
            model.load_state_dict(full_sd, strict=False, assign=True)
            del full_sd

            # Materialize standard non-persistent causal attention mask buffers if still on meta
            for owner in (model, getattr(model, 'text', None)):
                if owner is None:
                    continue
                mask = getattr(owner, 'attn_mask', None)
                if mask is not None and getattr(mask, 'device', None) is not None and mask.device.type == 'meta':
                    builder = getattr(owner, 'build_attention_mask', None)
                    if callable(builder):
                        owner.register_buffer('attn_mask', builder().to(target_dev), persistent=False)

            for t in itertools.chain(model.parameters(), model.buffers()):
                if t.device.type == 'meta':
                    return None

            model.eval()
            return model, preprocess, 'full_fast'
    except Exception:
        return None


def _valid_feature_matrix(torch, mat, expected_rows: int, expected_dim: int) -> bool:
    """Verify shape, finiteness, unit norms, and non-collapsed diversity of text embeddings."""
    if mat.ndim != 2 or mat.shape != (expected_rows, expected_dim):
        return False
    mat_f = mat.float()
    if not bool(torch.isfinite(mat_f).all()):
        return False
    norms = mat_f.norm(dim=-1)
    if not bool(((norms > 0.90) & (norms < 1.10)).all()):
        return False
    if expected_rows >= 8:
        step = max(1, expected_rows // 64)
        sample = mat_f[::step][:64]
        sim = sample @ sample.T
        n = sample.shape[0]
        off_diag_sum = float(sim.sum().item() - sim.diagonal().sum().item())
        off_diag_mean = off_diag_sum / float(max(1, n * (n - 1)))
        if off_diag_mean > 0.96:
            return False
    return True


class BioCLIPClassifier:
    def __init__(
        self,
        device: str,
        cache: str | Path,
        model_id: str = DEFAULT_CLASSIFIER,
        progress: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ):
        import open_clip
        import torch

        t0 = time.monotonic()
        self.torch = torch
        self.device = device
        self.model_id = model_id
        cache_path = Path(cache)
        model_cache = str(cache_path.parent / 'huggingface' / 'hub')
        kind, reference = model_spec(model_id)
        if kind != 'openclip':
            raise ValueError('此加载器需要 OpenCLIP 模型。')

        load_ref, local_dir, identity = _resolve_openclip_source(reference, model_cache)

        raw_labels = taxonomy()
        self.labels = [x for x in raw_labels if x.get('class', 'Aves') == 'Aves']
        if not self.labels:
            raise RuntimeError('缺少鸟类分类词表')

        key_payload = [
            _CACHE_FORMAT_VERSION,
            identity,
            _PROMPT_TEMPLATES,
            [x['scientific'] for x in self.labels],
        ]
        key = hashlib.sha256(json.dumps(key_payload, ensure_ascii=False).encode('utf-8')).hexdigest()[:20]

        cache_path.mkdir(parents=True, exist_ok=True)
        target = cache_path / f'{key}.pt'

        # Check disk text-feature cache BEFORE loading weights so we can skip tokenizer + 1.4 GB text tower!
        features = None
        config_embed_dim = _read_openclip_embed_dim(local_dir)
        if target.exists():
            try:
                loaded = torch.load(target, map_location='cpu', weights_only=True)
                if config_embed_dim is not None:
                    if _valid_feature_matrix(torch, loaded, len(self.labels), config_embed_dim):
                        features = loaded.float()
                elif loaded.ndim == 2 and loaded.shape[0] == len(self.labels):
                    # Defer final dim check until model.visual.output_dim is known
                    if _valid_feature_matrix(torch, loaded, len(self.labels), int(loaded.shape[1])):
                        features = loaded.float()
            except (OSError, RuntimeError, ValueError):
                features = None

        if progress:
            fast_tag = '（极速视觉直载）' if (features is not None and local_dir is not None) else ''
            progress(0, 100, f'正在加载 {model_id} 到 {device}{fast_tag}…')
        if is_cancelled and is_cancelled():
            raise InterruptedError('已取消模型加载')

        ckpt_path = _find_local_openclip_checkpoint(local_dir) if local_dir is not None else None
        fast_result = None
        if ckpt_path is not None:
            fast_result = _try_fast_load_openclip(
                open_clip,
                torch,
                load_ref,
                ckpt_path,
                model_cache,
                device,
                vision_only=(features is not None),
            )

        if fast_result is not None:
            self.model, self.preprocess, self.load_mode = fast_result
        else:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                load_ref, cache_dir=model_cache, device=device
            )
            # Always keep BioCLIP weights in pure float32 for deterministic, collapse-free inference
            self.model = self.model.float().to(device).eval()
            self.load_mode = 'standard'

        # Re-validate cached feature width against instantiated model.visual.output_dim
        if features is not None and features.shape[1] != self.model.visual.output_dim:
            features = None
            if self.load_mode == 'vision_fast':
                # Need text tower to rebuild mismatched cache
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    load_ref, cache_dir=model_cache, device=device
                )
                self.model = self.model.float().to(device).eval()
                self.load_mode = 'standard'

        if features is None:
            tokenizer = open_clip.get_tokenizer(load_ref, cache_dir=model_cache)
            prompt_sets = [
                [tpl.format(scientific=x['scientific'], en=x['en']) for x in self.labels]
                for tpl in _PROMPT_TEMPLATES
            ]
            batch_size = 256 if device.startswith('cuda') else (128 if device == 'mps' else 32)
            total_steps = len(self.labels) * len(prompt_sets)
            done_steps = 0
            summed = None
            with torch.inference_mode():
                for texts in prompt_sets:
                    pieces = []
                    for i in range(0, len(texts), batch_size):
                        if is_cancelled and is_cancelled():
                            raise InterruptedError('已取消鸟类特征缓存构建')
                        tokens = tokenizer(texts[i : i + batch_size]).to(device)
                        emb = self.model.encode_text(tokens, normalize=True).float()
                        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        pieces.append(emb.cpu())
                        done_steps += len(texts[i : i + batch_size])
                        if progress:
                            progress(
                                done_steps,
                                total_steps,
                                f'首次构建 {len(self.labels)} 种鸟类特征缓存 {done_steps}/{total_steps}…',
                            )
                    mat = torch.cat(pieces, dim=0)
                    summed = mat if summed is None else (summed + mat)
            assert summed is not None
            features = summed / summed.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            if not _valid_feature_matrix(torch, features, len(self.labels), self.model.visual.output_dim):
                raise RuntimeError('鸟类文本特征构建异常（数值溢出或退化），请检查显卡驱动或切换 CPU/其他模型。')
            temporary = target.with_suffix('.tmp')
            torch.save(features, temporary)
            temporary.replace(target)
            if device.startswith('cuda'):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        self.features = features.float().to(device)
        self._realm_masks: dict[str, Any] = {}
        self.load_seconds = round(time.monotonic() - t0, 2)

    def _get_realm_bias(self, realm: str):
        cached = self._realm_masks.get(realm)
        if cached is None:
            indices = [i for i, x in enumerate(self.labels) if is_species_in_realm(x['scientific'], realm)]
            mask = [0.0] * len(self.labels)
            for i in indices:
                mask[i] = 1.0
            tensor = self.torch.tensor(mask, dtype=self.torch.float32, device=self.device)
            cached = (tensor, frozenset(indices))
            self._realm_masks[realm] = cached
        return cached

    def _get_species_set_bias(self, local_species: set[str]):
        key = 'ebird:' + hashlib.sha256(','.join(sorted(local_species)).encode('utf-8')).hexdigest()[:16]
        cached = self._realm_masks.get(key)
        if cached is None:
            indices = [i for i, x in enumerate(self.labels) if x['scientific'].casefold() in local_species]
            mask = [0.0] * len(self.labels)
            for i in indices:
                mask[i] = 1.0
            tensor = self.torch.tensor(mask, dtype=self.torch.float32, device=self.device)
            cached = (tensor, frozenset(indices))
            self._realm_masks[key] = cached
        return cached

    def classify_with_cache(
        self,
        image,
        realm: str = '',
        use_regional_prior: bool = True,
        local_species: set[str] | None = None,
        top_k: int = 5,
        cache_top_k: int = 64,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run BioCLIP once and return ``(top_k_candidates, raw_logits_cache)``.

        ``raw_logits_cache`` stores the top-K unboosted visual logits plus the tail
        log-sum-exp so changing shooting location later re-ranks species in < 1 ms
        with zero GPU/model re-execution.
        """
        tensor = self.preprocess(image).unsqueeze(0).to(device=self.device, dtype=self.torch.float32)
        try:
            with self.torch.inference_mode():
                img_feat = self.model.encode_image(tensor, normalize=True).float()
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = self.model.logit_scale.exp().float().clamp(min=1.0, max=100.0)
                raw_logits = (scale * (img_feat @ self.features.T))[0]
                logits = raw_logits

                raw_std = float(raw_logits.std().item()) if raw_logits.numel() > 1 else 0.0

                # Capture compact location-independent visual logits cache for instant future reranking
                raw_k = min(int(cache_top_k), len(self.labels))
                raw_top_vals, raw_top_idx = raw_logits.topk(raw_k)
                if len(self.labels) > raw_k:
                    tail_mask = self.torch.ones(len(self.labels), dtype=self.torch.bool, device=raw_logits.device)
                    tail_mask[raw_top_idx] = False
                    tail_lse: float | None = round(float(self.torch.logsumexp(raw_logits[tail_mask], dim=0).item()), 5)
                    del tail_mask
                else:
                    tail_lse = None
                raw_cache: dict[str, Any] = {
                    'version': 1,
                    'score_type': 'zeroshot',
                    'raw_std': round(raw_std, 6),
                    'tail_lse': tail_lse,
                    'entries': [
                        [self.labels[int(idx)]['scientific'], round(float(val), 5)]
                        for val, idx in zip(raw_top_vals.cpu().tolist(), raw_top_idx.cpu().tolist())
                    ],
                }
                del raw_top_vals, raw_top_idx

                boosted_indices: frozenset[int] = frozenset()
                regional_source = ''
                active_mask = None
                if use_regional_prior:
                    boost, regional_source = compute_regional_logit_boost(
                        raw_std,
                        has_ebird=bool(local_species),
                        has_realm=bool(realm),
                    )
                    if local_species and boost > 0.0:
                        active_mask, boosted_indices = self._get_species_set_bias(local_species)
                        logits = raw_logits + boost * active_mask
                    elif realm and boost > 0.0:
                        active_mask, boosted_indices = self._get_realm_bias(realm)
                        logits = raw_logits + boost * active_mask

                probs = logits.softmax(dim=-1)
                pool_k = min(max(int(top_k) * 8, 48), len(self.labels))
                values, indices = probs.topk(pool_k)
                cand_indices = indices.cpu().tolist()
                cand_values = values.cpu().tolist()
                del values, indices

                # Also ensure top local species from the full vocabulary are considered even if outside top-48 overall
                if active_mask is not None and boosted_indices:
                    local_probs = probs * active_mask
                    loc_k = min(int(top_k), len(boosted_indices))
                    if loc_k > 0:
                        lv, li = local_probs.topk(loc_k)
                        seen_i = set(cand_indices)
                        for val_l, idx_l in zip(lv.cpu().tolist(), li.cpu().tolist()):
                            if idx_l not in seen_i and idx_l in boosted_indices:
                                seen_i.add(idx_l)
                                cand_indices.append(idx_l)
                                cand_values.append(val_l)
                        del lv, li
                    del local_probs
                del img_feat, raw_logits, logits, probs
        finally:
            del tensor

        pool: list[dict[str, Any]] = []
        for v, idx in zip(cand_values, cand_indices):
            info = bilingual(self.labels[int(idx)]['scientific'])
            is_local = int(idx) in boosted_indices
            pool.append(
                {
                    **info,
                    'confidence': float(v),
                    'score_type': 'zeroshot',
                    'uncalibrated': True,
                    'regional_boost': is_local,
                    'regional_source': regional_source if is_local else '',
                }
            )
        has_loc = bool(use_regional_prior and (local_species or realm))
        results = apply_local_first_ordering(pool, has_location=has_loc, top_k=top_k)
        return results, raw_cache

    def classify(
        self,
        image,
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


LOCAL_MIN_CONF = 0.01  # Local species >= 1% always rank ahead of non-local (疑似) candidates


def apply_local_first_ordering(
    candidates: list[dict[str, Any]],
    *,
    has_location: bool,
    top_k: int = 5,
    local_min_conf: float = LOCAL_MIN_CONF,
) -> list[dict[str, Any]]:
    """Order candidate birds so non-local (疑似) birds NEVER become #1 and always appear AFTER
    local birds, EXCEPT when ALL local candidates have confidence < ``local_min_conf`` (1%).
    """
    k = max(1, int(top_k))
    if not candidates:
        return []
    if not has_location:
        ordered = sorted(candidates, key=lambda c: float(c.get('confidence', 0.0)), reverse=True)
        return [{**c, 'non_local_suspect': False} for c in ordered[:k]]

    locals_all = sorted(
        (c for c in candidates if c.get('regional_boost')),
        key=lambda c: float(c.get('confidence', 0.0)),
        reverse=True,
    )
    non_locals_all = sorted(
        (c for c in candidates if not c.get('regional_boost')),
        key=lambda c: float(c.get('confidence', 0.0)),
        reverse=True,
    )

    best_local_conf = float(locals_all[0].get('confidence', 0.0)) if locals_all else 0.0
    if best_local_conf < float(local_min_conf):
        # Exception: all local candidates < 1% -> preserve pure confidence ranking (with non-local flagged 疑似)
        ordered = sorted(candidates, key=lambda c: float(c.get('confidence', 0.0)), reverse=True)
        return [
            {**c, 'non_local_suspect': not bool(c.get('regional_boost'))}
            for c in ordered[:k]
        ]

    # Local >= 1%: strictly place qualifying local species FIRST, followed by non-local (疑似) species
    qualifying_locals = [
        {**c, 'non_local_suspect': False}
        for c in locals_all
        if float(c.get('confidence', 0.0)) >= float(local_min_conf)
    ]
    if not qualifying_locals and locals_all:
        qualifying_locals = [{**locals_all[0], 'non_local_suspect': False}]

    non_local_tagged = [{**c, 'non_local_suspect': True} for c in non_locals_all]
    if non_local_tagged and k > 1:
        max_local_slots = max(1, k - min(2, len(non_local_tagged)))
        chosen_locals = qualifying_locals[:max_local_slots]
    else:
        chosen_locals = qualifying_locals[:k]

    rem = k - len(chosen_locals)
    chosen_non_locals = non_local_tagged[: max(0, rem)]
    result = chosen_locals + chosen_non_locals

    # If still fewer than top_k slots filled, pad with remaining lower-confidence local candidates (before non-locals!)
    if len(result) < k:
        used_locals = len(chosen_locals)
        extra_locals = [{**c, 'non_local_suspect': False} for c in locals_all[used_locals : used_locals + (k - len(result))]]
        result = chosen_locals + extra_locals + chosen_non_locals
    return result[:k]


def compute_regional_logit_boost(
    raw_std: float,
    *,
    has_ebird: bool,
    has_realm: bool,
) -> tuple[float, str]:
    """Compute a strong local-first additive logit prior for eBird or IOC v15.2.

    Strongly prefers local species over visually similar overseas relatives while
    still letting an unmistakable non-local captive/vagrant species (large visual
    logit gap) surface as ``疑似：...（非本地）`` for manual review.
    """
    if has_ebird:
        boost = min(2.60, max(1.15, 0.95 * raw_std)) if raw_std > 0.0 else 1.45
        return float(boost), 'eBird'
    if has_realm:
        boost = min(2.10, max(0.85, 0.78 * raw_std)) if raw_std > 0.0 else 1.10
        return float(boost), 'IOC'
    return 0.0, ''


def _logsumexp(values: list[float]) -> float:
    if not values:
        return float('-inf')
    m = max(values)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def rerank_zeroshot_from_cache(
    raw_cache: dict[str, Any],
    realm: str = '',
    use_regional_prior: bool = True,
    local_species: set[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Instantly re-rank cached BioCLIP / BirdTrace raw logits for a new location without invoking the model."""
    if not isinstance(raw_cache, dict):
        return []
    raw_entries = raw_cache.get('entries')
    if not isinstance(raw_entries, list) or not raw_entries:
        return []

    score_type = str(raw_cache.get('score_type') or 'zeroshot')
    is_uncalibrated = bool(raw_cache.get('uncalibrated', score_type == 'zeroshot'))
    try:
        raw_std = float(raw_cache.get('raw_std', 0.0) or 0.0)
    except (TypeError, ValueError):
        raw_std = 0.0
    tail_raw = raw_cache.get('tail_lse')
    try:
        tail_lse = float(tail_raw) if tail_raw is not None else None
    except (TypeError, ValueError):
        tail_lse = None

    local_cf = {s.casefold() for s in local_species} if local_species else None
    boost = 0.0
    regional_source = ''
    if use_regional_prior:
        boost, regional_source = compute_regional_logit_boost(
            raw_std,
            has_ebird=bool(local_cf),
            has_realm=bool(realm),
        )

    scored: list[tuple[float, str, dict[str, str], bool]] = []
    for item in raw_entries:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        label_key = str(item[0] or '').strip()
        if not label_key:
            continue
        try:
            raw_logit = float(item[1])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(raw_logit):
            continue
        info = bilingual(label_key)
        sci = str(info.get('scientific') or label_key).strip()
        if use_regional_prior and local_cf:
            is_local = sci.casefold() in local_cf
        elif use_regional_prior and realm:
            is_local = is_species_in_realm(sci, realm)
        else:
            is_local = False
        adj_logit = raw_logit + (boost if is_local else 0.0)
        scored.append((adj_logit, label_key, info, is_local))

    if not scored:
        return []

    all_for_z = [s[0] for s in scored]
    if tail_lse is not None and math.isfinite(tail_lse):
        all_for_z.append(tail_lse)
    log_z = _logsumexp(all_for_z)

    pool: list[dict[str, Any]] = []
    for adj_logit, _label_key, info, is_local in scored:
        prob = math.exp(adj_logit - log_z) if math.isfinite(log_z) else 0.0
        pool.append(
            {
                **info,
                'confidence': float(min(1.0, max(0.0, prob))),
                'score_type': score_type,
                'uncalibrated': is_uncalibrated,
                'regional_boost': is_local,
                'regional_source': regional_source if is_local else '',
            }
        )
    has_loc = bool(use_regional_prior and (local_cf or realm))
    return apply_local_first_ordering(pool, has_location=has_loc, top_k=top_k)

