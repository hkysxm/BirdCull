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
import json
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
    ):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model_id = model_id
        cache_path = Path(cache)
        model_cache = str(cache_path.parent / 'huggingface' / 'hub')
        kind, reference = model_spec(model_id)
        if kind != 'openclip':
            raise ValueError('此加载器需要 OpenCLIP 模型。')

        identity = reference
        if reference.startswith('local-dir:'):
            identity = local_identity(reference.removeprefix('local-dir:'))
        else:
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
            identity += ':' + Path(config_path).parent.name

        if progress:
            progress(0, 100, f'正在加载 {model_id} 到 {device}…')

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            reference, cache_dir=model_cache
        )
        # Always keep BioCLIP weights in pure float32 for deterministic, collapse-free inference
        self.model = self.model.float().to(device).eval()
        tokenizer = open_clip.get_tokenizer(reference, cache_dir=model_cache)

        raw_labels = taxonomy()
        self.labels = [x for x in raw_labels if x.get('class', 'Aves') == 'Aves']
        if not self.labels:
            raise RuntimeError('缺少鸟类分类词表')

        prompt_sets = [
            [tpl.format(scientific=x['scientific'], en=x['en']) for x in self.labels]
            for tpl in _PROMPT_TEMPLATES
        ]
        key_payload = [
            _CACHE_FORMAT_VERSION,
            identity,
            _PROMPT_TEMPLATES,
            [x['scientific'] for x in self.labels],
        ]
        key = hashlib.sha256(json.dumps(key_payload, ensure_ascii=False).encode('utf-8')).hexdigest()[:20]

        cache_path.mkdir(parents=True, exist_ok=True)
        target = cache_path / f'{key}.pt'
        features = None
        if target.exists():
            try:
                loaded = torch.load(target, map_location='cpu', weights_only=True)
                if _valid_feature_matrix(torch, loaded, len(self.labels), self.model.visual.output_dim):
                    features = loaded.float()
            except (OSError, RuntimeError, ValueError):
                features = None

        if features is None:
            batch_size = 128 if (device.startswith('cuda') or device == 'mps') else 16
            total_steps = len(self.labels) * len(prompt_sets)
            done_steps = 0
            summed = None
            with torch.inference_mode():
                for texts in prompt_sets:
                    pieces = []
                    for i in range(0, len(texts), batch_size):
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

        self.features = features.float().to(device)
        self._realm_masks: dict[str, Any] = {}

    def _get_realm_bias(self, realm: str):
        if realm not in self._realm_masks:
            mask = [1.0 if is_species_in_realm(x['scientific'], realm) else 0.0 for x in self.labels]
            self._realm_masks[realm] = self.torch.tensor(mask, dtype=self.torch.float32, device=self.device)
        return self._realm_masks[realm]

    def _get_species_set_bias(self, local_species: set[str]):
        key = 'ebird:' + hashlib.sha256(','.join(sorted(local_species)).encode('utf-8')).hexdigest()[:16]
        if key not in self._realm_masks:
            mask = [1.0 if x['scientific'].casefold() in local_species else 0.0 for x in self.labels]
            self._realm_masks[key] = self.torch.tensor(mask, dtype=self.torch.float32, device=self.device)
        return self._realm_masks[key]

    def classify(
        self,
        image,
        realm: str = '',
        use_regional_prior: bool = True,
        local_species: set[str] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        tensor = self.preprocess(image).unsqueeze(0).to(device=self.device, dtype=self.torch.float32)
        with self.torch.inference_mode():
            img_feat = self.model.encode_image(tensor, normalize=True).float()
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = self.model.logit_scale.exp().float().clamp(min=1.0, max=100.0)
            raw_logits = (scale * (img_feat @ self.features.T))[0]
            logits = raw_logits

            raw_std = float(raw_logits.std().item()) if raw_logits.numel() > 1 else 0.0
            boosted_indices: set[int] = set()
            regional_source = ''
            if use_regional_prior:
                if local_species:
                    # Cornell Lab eBird API 2.0 real-time local checklist (gentle variance-aware tie-breaker)
                    ebird_mask = self._get_species_set_bias(local_species)
                    boost = min(1.15, max(0.20, 0.45 * raw_std)) if raw_std > 0.0 else 0.60
                    logits = raw_logits + boost * ebird_mask
                    boosted_indices = set(
                        self.torch.nonzero(ebird_mask > 0.5, as_tuple=False).flatten().cpu().tolist()
                    )
                    regional_source = 'eBird'
                elif realm:
                    # Offline IOC World Bird List v15.2 species-level biogeographic range
                    # Gentle tie-breaker (<= +0.65) breaks close lookalikes without overriding clear visual cues
                    realm_mask = self._get_realm_bias(realm)
                    boost = min(0.65, max(0.15, 0.30 * raw_std)) if raw_std > 0.0 else 0.35
                    logits = raw_logits + boost * realm_mask
                    boosted_indices = set(
                        self.torch.nonzero(realm_mask > 0.5, as_tuple=False).flatten().cpu().tolist()
                    )
                    regional_source = 'IOC'

            probs = logits.softmax(dim=-1)
            k = min(top_k, len(self.labels))
            values, indices = probs.topk(k)

        results: list[dict[str, Any]] = []
        for v, idx in zip(values.cpu().tolist(), indices.cpu().tolist()):
            info = bilingual(self.labels[int(idx)]['scientific'])
            is_local = int(idx) in boosted_indices
            results.append(
                {
                    **info,
                    'confidence': float(v),
                    'score_type': 'zeroshot',
                    'uncalibrated': True,
                    'regional_boost': is_local,
                    'regional_source': regional_source if is_local else '',
                }
            )
        return results
