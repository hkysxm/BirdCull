"""High-accuracy OpenCLIP / BioCLIP zero-shot bird classifier with GPU acceleration.

Improvements over v0.x:
1. Uses the complete cleaned bird taxonomy (~11,170 species, recovering Passer,
   Pica, Acrocephalus, Aegypius, etc. that had empty GBIF class in OpenFauna).
2. Multi-prompt ensembling across two biological templates for better Top-1.
3. GPU-friendly text encoding batch size (128 on CUDA/MPS) + bf16/fp16 autocast
   on CUDA (matching BioCLIP 2.5 Huge's native bf16 training regime).
4. Offline-resilient Hugging Face loading (checks local cache first).
5. Optional soft regional prior boost (gentle additive logit bias before
   softmax; never hard-excludes vagrants or migratory birds).
"""
from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from .models import DEFAULT_CLASSIFIER, local_identity, model_spec
from .taxonomy import bilingual, bird_taxonomy, is_species_in_realm

# Kept for scripts/tests that override vocabulary via monkeypatch
taxonomy = bird_taxonomy

_PROMPT_TEMPLATES = (
    'a photo of Aves {scientific}, {en}.',
    'a wildlife photograph of {en} ({scientific}), a bird.',
)


def _autocast_ctx(torch, device: str):
    if device.startswith('cuda'):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type='cuda', dtype=dtype)
    return nullcontext()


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
        self.model = self.model.to(device).eval()
        tokenizer = open_clip.get_tokenizer(reference, cache_dir=model_cache)

        raw_labels = taxonomy()
        self.labels = [x for x in raw_labels if x.get('class', 'Aves') == 'Aves']
        if not self.labels:
            raise RuntimeError('缺少鸟类分类词表')

        prompt_sets = [
            [tpl.format(scientific=x['scientific'], en=x['en']) for x in self.labels]
            for tpl in _PROMPT_TEMPLATES
        ]
        key_payload = [identity, _PROMPT_TEMPLATES, [x['scientific'] for x in self.labels]]
        key = hashlib.sha256(json.dumps(key_payload, ensure_ascii=False).encode('utf-8')).hexdigest()[:20]

        cache_path.mkdir(parents=True, exist_ok=True)
        target = cache_path / f'{key}.pt'
        features = None
        if target.exists():
            try:
                loaded = torch.load(target, map_location='cpu', weights_only=True)
                if (
                    loaded.ndim == 2
                    and loaded.shape == (len(self.labels), self.model.visual.output_dim)
                    and torch.isfinite(loaded).all()
                ):
                    features = loaded.float()
            except (OSError, RuntimeError, ValueError):
                features = None

        if features is None:
            batch_size = 128 if (device.startswith('cuda') or device == 'mps') else 16
            total_steps = len(self.labels) * len(prompt_sets)
            done_steps = 0
            summed = None
            with torch.inference_mode(), _autocast_ctx(torch, device):
                for texts in prompt_sets:
                    pieces = []
                    for i in range(0, len(texts), batch_size):
                        tokens = tokenizer(texts[i : i + batch_size]).to(device)
                        emb = self.model.encode_text(tokens, normalize=True).float().cpu()
                        pieces.append(emb)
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
            temporary = target.with_suffix('.tmp')
            torch.save(features, temporary)
            temporary.replace(target)

        self.features = features.to(device)
        self._realm_masks: dict[str, Any] = {}

    def _get_realm_bias(self, realm: str):
        if realm not in self._realm_masks:
            mask = [1.0 if is_species_in_realm(x['scientific'], realm) else 0.0 for x in self.labels]
            self._realm_masks[realm] = self.torch.tensor(mask, dtype=self.torch.float32, device=self.device)
        return self._realm_masks[realm]

    def classify(
        self,
        image,
        realm: str = '',
        use_regional_prior: bool = True,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            with _autocast_ctx(self.torch, self.device):
                img_feat = self.model.encode_image(tensor, normalize=True)
            img_feat = img_feat.float()
            scale = self.model.logit_scale.exp().float().clamp(max=100.0)
            logits = (scale * (img_feat @ self.features.T))[0]

            boosted_indices: set[int] = set()
            if use_regional_prior and realm:
                realm_mask = self._get_realm_bias(realm)
                # Gentle soft logit bonus (+0.85) favors locally distributed genera
                # without ever blocking vagrants or rare migrants.
                logits = logits + 0.85 * realm_mask
                boosted_indices = set(
                    self.torch.nonzero(realm_mask > 0.5, as_tuple=False).flatten().cpu().tolist()
                )

            probs = logits.softmax(dim=-1)
            k = min(top_k, len(self.labels))
            values, indices = probs.topk(k)

        results: list[dict[str, Any]] = []
        for v, idx in zip(values.cpu().tolist(), indices.cpu().tolist()):
            info = bilingual(self.labels[int(idx)]['scientific'])
            results.append(
                {
                    **info,
                    'confidence': float(v),
                    'score_type': 'zeroshot',
                    'uncalibrated': True,
                    'regional_boost': int(idx) in boosted_indices,
                }
            )
        return results
