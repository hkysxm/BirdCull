"""OpenCLIP / BioCLIP classifier. Scores are not calibrated probabilities."""
import hashlib
import json
from pathlib import Path
from .names import taxonomy, bilingual
from .models import DEFAULT_CLASSIFIER, model_spec, local_identity


class BioCLIPClassifier:
    def __init__(self, device, cache, model_id=DEFAULT_CLASSIFIER):
        import torch
        import open_clip
        self.torch, self.device = torch, device
        model_cache = str(Path(cache).parent / 'huggingface' / 'hub')
        kind, reference = model_spec(model_id)
        if kind != 'openclip': raise ValueError('此加载器需要 OpenCLIP 模型。')
        identity = reference
        if reference.startswith('local-dir:'):
            identity = local_identity(reference.removeprefix('local-dir:'))
        else:
            from huggingface_hub import hf_hub_download
            config_path = hf_hub_download(reference.removeprefix('hf-hub:'), 'open_clip_config.json', cache_dir=model_cache)
            identity += ':' + Path(config_path).parent.name
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(reference, cache_dir=model_cache)
        self.model = self.model.to(device).eval()
        tokenizer = open_clip.get_tokenizer(reference, cache_dir=model_cache)
        self.labels = [x for x in taxonomy() if x.get('class') == 'Aves']
        if not self.labels: raise RuntimeError('缺少鸟类分类词表')
        texts = [f"a photo of {x['scientific']}, {x['en']}, a bird." for x in self.labels]
        key = hashlib.sha256(json.dumps([identity,texts]).encode()).hexdigest()[:20]
        cache = Path(cache); cache.mkdir(parents=True,exist_ok=True)
        target = cache / (key + '.pt')
        features = None
        if target.exists():
            try:
                features = torch.load(target, map_location='cpu', weights_only=True)
                if features.ndim != 2 or features.shape != (len(texts), self.model.visual.output_dim) or not torch.isfinite(features).all(): features = None
            except (OSError, RuntimeError, ValueError):
                features = None
        if features is None:
            pieces = []
            with torch.inference_mode():
                for i in range(0,len(texts),8):
                    tokens = tokenizer(texts[i:i+8]).to(device)
                    pieces.append(self.model.encode_text(tokens, normalize=True).cpu())
            features = torch.cat(pieces)
            temporary = target.with_suffix('.tmp')
            torch.save(features,temporary); temporary.replace(target)
        self.features = features.to(device)

    def classify(self, image):
        with self.torch.inference_mode():
            features = self.model.encode_image(self.preprocess(image).unsqueeze(0).to(self.device), normalize=True)
            scores = (self.model.logit_scale.exp() * features @ self.features.T).softmax(dim=-1)[0]
            values,indices = scores.topk(min(3,len(self.labels)))
        return [dict(bilingual(self.labels[int(i)]['scientific']),confidence=float(v),uncalibrated=True)
                for v,i in zip(values.cpu(),indices.cpu())]
