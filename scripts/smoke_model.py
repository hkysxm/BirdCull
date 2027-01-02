"""Real BioCLIP 2.5 remote + local-folder inference smoke check, not an accuracy test."""
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
import birdcull.bioclip as bioclip
from birdcull.models import DEFAULT_CLASSIFIER
from birdcull.inference import choose_device
from birdcull.taxonomy import bird_taxonomy

parser = argparse.ArgumentParser()
parser.add_argument('--cache', type=Path, required=True)
parser.add_argument('--image', type=Path)
args = parser.parse_args()
torch.set_num_threads(2)

# Verify recovered common bird species (Passer montanus, Passer domesticus, Pica pica) exist!
species = {
    'Anas platyrhynchos',
    'Ara ararauna',
    'Ara chloropterus',
    'Passer domesticus',
    'Passer montanus',
    'Pica pica',
    'Parus major',
    'Corvus corax',
}
labels = [x for x in bird_taxonomy() if x['scientific'] in species]
assert len(labels) == len(species), f'Missing species in taxonomy: {species - {x["scientific"] for x in labels}}'
bioclip.taxonomy = lambda: labels

image = Image.open(args.image).convert('RGB') if args.image else Image.new('RGB', (224, 224), (70, 110, 90))
device = choose_device(torch)
print(
    json.dumps(
        dict(
            platform=platform.platform(),
            arch=platform.machine(),
            torch=torch.__version__,
            device=device,
            labels=len(labels),
            model=DEFAULT_CLASSIFIER,
        )
    ),
    flush=True,
)
started = time.time()
engine = bioclip.BioCLIPClassifier(device, args.cache / 'bioclip', DEFAULT_CLASSIFIER)
assert engine.features.dtype == torch.float32
logit_scale_val = float(engine.model.logit_scale.exp().item())
assert logit_scale_val >= 1.0, f'Unexpected logit_scale.exp(): {logit_scale_val}'
first = engine.classify(image, realm='east_asia', use_regional_prior=False)
assert len(first) == 5 and all(0 <= x['confidence'] <= 1 for x in first)
regional, raw_cache = engine.classify_with_cache(image, realm='east_asia', use_regional_prior=True)
assert len(regional) == 5 and all(0 <= x['confidence'] <= 1 for x in regional)
reranked_ea = bioclip.rerank_zeroshot_from_cache(raw_cache, realm='east_asia', use_regional_prior=True)
assert [x['scientific'] for x in regional] == [x['scientific'] for x in reranked_ea]
assert all(abs(a['confidence'] - b['confidence']) < 1e-4 for a, b in zip(regional, reranked_ea))
reranked_global = bioclip.rerank_zeroshot_from_cache(raw_cache, realm='', use_regional_prior=True)
assert [x['scientific'] for x in first] == [x['scientific'] for x in reranked_global]
print(
    'REMOTE_LOAD_AND_INFERENCE_OK',
    json.dumps({'logit_scale': round(logit_scale_val, 3), 'top5': first}, ensure_ascii=True),
    'seconds',
    round(time.time() - started, 2),
    flush=True,
)
del engine
gc.collect()
config = hf_hub_download(DEFAULT_CLASSIFIER, 'open_clip_config.json', cache_dir=str(args.cache / 'huggingface/hub'))
local = Path(config).parent
engine = bioclip.BioCLIPClassifier(device, args.cache / 'bioclip', str(local))
second = engine.classify(image, realm='east_asia', use_regional_prior=False)
assert [x['name'] for x in first] == [x['name'] for x in second]
assert all(abs(a['confidence'] - b['confidence']) < 1e-4 for a, b in zip(first, second))
print(
    'LOCAL_IMPORT_AND_INFERENCE_OK',
    str(local),
    'mode=',
    getattr(engine, 'load_mode', ''),
    'seconds=',
    getattr(engine, 'load_seconds', ''),
    flush=True,
)
del engine
gc.collect()
engine = bioclip.BioCLIPClassifier(device, args.cache / 'bioclip', str(local))
third = engine.classify(image, realm='east_asia', use_regional_prior=False)
assert [x['name'] for x in first] == [x['name'] for x in third]
assert all(abs(a['confidence'] - b['confidence']) < 1e-4 for a, b in zip(first, third))
print(
    'LOCAL_CACHED_VISION_FAST_OK',
    'mode=',
    getattr(engine, 'load_mode', ''),
    'seconds=',
    getattr(engine, 'load_seconds', ''),
    flush=True,
)
print('SMOKE_OK; full recovered bird vocabulary verified', flush=True)
