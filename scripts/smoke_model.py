"""Real BioCLIP 2.5 remote + local-folder inference smoke check, not an accuracy test."""
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

# Permit running from the source package without an editable installation.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
import birdcull.bioclip as bioclip
from birdcull.models import DEFAULT_CLASSIFIER
from birdcull.inference import choose_device

parser=argparse.ArgumentParser()
parser.add_argument('--cache',type=Path,required=True)
parser.add_argument('--image',type=Path)
args=parser.parse_args()
torch.set_num_threads(2)
species={'Anas platyrhynchos','Ara ararauna','Ara chloropterus','Passer domesticus','Parus major','Corvus corax'}
labels=[x for x in bioclip.taxonomy() if x['scientific'] in species and x.get('class')=='Aves']
assert len(labels)>=3
bioclip.taxonomy=lambda:labels
image=Image.open(args.image).convert('RGB') if args.image else Image.new('RGB',(224,224),(70,110,90))
device=choose_device(torch)
print(json.dumps(dict(platform=platform.platform(),arch=platform.machine(),torch=torch.__version__,device=device,labels=len(labels),model=DEFAULT_CLASSIFIER)),flush=True)
started=time.time()
engine=bioclip.BioCLIPClassifier(device,args.cache/'bioclip',DEFAULT_CLASSIFIER)
first=engine.classify(image)
assert len(first)==3 and all(0 <= x['confidence'] <= 1 for x in first)
print('REMOTE_LOAD_AND_INFERENCE_OK',json.dumps(first,ensure_ascii=True),'seconds',round(time.time()-started,2),flush=True)
del engine;gc.collect()
config=hf_hub_download(DEFAULT_CLASSIFIER,'open_clip_config.json',cache_dir=str(args.cache/'huggingface/hub'))
local=Path(config).parent
engine=bioclip.BioCLIPClassifier(device,args.cache/'bioclip',str(local))
second=engine.classify(image)
assert [x['name'] for x in first]==[x['name'] for x in second]
assert all(abs(a['confidence']-b['confidence'])<1e-4 for a,b in zip(first,second))
print('LOCAL_IMPORT_AND_INFERENCE_OK',str(local),flush=True)
print('SMOKE_OK; limited candidate vocabulary; no accuracy or GPU claim beyond device above',flush=True)
