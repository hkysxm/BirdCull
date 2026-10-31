"""Local bird segmentation and classification; original images are never uploaded."""
from __future__ import annotations
from .models import DEFAULT_CLASSIFIER, model_spec
from pathlib import Path
import math
from PIL import Image
from .core import Photo, read_image, subject_quality


def choose_device(torch):
    if torch.cuda.is_available():
        return 'cuda:0'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def area(a):
    return max(0, a[2]-a[0])*max(0, a[3]-a[1])


def intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def iou(a, b):
    return intersection(a, b) / max(1, area(a)+area(b)-intersection(a, b))


def deduplicate(boxes, threshold=.45):
    # Remove contained tile fragments even if their confidence exceeds the parent.
    boxes = [box for box in boxes if not any(
        area(box['box']) < .5*area(other['box'])
        and intersection(box['box'], other['box'])/max(1, area(box['box'])) > .9
        for other in boxes if other is not box)]
    result = []
    for box in sorted(boxes, key=lambda b: b['confidence'], reverse=True):
        if all(iou(box['box'], old['box']) < threshold for old in result):
            result.append(box)
    return result


def filter_boxes(boxes, size, min_area=.0003):
    w, h = size
    valid = []
    for bird in boxes:
        a, b, c, d = bird['box']
        if not all(math.isfinite(v) for v in (a,b,c,d,bird['confidence'])):
            continue
        bird = dict(bird, box=[max(0,a),max(0,b),min(w,c),min(h,d)])
        a,b,c,d = bird['box']
        if min(c-a,d-b) < 16 or area(bird['box']) < w*h*min_area:
            continue
        if max(c-a,d-b)/max(1,min(c-a,d-b)) > 12:
            continue
        valid.append(bird)
    return deduplicate(valid)


class LocalBirdID:
    def __init__(self, detector='yolo11s-seg.pt', classifier=DEFAULT_CLASSIFIER,
                 min_area=.0003, cache=None):
        import torch
        from ultralytics import YOLO
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.device = choose_device(torch)
        self.min_area = min_area
        self.detector = YOLO(detector)
        self.bioclip = None
        kind, reference = model_spec(classifier)
        if kind == 'openclip':
            from .bioclip import BioCLIPClassifier
            self.bioclip = BioCLIPClassifier(self.device, cache or Path.home()/'.cache/birdcull/bioclip', model_id=classifier)
        else:
            model_cache = str(Path(cache).parent / 'huggingface' / 'hub') if cache else None
            self.processor = AutoImageProcessor.from_pretrained(reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=Path(reference).is_dir())
            self.classifier = AutoModelForImageClassification.from_pretrained(reference, cache_dir=model_cache, trust_remote_code=False, local_files_only=Path(reference).is_dir()).to(self.device).eval()
        self.bird_classes = [int(k) for k, v in self.detector.names.items() if v.lower() == 'bird']
        if not self.bird_classes:
            raise ValueError('检测模型需要包含名为 bird 的类别')

    def predict_boxes(self, image):
        w, h = image.size
        regions = [(0, 0, w, h)]
        if max(w, h) > 1400:
            tile = 1280
            xs = sorted(set(list(range(0, max(1, w-tile), 960)) + [max(0, w-tile)]))
            ys = sorted(set(list(range(0, max(1, h-tile), 960)) + [max(0, h-tile)]))
            regions += [(x,y,min(w,x+tile),min(h,y+tile)) for y in ys for x in xs]
        boxes = []
        for x,y,right,bottom in regions:
            result = self.detector.predict(image.crop((x,y,right,bottom)),
                classes=self.bird_classes, conf=.4, imgsz=960, device=self.device, verbose=False)[0]
            polygons = result.masks.xy if result.masks is not None else None
            for i, (box, conf) in enumerate(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())):
                a,b,c,d = box
                # Truncated boxes at internal tile edges commonly duplicate a bird's wing/head.
                if (x>0 and a<3) or (y>0 and b<3) or (right<w and c>right-x-3) or (bottom<h and d>bottom-y-3):
                    continue
                bird = {'box':[a+x,b+y,c+x,d+y], 'confidence':conf}
                if polygons is not None:
                    polygon = polygons[i]
                    bird['polygon'] = [[float(px+x),float(py+y)] for px,py in polygon]
                boxes.append(bird)
        return filter_boxes(boxes, image.size, self.min_area)

    def classify(self, crop):
        if self.bioclip is not None: return self.bioclip.classify(crop)
        from .names import bilingual
        inputs = self.processor(images=crop, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            probs = self.classifier(**inputs).logits.softmax(dim=-1)[0]
        values, indices = probs.topk(min(3, probs.shape[0]))
        return [dict(bilingual(self.classifier.config.id2label[int(i)]), confidence=float(v))
                for v,i in zip(values.cpu(),indices.cpu())]

    def analyze(self, photo: Photo):
        with Image.open(photo.preview) as preview:
            image = preview.convert('RGB')
        try:
            boxes = self.predict_boxes(image)
            if not boxes:
                photo.birds = []
                photo.sharpness = photo.exposure = photo.score = 0.
                photo.score_source = '未检测到鸟主体（不使用整图评分）'
                photo.ai_status = f'{self.device} · 未检测到鸟 · 待人工复核'
                return
            full = read_image(Path(photo.path), full=True)
            try:
                sx,sy = full.width/image.width, full.height/image.height
                photo.decode_source = full.info.get('decode_source', photo.decode_source)
                for bird in boxes:
                    a,b,c,d = bird['box']
                    bounds = (int(a*sx), int(b*sy), min(full.width,math.ceil(c*sx)), min(full.height,math.ceil(d*sy)))
                    crop = full.crop(bounds)
                    try:
                        bird['candidates'] = self.classify(crop)
                        top = bird['candidates'][0]
                        margin = top['confidence']-bird['candidates'][1]['confidence'] if len(bird['candidates'])>1 else 1
                        bird['species'] = top['name'] if top['confidence']>=.65 and margin>=.2 and not top.get('uncalibrated') and bool(top.get('scientific')) else '待确认 / Uncertain'
                        polygon = [[x*sx-bounds[0],y*sy-bounds[1]] for x,y in bird.get('polygon',[])] or None
                        bird['sharpness'],bird['exposure'],bird['score'],bird['focus_status'] = subject_quality(crop, polygon)
                        bird['focus_method'] = '分割主体' if polygon else '鸟框中央区域（无分割掩膜）'
                    finally:
                        crop.close()
            finally:
                full.close()
            photo.birds = boxes
            photo.ai_status = f'{self.device} · 检出 {len(boxes)} 只鸟'
            weakest = min(boxes,key=lambda b:b['score'])
            photo.sharpness,photo.exposure,photo.score = weakest['sharpness'],weakest['exposure'],weakest['score']
            photo.score_source = ('内嵌 JPEG 鸟主体细节' if '内嵌' in photo.decode_source else '原图鸟主体细节') + '（多鸟取最低；非相机AF点/鸟眼检测）'
        finally:
            image.close()
