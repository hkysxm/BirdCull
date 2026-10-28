"""Optional on-device detection and crop classification; no photo upload."""
from __future__ import annotations
from PIL import Image
from .core import Photo, quality


def choose_device(torch):
    if torch.cuda.is_available():
        return 'cuda:0'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, right-left)*max(0, bottom-top)
    area = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter / max(1, area)


def deduplicate(boxes, threshold=.45):
    result = []
    for box in sorted(boxes, key=lambda b: b['confidence'], reverse=True):
        if all(iou(box['box'], old['box']) < threshold for old in result):
            result.append(box)
    return result


class LocalBirdID:
    def __init__(self, detector='yolo11n.pt', classifier='dima806/bird_species_image_detection'):
        import torch
        from ultralytics import YOLO
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.device = choose_device(torch)
        self.detector = YOLO(detector)
        self.processor = AutoImageProcessor.from_pretrained(classifier)
        self.classifier = AutoModelForImageClassification.from_pretrained(classifier).to(self.device).eval()
        self.bird_classes = [int(k) for k, v in self.detector.names.items() if v.lower() == 'bird']
        if not self.bird_classes:
            raise ValueError('检测模型需要包含名为 bird 的类别')

    def predict_boxes(self, image):
        w, h = image.size
        # Full frame plus overlapping tiles makes smaller distant birds more detectable.
        regions = [(0, 0, w, h)]
        if max(w, h) > 1400:
            tile = 1280
            xs = sorted(set(list(range(0, max(1, w-tile), 960)) + [max(0, w-tile)]))
            ys = sorted(set(list(range(0, max(1, h-tile), 960)) + [max(0, h-tile)]))
            regions += [(x, y, min(w, x+tile), min(h, y+tile)) for y in ys for x in xs]
        boxes = []
        for x, y, right, bottom in regions:
            result = self.detector.predict(image.crop((x, y, right, bottom)),
                classes=self.bird_classes, conf=.25, device=self.device, verbose=False)[0]
            for box, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                a, b, c, d = box
                boxes.append({'box': [max(0, a+x), max(0, b+y), min(w, c+x), min(h, d+y)],
                              'confidence': conf})
        return deduplicate(boxes)

    def analyze(self, photo: Photo):
        image = Image.open(photo.preview).convert('RGB')
        try:
            boxes = self.predict_boxes(image)
            for bird in boxes:
                crop = image.crop(tuple(int(v) for v in bird['box']))
                inputs = self.processor(images=crop, return_tensors='pt').to(self.device)
                with self.torch.inference_mode():
                    probs = self.classifier(**inputs).logits.softmax(dim=-1)[0]
                values, indices = probs.topk(min(3, probs.shape[0]))
                bird['candidates'] = [
                    {'name': self.classifier.config.id2label[int(i)], 'confidence': float(v)}
                    for v, i in zip(values.cpu(), indices.cpu())]
                top = bird['candidates'][0]
                bird['species'] = top['name'] if top['confidence'] >= .55 else '待确认'
                bird['sharpness'], bird['exposure'], bird['score'] = quality(crop)
            photo.birds = boxes
            photo.ai_status = f'{self.device} · 检出 {len(boxes)} 只鸟'
            if boxes:
                # Conservative multi-bird ranking: prefer frames where the weakest bird is clearer.
                weakest = min(boxes, key=lambda b: b['score'])
                photo.sharpness, photo.exposure, photo.score = (
                    weakest['sharpness'], weakest['exposure'], weakest['score'])
                photo.score_source = '鸟主体预览估计（多鸟取最低分）'
            else:
                photo.sharpness, photo.exposure, photo.score = quality(image)
                photo.score_source = '整图预览估计（未检测到鸟）'
        finally:
            image.close()
