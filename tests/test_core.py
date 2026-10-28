from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from birdcull.core import Library, Photo, group_photos, quality, signature, trash_photos, discover
from birdcull.inference import deduplicate, choose_device


def photo(name, time, feature, camera='body-a'):
    return Photo(name, name, '', time, 'EXIF', camera, 100, 100, feature, 0, 0, 0)


def test_multiple_bursts_same_position_and_camera():
    a = photo('a', 0, [.1, .2, .3]); b = photo('b', 10, [.11, .19, .3])
    c = photo('c', 500, [.12, .21, .31]); d = photo('d', 501, [.9, .8, .7])
    e = photo('e', 502, [.1, .2, .3], 'body-b'); f = photo('f', 3000, [.1, .2, .3])
    group_photos([f, e, d, c, b, a], gap=1200)
    assert a.group == b.group == c.group
    assert len({a.group, d.group, e.group, f.group}) == 4


def test_no_scene_chain_drift():
    photos = [photo(str(i), i, [i*.06]*3) for i in range(4)]
    group_photos(photos, threshold=.09)
    assert photos[0].group == photos[1].group
    assert photos[0].group != photos[2].group


def test_quality_prefers_sharp_over_blurred():
    rng = np.random.default_rng(2)
    im = Image.fromarray(rng.integers(20, 230, (512, 512, 3), dtype=np.uint8))
    assert quality(im)[2] > quality(im.filter(ImageFilter.GaussianBlur(3)))[2]


def test_import_cache_and_marks_survive(tmp_path):
    path = tmp_path/'test.jpg'; Image.new('RGB', (800, 600), 'green').save(path)
    library = Library(tmp_path/'cache'); p = library.import_one(path)
    p.mark = 'reject'; p.group = 'manual'; library.save([p])
    restored = Library(tmp_path/'cache').import_one(path)
    assert restored.mark == 'reject' and restored.group == 'manual'
    assert Path(restored.preview).exists()
    Image.new('RGB', (810, 610), 'blue').save(path)
    assert library.import_one(path).mark == ''


def test_recycle_only_marked_unchanged_files(tmp_path):
    library = Library(tmp_path/'cache'); photos=[]
    for name in ('keep.jpg', 'reject.jpg', 'changed.jpg'):
        path = tmp_path/name; Image.new('RGB', (30, 30)).save(path)
        photos.append(library.import_one(path))
    photos[1].mark = photos[2].mark = 'reject'
    Path(photos[2].path).write_bytes(b'changed since import')
    called=[]
    removed, errors = trash_photos(photos, called.append)
    assert called == [photos[1].path]
    assert removed == [photos[1]] and len(errors) == 1
    assert all(Path(p.path).exists() for p in photos)


def test_recycle_failure_never_deletes(tmp_path):
    path = tmp_path/'keep.jpg'; Image.new('RGB', (20, 20)).save(path)
    p = Library(tmp_path/'cache').import_one(path); p.mark='reject'
    def fail(path): raise OSError('recycling unavailable')
    removed, errors = trash_photos([p], fail)
    assert not removed and errors and path.exists()


def test_detection_nms_preserves_separate_birds():
    boxes = [{'box':[0,0,100,100], 'confidence':.9},
             {'box':[5,5,98,98], 'confidence':.8},
             {'box':[150,0,250,100], 'confidence':.7}]
    assert len(deduplicate(boxes)) == 2


def test_device_priority():
    from types import SimpleNamespace as NS
    def fake(cuda, mps): return NS(cuda=NS(is_available=lambda: cuda), backends=NS(mps=NS(is_available=lambda: mps)))
    assert choose_device(fake(True, True)) == 'cuda:0'
    assert choose_device(fake(False, True)) == 'mps'
    assert choose_device(fake(False, False)) == 'cpu'


def test_no_detection_clears_stale_subject_score(tmp_path):
    from birdcull.inference import LocalBirdID
    path=tmp_path/'blank.jpg'; Image.new('RGB',(100,100),'gray').save(path)
    p=Library(tmp_path/'cache').import_one(path)
    p.birds=[{'box':[0,0,20,20]}]; p.score=99.; p.score_source='old subject score'
    engine=LocalBirdID.__new__(LocalBirdID); engine.device='cpu'
    engine.predict_boxes=lambda image: []
    engine.analyze(p)
    assert not p.birds and p.score<99 and '整图' in p.score_source
