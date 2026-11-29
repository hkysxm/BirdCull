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


def test_selected_import_never_copies_original(tmp_path):
    import hashlib
    source = tmp_path/'照片 原片'; source.mkdir()
    path = source/'bird.jpg'; Image.new('RGB',(200,100),'red').save(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = tmp_path/'cache'; photo = Library(cache).import_one(path)
    assert photo.path == str(path.resolve())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert photo.score == 0 and '待识别' in photo.score_source
    cache_entries = {p.name for p in cache.iterdir() if not p.name.startswith('catalog.sqlite3-')}
    assert cache_entries == {'catalog.sqlite3', 'thumbs', photo.signature + '.jpg'}
    assert (cache / 'thumbs' / (photo.signature + '.jpg')).is_file()
    assert not any(p.name == 'bird.jpg' for p in cache.rglob('*'))


def test_subject_focus_ignores_sharp_background():
    from birdcull.core import subject_quality
    rng = np.random.default_rng(4)
    background = rng.integers(20,230,(300,300,3),dtype=np.uint8)
    bird = Image.fromarray(rng.integers(20,230,(140,140,3),dtype=np.uint8))
    sharp = Image.fromarray(background.copy()); sharp.paste(bird,(80,80))
    blurred = Image.fromarray(background.copy()); blurred.paste(bird.filter(ImageFilter.GaussianBlur(4)),(80,80))
    polygon = [(85,85),(215,85),(215,215),(85,215)]
    assert subject_quality(sharp,polygon)[2] > subject_quality(blurred,polygon)[2] + 30
    changed_bg = Image.new('RGB',(300,300),'black'); changed_bg.paste(bird,(80,80))
    assert abs(subject_quality(sharp,polygon)[2]-subject_quality(changed_bg,polygon)[2]) < .1


def test_tiny_and_nested_tile_detections_filtered():
    from birdcull.inference import filter_boxes
    boxes = [
        {'box':[100,100,500,500],'confidence':.8},
        {'box':[200,200,220,220],'confidence':.99},  # contained fragment
        {'box':[800,800,804,804],'confidence':.9},  # anomalous tiny box
        {'box':[600,100,700,200],'confidence':.7},  # separate real small bird
        {'box':[float('nan'),1,10,10],'confidence':.8}]
    result = filter_boxes(boxes,(1000,1000))
    assert [x['box'] for x in result] == [[100,100,500,500],[600,100,700,200]]


def test_bilingual_names_no_invented_translation():
    from birdcull.names import bilingual
    assert bilingual('HOUSE SPARROW')['name_zh'] == '家麻雀'
    assert bilingual('MANDRIN DUCK')['name_zh']
    assert bilingual('NOT A REAL SPECIES')['name_zh'] == ''


def test_unsupported_raw_embedded_jpeg_is_explicit(tmp_path, monkeypatch):
    import rawpy, exifread, io
    from types import SimpleNamespace
    from birdcull.core import read_image
    buffer = io.BytesIO();Image.new('RGB',(100,60),'red').save(buffer,format='JPEG')
    jpeg = buffer.getvalue()
    path = tmp_path/'unsupported.ARW';path.write_bytes(b'0'*16+jpeg);original=path.read_bytes()
    def unsupported(*args):raise rawpy.LibRawFileUnsupportedError('unsupported')
    monkeypatch.setattr(rawpy,'imread',unsupported)
    monkeypatch.setattr(exifread,'process_file',lambda *a,**k:{
        'Image JPEGInterchangeFormat':SimpleNamespace(values=[16]),
        'Image JPEGInterchangeFormatLength':SimpleNamespace(values=[len(jpeg)])})
    im=read_image(path,full=True)
    assert im.size==(100,60) and '内嵌 JPEG' in im.info['decode_source']
    assert path.read_bytes()==original
    im.close()


def test_invalid_raw_jpeg_offsets_fail_safely(tmp_path, monkeypatch):
    import exifread, pytest
    from types import SimpleNamespace
    from birdcull.core import embedded_preview
    path=tmp_path/'bad.ARW';path.write_bytes(b'not a valid raw')
    monkeypatch.setattr(exifread,'process_file',lambda *a,**k:{
        'Image JPEGInterchangeFormat':SimpleNamespace(values=[-1]),
        'Image JPEGInterchangeFormatLength':SimpleNamespace(values=[100000000])})
    with pytest.raises(RuntimeError,match='没有可读'):embedded_preview(path)
