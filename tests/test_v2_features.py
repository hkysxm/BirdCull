"""Comprehensive tests for BirdCull v2 features and fixes over main."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from birdcull.birdid import (
    CustomBirdIDAPIProvider,
    DongniaoAPIProvider,
    _decide_species_label,
    analyze_non_bird_focus,
)
from birdcull.catalog import Library, trash_photos
from birdcull.focus import aggregate_subject_scores, assess_subject_focus, detect_salient_subject_region
from birdcull.grouping import group_photos
from birdcull.location import (
    detect_location_by_ip,
    infer_region_from_coords,
    location_to_dongniao_area,
    location_to_realm,
    parse_coordinates,
)
from birdcull.models import Photo, model_spec
from birdcull.raw_io import embedded_preview, read_image, read_metadata
from birdcull.taxonomy import bilingual, bird_taxonomy, is_species_in_realm


# ---------------------------------------------------------------------------
# 1. Taxonomy & Bilingual Bird Names (fixes main's missing ~1,540 bird species)
# ---------------------------------------------------------------------------

def test_recovered_common_birds_and_no_non_birds_in_taxonomy():
    birds = bird_taxonomy()
    assert len(birds) >= 11000
    sci_set = {b['scientific'] for b in birds}
    # All of these were silently dropped on main!
    for required in (
        'Passer montanus',       # 树麻雀
        'Passer domesticus',     # 家麻雀
        'Pica pica',             # 喜鹊
        'Acrocephalus orientalis',  # 东方大苇莺
        'Aegypius monachus',     # 秃鹫
        'Alcippe davidi',        # 灰眶雀鹛
        'Alectoris chukar',      # 石鸡
        'Agricola pallidus',     # 苍色鹟
    ):
        assert required in sci_set, f'Expected {required} in bird_taxonomy()'

    # Non-birds and AudioSet sound classes must stay excluded
    for forbidden in (
        'Accordion',
        'Aircraft',
        'Human vocal',
        'Ailuropoda melanoleuca',
        'Acheta domesticus',
        'Alligator mississippiensis',
    ):
        assert forbidden not in sci_set


def test_bilingual_parses_pipe_format_and_cleans_fake_chinese():
    parsed = bilingual('大白鹭|Great Egret|Ardea alba')
    assert parsed['name_zh'] == '大白鹭'
    assert parsed['name_en'] == 'Great Egret'
    assert parsed['scientific'] == 'Ardea alba'
    assert parsed['name'] == '大白鹭 / Great Egret'

    sparrow = bilingual('Passer montanus')
    assert sparrow['name_zh'] == '麻雀'
    assert 'Sparrow' in sparrow['name_en']


def test_bioclip_zeroshot_species_label_not_always_uncertain():
    cands = [
        {**bilingual('Alcedo atthis'), 'confidence': 0.78, 'score_type': 'zeroshot', 'uncalibrated': True},
        {**bilingual('Passer montanus'), 'confidence': 0.05, 'score_type': 'zeroshot', 'uncalibrated': True},
    ]
    label = _decide_species_label(cands)
    assert '普通翠鸟' in label and '待确认' not in label

    ambiguous = [
        {**bilingual('Alcedo atthis'), 'confidence': 0.28, 'score_type': 'zeroshot', 'uncalibrated': True},
        {**bilingual('Alcedo meninting'), 'confidence': 0.24, 'score_type': 'zeroshot', 'uncalibrated': True},
    ]
    assert _decide_species_label(ambiguous).startswith('疑似：')


# ---------------------------------------------------------------------------
# 2. RAW Portrait Orientation Fix & EXIF GPS Parsing
# ---------------------------------------------------------------------------

def test_embedded_raw_jpeg_applies_outer_tiff_orientation(tmp_path, monkeypatch):
    import exifread

    # Landscape inner JPEG (120x80) with NO internal EXIF orientation,
    # wrapped inside a RAW whose outer TIFF specifies Orientation=6 (Rotate 90 CW -> 80x120).
    buf = io.BytesIO()
    Image.new('RGB', (120, 80), 'blue').save(buf, format='JPEG')
    jpeg = buf.getvalue()
    raw_file = tmp_path / 'a7r6_vertical.ARW'
    raw_file.write_bytes(b'HDR!' * 4 + jpeg)
    before = hashlib.sha256(raw_file.read_bytes()).hexdigest()

    monkeypatch.setattr(
        exifread,
        'process_file',
        lambda *a, **k: {
            'Image Orientation': SimpleNamespace(values=[6]),
            'Image JPEGInterchangeFormat': SimpleNamespace(values=[16]),
            'Image JPEGInterchangeFormatLength': SimpleNamespace(values=[len(jpeg)]),
        },
    )
    im = embedded_preview(raw_file)
    try:
        assert im.size == (80, 120)
        assert '内嵌 JPEG' in im.info['decode_source']
        assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == before
    finally:
        im.close()


def test_read_metadata_extracts_gps_and_exposure(tmp_path, monkeypatch):
    import exifread

    p = tmp_path / 'gps_bird.ARW'
    p.write_bytes(b'dummy')
    rat = lambda n, d=1: SimpleNamespace(num=n, den=d)
    monkeypatch.setattr(
        exifread,
        'process_file',
        lambda *a, **k: {
            'EXIF DateTimeOriginal': '2026:10:28 08:15:30',
            'EXIF SubSecTimeOriginal': '42\x00 ',
            'Image Model': 'ILCE-7RM6',
            'EXIF LensModel': 'FE 200-600mm F5.6-6.3 G OSS',
            'EXIF FocalLength': SimpleNamespace(values=[rat(600, 1)]),
            'EXIF ISOSpeedRatings': '800',
            'EXIF ExposureTime': '1/2000',
            'EXIF FNumber': SimpleNamespace(values=[rat(63, 10)]),
            'GPS GPSLatitude': SimpleNamespace(values=[rat(22), rat(31), rat(22)]),
            'GPS GPSLatitudeRef': 'N',
            'GPS GPSLongitude': SimpleNamespace(values=[rat(113), rat(56), rat(40)]),
            'GPS GPSLongitudeRef': 'E',
        },
    )
    ts, src, cam, exif = read_metadata(p)
    assert src == 'EXIF 拍摄时间'
    assert abs((ts % 1.0) - 0.42) < 0.01
    assert exif['body'] == 'ILCE-7RM6'
    assert exif['focal_mm'] == 600.0
    assert exif['aperture'] == 'f/6.3'
    assert 22.5 < exif['gps_lat'] < 22.6
    assert 113.9 < exif['gps_lon'] < 114.0
    assert exif['gps_region'] in ('中国大陆', '中国香港')


# ---------------------------------------------------------------------------
# 3. Focus Precision, Peak Focus Point, Bokeh Contrast & Non-Bird Photos
# ---------------------------------------------------------------------------

def test_focus_peak_locates_sharp_eye_and_detects_backfocus_miss():
    rng = np.random.default_rng(7)
    # Sharp background ring + blurred subject => back-focus miss!
    bg = rng.integers(15, 240, (420, 420, 3), dtype=np.uint8)
    full_img = Image.fromarray(bg)
    soft_subject = Image.fromarray(rng.integers(60, 190, (160, 160, 3), dtype=np.uint8)).filter(
        ImageFilter.GaussianBlur(5.0)
    )
    box = (130, 130, 290, 290)
    full_img.paste(soft_subject, (box[0], box[1]))
    missed = assess_subject_focus(soft_subject, context_image=full_img, context_box=box)
    assert missed['bg_contrast'] < 0.45
    assert '跑焦' in missed['focus_status']

    # Sharp subject with crisp top-left eye detail against smooth bokeh background
    bokeh = Image.new('RGB', (420, 420), (45, 70, 50))
    sharp_subj = Image.new('RGB', (180, 180), (110, 110, 110))
    draw = ImageDraw.Draw(sharp_subj)
    # High-contrast eye/feather texture concentrated in top-left quadrant
    for r in range(25, 65, 4):
        draw.line([(20, r), (75, r)], fill=(235, 235, 235), width=2)
    draw.ellipse((35, 32, 58, 55), fill=(10, 10, 10), outline=(250, 250, 250), width=2)
    bokeh.paste(sharp_subj, (120, 120))
    sharp_res = assess_subject_focus(sharp_subj, context_image=bokeh, context_box=(120, 120, 300, 300))
    assert sharp_res['score'] > missed['score'] + 25
    assert sharp_res['focus_point'] is not None
    # Peak focus point should lock near top-left eye region (< 100, < 100)
    assert sharp_res['focus_point'][0] < 105 and sharp_res['focus_point'][1] < 105


def test_non_bird_photo_focus_detection_excludes_bokeh(tmp_path):
    # Create a non-bird photo: smooth dark bokeh background + sharp foreground flower/texture
    sharp_photo = Image.new('RGB', (600, 400), (30, 50, 35))
    draw = ImageDraw.Draw(sharp_photo)
    for y in range(130, 270, 6):
        draw.line([(220, y), (380, y)], fill=(235, 210, 80), width=2)
    for x in range(220, 380, 8):
        draw.line([(x, 130), (x, 270)], fill=(220, 90, 60), width=2)

    blurred_photo = sharp_photo.filter(ImageFilter.GaussianBlur(6.0))

    p_sharp = tmp_path / 'flower_sharp.jpg'
    p_blur = tmp_path / 'flower_blur.jpg'
    sharp_photo.save(p_sharp, quality=95)
    blurred_photo.save(p_blur, quality=95)

    lib = Library(tmp_path / 'cache')
    rec_sharp = lib.import_one(p_sharp)
    rec_blur = lib.import_one(p_blur)

    analyze_non_bird_focus(rec_sharp)
    analyze_non_bird_focus(rec_blur)

    assert len(rec_sharp.birds) == 1
    assert rec_sharp.birds[0]['category'] == 'salient'
    assert rec_sharp.score > rec_blur.score + 30
    assert '非鸟类' in rec_sharp.score_source


def test_multi_bird_aggregation_policies():
    hero = {'box': [100, 100, 500, 500], 'confidence': 0.95, 'score': 88.0, 'sharpness': 900.0, 'exposure': 98.0, 'focus_status': '合焦清晰'}
    bg_bird = {'box': [10, 10, 60, 60], 'confidence': 0.55, 'score': 18.0, 'sharpness': 20.0, 'exposure': 95.0, 'focus_status': '严重虚焦'}
    assert aggregate_subject_scores([hero, bg_bird], 'primary')['score'] == 88.0
    assert aggregate_subject_scores([hero, bg_bird], 'min')['score'] == 18.0
    assert aggregate_subject_scores([hero, bg_bird], 'max')['score'] == 88.0


# ---------------------------------------------------------------------------
# 4. Two-Stage Burst & Same-Perch Grouping
# ---------------------------------------------------------------------------

def test_rapid_panning_burst_and_slight_focal_zoom_stay_grouped():
    p1 = Photo('1.arw', 's1', '', 100.00, 'EXIF', 'A7R6|001|200-600|600mm', 100, 100, [0.1] * 288)
    p2 = Photo('2.arw', 's2', '', 100.05, 'EXIF', 'A7R6|001|200-600|600mm', 100, 100, [0.8] * 288)  # 20fps panning BIF!
    p3 = Photo('3.arw', 's3', '', 100.10, 'EXIF', 'A7R6|001|200-600|600mm', 100, 100, [0.2] * 288)
    # 5 minutes later, same perch, zoomed slightly from 600mm to 550mm
    p4 = Photo('4.arw', 's4', '', 400.00, 'EXIF', 'A7R6|001|200-600|550mm', 100, 100, [0.11] * 288)
    # Different body -> must be separate group
    p5 = Photo('5.arw', 's5', '', 400.10, 'EXIF', 'A1|002|200-600|550mm', 100, 100, [0.11] * 288)

    group_photos([p1, p2, p3, p4, p5], gap=1200.0, threshold=0.09, burst_gap=0.65)
    assert p1.group == p2.group == p3.group == p4.group
    assert p5.group != p1.group


# ---------------------------------------------------------------------------
# 5. Location Services (IP Geolocation + Coords + Regional Prior)
# ---------------------------------------------------------------------------

def test_ip_geolocation_and_region_mapping():
    calls = []

    def fake_fetch(url, timeout):
        calls.append(url)
        if 'ipwho.is' in url:
            raise OSError('primary unavailable')
        return {
            'country_code': 'CN',
            'region': 'Guangdong',
            'city': 'Shenzhen',
            'latitude': 22.5431,
            'longitude': 114.0579,
        }

    loc = detect_location_by_ip(fetcher=fake_fetch)
    assert len(calls) == 2
    assert loc['region'] == '中国大陆'
    assert loc['place'] == 'Guangdong Shenzhen'
    assert loc['source'] == 'IP 定位'
    assert location_to_realm(loc) == 'east_asia'
    assert location_to_dongniao_area(loc) == 'CN'
    assert is_species_in_realm('Alcedo atthis', 'east_asia')
    assert infer_region_from_coords(22.32, 114.17) == '中国香港'
    assert parse_coordinates('22.5431, 114.0579') == (22.5431, 114.0579)
    with pytest.raises(ValueError):
        parse_coordinates('not-a-coord')


# ---------------------------------------------------------------------------
# 6. Pluggable BirdID Providers (Dongniao API v2, Custom HTTP API, timm EVA-02)
# ---------------------------------------------------------------------------

def test_model_spec_supports_timm_and_birdid_apis():
    assert model_spec('timm:eva02_large_patch14_clip_336.merged2b_ft_inat21') == (
        'timm',
        'eva02_large_patch14_clip_336.merged2b_ft_inat21',
    )
    assert model_spec('api:dongniao') == ('api', 'dongniao')
    assert model_spec('api:custom') == ('api', 'custom')


def test_dongniao_and_custom_birdid_api_clients(monkeypatch):
    import urllib.request

    # Test Dongniao submit -> 1001 pending -> 1000 result
    responses = iter([
        json.dumps([1000, 'TASK-123']).encode('utf-8'),
        json.dumps([1001, 'TASK-123']).encode('utf-8'),
        json.dumps([1000, [{'box': [0, 0, 100, 100], 'list': [[0.96, '普通翠鸟|Common Kingfisher|Alcedo atthis', 101, 'B']]}]]).encode('utf-8'),
    ])

    class FakeResp:
        def __init__(self, payload):
            self._p = payload
        def read(self):
            return self._p
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    monkeypatch.setattr(urllib.request, 'urlopen', lambda req, timeout=15: FakeResp(next(responses)))
    monkeypatch.setattr('birdcull.birdid.time.sleep', lambda _: None)

    dn = DongniaoAPIProvider(api_key='test-key')
    cands = dn.classify(Image.new('RGB', (120, 120), 'teal'), location={'region': '中国大陆'})
    assert len(cands) == 1
    assert cands[0]['name_zh'] == '普通翠鸟'
    assert cands[0]['scientific'] == 'Alcedo atthis'
    assert cands[0]['confidence'] == pytest.approx(0.96)

    # Test Custom HTTP BirdID endpoint
    custom_payload = json.dumps({
        'candidates': [{'scientific': 'Passer montanus', 'confidence': 0.89}]
    }).encode('utf-8')
    monkeypatch.setattr(urllib.request, 'urlopen', lambda req, timeout=15: FakeResp(custom_payload))
    custom = CustomBirdIDAPIProvider(endpoint='https://birdid.local/predict', api_key='secret')
    cc = custom.classify(Image.new('RGB', (120, 120), 'brown'))
    assert cc[0]['name_zh'] == '麻雀'


# ---------------------------------------------------------------------------
# 7. UI: 200% Zoom Cap, Pointer-Anchored Double-Click, Startup Restore, Trash Cleanup
# ---------------------------------------------------------------------------

def test_viewer_caps_zoom_at_200_percent_and_double_click_anchors_cursor(tmp_path):
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'hi_res.jpg'
    Image.new('RGB', (4000, 2600), 'darkgreen').save(p)
    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p])
    wait(app, win)

    viewer = win.viewer
    pos = QPoint(viewer.viewport().width() * 2 // 3, viewer.viewport().height() * 2 // 3)
    # Scroll up 25 times -> must NEVER exceed 200% (2.0)!
    for _ in range(25):
        ev = QWheelEvent(
            QPointF(pos), QPointF(viewer.viewport().mapToGlobal(pos)),
            QPoint(), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )
        viewer.wheelEvent(ev)
        app.processEvents()
    wait(app, win)
    assert viewer.full
    assert viewer.current_true_zoom() <= 2.005

    # Reset to fit, double-click off-center -> should zoom to 100% anchored at clicked point
    viewer.fit()
    app.processEvents()
    before_pt = viewer.mapToScene(pos)
    dbl = QMouseEvent(
        QEvent.Type.MouseButtonDblClick, QPointF(pos), QPointF(viewer.viewport().mapToGlobal(pos)),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    viewer.mouseDoubleClickEvent(dbl)
    app.processEvents()
    assert abs(viewer.current_true_zoom() - 1.0) < 0.02
    assert (viewer.mapFromScene(before_pt) - pos).manhattanLength() <= 3
    win.close()


def test_window_restores_library_persists_settings_and_cleans_cache_on_trash(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from birdcull.app import Window
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    src = tmp_path / 'shoot'
    src.mkdir()
    p1 = src / 'a.jpg'
    p2 = src / 'b.jpg'
    Image.new('RGB', (600, 400), 'green').save(p1)
    Image.new('RGB', (600, 400), 'blue').save(p2)

    cache = tmp_path / 'cache'
    w1 = Window(cache)
    w1.gap = 35
    w1.burst_gap = 1.2
    w1.distance = 0.14
    w1.detect_non_bird = False
    w1.save_preferences()
    w1.import_paths([p1, p2])
    wait(app, w1)
    w1.photos[0].mark = 'reject'
    w1.photos[1].mark = 'reject'
    w1.persist()
    prev0 = Path(w1.photos[0].preview)
    thumb0 = Path(w1.photos[0].thumb)
    assert prev0.is_file() and thumb0.is_file()
    w1.close()

    # Restart window -> automatically restores both photos & all grouping preferences!
    w2 = Window(cache)
    assert len(w2.photos) == 2
    assert w2.gap == 35 and w2.burst_gap == pytest.approx(1.2)
    assert w2.distance == pytest.approx(0.14) and w2.detect_non_bird is False

    # Trash all rejected with mocked send2trash -> cleans up orphan preview & thumb!
    trashed = []
    monkeypatch.setattr(QMessageBox, 'exec', lambda self: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr('birdcull.ui.main_window.trash_photos', lambda ps: trash_photos(ps, trashed.append))
    w2.recycle(all_rejected=True)
    wait(app, w2)
    assert len(trashed) == 2
    assert len(w2.photos) == 0
    assert not prev0.exists() and not thumb0.exists()
    w2.close()


def test_manual_roi_focus_and_analyze_preserves_custom_photo_location(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from birdcull.app import Window
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    img = Image.new('RGB', (800, 600), (40, 60, 45))
    draw = ImageDraw.Draw(img)
    for y in range(200, 380, 6):
        draw.line([(250, y), (520, y)], fill=(230, 230, 230), width=2)
    p = tmp_path / 'subject.jpg'
    img.save(p, quality=95)

    w = Window(tmp_path / 'cache')
    w.location = {'region': '中国香港', 'place': '米埔', 'lat': 22.49, 'lon': 114.04, 'country_code': 'HK', 'source': '手动'}
    w.import_paths([p])
    wait(app, w)
    assert w.current.location['place'] == '米埔'

    # Change global default location -> analyzing photo MUST NOT overwrite its existing location!
    w.location = {'region': '中国大陆', 'place': '深圳', 'lat': None, 'lon': None, 'country_code': 'CN', 'source': '手动'}

    class FakeEngine:
        device = 'cpu'
        def analyze(self, photo):
            photo.ai_status = 'cpu · 检出 1 只鸟'

    w.engine = FakeEngine()
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.Yes)
    w.film.setCurrentRow(0)
    w.analyze('selected')
    wait(app, w)
    assert w.current.location['place'] == '米埔'

    # Test manual ROI focus box evaluation directly on sharp region
    w._evaluate_manual_roi(240.0, 190.0, 530.0, 390.0)
    wait(app, w)
    assert len(w.current.birds) == 1
    assert w.current.birds[0]['category'] == 'manual'
    assert w.current.score > 40.0
    w.close()
