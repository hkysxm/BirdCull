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
    from PySide6.QtWidgets import QApplication, QDialog
    from birdcull.app import Window
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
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

    # Change global default location -> analyzing photo with "use settings" MUST NOT overwrite its existing location!
    w.location = {'region': '中国大陆', 'place': '深圳', 'lat': None, 'lon': None, 'country_code': 'CN', 'source': '手动'}

    class FakeEngine:
        device = 'cpu'
        def analyze(self, photo):
            photo.ai_status = 'cpu · 检出 1 只鸟'

    w.engine = FakeEngine()
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)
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


# ---------------------------------------------------------------------------
# 8. v2.1 Features: Camera AF Point, FilmStrip Horizontal Scroll, 0.1% Progress,
#    Streaming Live Results, Fullscreen Mode, Non-Destructive Preview Exposure
# ---------------------------------------------------------------------------

def test_camera_af_point_extraction_sony_fuji_exif_and_exiftool(tmp_path, monkeypatch):
    from birdcull.af_point import extract_camera_af_point

    dummy = tmp_path / 'sample.ARW'
    dummy.write_bytes(b'raw')

    # Sony FocusLocation (0x2027) in landscape (orientation 1)
    sony_tags = {
        'Image Orientation': SimpleNamespace(values=[1]),
        'MakerNote Tag 0x2027': SimpleNamespace(values=[6000, 4000, 1500, 1000]),
        'MakerNote Tag 0x2037': SimpleNamespace(values=[300, 200]),
    }
    af_land = extract_camera_af_point(dummy, tags=sony_tags, allow_exiftool=False)
    assert af_land is not None
    assert af_land['u'] == pytest.approx(0.25, abs=1e-4)
    assert af_land['v'] == pytest.approx(0.25, abs=1e-4)
    assert af_land['w'] == pytest.approx(0.05, abs=1e-4)
    assert af_land['h'] == pytest.approx(0.05, abs=1e-4)
    assert 'Sony' in af_land['source']

    # Sony FocusLocation in portrait (orientation 6 = 90 deg CW: u' = 1 - v, v' = u)
    sony_portrait = {
        'Image Orientation': SimpleNamespace(values=[6]),
        'MakerNote Tag 0x2027': SimpleNamespace(values=[6000, 4000, 1500, 1200]),
        'MakerNote Tag 0x2037': SimpleNamespace(values=[600, 200]),
    }
    af_port = extract_camera_af_point(dummy, tags=sony_portrait, allow_exiftool=False)
    assert af_port is not None
    assert af_port['u'] == pytest.approx(1.0 - 0.30, abs=1e-4)
    assert af_port['v'] == pytest.approx(0.25, abs=1e-4)
    assert af_port['w'] == pytest.approx(0.05, abs=1e-4)  # swapped h -> w
    assert af_port['h'] == pytest.approx(0.10, abs=1e-4)  # swapped w -> h

    # Fujifilm FocusPixel (0x1023)
    fuji_tags = {
        'EXIF ExifImageWidth': SimpleNamespace(values=[4000]),
        'EXIF ExifImageLength': SimpleNamespace(values=[3000]),
        'MakerNote FocusPixel': SimpleNamespace(values=[2000, 900]),
    }
    af_fuji = extract_camera_af_point(dummy, tags=fuji_tags, allow_exiftool=False)
    assert af_fuji is not None and af_fuji['u'] == pytest.approx(0.5) and af_fuji['v'] == pytest.approx(0.3)

    # Standard EXIF SubjectArea
    exif_tags = {
        'EXIF ExifImageWidth': SimpleNamespace(values=[4000]),
        'EXIF ExifImageLength': SimpleNamespace(values=[2000]),
        'EXIF SubjectArea': SimpleNamespace(values=[1000, 1500, 400, 200]),
    }
    af_std = extract_camera_af_point(dummy, tags=exif_tags, allow_exiftool=False)
    assert af_std is not None and af_std['u'] == pytest.approx(0.25) and af_std['v'] == pytest.approx(0.75)

    # Automatic reuse of system exiftool for Canon AFPointsInFocus
    import birdcull.af_point as af_mod
    monkeypatch.setattr(af_mod.shutil, 'which', lambda name: '/usr/bin/exiftool' if name == 'exiftool' else None)
    canon_json = json.dumps([{
        'Orientation': 1,
        'AFImageWidth': 6000,
        'AFImageHeight': 4000,
        'AFPointsInFocus': [1],
        'AFAreaXPositions': [-1000, 1500],
        'AFAreaYPositions': [0, 500],
        'AFAreaWidths': [300, 300],
        'AFAreaHeights': [200, 200],
    }])
    monkeypatch.setattr(af_mod.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout=canon_json))
    af_canon = extract_camera_af_point(dummy, tags={}, allow_exiftool=True)
    assert af_canon is not None
    assert af_canon['u'] == pytest.approx(0.75, abs=1e-4)
    assert af_canon['v'] == pytest.approx(0.375, abs=1e-4)
    assert 'Canon' in af_canon['source']


def test_camera_af_point_drives_focus_evaluation_and_primary_subject(tmp_path):
    from birdcull.birdid import BirdAnalysisEngine

    # Create photo with sharp subject on the right (u=0.75, v=0.50) and blurry decoy on the left
    img = Image.new('RGB', (800, 500), (35, 55, 40))
    draw = ImageDraw.Draw(img)
    for y in range(180, 320, 4):
        draw.line([(540, y), (660, y)], fill=(235, 235, 235), width=2)
    for x in range(540, 660, 6):
        draw.line([(x, 180), (x, 320)], fill=(210, 160, 40), width=2)
    p = tmp_path / 'camera_af_bird.jpg'
    img.save(p, quality=95)

    lib = Library(tmp_path / 'cache')
    rec = lib.import_one(p)
    rec.exif['af_point'] = {
        'u': 0.75,
        'v': 0.50,
        'w': 0.12,
        'h': 0.16,
        'source': 'Sony 相机拍摄对焦点 (FocusLocation)',
    }

    # 1. Direct non-bird / quick focus uses the camera AF point directly
    analyze_non_bird_focus(rec, use_camera_af=True)
    assert len(rec.birds) == 1
    assert rec.birds[0]['category'] == 'camera_af'
    assert rec.birds[0]['is_camera_af_target'] is True
    assert rec.birds[0]['used_camera_af'] is True
    assert rec.score > 45.0
    assert 'Sony' in rec.score_source

    # 2. Multi-bird AI analysis prioritizes the bird matched by the camera AF point!
    eng = object.__new__(BirdAnalysisEngine)
    eng.device = 'cpu'
    eng.api_provider = None
    eng.detect_non_bird = True
    eng.use_camera_af = True
    eng.multi_bird_policy = 'primary'
    eng.bird_classes = [14]
    # Left decoy is LARGER than right bird, so without AF it would win primary — with AF right bird must win!
    eng.predict_boxes = lambda image, classes=None, conf=0.35: [
        {'box': [40.0, 60.0, 420.0, 440.0], 'confidence': 0.95, 'category': 'bird', 'category_label': '鸟类'},
        {'box': [520.0, 170.0, 680.0, 330.0], 'confidence': 0.85, 'category': 'bird', 'category_label': '鸟类'},
    ]
    eng.classify = lambda crop, location=None: [
        {**bilingual('Alcedo atthis'), 'confidence': 0.92, 'score_type': 'supervised'}
    ]
    rec2 = lib.import_one(p)
    rec2.exif['af_point'] = rec.exif['af_point']
    eng.analyze(rec2)
    assert rec2.birds[0]['is_camera_af_target'] is False
    assert rec2.birds[1]['is_camera_af_target'] is True
    assert rec2.score == pytest.approx(rec2.birds[1]['score'])
    assert '相机拍摄对焦点' in rec2.score_source


def test_filmstrip_wheel_scrolls_horizontally_without_vertical_scroll(tmp_path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    photos = []
    for i in range(18):
        p = tmp_path / f'frame_{i:02d}.jpg'
        Image.new('RGB', (200, 140), (20 + i * 10, 80, 120)).save(p)
        photos.append(p)

    win = Window(tmp_path / 'cache')
    win.resize(1100, 760)
    win.show()
    win.import_paths(photos)
    wait(app, win)
    app.processEvents()

    film = win.film
    assert film.horizontalScrollBar().maximum() > 0
    assert film.verticalScrollBar().value() == 0
    start_x = film.horizontalScrollBar().value()

    # Standard mouse wheel DOWN (angleDelta.y = -120) must scroll RIGHT horizontally, keeping vertical at 0!
    center = QPoint(film.viewport().width() // 2, film.viewport().height() // 2)
    for _ in range(3):
        ev_down = QWheelEvent(
            QPointF(center), QPointF(film.viewport().mapToGlobal(center)),
            QPoint(), QPoint(0, -120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )
        film.wheelEvent(ev_down)
        app.processEvents()
    after_down = film.horizontalScrollBar().value()
    assert after_down > start_x
    assert film.verticalScrollBar().value() == 0

    # Mouse wheel UP (angleDelta.y = +120) scrolls LEFT back toward start
    ev_up = QWheelEvent(
        QPointF(center), QPointF(film.viewport().mapToGlobal(center)),
        QPoint(), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )
    film.wheelEvent(ev_up)
    app.processEvents()
    assert film.horizontalScrollBar().value() < after_down
    assert film.verticalScrollBar().value() == 0
    win.close()


def test_progress_bar_tenth_percent_and_streaming_live_results_while_browsing(tmp_path, monkeypatch):
    import re
    import threading
    import time
    from PySide6.QtWidgets import QApplication, QDialog
    from birdcull.app import Window
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    p1 = tmp_path / 'bird_01.jpg'
    p2 = tmp_path / 'bird_02.jpg'
    Image.new('RGB', (400, 300), (40, 100, 60)).save(p1)
    Image.new('RGB', (400, 300), (60, 80, 120)).save(p2)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p1, p2])
    wait(app, win)
    win.film.setCurrentRow(0)
    app.processEvents()

    first_done = threading.Event()
    allow_second = threading.Event()
    seen_pcts: list[str] = []

    orig_report = win.report
    def spy_report(n, total, message):
        orig_report(n, total, message)
        seen_pcts.append(win.progress_pct.text())
    monkeypatch.setattr(win, 'report', spy_report)

    class StreamingFakeEngine:
        device = 'cpu'
        def analyze(self, photo, sub_progress=None):
            if sub_progress:
                sub_progress(0.25, '检测主体…')
            if Path(photo.path).name == 'bird_01.jpg':
                photo.birds = [{
                    'box': [40, 40, 200, 200],
                    'confidence': 0.95,
                    'category': 'bird',
                    'species': '普通翠鸟 / Common Kingfisher',
                    'score': 86.5,
                    'sharpness': 520.0,
                    'exposure': 98.0,
                    'focus_status': '合焦清晰',
                    'candidates': [{**bilingual('Alcedo atthis'), 'confidence': 0.94}],
                }]
                photo.score = 86.5
                photo.sharpness = 520.0
                photo.exposure = 98.0
                photo.focus_status = '合焦清晰'
                photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'
                if sub_progress:
                    sub_progress(1.0, '完成')
                first_done.set()
            else:
                # Hold photo 2 until we assert photo 1 is ALREADY live in UI and interactive!
                allow_second.wait(timeout=10.0)
                photo.birds = [{
                    'box': [50, 50, 220, 220],
                    'confidence': 0.91,
                    'category': 'bird',
                    'species': '麻雀 / Eurasian Tree Sparrow',
                    'score': 74.0,
                    'sharpness': 380.0,
                    'exposure': 97.0,
                    'focus_status': '合焦清晰',
                    'candidates': [{**bilingual('Passer montanus'), 'confidence': 0.91}],
                }]
                photo.score = 74.0
                photo.sharpness = 380.0
                photo.exposure = 97.0
                photo.focus_status = '合焦清晰'
                photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    win.engine = StreamingFakeEngine()
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)
    win.analyze('visible')

    # Wait until photo 1 finishes while photo 2 is STILL blocked
    assert first_done.wait(timeout=10.0)
    deadline = time.time() + 5.0
    while time.time() < deadline and win.photos[0].score < 80.0:
        app.processEvents()
        time.sleep(0.02)

    try:
        # Photo 1 result MUST already be live while photo 2 is still running!
        assert win.analyzing is True
        assert win.progress_wrap.isVisible()
        assert re.match(r'^\d+\.\d%$', win.progress_pct.text())
        assert win.photos[0].score == pytest.approx(86.5)
        assert '普通翠鸟' in win.bird_list.item(0).text()
        assert '86.5分' in win.film.item(0).text()
        # Persisted to SQLite already!
        reloaded = Library(tmp_path / 'cache').records[win.photos[0].signature]
        assert reloaded['score'] == pytest.approx(86.5)
        # User can mark Photo 1 IMMEDIATELY mid-batch without waiting!
        win.auto_advance.setChecked(False)
        win.mark('pick')
        assert win.photos[0].mark == 'pick'
    finally:
        allow_second.set()

    wait(app, win)
    assert win.analyzing is False
    assert any(p == '100.0%' for p in seen_pcts)
    # Fractional tenths-of-percent progress (e.g. 12.5% or 62.5%) was emitted!
    assert any(re.match(r'^\d+\.\d%$', p) and not p.endswith('.0%') for p in seen_pcts)
    # Both photos done AND user's mid-batch 'pick' mark on photo 1 was preserved!
    by_name = {Path(p.path).name: p for p in win.photos}
    assert by_name['bird_01.jpg'].mark == 'pick'
    assert by_name['bird_01.jpg'].score == pytest.approx(86.5)
    assert by_name['bird_02.jpg'].score == pytest.approx(74.0)
    win.close()


def test_fullscreen_mode_toggles_panels_and_exits_on_escape(tmp_path):
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'fs_bird.jpg'
    Image.new('RGB', (800, 500), (30, 90, 50)).save(p)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p])
    wait(app, win)
    app.processEvents()

    assert not win.is_fullscreen
    assert win.header_widget.isVisible()
    assert win.left_pane.isVisible()
    assert win.right_pane.isVisible()
    assert win.film.isVisible()
    assert not win.fullscreen_hud.isVisible()

    # Enter fullscreen
    win.toggle_fullscreen(True)
    app.processEvents()
    assert win.is_fullscreen is True
    assert not win.header_widget.isVisible()
    assert not win.left_pane.isVisible()
    assert not win.right_pane.isVisible()
    assert not win.film.isVisible()
    assert win.fullscreen_hud.isVisible()
    assert 'fs_bird.jpg' in win.fs_title.text()

    # Exit via Escape handler
    win._on_escape()
    app.processEvents()
    assert win.is_fullscreen is False
    assert win.header_widget.isVisible()
    assert win.left_pane.isVisible()
    assert win.right_pane.isVisible()
    assert win.film.isVisible()
    assert not win.fullscreen_hud.isVisible()
    win.close()


def test_preview_exposure_single_and_group_never_modifies_originals(tmp_path):
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from birdcull.exposure import apply_exposure_ev
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    # Mid-gray test photos so +EV brightens and -EV darkens cleanly
    p1 = tmp_path / 'g1_a.jpg'
    p2 = tmp_path / 'g1_b.jpg'
    p3 = tmp_path / 'g2_c.jpg'
    Image.new('RGB', (600, 400), (90, 90, 90)).save(p1, quality=95)
    Image.new('RGB', (600, 400), (90, 90, 90)).save(p2, quality=95)
    Image.new('RGB', (600, 400), (90, 90, 90)).save(p3, quality=95)
    hashes_before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (p1, p2, p3)}

    # Unit check on exposure curve itself
    base_im = Image.new('RGB', (32, 32), (90, 90, 90))
    bright = apply_exposure_ev(base_im, 1.5)
    dark = apply_exposure_ev(base_im, -1.5)
    assert bright.getpixel((16, 16))[0] > 140
    assert dark.getpixel((16, 16))[0] < 60

    cache = tmp_path / 'cache'
    win = Window(cache)
    win.show()
    win.import_paths([p1, p2, p3])
    wait(app, win)
    # Assign explicit groups: p1 & p2 share group 'burst-A', p3 is in 'burst-B'
    by_name = {Path(p.path).name: p for p in win.photos}
    by_name['g1_a.jpg'].group = 'burst-A'
    by_name['g1_b.jpg'].group = 'burst-A'
    by_name['g2_c.jpg'].group = 'burst-B'
    win.persist()
    win.refresh_groups()
    win.film.setCurrentRow(0)
    app.processEvents()

    # Zoom to 100% first, then adjust exposure -> brightness changes while zoom stays exact!
    win.viewer.zoom(1.0)
    wait(app, win)
    zoom_before = win.viewer.current_true_zoom()
    px_before = win.viewer.pixmap.pixmap().toImage().pixelColor(100, 100).red()

    win.set_exposure_ev(1.5)
    app.processEvents()
    px_after = win.viewer.pixmap.pixmap().toImage().pixelColor(100, 100).red()
    assert px_after > px_before + 30
    assert abs(win.viewer.current_true_zoom() - zoom_before) < 0.02
    assert win.ev_label.text() == '+1.50 EV'

    # Apply to same group -> both burst-A photos get +1.50 EV, burst-B stays 0.0
    win.apply_exposure_to_group()
    assert by_name['g1_a.jpg'].exposure_ev == pytest.approx(1.5)
    assert by_name['g1_b.jpg'].exposure_ev == pytest.approx(1.5)
    assert by_name['g2_c.jpg'].exposure_ev == pytest.approx(0.0)
    win.close()

    # Restart window -> persisted exposure_ev survives cleanly!
    win2 = Window(cache)
    by_name2 = {Path(p.path).name: p for p in win2.photos}
    assert by_name2['g1_a.jpg'].exposure_ev == pytest.approx(1.5)
    assert by_name2['g1_b.jpg'].exposure_ev == pytest.approx(1.5)
    assert by_name2['g2_c.jpg'].exposure_ev == pytest.approx(0.0)
    win2.close()

    # Original files MUST remain 100% untouched byte-for-byte!
    for p, digest in hashes_before.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest


# ---------------------------------------------------------------------------
# 9. v2.2 Features: Exact IOC v15.2 Species-Level Biogeographic Ranges,
#    3-Mode Focus System (Linked Default / Detected / Camera AF),
#    Pre-Recognition Region/Focus Dialog, and Cornell eBird API 2.0
# ---------------------------------------------------------------------------

def test_species_level_regional_ranges_never_mark_foreign_ducks_local_in_china():
    """Regression test for screenshot bug: Mexican/Mottled/Black/Hawaiian Ducks in Shanghai."""
    from birdcull.birdid import _rerank_supervised_candidates

    shanghai = {'region': '中国大陆', 'place': '上海', 'lat': 31.23, 'lon': 121.47, 'country_code': 'CN', 'source': 'IP 定位'}
    realm = location_to_realm(shanghai)
    assert realm == 'east_asia'

    # Foreign species in cosmopolitan genera (Anas / Aix / Ardea / Egretta / Erithacus / Cyanistes)
    # MUST NOT be flagged as local to East Asia!
    foreign_in_shanghai = [
        'Anas diazi',          # 墨西哥鸭 Mexican Duck (North America)
        'Anas fulvigula',      # 北美斑鸭 Mottled Duck (North America)
        'Anas rubripes',       # 北美黑鸭 American Black Duck (North America)
        'Anas wyvilliana',     # 夏威夷鸭 Hawaiian Duck (Oceania / Hawaii)
        'Aix sponsa',          # 林鸳鸯 Wood Duck (North America)
        'Ardea herodias',      # 大蓝鹭 Great Blue Heron (North America)
        'Egretta thula',       # 雪鹭 Snowy Egret (Americas)
        'Erithacus rubecula',  # 欧亚鸲 European Robin (Europe/Africa)
        'Cyanistes caeruleus', # 青山雀 Eurasian Blue Tit (Europe)
    ]
    for sci in foreign_in_shanghai:
        assert is_species_in_realm(sci, 'east_asia') is False, f'{sci} must NOT be marked local in east_asia!'

    # True East Asian / Chinese species MUST be recognized as local
    local_in_shanghai = [
        'Anas zonorhyncha',       # 斑嘴鸭 Eastern Spot-billed Duck
        'Anas platyrhynchos',     # 绿头鸭 Mallard
        'Aix galericulata',       # 鸳鸯 Mandarin Duck
        'Alcedo atthis',          # 普通翠鸟 Common Kingfisher
        'Passer montanus',        # 麻雀 Eurasian Tree Sparrow
        'Phalacrocorax carbo',    # 普通鸬鹚 Great Cormorant
        'Urocissa erythroryncha', # 红嘴蓝鹊 Red-billed Blue Magpie
        'Ardea coromanda',        # 牛背鹭 Eastern Cattle Egret
        'Saundersilarus saundersi', # 黑嘴鸥 Saunders's Gull
    ]
    for sci in local_in_shanghai:
        assert is_species_in_realm(sci, 'east_asia') is True, f'{sci} SHOULD be marked local in east_asia!'

    # Verify supervised reranking in Shanghai boosts Anas zonorhyncha and NEVER flags Anas diazi / fulvigula as local!
    raw_candidates = [
        {**bilingual('Anas diazi'), 'confidence': 0.50, 'score_type': 'supervised'},
        {**bilingual('Anas fulvigula'), 'confidence': 0.25, 'score_type': 'supervised'},
        {**bilingual('Anas zonorhyncha'), 'confidence': 0.42, 'score_type': 'supervised'},
    ]
    reranked = _rerank_supervised_candidates(raw_candidates, shanghai, use_regional_prior=True, top_k=3)
    by_sci = {c['scientific']: c for c in reranked}
    assert by_sci['Anas diazi']['regional_boost'] is False
    assert by_sci['Anas fulvigula']['regional_boost'] is False
    assert by_sci['Anas zonorhyncha']['regional_boost'] is True
    assert by_sci['Anas zonorhyncha']['regional_source'] == 'IOC'
    assert reranked[0]['scientific'] == 'Anas zonorhyncha'

    # With Cornell eBird real-time checklist, local badge reports 'eBird'
    ebird_reranked = _rerank_supervised_candidates(
        raw_candidates, shanghai, use_regional_prior=True, local_species={'anas zonorhyncha'}, top_k=3
    )
    assert ebird_reranked[0]['scientific'] == 'Anas zonorhyncha'
    assert ebird_reranked[0]['regional_source'] == 'eBird'
    assert all(c['regional_boost'] is False for c in ebird_reranked if c['scientific'] != 'Anas zonorhyncha')


def test_three_focus_modes_detected_default_linked_and_camera_af(tmp_path):
    """Verify first-run default is 'detected' (视觉识别焦点), switching/persisting works, and all 3 modes behave distinctly."""
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from birdcull.birdid import BirdAnalysisEngine, DEFAULT_FOCUS_MODE

    app = QApplication.instance() or QApplication([])

    # 1. First-run Window defaults to 'detected' (视觉识别焦点) and persists mode switches cleanly
    cache = tmp_path / 'ui_cache'
    w1 = Window(cache)
    assert DEFAULT_FOCUS_MODE == 'detected'
    assert w1.focus_mode == 'detected'
    assert w1.focus_mode_actions['detected'].isChecked() is True
    assert w1.viewer.show_camera_af is False

    w1.set_focus_mode('linked', persist=True)
    assert w1.focus_mode == 'linked'
    assert w1.focus_mode_actions['linked'].isChecked() is True
    assert w1.viewer.show_camera_af is True
    w1.close()

    w2 = Window(cache)
    assert w2.focus_mode == 'linked'
    w2.set_focus_mode('camera_af', persist=True)
    assert w2.focus_mode == 'camera_af'
    w2.close()

    w3 = Window(cache)
    assert w3.focus_mode == 'camera_af'
    w3.close()

    # 2. Functional comparison of all 3 modes on a 2-bird scene (large blurry decoy left, crisp bird right)
    img = Image.new('RGB', (800, 500), (35, 55, 40))
    draw = ImageDraw.Draw(img)
    # Left decoy: gentle low-contrast gradient (softer than right)
    for y in range(100, 400, 12):
        draw.line([(80, y), (380, y)], fill=(55, 75, 60), width=4)
    # Right bird: crisp high-contrast eye/feather grid
    for y in range(180, 320, 4):
        draw.line([(540, y), (660, y)], fill=(235, 235, 235), width=2)
    for x in range(540, 660, 6):
        draw.line([(x, 180), (x, 320)], fill=(210, 160, 40), width=2)
    p = tmp_path / 'two_birds.jpg'
    img.save(p, quality=95)

    lib = Library(tmp_path / 'eng_cache')

    def _make_engine(boxes_list):
        eng = object.__new__(BirdAnalysisEngine)
        eng.device = 'cpu'
        eng.api_provider = None
        eng.detect_non_bird = True
        eng.focus_mode = 'detected'
        eng.use_camera_af = False
        eng.multi_bird_policy = 'primary'
        eng.bird_classes = [14]
        eng.predict_boxes = lambda image, classes=None, conf=0.35: [dict(b) for b in boxes_list]
        eng.classify = lambda crop, location=None: [
            {**bilingual('Alcedo atthis'), 'confidence': 0.92, 'score_type': 'supervised'}
        ]
        return eng

    two_boxes = [
        {'box': [60.0, 80.0, 400.0, 420.0], 'confidence': 0.95, 'category': 'bird', 'category_label': '鸟类'},
        {'box': [520.0, 170.0, 680.0, 330.0], 'confidence': 0.85, 'category': 'bird', 'category_label': '鸟类'},
    ]
    af_on_right = {'u': 0.75, 'v': 0.50, 'w': 0.12, 'h': 0.16, 'source': 'Sony 相机拍摄对焦点 (FocusLocation)'}

    # Mode A: 'linked' picks right bird via AF and confirms sharp match
    rec_linked = lib.import_one(p)
    rec_linked.exif['af_point'] = dict(af_on_right)
    _make_engine(two_boxes).analyze(rec_linked, focus_mode='linked')
    assert rec_linked.birds[1]['is_camera_af_target'] is True
    assert rec_linked.birds[1]['af_fusion_state'] == 'linked_confirmed'
    assert '智能联动焦点' in rec_linked.score_source
    assert rec_linked.score == pytest.approx(rec_linked.birds[1]['score'])

    # Mode B: 'detected' completely ignores camera AF point!
    rec_det = lib.import_one(p)
    rec_det.exif['af_point'] = dict(af_on_right)
    _make_engine(two_boxes).analyze(rec_det, focus_mode='detected')
    assert all(b['is_camera_af_target'] is False for b in rec_det.birds)
    assert all(b['af_fusion_state'] == 'detected_only' for b in rec_det.birds)
    assert '视觉识别焦点' in rec_det.score_source

    # Mode C: 'camera_af' directly prioritizes camera AF point
    rec_af = lib.import_one(p)
    rec_af.exif['af_point'] = dict(af_on_right)
    _make_engine(two_boxes).analyze(rec_af, focus_mode='camera_af')
    assert rec_af.birds[1]['is_camera_af_target'] is True
    assert rec_af.birds[1]['af_fusion_state'] == 'camera_af_direct'
    assert '相机拍摄焦点优先' in rec_af.score_source

    # 3. Smart Linkage Advantage: AF box lags onto soft feathers while bird's eye is tack-sharp!
    lag_img = Image.new('RGB', (800, 500), (45, 65, 50))
    lag_draw = ImageDraw.Draw(lag_img)
    for y in range(130, 230, 4):
        lag_draw.line([(230, y), (330, y)], fill=(245, 245, 245), width=2)
    for x in range(230, 330, 4):
        lag_draw.line([(x, 130), (x, 230)], fill=(15, 15, 15), width=1)
    p_lag = tmp_path / 'lagged_af_bird.jpg'
    lag_img.save(p_lag, quality=95)

    single_box = [{'box': [200.0, 100.0, 600.0, 400.0], 'confidence': 0.95, 'category': 'bird', 'category_label': '鸟类'}]
    af_on_soft_belly = {'u': 520.0 / 800.0, 'v': 330.0 / 500.0, 'w': 0.08, 'h': 0.08, 'source': 'Sony 相机拍摄对焦点'}

    rec_lag_linked = lib.import_one(p_lag)
    rec_lag_linked.exif['af_point'] = dict(af_on_soft_belly)
    _make_engine(single_box).analyze(rec_lag_linked, focus_mode='linked')
    assert rec_lag_linked.birds[0]['af_fusion_state'] == 'linked_peak_refined'
    assert '联动峰值修正' in rec_lag_linked.score_source

    rec_lag_cam = lib.import_one(p_lag)
    rec_lag_cam.exif['af_point'] = dict(af_on_soft_belly)
    _make_engine(single_box).analyze(rec_lag_cam, focus_mode='camera_af')
    assert rec_lag_cam.birds[0]['af_fusion_state'] == 'camera_af_direct'
    assert rec_lag_linked.score > rec_lag_cam.score + 20.0

    # 4. Out-of-box camera AF (background hunt): 'linked' trusts bird, 'camera_af' obeys camera AF!
    af_on_blurry_bg = {'u': 0.08, 'v': 0.12, 'w': 0.06, 'h': 0.06, 'source': 'Sony 相机拍摄对焦点'}
    rec_bg_linked = lib.import_one(p_lag)
    rec_bg_linked.exif['af_point'] = dict(af_on_blurry_bg)
    _make_engine(single_box).analyze(rec_bg_linked, focus_mode='linked')
    assert '相机对焦点在主体外，已用识别焦点' in rec_bg_linked.score_source
    assert rec_bg_linked.score > 55.0

    rec_bg_cam = lib.import_one(p_lag)
    rec_bg_cam.exif['af_point'] = dict(af_on_blurry_bg)
    _make_engine(single_box).analyze(rec_bg_cam, focus_mode='camera_af')
    assert any(b.get('category') == 'camera_af' and b.get('is_camera_af_target') for b in rec_bg_cam.birds)
    assert rec_bg_cam.bird_count == 1
    assert rec_bg_cam.score < 20.0


def test_pre_recognition_dialog_region_search_and_focus_mode_override(tmp_path, monkeypatch):
    """Pre-recognition dialog provides region/place search box (no manual lat/lon) + focus mode selector."""
    from PySide6.QtWidgets import QApplication, QDialog
    from birdcull.app import Window
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'lake_bird.jpg'
    Image.new('RGB', (400, 300), (40, 90, 120)).save(p)

    cache = tmp_path / 'cache'
    win = Window(cache)
    win.location = {'region': '中国香港', 'place': '米埔', 'lat': 22.49, 'lon': 114.04, 'country_code': 'HK', 'source': '手动'}
    win.import_paths([p])
    wait(app, win)
    win.film.setCurrentRow(0)

    seen_calls: list[tuple[dict, str]] = []

    class CaptureEngine:
        device = 'cpu'
        def analyze(self, photo, sub_progress=None, focus_mode=None):
            seen_calls.append((dict(photo.location), str(focus_mode)))
            photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    win.engine = CaptureEngine()

    # Search for 青海湖 (no manual lat/lon input box!) + switch focus mode to 'linked' + save both as default
    def simulate_manual_region(self):
        assert not hasattr(self, 'coords')
        self.use_manual_loc.setChecked(True)
        self.location_search.set_query('青海湖')
        self.save_as_default_loc.setChecked(True)
        idx = self.focus_mode.findData('linked')
        self.focus_mode.setCurrentIndex(idx)
        self.save_default_focus.setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', simulate_manual_region)
    win.analyze('selected')
    wait(app, win)

    assert len(seen_calls) == 1
    loc_used, mode_used = seen_calls[0]
    assert loc_used['region'] == '中国大陆'
    assert loc_used['place'] == '青海湖'
    assert loc_used['country_code'] == 'CN'
    assert isinstance(loc_used['lat'], float) and 35.0 <= loc_used['lat'] <= 38.0
    assert mode_used == 'linked'
    assert win.current.location['place'] == '青海湖'
    assert win.location['place'] == '青海湖'
    assert win.focus_mode == 'linked'
    win.close()

    # Restart -> both newly saved default location & default focus mode persisted!
    win2 = Window(cache)
    assert win2.location['place'] == '青海湖'
    assert win2.focus_mode == 'linked'
    win2.close()


def test_ebird_api_client_geo_region_and_disk_cache(tmp_path, monkeypatch):
    """Verify Cornell Lab eBird API 2.0 client queries geo/region endpoints, caches 7d, and degrades cleanly offline."""
    import birdcull.ebird as ebird_mod

    requests_made: list[tuple[str, str]] = []

    class FakeResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode('utf-8')
        def read(self):
            return self._data
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=8.0):
        requests_made.append((req.full_url, req.get_header('X-ebirdapitoken')))
        return FakeResp([
            {'sciName': 'Anas zonorhyncha', 'comName': 'Eastern Spot-billed Duck'},
            {'sciName': 'Alcedo atthis', 'comName': 'Common Kingfisher'},
        ])

    monkeypatch.setattr(ebird_mod.urllib.request, 'urlopen', fake_urlopen)

    loc_geo = {'region': '中国大陆', 'place': '上海', 'lat': 31.23, 'lon': 121.47, 'country_code': 'CN'}
    species = ebird_mod.fetch_ebird_local_species('test-token-123', loc_geo, cache_dir=tmp_path)
    assert species == {'anas zonorhyncha', 'alcedo atthis'}
    assert len(requests_made) == 1
    assert '/data/obs/geo/recent' in requests_made[0][0]
    assert requests_made[0][1] == 'test-token-123'

    # Second call MUST hit the 7-day disk cache without making another network call!
    species_cached = ebird_mod.fetch_ebird_local_species('test-token-123', loc_geo, cache_dir=tmp_path)
    assert species_cached == {'anas zonorhyncha', 'alcedo atthis'}
    assert len(requests_made) == 1

    # Region-only query (no lat/lon) uses /data/obs/CN/recent
    loc_reg = {'region': '中国大陆', 'place': '北京', 'lat': None, 'lon': None, 'country_code': ''}
    species_reg = ebird_mod.fetch_ebird_local_species('test-token-123', loc_reg, cache_dir=tmp_path)
    assert species_reg == {'anas zonorhyncha', 'alcedo atthis'}
    assert '/data/obs/CN/recent' in requests_made[-1][0]

    # Network failure degrades gracefully to None without raising
    def fail_urlopen(req, timeout=8.0):
        raise OSError('offline')

    monkeypatch.setattr(ebird_mod.urllib.request, 'urlopen', fail_urlopen)
    loc_offline = {'region': '日本', 'place': '东京', 'lat': None, 'lon': None, 'country_code': 'JP'}
    assert ebird_mod.fetch_ebird_local_species('test-token-123', loc_offline, cache_dir=tmp_path) is None


# ---------------------------------------------------------------------------
# 10. v2.3 Features: Model Single-Load Reuse, Location Search Box (No Manual Lat/Lon),
#     IOC v15.2 Migratory Ranges & Square Bird Crop, FilmStrip Explorer / Open With
# ---------------------------------------------------------------------------

def test_v23_model_loaded_once_and_reused_across_settings_and_recognitions(tmp_path, monkeypatch):
    """Changing location/focus/grouping/options keeps the loaded AI engine resident; only model change reloads it."""
    from PySide6.QtWidgets import QApplication, QDialog
    from birdcull.app import Window
    from birdcull.ui.dialogs import AnalyzeConfirmDialog, Settings
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'shorebird.jpg'
    Image.new('RGB', (400, 300), (50, 90, 110)).save(p)

    win = Window(tmp_path / 'cache')
    win.import_paths([p])
    wait(app, win)
    win.film.setCurrentRow(0)

    updated_options: list[dict] = []
    analyze_calls: list[str] = []

    class ResidentFakeEngine:
        device = 'cuda:0'

        def update_options(self, **kwargs):
            updated_options.append(kwargs)

        def analyze(self, photo, sub_progress=None, focus_mode=None):
            analyze_calls.append(Path(photo.path).name)
            photo.ai_status = 'cuda:0 · 检出 1 只鸟 · 合焦清晰'

    eng = ResidentFakeEngine()
    win.engine = eng
    win._engine_sig = win._engine_signature()

    # Confirm dialog detects resident model and displays reuse hint
    confirm = AnalyzeConfirmDialog(win, '选中的', 1)
    assert '已常驻' in confirm.findChildren(type(win.title))[0].text()
    confirm.close()

    # 1. Open Settings and change location, focus mode, eBird key, min_area -> engine MUST stay resident!
    def change_non_model_settings(self):
        assert not hasattr(self, 'coords')
        self.location_search.set_query('盐城')
        self.focus_mode.setCurrentIndex(self.focus_mode.findData('linked'))
        self.ebird_api_key.setText('new-ebird-token')
        self.min_area.setValue(0.05)
        self.detect_non_bird.setChecked(False)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(Settings, 'exec', change_non_model_settings)
    win.settings()
    assert win.engine is eng
    assert win.location['region'] == '中国大陆'
    assert '盐城' in win.location['place']
    assert len(updated_options) >= 1
    assert updated_options[-1]['focus_mode'] == 'linked'
    assert updated_options[-1]['detect_non_bird'] is False

    # 2. Run analyze twice consecutively -> exact same engine object reused both times!
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)
    win.analyze('selected')
    wait(app, win)
    win.analyze('selected')
    wait(app, win)
    assert win.engine is eng
    assert len(analyze_calls) == 2

    # 3. Open Settings and actually switch classifier model -> engine MUST be cleared to load new model!
    def change_classifier_model(self):
        self.classifier.setText('imageomics/bioclip-2')
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(Settings, 'exec', change_classifier_model)
    win.settings()
    assert win.engine is None
    assert win.classifier == 'imageomics/bioclip-2'
    win.close()


def test_v23_location_search_catalog_ioc_migratory_ranges_and_square_crop():
    """Verify offline location search, IOC breeding+nonbreeding migratory ranges, and square bird crops."""
    from birdcull.birdid import _prepare_classifier_crop
    from birdcull.location import (
        location_to_species_realm,
        resolve_location_query,
        search_locations,
    )

    # 1. Offline location search (Chinese, English, pinyin, hotspots, countries, free text)
    yc_matches = search_locations('盐城')
    assert yc_matches and yc_matches[0]['region'] == '中国大陆' and yc_matches[0]['country_code'] == 'CN'

    yc_py = resolve_location_query('yancheng')
    assert yc_py['region'] == '中国大陆' and yc_py['country_code'] == 'CN'

    yc_custom = resolve_location_query('江苏省盐城市条子泥湿地')
    assert yc_custom['region'] == '中国大陆'
    assert yc_custom['place'] == '江苏省盐城市条子泥湿地'
    assert location_to_species_realm(yc_custom) == 'east_asia'

    tw = resolve_location_query('台北')
    assert tw['region'] == '中国台湾'
    assert location_to_species_realm(tw) == 'taiwan'

    jp = resolve_location_query('Japan')
    assert jp['region'] == '东亚（日韩等）' and jp['country_code'] == 'JP'
    assert location_to_species_realm(jp) == 'japan'

    uk = resolve_location_query('英国')
    assert uk['region'] == '欧洲' and uk['country_code'] == 'GB'
    assert location_to_species_realm(uk) == 'europe'

    cleared = resolve_location_query('')
    assert cleared['region'] == '未指定' and location_to_species_realm(cleared) == ''

    # 2. IOC v15.2 Breeding + Nonbreeding ranges: Yancheng coastal migrants MUST be in east_asia,
    #    while European/West-Siberian/Christmas-Island/Taiwan-endemic species must NOT pollute China mainland!
    for migrant in (
        'Pluvialis squatarola',      # 灰斑鸻 (Arctic breeder, worldwide coastal migrant!)
        'Tringa nebularia',          # 青脚鹬
        'Calidris alpina',           # 黑腹滨鹬
        'Anarhynchus alexandrinus',  # 环颈鸻
        'Saundersilarus saundersi',  # 黑嘴鸥
        'Platalea leucorodia',       # 白琵鹭
        'Grus japonensis',           # 丹顶鹤
    ):
        assert is_species_in_realm(migrant, 'east_asia') is True, f'{migrant} should be local in east_asia'

    for non_mainland in (
        'Lanius collurio',       # 红背伯劳 (Europe / West Siberia -> Africa)
        'Fregata andrewsi',      # 白腹军舰鸟 (Christmas Island / tropical SE Asia)
        'Staphida everetti',     # 栗顶凤鹛 (Borneo endemic — unlike S. castaniceps ssp. plumbeiceps in SW China)
        'Pyrrhula owstoni',      # 台湾灰头灰雀 (Taiwan island endemic)
    ):
        assert is_species_in_realm(non_mainland, 'east_asia') is False, f'{non_mainland} should NOT pollute east_asia'

    # Taiwan endemic IS recognized as local when shooting in Taiwan!
    assert is_species_in_realm('Pyrrhula owstoni', 'taiwan') is True

    # 3. Square context-preserving classifier crop (keeps full bird width+height for OpenCLIP CenterCrop!)
    full = Image.new('RGB', (1000, 700), (80, 100, 120))
    sq_mid = _prepare_classifier_crop(full, (300, 250, 500, 330))  # wide 200x80 shorebird
    assert sq_mid.width == sq_mid.height
    assert sq_mid.width >= 240  # wider than bird + context padding
    sq_mid.close()

    sq_edge = _prepare_classifier_crop(full, (0, 0, 90, 40))  # touching top-left corner
    assert sq_edge.width == sq_edge.height
    assert sq_edge.width >= 90
    sq_edge.close()
    full.close()


def test_v23_filmstrip_context_menu_and_os_open_commands(tmp_path, monkeypatch):
    """Candidate thumbnails expose right-click Explorer reveal & Open With actions with correct OS commands."""
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window
    from birdcull.os_open import (
        build_open_default_command,
        build_open_with_command,
        build_reveal_command,
    )
    from test_ui import wait

    # 1. Verify cross-platform OS command builders (Windows, macOS, Linux)
    win_path = Path('D:/Photos/Yancheng/DSC01554.ARW')
    assert build_reveal_command(win_path, 'win32') == ['explorer.exe', '/select,D:\\Photos\\Yancheng\\DSC01554.ARW']
    assert build_open_with_command(win_path, 'win32') == [
        'rundll32.exe', 'shell32.dll,OpenAs_RunDLL', 'D:\\Photos\\Yancheng\\DSC01554.ARW'
    ]
    assert build_reveal_command('/Users/me/DSC01554.ARW', 'darwin') == ['open', '-R', '/Users/me/DSC01554.ARW']
    assert build_open_with_command('/Users/me/DSC01554.ARW', 'darwin', '/Applications/Lightroom.app') == [
        'open', '-a', '/Applications/Lightroom.app', '/Users/me/DSC01554.ARW'
    ]
    assert build_open_default_command('/tmp/a.jpg', 'linux') == ['xdg-open', '/tmp/a.jpg']

    # 2. Verify FilmStrip context menu builds and triggers actions on the right-clicked photo
    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'DSC01554.jpg'
    Image.new('RGB', (400, 300), (60, 100, 90)).save(p)

    win = Window(tmp_path / 'cache')
    win.import_paths([p])
    wait(app, win)
    win.film.setCurrentRow(0)

    called: list[tuple[str, str]] = []
    monkeypatch.setattr('birdcull.ui.main_window.reveal_in_file_manager', lambda path: called.append(('reveal', str(path))))
    monkeypatch.setattr('birdcull.ui.main_window.open_with_default_app', lambda path: called.append(('default', str(path))))
    monkeypatch.setattr('birdcull.ui.main_window.open_with_dialog', lambda path, parent=None: called.append(('open_with', str(path))) or ['cmd'])

    menu = win._build_film_context_menu(win.current)
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert any('打开所在位置' in t or '访达' in t for t in texts)
    assert any('默认程序' in t for t in texts)
    assert any('打开方式' in t for t in texts)
    assert any('复制原文件路径' in t for t in texts)

    for act in menu.actions():
        t = act.text()
        if '打开所在位置' in t or '访达' in t:
            act.trigger()
        elif '默认程序' in t:
            act.trigger()
        elif '打开方式' in t:
            act.trigger()
        elif '复制原文件路径' in t:
            act.trigger()

    assert ('reveal', str(p.resolve())) in called
    assert ('default', str(p.resolve())) in called
    assert ('open_with', str(p.resolve())) in called
    assert QApplication.clipboard().text() == str(p.resolve())
    win.close()


def test_yolo_precision_kwargs_no_half_deprecation(monkeypatch):
    """Ensure YOLO predict() uses quantize=16 on modern Ultralytics CUDA and never triggers deprecated half warning."""
    import logging
    from types import SimpleNamespace
    from PIL import Image
    from birdcull.birdid import BirdAnalysisEngine, _ultralytics_cfg_keys, _yolo_precision_kwargs

    # 1. Pure unit matrix across devices and Ultralytics schema versions
    modern_keys = {'imgsz', 'conf', 'device', 'quantize'}
    legacy_keys = {'imgsz', 'conf', 'device', 'half'}

    assert _yolo_precision_kwargs('cpu', cfg_keys=modern_keys) == {}
    assert _yolo_precision_kwargs('mps', cfg_keys=modern_keys) == {}
    assert _yolo_precision_kwargs('cpu', cfg_keys=legacy_keys) == {}
    assert _yolo_precision_kwargs('mps', cfg_keys=legacy_keys) == {}
    assert _yolo_precision_kwargs('cuda:0', cfg_keys=modern_keys) == {'quantize': 16}
    assert _yolo_precision_kwargs('cuda:0', cfg_keys=legacy_keys) == {'half': True}
    assert _yolo_precision_kwargs('cuda:0', cfg_keys=set()) == {'quantize': 16}

    # 2. Verify BirdAnalysisEngine.predict_boxes forwards exact precision kwargs
    recorded: list[dict] = []

    class FakeDetector:
        def predict(self, crops, **kwargs):
            recorded.append(dict(kwargs))
            return [SimpleNamespace(boxes=None, masks=None) for _ in crops]

    engine = BirdAnalysisEngine.__new__(BirdAnalysisEngine)
    engine.detector = FakeDetector()
    engine.class_names = {14: 'bird'}
    engine.bird_classes = [14]
    engine.min_area = 0.002

    img = Image.new('RGB', (640, 480), (80, 120, 90))

    monkeypatch.setattr('birdcull.birdid._ultralytics_cfg_keys', lambda: set(modern_keys))
    engine.device = 'cpu'
    engine.predict_boxes(img, classes=[14], conf=0.35)
    assert 'half' not in recorded[-1]
    assert 'quantize' not in recorded[-1]

    engine.device = 'cuda:0'
    engine.predict_boxes(img, classes=[14], conf=0.35)
    assert 'half' not in recorded[-1]
    assert recorded[-1].get('quantize') == 16

    monkeypatch.setattr('birdcull.birdid._ultralytics_cfg_keys', lambda: set(legacy_keys))
    engine.device = 'cuda:0'
    engine.predict_boxes(img, classes=[14], conf=0.35)
    assert recorded[-1].get('half') is True
    assert 'quantize' not in recorded[-1]

    # 3. When real ultralytics is installed (e.g. Windows CI), validate against real get_cfg with zero warnings
    monkeypatch.undo()
    try:
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import LOGGER
    except ImportError:
        return

    keys = _ultralytics_cfg_keys()
    assert keys, 'Expected non-empty Ultralytics DEFAULT_CFG keys'

    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _CaptureHandler()
    LOGGER.addHandler(handler)
    try:
        for dev in ('cpu', 'cuda:0'):
            kw = _yolo_precision_kwargs(dev)
            cfg = get_cfg(overrides={'imgsz': 960, 'conf': 0.35, 'verbose': False, **kw})
            if dev == 'cuda:0' and 'quantize' in keys:
                assert kw == {'quantize': 16}
                assert getattr(cfg, 'quantize', None) == 16
            elif dev == 'cpu':
                assert kw == {}
    finally:
        LOGGER.removeHandler(handler)

    assert not any("'half' is deprecated" in msg for msg in records), f'Unexpected deprecation warning: {records}'


def test_v24_import_and_analyze_pipeline(tmp_path, monkeypatch):
    """Import & Analyze must seamlessly import photos and immediately launch analysis without a second click."""
    from PySide6.QtWidgets import QApplication, QDialog
    from test_ui import wait
    import birdcull.birdid as birdid_mod
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    folder = tmp_path / 'shoot'
    folder.mkdir()
    for i in range(2):
        Image.new('RGB', (500, 350), (40 + i * 25, 110, 70)).save(folder / f'BIRD_{i}.jpg')

    init_calls: list[dict] = []
    analyze_calls: list[tuple[str, bool]] = []

    class FakeEngine:
        def __init__(self, **kwargs):
            init_calls.append(dict(kwargs))
            self.device = 'cpu'
            self.classifier_loaded = kwargs.get('load_classifier', True)

        def update_options(self, **kwargs):
            pass

        def analyze(self, photo, sub_progress=None, focus_mode=None, classify_species=True):
            analyze_calls.append((Path(photo.path).name, bool(classify_species)))
            photo.score = 88.0
            photo.focus_status = '合焦清晰'
            photo.birds = [
                {
                    'box': [50.0, 50.0, 200.0, 200.0],
                    'category': 'bird',
                    'species': '麻雀 / Eurasian Tree Sparrow' if classify_species else '鸟类（仅测焦，未辨种）',
                    'score': 88.0,
                    'focus_status': '合焦清晰',
                    'candidates': [],
                }
            ]
            photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰' if classify_species else 'cpu · 仅测焦 · 检出 1 只鸟 · 合焦清晰'

    monkeypatch.setattr(birdid_mod, 'BirdAnalysisEngine', FakeEngine)
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)

    win = Window(tmp_path / 'cache')
    win.import_and_analyze_paths(folder, focus_only=False)
    wait(app, win)

    assert len(win.photos) == 2
    assert len(analyze_calls) == 2
    assert all(cls_flag is True for _, cls_flag in analyze_calls)
    assert all(p.score == 88.0 for p in win.photos)

    # Second batch using focus-only Import & Analyze on a new file
    extra = tmp_path / 'extra.jpg'
    Image.new('RGB', (500, 350), (90, 90, 90)).save(extra)
    analyze_calls.clear()
    win.engine = None
    win._engine_sig = None
    win._engine_det_sig = None
    init_calls.clear()

    win.import_and_analyze_paths([extra], focus_only=True)
    wait(app, win)
    assert len(win.photos) == 3
    assert init_calls and init_calls[0].get('load_classifier') is False
    assert analyze_calls == [('extra.jpg', False)]
    win.close()


def test_v24_provincial_catalog_and_online_location_search(monkeypatch):
    """Offline catalog should standardize to complete global countries + provincial level, with online county/wetland search."""
    from PySide6.QtWidgets import QApplication
    from birdcull.location import (
        LOCATION_CATALOG,
        location_to_species_realm,
        search_locations,
        search_locations_online,
    )
    from birdcull.ui.dialogs import LocationSearchWidget

    # 1. Verify complete 34 Chinese provincial divisions in offline catalog
    displays = [item['display'] for item in LOCATION_CATALOG]
    for prov in (
        '北京市', '天津市', '上海市', '重庆市',
        '河北省', '山西省', '内蒙古自治区', '辽宁省', '吉林省', '黑龙江省',
        '江苏省', '浙江省', '安徽省', '福建省', '江西省', '山东省',
        '河南省', '湖北省', '湖南省', '广东省', '广西壮族自治区', '海南省',
        '四川省', '贵州省', '云南省', '西藏自治区', '陕西省', '甘肃省',
        '青海省', '宁夏回族自治区', '新疆维吾尔自治区',
        '中国香港', '中国澳门', '中国台湾',
    ):
        assert any(prov in d for d in displays), f'Missing Chinese province/SAR in LOCATION_CATALOG: {prov}'

    # Global states/provinces also available
    assert search_locations('北海道')[0]['country_code'] == 'JP'
    assert search_locations('加利福尼亚')[0]['country_code'] == 'US'
    assert search_locations('新南威尔士')[0]['country_code'] == 'AU'

    # 2. Online search via Open-Meteo Geocoding (county/district level with coordinates)
    def fake_open_meteo(url, timeout):
        assert 'open-meteo.com' in url
        return {
            'results': [
                {
                    'name': '东台市',
                    'admin1': '江苏省',
                    'admin2': '盐城市',
                    'country': '中国',
                    'country_code': 'CN',
                    'latitude': 32.8529,
                    'longitude': 120.3137,
                }
            ]
        }

    online = search_locations_online('东台市', fetcher=fake_open_meteo)
    assert len(online) == 1
    assert online[0]['region'] == '中国大陆'
    assert online[0]['country_code'] == 'CN'
    assert '东台市' in online[0]['place']
    assert abs(online[0]['lat'] - 32.8529) < 1e-3
    assert online[0]['source'] == '在线搜索'
    assert location_to_species_realm(online[0]) == 'east_asia'

    # 3. Nominatim fallback when Open-Meteo returns empty (e.g. wetland / national park)
    def fake_nominatim_fallback(url, timeout):
        if 'open-meteo.com' in url:
            return {'results': []}
        assert 'nominatim.openstreetmap.org' in url
        return [
            {
                'name': '条子泥湿地',
                'lat': '32.752',
                'lon': '120.941',
                'address': {
                    'country_code': 'cn',
                    'country': '中国',
                    'state': '江苏省',
                    'city': '盐城市',
                },
            }
        ]

    wetland = search_locations_online('条子泥湿地', fetcher=fake_nominatim_fallback)
    assert len(wetland) == 1
    assert wetland[0]['region'] == '中国大陆'
    assert '条子泥湿地' in wetland[0]['place']
    assert abs(wetland[0]['lat'] - 32.752) < 1e-3

    # 4. LocationSearchWidget preserves exact online coordinates when picking an online suggestion
    app = QApplication.instance() or QApplication([])
    widget = LocationSearchWidget()
    entry = online[0]
    widget._online_entries[entry['display']] = entry
    widget.search_input.setText(entry['display'])
    payload = widget.location_payload()
    assert payload['source'] == '在线搜索'
    assert abs(payload['lat'] - 32.8529) < 1e-3
    assert abs(payload['lon'] - 120.3137) < 1e-3
    widget.close()


def test_v24_same_day_recognition_and_same_day_location_and_date_filter(tmp_path, monkeypatch):
    """Support one-click same-day recognition, same-day batch location setting, and date filtering."""
    from datetime import datetime
    from PySide6.QtWidgets import QApplication, QDialog
    from test_ui import wait
    import birdcull.birdid as birdid_mod
    from birdcull.ui.dialogs import AnalyzeConfirmDialog, SetLocationDialog
    from birdcull.ui.main_window import Window, photo_date_key

    app = QApplication.instance() or QApplication([])
    p_d1_a = tmp_path / 'day1_a.jpg'
    p_d1_b = tmp_path / 'day1_b.jpg'
    p_d2_a = tmp_path / 'day2_a.jpg'
    for p in (p_d1_a, p_d1_b, p_d2_a):
        Image.new('RGB', (400, 300), (60, 100, 80)).save(p)

    win = Window(tmp_path / 'cache')
    win.import_paths([p_d1_a, p_d1_b, p_d2_a])
    wait(app, win)

    # Set distinct capture dates on the photos
    ts_day1 = datetime(2025, 11, 10, 8, 30, 0).timestamp()
    ts_day2 = datetime(2025, 11, 12, 9, 15, 0).timestamp()
    for p in win.photos:
        name = Path(p.path).name
        p.timestamp = ts_day1 if name.startswith('day1_') else ts_day2
    win.persist()
    win.refresh_groups()

    assert dict(win.available_dates()) == {'2025-11-10': 2, '2025-11-12': 1}
    assert len(win.photos_on_date('2025-11-10')) == 2
    assert len(win.photos_on_date('2025-11-12')) == 1

    # Date filter restricts visible_photos cleanly
    idx = win.date_filter.findData('2025-11-10')
    assert idx > 0
    win.date_filter.setCurrentIndex(idx)
    assert len(win.visible_photos()) == 2
    assert all(photo_date_key(p) == '2025-11-10' for p in win.visible_photos())
    win.date_filter.setCurrentIndex(0)  # reset to all dates
    assert len(win.visible_photos()) == 3

    # 1. One-click same-day recognition analyzes ONLY 2025-11-10 photos
    analyzed_names: list[str] = []

    class FakeEngine:
        def __init__(self, **kwargs):
            self.device = 'cpu'
            self.classifier_loaded = True

        def update_options(self, **kwargs):
            pass

        def analyze(self, photo, sub_progress=None, focus_mode=None, classify_species=True):
            analyzed_names.append(Path(photo.path).name)
            photo.score = 76.0
            photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    monkeypatch.setattr(birdid_mod, 'BirdAnalysisEngine', FakeEngine)
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)

    win.analyze('same_day', date_str='2025-11-10')
    wait(app, win)
    assert sorted(analyzed_names) == ['day1_a.jpg', 'day1_b.jpg']

    # 2. Same-day batch location via SetLocationDialog updates ONLY 2025-11-10 photos
    day1_photo = next(p for p in win.photos if Path(p.path).name == 'day1_a.jpg')
    day2_photo = next(p for p in win.photos if Path(p.path).name == 'day2_a.jpg')

    def pick_yunnan_same_day(self):
        assert self.selected_scope() == 'same_day'
        self.location_search.set_query('云南省')
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SetLocationDialog, 'exec', pick_yunnan_same_day)
    win.open_set_location_dialog('same_day', anchor_photo=day1_photo)

    for p in win.photos_on_date('2025-11-10'):
        assert p.location['region'] == '中国大陆'
        assert '云南' in p.location['place']
    assert '云南' not in day2_photo.location.get('place', '')

    # 3. Context menu exposes same-day recognition & same-day location
    menu = win._build_film_context_menu(day1_photo)
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert any('同一天全部照片' in t and '2025-11-10' in t for t in texts)
    assert any('当天全部照片设为同一地点' in t and '2025-11-10' in t for t in texts)
    win.close()


def test_v24_location_change_reranks_species_without_calling_model(tmp_path):
    """Changing location on an already-recognized photo must instantly re-rank birds from cached logits with ZERO model call."""
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.bioclip import rerank_zeroshot_from_cache
    from birdcull.birdid import rerank_photo_for_location
    from birdcull.location import resolve_location_query
    from birdcull.ui.main_window import Window

    # Two visually close bullfinches: Pyrrhula owstoni (Taiwan endemic) slightly ahead in raw visual score,
    # vs Pyrrhula pyrrhula (East Asia / Europe).
    raw_cache = {
        'version': 1,
        'score_type': 'zeroshot',
        'raw_std': 1.8,
        'tail_lse': 9.5,
        'entries': [
            ['Pyrrhula owstoni', 14.08],
            ['Pyrrhula pyrrhula', 14.00],
            ['Passer montanus', 11.20],
        ],
    }

    # Taiwan -> Pyrrhula owstoni boosted as local #1
    tw_cands = rerank_zeroshot_from_cache(raw_cache, realm='taiwan', use_regional_prior=True)
    assert tw_cands[0]['scientific'] == 'Pyrrhula owstoni'
    assert tw_cands[0]['regional_boost'] is True

    # China mainland (east_asia) -> Pyrrhula pyrrhula & Passer montanus (both local >= 1%) come BEFORE non-local Taiwan endemic!
    cn_cands = rerank_zeroshot_from_cache(raw_cache, realm='east_asia', use_regional_prior=True)
    assert cn_cands[0]['scientific'] == 'Pyrrhula pyrrhula'
    assert cn_cands[0]['regional_boost'] is True
    assert cn_cands[1]['scientific'] == 'Passer montanus'
    assert cn_cands[1]['regional_boost'] is True
    assert cn_cands[2]['scientific'] == 'Pyrrhula owstoni'
    assert cn_cands[2]['regional_boost'] is False
    assert cn_cands[2]['non_local_suspect'] is True

    # Cleared location (global) -> no regional boost, pure visual order restored
    global_cands = rerank_zeroshot_from_cache(raw_cache, realm='', use_regional_prior=True)
    assert global_cands[0]['scientific'] == 'Pyrrhula owstoni'
    assert all(not c['regional_boost'] for c in global_cands)

    # Full Window integration with win.engine = None (proves zero AI model load or inference!)
    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'bullfinch.jpg'
    Image.new('RGB', (400, 300), (70, 90, 80)).save(p)
    win = Window(tmp_path / 'cache')
    win.import_paths([p])
    wait(app, win)
    assert win.engine is None

    photo = win.photos[0]
    photo.birds = [
        {
            'box': [40.0, 40.0, 220.0, 220.0],
            'category': 'bird',
            'species': tw_cands[0]['name'],
            'score': 90.0,
            'focus_status': '合焦清晰',
            'candidates': tw_cands,
            'raw_logits_cache': raw_cache,
        }
    ]
    photo.ai_status = 'cuda:0 · 检出 1 只鸟 · 合焦清晰'
    photo.location = resolve_location_query('中国台湾')

    stats = win.set_location_for_targets([photo], resolve_location_query('江苏省'), scope_label='所选')
    assert win.engine is None  # ZERO model loaded!
    assert stats['reranked'] == 1
    assert photo.birds[0]['candidates'][0]['scientific'] == 'Pyrrhula pyrrhula'
    assert photo.birds[0]['candidates'][0]['regional_boost'] is True
    assert photo.birds[0]['candidates'][1]['scientific'] == 'Passer montanus'
    assert photo.birds[0]['candidates'][1]['regional_boost'] is True
    assert photo.birds[0]['candidates'][2]['scientific'] == 'Pyrrhula owstoni'
    assert photo.birds[0]['candidates'][2]['regional_boost'] is False
    assert '无需重新调用模型' in win.statusBar().currentMessage()

    # Also test legacy bird record without raw_logits_cache refreshes local tags & local-first order cleanly
    legacy_photo = photo
    legacy_photo.birds[0].pop('raw_logits_cache')
    legacy_stats = rerank_photo_for_location(legacy_photo, resolve_location_query('中国台湾'))
    assert legacy_stats['legacy_updated'] == 1
    assert legacy_photo.birds[0]['candidates'][0]['regional_boost'] is True
    assert any(
        c['scientific'] == 'Pyrrhula owstoni' and c['regional_boost'] is True
        for c in legacy_photo.birds[0]['candidates'][:2]
    )
    assert legacy_photo.birds[0]['candidates'][-1]['scientific'] == 'Pyrrhula pyrrhula'
    assert legacy_photo.birds[0]['candidates'][-1]['regional_boost'] is False
    win.close()


def test_v24_fast_focus_only_mode_skips_classifier_and_upgrades_in_place(tmp_path, monkeypatch):
    """Focus-only mode must skip BioCLIP loading & species classification, preserve prior species, and upgrade in-place."""
    from PySide6.QtWidgets import QApplication, QDialog
    from test_ui import wait
    import birdcull.birdid as birdid_mod
    from birdcull.birdid import BirdAnalysisEngine
    from birdcull.catalog import Library
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
    from birdcull.ui.main_window import Window

    # 1. Engine-level test: classify_species=False NEVER calls self.classify()
    img_path = tmp_path / 'sharp_bird.jpg'
    base = Image.new('RGB', (480, 360), (40, 40, 40))
    # High-contrast bird texture in center box
    for y in range(100, 260, 2):
        for x in range(140, 340, 2):
            base.putpixel((x, y), (235, 235, 235))
    base.save(img_path)

    lib = Library(tmp_path / 'lib_cache')
    rec = lib.import_one(img_path)

    classify_calls = 0

    class MockFocusEngine(BirdAnalysisEngine):
        def __init__(self):
            self.device = 'cpu'
            self.min_area = 0.0003
            self.detect_non_bird = False
            self.use_regional_prior = True
            self.multi_bird_policy = 'primary'
            self.focus_mode = 'detected'
            self.use_camera_af = False
            self.api_provider = None
            self.bird_classes = [14]
            self.classifier_loaded = False

        def predict_boxes(self, image, classes=None, conf=0.35):
            return [{'box': [140.0, 100.0, 340.0, 260.0], 'confidence': 0.92, 'category': 'bird', 'category_label': '鸟类'}]

        def classify(self, crop, location=None):
            nonlocal classify_calls
            classify_calls += 1
            return [{'scientific': 'Passer montanus', 'name': '麻雀 / Eurasian Tree Sparrow', 'confidence': 0.95, 'score_type': 'zeroshot', 'uncalibrated': True}]

    eng = MockFocusEngine()
    eng.analyze(rec, classify_species=False)
    assert classify_calls == 0
    assert rec.score > 0
    assert rec.bird_count == 1
    assert '未辨种' in rec.birds[0]['species']
    assert '仅测焦' in rec.ai_status

    # Now classify full -> species populated
    eng.analyze(rec, classify_species=True)
    assert classify_calls == 1
    assert '麻雀' in rec.birds[0]['species']

    # Re-running focus-only preserves already-identified species on overlapping box!
    eng.analyze(rec, classify_species=False)
    assert classify_calls == 1  # Still NOT called again!
    assert '麻雀' in rec.birds[0]['species']

    # 2. UI lifecycle test: focus-only initializes with load_classifier=False, then full mode upgrades in-place!
    app = QApplication.instance() or QApplication([])
    events: list[str] = []

    class LifecycleEngine:
        def __init__(self, **kwargs):
            self.device = 'cpu'
            self.classifier_loaded = bool(kwargs.get('load_classifier', True))
            events.append(f'init:load_cls={self.classifier_loaded}')

        def ensure_classifier_loaded(self, progress=None):
            self.classifier_loaded = True
            events.append('upgrade_classifier')

        def update_options(self, **kwargs):
            pass

        def analyze(self, photo, sub_progress=None, focus_mode=None, classify_species=True):
            events.append(f'analyze:cls={classify_species}')
            photo.score = 85.0
            photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰' if classify_species else 'cpu · 仅测焦 · 检出 1 只鸟 · 合焦清晰'

    monkeypatch.setattr(birdid_mod, 'BirdAnalysisEngine', LifecycleEngine)
    monkeypatch.setattr(AnalyzeConfirmDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)

    win = Window(tmp_path / 'ui_cache')
    win.import_paths([img_path])
    wait(app, win)
    win.film.setCurrentRow(0)

    win.analyze('selected', focus_only=True)
    wait(app, win)
    first_engine = win.engine
    assert events == ['init:load_cls=False', 'analyze:cls=False']

    # Next: full bird ID upgrades the SAME engine in-place without reloading YOLO!
    win.analyze('selected', focus_only=False)
    wait(app, win)
    assert win.engine is first_engine
    assert events == ['init:load_cls=False', 'analyze:cls=False', 'upgrade_classifier', 'analyze:cls=True']
    win.close()


# ---------------------------------------------------------------------------
# 16. v2.4.1 Focus Optical Calibration (Crete Re-Blur) & Strict IOC Ranges
# ---------------------------------------------------------------------------

def _synthetic_bird_crop(
    size: int = 320,
    contrast: float = 1.0,
    blur_r: float = 0.0,
    iso_sigma: float = 0.0,
    motion_px: int = 0,
    soft_body: bool = False,
    clumpy_nr: bool = False,
) -> Image.Image:
    rng = np.random.default_rng(42)
    base = np.full((size, size), 115.0, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.55
    body = ((xx - cx) / (size * 0.30)) ** 2 + ((yy - cy) / (size * 0.24)) ** 2 <= 1.0
    feathers = (
        26.0 * np.sin(xx * 0.45 + 0.15 * yy) * np.cos(yy * 0.35)
        + 18.0 * np.sin(xx * 1.15 - yy * 0.8)
    )
    base[body] = 110.0 + contrast * feathers[body]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), 'L').convert('RGB')
    if soft_body:
        img = img.filter(ImageFilter.GaussianBlur(3.0))
    head = Image.new('RGB', (size, size), (0, 0, 0))
    hmask = Image.new('L', (size, size), 0)
    hd = ImageDraw.Draw(head)
    md = ImageDraw.Draw(hmask)
    ex, ey = int(size * 0.36), int(size * 0.36)
    hi = int(115 + 110 * contrast)
    lo = int(115 - 95 * contrast)
    md.ellipse((ex - 36, ey - 32, ex + 44, ey + 32), fill=255)
    hd.ellipse((ex - 36, ey - 32, ex + 44, ey + 32), fill=(int(115 + 25 * contrast),) * 3)
    for k in range(-28, 28, 4):
        hd.line([(ex - 30, ey + k), (ex + 36, ey + k + 2)], fill=(hi, hi, hi), width=1)
    hd.ellipse((ex - 11, ey - 11, ex + 11, ey + 11), fill=(lo, lo, lo), outline=(hi, hi, hi), width=2)
    hd.ellipse((ex - 4, ey - 5, ex, ey - 1), fill=(min(255, hi + 15),) * 3)
    img.paste(head, (0, 0), hmask)
    if blur_r > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur_r))
    if motion_px > 0:
        arr = np.asarray(img, dtype=np.float32)
        acc = np.zeros_like(arr)
        for k in range(motion_px):
            acc += np.roll(arr, k - motion_px // 2, axis=1)
        img = Image.fromarray(np.clip(acc / motion_px, 0, 255).astype(np.uint8))
    if iso_sigma > 0:
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, iso_sigma, arr.shape).astype(np.float32)
        if clumpy_nr:
            n_img = Image.fromarray(np.clip(noise + 128, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(0.85)
            )
            noise = (np.asarray(n_img, dtype=np.float32) - 128.0) * 1.65
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return img


def test_v241_crete_focus_engine_noise_contrast_and_bleed_resilience():
    """Verify v2.4.1 focus precision fixes: high-ISO OOF rejection, low-contrast/RAW fairness, motion penalty, mask bleed."""
    # 1. Sharp variants (normal, RAW unsharpened, low-contrast overcast, f/2.8 soft body, sharp ISO 6400/12800)
    tack_sharp = assess_subject_focus(_synthetic_bird_crop(blur_r=0.0))
    raw_sharp = assess_subject_focus(_synthetic_bird_crop(blur_r=0.5))
    overcast_low_c = assess_subject_focus(_synthetic_bird_crop(contrast=0.35, blur_r=0.3))
    shallow_dof_eye = assess_subject_focus(_synthetic_bird_crop(soft_body=True, blur_r=0.0))
    sharp_iso6400 = assess_subject_focus(_synthetic_bird_crop(blur_r=0.3, iso_sigma=9.0))
    sharp_iso12800 = assess_subject_focus(_synthetic_bird_crop(blur_r=0.3, iso_sigma=15.0))

    for label, res in (
        ('tack_sharp', tack_sharp),
        ('raw_sharp', raw_sharp),
        ('overcast_low_c', overcast_low_c),
        ('shallow_dof_eye', shallow_dof_eye),
        ('sharp_iso6400', sharp_iso6400),
        ('sharp_iso12800', sharp_iso12800),
    ):
        assert res['score'] >= 68.0, f'{label} should be 合焦清晰, got {res}'
        assert res['focus_status'] == '合焦清晰', f'{label} got {res}'

    # 2. Monotonic blur degradation (including high-contrast blurry subjects!)
    soft_14 = assess_subject_focus(_synthetic_bird_crop(blur_r=1.4))
    soft_22 = assess_subject_focus(_synthetic_bird_crop(blur_r=2.2))
    blur_32_hic = assess_subject_focus(_synthetic_bird_crop(contrast=1.2, blur_r=3.2))
    assert tack_sharp['score'] > soft_14['score'] > soft_22['score'] > blur_32_hic['score']
    assert blur_32_hic['score'] < 26.0

    # 3. High-ISO out-of-focus photos & clumpy JPEG NR MUST score severe blur, NEVER 合焦清晰!
    oof_iso6400 = assess_subject_focus(_synthetic_bird_crop(blur_r=5.0, iso_sigma=9.0))
    oof_iso12800 = assess_subject_focus(_synthetic_bird_crop(blur_r=7.0, iso_sigma=15.0))
    oof_clumpy_nr = assess_subject_focus(_synthetic_bird_crop(blur_r=5.0, iso_sigma=9.0, clumpy_nr=True))
    flat_iso12800 = assess_subject_focus(
        Image.fromarray(
            np.clip(120.0 + np.random.default_rng(1).normal(0, 15, (320, 320, 3)), 0, 255).astype(np.uint8)
        )
    )
    for label, res in (
        ('oof_iso6400', oof_iso6400),
        ('oof_iso12800', oof_iso12800),
        ('oof_clumpy_nr', oof_clumpy_nr),
        ('flat_iso12800', flat_iso12800),
    ):
        assert res['score'] < 20.0, f'{label} leaked high-ISO noise as sharpness: {res}'
        assert res['focus_status'] == '严重虚焦', f'{label} got {res}'

    # 4. Panning motion blur drops cleanly below tack-sharp
    pan_blur = assess_subject_focus(_synthetic_bird_crop(motion_px=11))
    assert pan_blur['score'] < tack_sharp['score'] - 25.0

    # 5. Proportional polygon erosion strips over-segmented YOLO mask bleeding onto razor-sharp reeds
    bleed_img = _synthetic_bird_crop(size=500, blur_r=4.5)
    bd = ImageDraw.Draw(bleed_img)
    for x in range(0, 500, 5):
        if x < 98 or x > 402:
            bd.line([(x, 0), (x, 500)], fill=(245, 245, 245), width=2)
    overseg_poly = [(95, 95), (405, 95), (405, 405), (95, 405)]
    bleed_res = assess_subject_focus(bleed_img, polygon=overseg_poly)
    assert bleed_res['score'] < 20.0, f'Sharp background reeds leaked through polygon edge: {bleed_res}'


def test_v241_strict_ioc_species_ranges_exclude_overseas_intruders():
    """Verify rebuilt IOC v15.2 species+subspecies ranges reject Arabian/African/European/Taiwan/Japan-only intruders in China Mainland."""
    from birdcull.location import location_to_species_realm, resolve_location_query

    # 1. Overseas endemics that previously leaked into China Mainland ('east_asia' -> 'cn') MUST be False!
    overseas_intruders = (
        # Middle East / Arabia / Socotra
        'Bubo milesi', 'Merops cyanophrys', 'Oenanthe lugentoides', 'Passer euchlorus',
        'Rhynchostruthus percivali', 'Argya squamiceps', 'Ammoperdix heyi', 'Incana incana',
        'Phalacrocorax nigrogularis', 'Strix butleri', 'Strix hadorami', 'Sitta tephronota',
        'Acrocephalus griseldis', 'Sterna repressa', 'Caprimulgus mahrattensis',
        # Europe / Corsica / W Palearctic
        'Sitta whiteheadi', 'Ardeola ralloides', 'Curruca balearica', 'Curruca melanothorax',
        'Saxicola rubetra', 'Turdus pilaris', 'Strix aluco', 'Erithacus rubecula',
        # Africa
        'Anhinga rufa', 'Fringilla spodiogenys', 'Acrocephalus baeticatus',
        'Streptopelia lugens', 'Streptopelia semitorquata', 'Tyto alba',
        # Taiwan-only endemics
        'Pyrrhula owstoni', 'Carpodacus formosanus', 'Brachypteryx goodfellowi',
        'Urocissa caerulea', 'Lophura swinhoii', 'Syrmaticus mikado', 'Treron formosae',
        # Japan / Okinawa / Ryukyu / Izu-only endemics
        'Gallirallus okinawae', 'Dendrocopos noguchii', 'Picus awokera', 'Pericrocotus tegimae',
        'Turdus celaenops', 'Motacilla grandis', 'Scolopax mira', 'Sittiparus olivaceus',
        'Sittiparus owstoni', 'Syrmaticus soemmerringii', 'Zoothera major', 'Prunella rubida',
        # SE Asia / Philippines / Arctic pelagic / Americas / Oceania
        'Cacatua haematuropygia', 'Fregata andrewsi', 'Hemicircus canente', 'Zosterops meyeni',
        'Calidris pusilla', 'Somateria fischeri', 'Uria aalge', 'Urile urile',
        'Xema sabini', 'Stercorarius maccormicki',
    )
    for sci in overseas_intruders:
        assert is_species_in_realm(sci, 'east_asia') is False, f'{sci} falsely marked local in China Mainland!'

    # 2. Taiwan & Japan endemics MUST still be local in their own realms!
    for tw_sp in ('Pyrrhula owstoni', 'Carpodacus formosanus', 'Urocissa caerulea', 'Lophura swinhoii'):
        assert is_species_in_realm(tw_sp, 'taiwan') is True, f'{tw_sp} should be local in taiwan'
    for jp_sp in ('Gallirallus okinawae', 'Picus awokera', 'Turdus celaenops', 'Motacilla grandis'):
        assert is_species_in_realm(jp_sp, 'japan') is True, f'{jp_sp} should be local in japan'
    for me_sp in ('Bubo milesi', 'Merops cyanophrys', 'Oenanthe lugentoides', 'Strix butleri'):
        assert is_species_in_realm(me_sp, 'middle_east') is True, f'{me_sp} should be local in middle_east'

    # 3. Genuine China Mainland residents, migrants, subspecies-recovered birds, and OpenFauna synonyms MUST be True!
    china_locals = (
        'Anas platyrhynchos', 'Anser indicus', 'Tadorna ferruginea', 'Cygnus olor', 'Cygnus columbianus',
        'Ardea intermedia', 'Egretta garzetta', 'Grus japonensis', 'Grus grus',
        'Aquila chrysaetos', 'Circus cyaneus', 'Gyps himalayensis', 'Asio otus',
        'Pluvialis squatarola', 'Tringa nebularia', 'Tringa guttifer', 'Saundersilarus saundersi',
        'Passer montanus', 'Pica serica', 'Pica pica', 'Parus minor', 'Parus major',
        'Aegithalos caudatus', 'Anthus spinoletta', 'Turdus eunomus', 'Tarsiger cyanurus',
        'Saxicola stejnegeri', 'Charadrius mongolus', 'Apus salimalii', 'Phylloscopus occisinensis',
    )
    for sci in china_locals:
        assert is_species_in_realm(sci, 'east_asia') is True, f'{sci} missing from China Mainland!'

    # 4. Korea & Middle East location queries resolve to dedicated realms
    kr = resolve_location_query('韩国')
    assert location_to_species_realm(kr) == 'korea'
    assert location_to_species_realm({'region': '其他', 'place': 'Dubai', 'country_code': 'AE'}) == 'middle_east'


# ---------------------------------------------------------------------------
# 17. v2.5.0 Features: Local-First & Mandatory Non-Local 疑似 + Manual Species Picker,
#     Click Bird Box -> Jump List, Date Filter Sidebar Fix, BirdTrace ONNX, Species Search
# ---------------------------------------------------------------------------

def test_v25_local_first_priority_non_local_suspect_and_manual_species_picker(tmp_path, monkeypatch):
    """Strongly prefer local species, always mark non-local top predictions 疑似, and support manual species picking."""
    from PySide6.QtWidgets import QApplication, QDialog
    from test_ui import wait
    from birdcull.bioclip import rerank_zeroshot_from_cache
    from birdcull.birdid import _decide_species_label, rerank_photo_for_location
    from birdcull.location import resolve_location_query
    from birdcull.ui.dialogs import SpeciesPickerDialog
    from birdcull.ui.main_window import Window

    # 1. Strong local-first prior: local Passer montanus overcomes a +1.0 visual logit lead by Arabian Passer euchlorus
    close_cache = {
        'version': 1,
        'score_type': 'zeroshot',
        'raw_std': 1.8,
        'tail_lse': 9.0,
        'entries': [
            ['Passer euchlorus', 15.0],  # Middle East only
            ['Passer montanus', 14.0],   # China Mainland local
            ['Alcedo atthis', 10.5],
        ],
    }
    cn_cands = rerank_zeroshot_from_cache(close_cache, realm='east_asia', use_regional_prior=True)
    assert cn_cands[0]['scientific'] == 'Passer montanus'
    assert cn_cands[0]['regional_boost'] is True
    assert not _decide_species_label(cn_cands, has_location=True).startswith('疑似：')

    # 2. Unmistakable non-local bird (South American Toco Toucan in Jiangsu) stays #1 visually
    #    AND MUST ALWAYS be flagged as 疑似：...（非本地） when location is active!
    toucan_cache = {
        'version': 1,
        'score_type': 'zeroshot',
        'raw_std': 1.6,
        'tail_lse': 8.0,
        'entries': [
            ['Ramphastos toco', 20.5],   # South America only (+6.5 visual lead)
            ['Passer montanus', 14.0],
        ],
    }
    toucan_cands = rerank_zeroshot_from_cache(toucan_cache, realm='east_asia', use_regional_prior=True)
    assert toucan_cands[0]['scientific'] == 'Ramphastos toco'
    assert toucan_cands[0]['regional_boost'] is False
    nl_label = _decide_species_label(toucan_cands, has_location=True)
    assert nl_label.startswith('疑似：') and '非本地' in nl_label
    # Without location set, confident match stays clean
    assert not _decide_species_label(toucan_cands, has_location=False).startswith('疑似：')

    # Same mandatory 疑似 rule for high-confidence supervised models!
    sup_non_local = [
        {**bilingual('Ramphastos toco'), 'confidence': 0.96, 'score_type': 'supervised', 'regional_boost': False},
        {**bilingual('Passer montanus'), 'confidence': 0.02, 'score_type': 'supervised', 'regional_boost': True},
    ]
    sup_label = _decide_species_label(sup_non_local, has_location=True)
    assert sup_label.startswith('疑似：') and '非本地' in sup_label

    # 3. Manual species selection via SpeciesPickerDialog, context menu, persistence, location-rerank protection, and restore
    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'toucan_or_sparrow.jpg'
    Image.new('RGB', (480, 320), (50, 95, 70)).save(p)
    win = Window(tmp_path / 'cache')
    win.import_paths([p])
    wait(app, win)

    photo = win.photos[0]
    photo.location = resolve_location_query('江苏省')
    photo.birds = [
        {
            'box': [60.0, 50.0, 260.0, 240.0],
            'category': 'bird',
            'species': nl_label,
            'score': 86.0,
            'focus_status': '合焦清晰',
            'candidates': toucan_cands,
            'raw_logits_cache': toucan_cache,
        }
    ]
    photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'
    win.persist([photo])
    win.refresh_groups()

    # Inspect SpeciesPickerDialog directly: shows AI alternatives & searches full bilingual taxonomy
    dlg = SpeciesPickerDialog(win, photo.birds[0], subject_index=0, location=photo.location)
    assert dlg.cand_list.count() >= 2
    dlg.search_input.setText('普通翠鸟')
    assert dlg.search_list.count() >= 1
    first_match = dlg.search_list.item(0).data(256)  # Qt.ItemDataRole.UserRole == 256
    assert first_match['scientific'] == 'Alcedo atthis'
    assert first_match['regional_boost'] is True
    dlg.close()

    # Apply manual selection via Window.open_species_picker (mocking dialog to pick Alcedo atthis)
    def pick_kingfisher(self):
        self._chosen = {**bilingual('Alcedo atthis'), 'regional_boost': True, 'regional_source': 'IOC'}
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SpeciesPickerDialog, 'exec', pick_kingfisher)
    win.open_species_picker(0)
    assert photo.birds[0]['manual_species'] is True
    assert '普通翠鸟' in photo.birds[0]['species']
    assert '疑似' not in photo.birds[0]['species']
    assert '✓人工指定' in win.bird_list.item(0).text()

    # Changing location later MUST NOT overwrite the user's manual species choice!
    rerank_photo_for_location(photo, resolve_location_query('巴西'))
    assert photo.birds[0]['manual_species'] is True
    assert '普通翠鸟' in photo.birds[0]['species']
    assert photo.birds[0]['candidates'][0]['regional_boost'] is False  # Badge refreshed for Brazil (South America)!

    # Right-click context menu on bird_list exposes quick candidate switching & restore auto
    ctx_menu = win._build_bird_list_context_menu(photo, 0)
    menu_texts = [a.text() for a in ctx_menu.actions() if not a.isSeparator()]
    assert any('选为：' in t for t in menu_texts)
    assert any('恢复 AI 自动鸟种判定' in t for t in menu_texts)

    # Restore AI auto decision switches back to location-ranked AI result (with 疑似 in Jiangsu!)
    photo.location = resolve_location_query('江苏省')
    win.restore_auto_species(photo, 0)
    assert not photo.birds[0].get('manual_species')
    assert photo.birds[0]['species'].startswith('疑似：') and '非本地' in photo.birds[0]['species']
    win.close()


def test_v25_click_bird_box_on_viewer_jumps_bird_list_to_matching_row(tmp_path):
    """Clicking a bird box on the image must select & highlight the matching item in bird_list without dragging false hits."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    p = tmp_path / 'three_birds.jpg'
    Image.new('RGB', (800, 600), (45, 75, 55)).save(p)

    win = Window(tmp_path / 'cache')
    win.resize(1280, 820)
    win.show()
    win.import_paths([p])
    wait(app, win)

    photo = win.photos[0]
    pw, ph = photo.preview_width, photo.preview_height
    photo.birds = [
        {
            'box': [pw * 0.05, ph * 0.10, pw * 0.55, ph * 0.85],  # Larger outer box #0
            'category': 'bird',
            'species': '大白鹭 / Great Egret',
            'score': 78.0,
            'focus_status': '合焦清晰',
            'candidates': [{**bilingual('Ardea alba'), 'confidence': 0.91}],
        },
        {
            'box': [pw * 0.18, ph * 0.30, pw * 0.36, ph * 0.55],  # Smaller foreground bird #1 inside #0
            'category': 'bird',
            'species': '普通翠鸟 / Common Kingfisher',
            'score': 92.0,
            'focus_status': '合焦清晰',
            'candidates': [{**bilingual('Alcedo atthis'), 'confidence': 0.95}],
        },
        {
            'box': [pw * 0.68, ph * 0.25, pw * 0.92, ph * 0.65],  # Separate bird #2 on right
            'category': 'bird',
            'species': '麻雀 / Eurasian Tree Sparrow',
            'score': 84.0,
            'focus_status': '合焦清晰',
            'candidates': [{**bilingual('Passer montanus'), 'confidence': 0.89}],
        },
    ]
    photo.ai_status = 'cpu · 检出 3 只鸟 · 合焦清晰'
    win.viewer.redraw_overlays()
    win.update_info()
    app.processEvents()

    viewer = win.viewer
    pix_w = float(viewer.pixmap.pixmap().width())
    pix_h = float(viewer.pixmap.pixmap().height())

    def _vp_point_for_preview_frac(fx: float, fy: float) -> QPoint:
        return viewer.mapFromScene(QPointF(fx * pix_w, fy * pix_h))

    def _simulate_click(vp_pos: QPoint, drag_dx: int = 0) -> None:
        end_pos = QPoint(vp_pos.x() + drag_dx, vp_pos.y())
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(vp_pos),
            QPointF(viewer.viewport().mapToGlobal(vp_pos)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(end_pos),
            QPointF(viewer.viewport().mapToGlobal(end_pos)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        viewer.mousePressEvent(press)
        viewer.mouseReleaseEvent(release)
        app.processEvents()

    # 1. Click inside overlapping region of #0 and smaller #1 -> smallest-area box #1 wins!
    _simulate_click(_vp_point_for_preview_frac(0.27, 0.42))
    assert win.bird_list.currentRow() == 1
    assert viewer.highlighted_subject == 1
    assert '普通翠鸟' in win.statusBar().currentMessage()

    # 2. Click inside right bird #2 -> jumps bird_list directly to row 2!
    _simulate_click(_vp_point_for_preview_frac(0.80, 0.45))
    assert win.bird_list.currentRow() == 2
    assert viewer.highlighted_subject == 2

    # 3. Click outer-only region of #0 -> jumps bird_list to row 0!
    _simulate_click(_vp_point_for_preview_frac(0.10, 0.18))
    assert win.bird_list.currentRow() == 0
    assert viewer.highlighted_subject == 0

    # 4. Pan drag (> 5px movement) starting inside #2 must NOT hijack selection away from row 0!
    _simulate_click(_vp_point_for_preview_frac(0.80, 0.45), drag_dx=30)
    assert win.bird_list.currentRow() == 0
    win.close()


def test_v25_date_filter_updates_group_sidebar_and_never_turns_black(tmp_path):
    """Selecting a capture date must update left group sidebar counts/groups and switch away from stale groups (no black screen)."""
    from datetime import datetime
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.ui.main_window import Window, photo_date_key

    app = QApplication.instance() or QApplication([])
    p_d1_a = tmp_path / 'd1_a.jpg'
    p_d1_b = tmp_path / 'd1_b.jpg'
    p_d2_a = tmp_path / 'd2_a.jpg'
    for p, color in ((p_d1_a, (30, 110, 60)), (p_d1_b, (40, 120, 70)), (p_d2_a, (110, 60, 40))):
        Image.new('RGB', (400, 300), color).save(p)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p_d1_a, p_d1_b, p_d2_a])
    wait(app, win)

    ts_d1 = datetime(2025, 11, 10, 8, 0, 0).timestamp()
    ts_d2 = datetime(2025, 11, 12, 9, 0, 0).timestamp()
    for p in win.photos:
        if Path(p.path).name.startswith('d1_'):
            p.timestamp = ts_d1
            p.group = 'grp-day1'
        else:
            p.timestamp = ts_d2
            p.group = 'grp-day2'
    win.persist()
    win.refresh_groups()

    # Explicitly select the Day 2 burst group in the left sidebar first!
    day2_row = next(
        r for r in range(win.groups.count())
        if win.groups.item(r).data(Qt.ItemDataRole.UserRole) == 'grp-day2'
    )
    win.groups.setCurrentRow(day2_row)
    app.processEvents()
    assert win.mode == 'grp-day2'
    assert len(win.visible_photos()) == 1

    # Now filter by Day 1 (2025-11-10) -> sidebar MUST drop grp-day2, update counts to 2, and show Day 1 photo (NO black screen!)
    idx_d1 = win.date_filter.findData('2025-11-10')
    assert idx_d1 > 0
    win.date_filter.setCurrentIndex(idx_d1)
    app.processEvents()

    sidebar_ids = [win.groups.item(r).data(Qt.ItemDataRole.UserRole) for r in range(win.groups.count())]
    assert 'grp-day1' in sidebar_ids
    assert 'grp-day2' not in sidebar_ids
    assert '2' in win.groups.item(0).text()
    assert win.mode == '@all'
    assert len(win.visible_photos()) == 2
    assert all(photo_date_key(p) == '2025-11-10' for p in win.visible_photos())
    assert win.current is not None and photo_date_key(win.current) == '2025-11-10'
    assert win.viewer.pixmap is not None  # Never cleared to black screen!

    # Marking a Day 1 photo updates sidebar count strictly within the Day 1 subset
    win.auto_advance.setChecked(False)
    win.mark('pick')
    assert '1' in win.groups.item(1).text()

    # Switching back to All Dates restores both groups
    win.date_filter.setCurrentIndex(0)
    app.processEvents()
    all_ids = [win.groups.item(r).data(Qt.ItemDataRole.UserRole) for r in range(win.groups.count())]
    assert 'grp-day1' in all_ids and 'grp-day2' in all_ids
    assert '3' in win.groups.item(0).text()
    win.close()


def test_v25_birdtrace_model_spec_onnx_inference_and_cached_location_rerank(tmp_path, monkeypatch):
    """BirdTrace FastViT-MA36 must be registered as a preset, run cleanly via ONNX, and rerank via cached logits."""
    import sys
    from birdcull.bioclip import rerank_zeroshot_from_cache
    from birdcull.birdtrace import BirdTraceClassifier, preprocess_birdtrace_image
    from birdcull.models import PRESETS

    # 1. Preset & model_spec recognition (HF repo, birdtrace: prefix, and local ONNX directory)
    assert any(val == 'warden123/BirdTrace-FastViT-MA36-10K' for _, val in PRESETS)
    assert model_spec('warden123/BirdTrace-FastViT-MA36-10K') == ('birdtrace', 'warden123/BirdTrace-FastViT-MA36-10K')
    assert model_spec('birdtrace:warden123/BirdTrace-FastViT-MA36-10K') == ('birdtrace', 'warden123/BirdTrace-FastViT-MA36-10K')

    local_dir = tmp_path / 'BirdTrace-local'
    local_dir.mkdir()
    (local_dir / 'model.onnx').write_bytes(b'dummy-onnx')
    (local_dir / 'classes.json').write_text(
        json.dumps([
            {'index': 0, 'species_id': '0', 'species_name': 'Taiwan_Blue_Magpie'},
            {'index': 1, 'species_id': '1', 'species_name': 'Eurasian_Tree_Sparrow'},
            {'index': 2, 'species_id': '2', 'species_name': 'Western_Barn_Owl'},
            {'index': 3, 'species_id': '3', 'species_name': 'Common_Kingfisher'},
        ]),
        encoding='utf-8',
    )
    # Even when config.json + preprocessor_config.json coexist (as in HF download), model.onnx picks 'birdtrace'!
    (local_dir / 'config.json').write_text(json.dumps({'input_size': [3, 384, 384]}), encoding='utf-8')
    (local_dir / 'preprocessor_config.json').write_text(json.dumps({'do_rescale': True}), encoding='utf-8')
    assert model_spec(str(local_dir)) == ('birdtrace', str(local_dir.resolve()))

    # 2. Preprocessing preserves exact [1, 3, 384, 384] float32 RGB in [0, 1] without double mean/std normalization
    sample_img = Image.new('RGB', (200, 150), (255, 128, 0))
    arr = preprocess_birdtrace_image(sample_img)
    assert arr.shape == (1, 3, 384, 384)
    assert arr.dtype == np.float32
    assert arr[0, 0].mean() == pytest.approx(1.0, abs=1e-4)
    assert arr[0, 1].mean() == pytest.approx(128.0 / 255.0, abs=1e-2)
    assert arr[0, 2].mean() == pytest.approx(0.0, abs=1e-4)

    # 3. Mocked ONNX Runtime inference verifies bilingual taxonomy, local-first boosting, and cached logit reranking
    class _FakeNode:
        def __init__(self, name):
            self.name = name

    class _FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = path
            self.providers = providers or ['CPUExecutionProvider']

        def get_inputs(self):
            return [_FakeNode('image')]

        def get_outputs(self):
            return [_FakeNode('visual_logits')]

        def get_providers(self):
            return self.providers

        def run(self, outputs, feeds):
            assert 'image' in feeds and feeds['image'].shape == (1, 3, 384, 384)
            # Taiwan Blue Magpie (0) leads slightly over Eurasian Tree Sparrow (1) in raw visual logits
            return [np.array([[11.2, 10.6, 5.0, 4.2]], dtype=np.float32)]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(graph_optimization_level=None),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        get_available_providers=lambda: ['CPUExecutionProvider'],
        InferenceSession=_FakeSession,
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake_ort)

    clf = BirdTraceClassifier(device='cpu', model_id=str(local_dir))
    assert clf.labels[2]['scientific'] == 'Tyto alba'
    assert clf.labels[2]['name_zh'] == '西方仓鸮'

    # In China Mainland ('east_asia'), local Eurasian Tree Sparrow overtakes Taiwan endemic!
    cands_cn, raw_cache = clf.classify_with_cache(sample_img, realm='east_asia', use_regional_prior=True)
    assert cands_cn[0]['scientific'] == 'Passer montanus'
    assert cands_cn[0]['name_zh'] == '麻雀'
    assert cands_cn[0]['regional_boost'] is True
    assert cands_cn[0]['score_type'] == 'supervised'
    assert raw_cache['score_type'] == 'supervised'

    # Instant location change to Taiwan via cached logits (zero ONNX call!) boosts Taiwan Blue Magpie to #1
    cands_tw = rerank_zeroshot_from_cache(raw_cache, realm='taiwan', use_regional_prior=True)
    assert cands_tw[0]['scientific'] == 'Urocissa caerulea'
    assert cands_tw[0]['regional_boost'] is True
    assert cands_tw[0]['score_type'] == 'supervised'


def test_v25_species_search_and_species_filter_display_matching_photos(tmp_path):
    """Bird species search (Chinese/English/scientific) and species dropdown must filter groups and display matching photos."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    p_kf = tmp_path / 'img_kf.jpg'
    p_sp = tmp_path / 'img_sp.jpg'
    p_eg = tmp_path / 'img_eg.jpg'
    for p, c in ((p_kf, (20, 120, 140)), (p_sp, (110, 90, 60)), (p_eg, (220, 220, 220))):
        Image.new('RGB', (400, 300), c).save(p)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p_kf, p_sp, p_eg])
    wait(app, win)

    by_name = {Path(p.path).name: p for p in win.photos}
    by_name['img_kf.jpg'].group = 'grp-wetland'
    by_name['img_kf.jpg'].birds = [{
        'box': [50, 50, 200, 200],
        'category': 'bird',
        'species': '普通翠鸟 / Common Kingfisher',
        'score': 90.0,
        'focus_status': '合焦清晰',
        'candidates': [{**bilingual('Alcedo atthis'), 'confidence': 0.94}],
    }]
    by_name['img_kf.jpg'].ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    by_name['img_sp.jpg'].group = 'grp-wetland'
    by_name['img_sp.jpg'].birds = [{
        'box': [50, 50, 200, 200],
        'category': 'bird',
        'species': '麻雀 / Eurasian Tree Sparrow',
        'score': 82.0,
        'focus_status': '合焦清晰',
        'candidates': [{**bilingual('Passer montanus'), 'confidence': 0.92}],
    }]
    by_name['img_sp.jpg'].ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    by_name['img_eg.jpg'].group = 'grp-shore'
    by_name['img_eg.jpg'].birds = [{
        'box': [50, 50, 200, 200],
        'category': 'bird',
        'species': '大白鹭 / Great Egret',
        'score': 88.0,
        'focus_status': '合焦清晰',
        'candidates': [{**bilingual('Ardea alba'), 'confidence': 0.95}],
    }]
    by_name['img_eg.jpg'].ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'

    win.persist()
    win.refresh_groups()

    # Autocomplete suggestions include Chinese, English, and scientific bird names
    sug = win._species_completer_model.stringList()
    assert '普通翠鸟' in sug and 'Alcedo atthis' in sug and '大白鹭' in sug

    # First lock sidebar onto grp-shore (Great Egret ONLY) to confirm searching another species never causes black screen!
    shore_row = next(
        r for r in range(win.groups.count())
        if win.groups.item(r).data(Qt.ItemDataRole.UserRole) == 'grp-shore'
    )
    win.groups.setCurrentRow(shore_row)
    app.processEvents()
    assert win.mode == 'grp-shore'

    # 1. Search by Chinese bird name "翠鸟" -> jumps cleanly to matching photo!
    win.search.setText('翠鸟')
    app.processEvents()
    assert [Path(p.path).name for p in win.visible_photos()] == ['img_kf.jpg']
    assert win.current is not None and Path(win.current.path).name == 'img_kf.jpg'
    assert win.viewer.pixmap is not None

    # 2. Search by Latin scientific name "Alcedo atthis" -> matches same photo!
    win.search.setText('Alcedo atthis')
    app.processEvents()
    assert [Path(p.path).name for p in win.visible_photos()] == ['img_kf.jpg']

    # 3. Search by English bird name "Kingfisher" -> matches same photo!
    win.search.setText('Kingfisher')
    app.processEvents()
    assert [Path(p.path).name for p in win.visible_photos()] == ['img_kf.jpg']

    # 4. Clear text search and pick "大白鹭" from species_filter dropdown -> shows ONLY Great Egret photo!
    win.search.clear()
    app.processEvents()
    egret_idx = win.species_filter.findData('sci:ardea alba')
    assert egret_idx > 0
    win.species_filter.setCurrentIndex(egret_idx)
    app.processEvents()
    assert [Path(p.path).name for p in win.visible_photos()] == ['img_eg.jpg']
    assert win.current is not None and Path(win.current.path).name == 'img_eg.jpg'
    assert win.viewer.pixmap is not None
    win.close()


def test_v26_right_pane_prioritizes_bird_list_under_compact_resolution_and_dpi(tmp_path):
    """Right sidebar must prioritize vertical space for bird_list even at 1280x720 (1080p@150% DPI) and allow collapsing photo info."""
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.taxonomy import bilingual
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    img = tmp_path / 'tight_dpi_bird.jpg'
    Image.new('RGB', (600, 400), (45, 75, 55)).save(img)

    win = Window(tmp_path / 'cache')
    win.resize(1280, 720)
    win.show()
    win.import_paths([img])
    wait(app, win)

    photo = win.photos[0]
    photo.exif = {
        'body': 'SONY ILCE-7RM6',
        'lens': 'FE 200-600mm F5.6-6.3 G OSS + 1.4x Teleconverter',
        'aperture': 'f/9.0',
        'shutter': '1/2000',
        'iso': 1600,
        'focal_mm': 840.0,
        'af_point': {'u': 0.52, 'v': 0.48, 'source': 'Sony AF'},
    }
    photo.exposure_ev = 0.5
    photo.score_source = '原图 1:1 智能联动焦点（主鸟优先 · 联动峰值修正 · 超长说明文本测试换行）'
    photo.birds = [
        {
            'box': [40, 40, 200, 200],
            'category': 'bird',
            'species': '普通翠鸟 / Common Kingfisher',
            'score': 92.0,
            'focus_status': '合焦清晰',
            'candidates': [{**bilingual('Alcedo atthis'), 'confidence': 0.91, 'regional_boost': True}],
        },
        {
            'box': [220, 40, 380, 200],
            'category': 'bird',
            'species': '白鹭 / Little Egret',
            'score': 86.0,
            'focus_status': '合焦清晰',
            'candidates': [{**bilingual('Egretta garzetta'), 'confidence': 0.88, 'regional_boost': True}],
        },
    ]
    win.update_info()
    win._stabilize_layout()
    app.processEvents()

    # At 1280x720 (1080p @ 150% Windows DPI), bird_list MUST dominate right sidebar height
    assert win.bird_list.height() >= 180
    assert win.bird_list.height() > win.info_scroll.height() * 1.4

    # Even on a cramped 1024x640 window, bird_list stays large and usable
    win.resize(1024, 640)
    win._stabilize_layout()
    app.processEvents()
    assert win.bird_list.height() >= 180
    assert win.bird_list.height() > win.info_scroll.height()

    # Collapsing photo info gives even more vertical space to bird_list
    before_h = win.bird_list.height()
    win.toggle_info_button.click()
    win._stabilize_layout()
    app.processEvents()
    assert not win.info_scroll.isVisible()
    assert win.bird_list.height() > before_h

    # Re-expanding restores compact scrollable photo info cleanly
    win.toggle_info_button.click()
    win._stabilize_layout()
    app.processEvents()
    assert win.info_scroll.isVisible()
    assert win.bird_list.height() > win.info_scroll.height()
    win.close()


def test_v26_layout_remains_stable_across_view_switches_long_titles_resizes_and_fullscreen(tmp_path):
    """Switching filters/views, long titles, rapid window resizes, and fullscreen toggles must never corrupt pane sizes or overflow."""
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    from birdcull.taxonomy import bilingual
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    p1 = tmp_path / 'very_long_wildlife_photograph_filename_for_layout_overflow_check_001.jpg'
    p2 = tmp_path / 'very_long_wildlife_photograph_filename_for_layout_overflow_check_002.jpg'
    Image.new('RGB', (600, 400), (60, 100, 90)).save(p1)
    Image.new('RGB', (600, 400), (90, 80, 60)).save(p2)

    win = Window(tmp_path / 'cache')
    win.resize(1400, 860)
    win.show()
    win.import_paths([p1, p2])
    wait(app, win)

    win.photos[0].birds = [{
        'box': [50, 50, 220, 220],
        'category': 'bird',
        'species': '超长鸟种名称测试验证横向不撑爆左侧栏 / Super Long Bird Species Display Name For Stress Test',
        'score': 90.0,
        'focus_status': '合焦清晰',
        'candidates': [{**bilingual('Alcedo atthis'), 'confidence': 0.92, 'regional_boost': True}],
    }]
    win.photos[0].ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'
    win.refresh_groups()

    # Apply combined date + species + long search query so toolbar title becomes very long
    win.search.setText('very_long_wildlife_photograph_filename')
    win._stabilize_layout()
    app.processEvents()

    for w, h in ((1400, 860), (1024, 640), (1560, 900), (1180, 700)):
        win.resize(w, h)
        win._stabilize_layout()
        app.processEvents()
        left_w, mid_w, right_w = win.main_splitter.sizes()
        assert 180 <= left_w <= 300
        assert mid_w >= 340
        assert 250 <= right_w <= 400
        assert win.header_subtitle.isVisible() == (w >= 1260)
        assert win.film.verticalScrollBar().value() == 0

    # Fullscreen toggle round-trip must restore healthy 3-pane layout without collapsing panes
    win.toggle_fullscreen(True)
    app.processEvents()
    assert win.is_fullscreen is True
    win.toggle_fullscreen(False)
    app.processEvents()
    win._restore_after_fullscreen()
    app.processEvents()
    left_w, mid_w, right_w = win.main_splitter.sizes()
    assert left_w >= 180 and mid_w >= 340 and right_w >= 250
    win.close()


def test_v26_suspect_species_never_first_or_on_image_unless_local_below_1_percent(tmp_path):
    """Non-local suspect birds must rank AFTER local birds (never #1) and never appear on image overlay unless ALL local < 1%."""
    from PySide6.QtWidgets import QApplication, QGraphicsSimpleTextItem
    from test_ui import wait
    from birdcull.bioclip import apply_local_first_ordering, rerank_zeroshot_from_cache
    from birdcull.birdid import _decide_species_label
    from birdcull.location import resolve_location_query
    from birdcull.taxonomy import bilingual
    from birdcull.ui.main_window import Window

    # Case 1: Local bird has 5% (>= 1%) while non-local has 80% -> local MUST be #1, non-local AFTER local!
    mixed = [
        {**bilingual('Cardinalis cardinalis'), 'confidence': 0.80, 'regional_boost': False, 'score_type': 'zeroshot'},
        {**bilingual('Alcedo atthis'), 'confidence': 0.05, 'regional_boost': True, 'score_type': 'zeroshot'},
        {**bilingual('Passer montanus'), 'confidence': 0.03, 'regional_boost': True, 'score_type': 'zeroshot'},
        {**bilingual('Turdus migratorius'), 'confidence': 0.12, 'regional_boost': False, 'score_type': 'zeroshot'},
    ]
    ordered = apply_local_first_ordering(mixed, has_location=True, top_k=5)
    assert ordered[0]['scientific'] == 'Alcedo atthis' and ordered[0]['regional_boost'] is True
    assert ordered[1]['scientific'] == 'Passer montanus' and ordered[1]['regional_boost'] is True
    assert ordered[2]['scientific'] == 'Cardinalis cardinalis' and ordered[2]['non_local_suspect'] is True
    assert ordered[3]['scientific'] == 'Turdus migratorius' and ordered[3]['non_local_suspect'] is True

    # Case 2: Exception — ALL local candidates < 1% -> non-local takes #1, still flagged 疑似（非本地）!
    sub_one_pct = [
        {**bilingual('Cardinalis cardinalis'), 'confidence': 0.94, 'regional_boost': False, 'score_type': 'zeroshot'},
        {**bilingual('Alcedo atthis'), 'confidence': 0.004, 'regional_boost': True, 'score_type': 'zeroshot'},
    ]
    exc_ordered = apply_local_first_ordering(sub_one_pct, has_location=True, top_k=5)
    assert exc_ordered[0]['scientific'] == 'Cardinalis cardinalis'
    assert exc_ordered[0]['non_local_suspect'] is True
    exc_label = _decide_species_label(exc_ordered, has_location=True)
    assert exc_label.startswith('疑似：') and '（非本地）' in exc_label

    # Case 3: Cached BioCLIP rerank also obeys the exact 1% threshold!
    raw_cache_extreme = {
        'version': 1,
        'score_type': 'zeroshot',
        'raw_std': 1.2,
        'tail_lse': 2.0,
        'entries': [
            ['Cardinalis cardinalis', 18.0],  # North America non-local
            ['Alcedo atthis', 10.0],          # East Asia local -> < 0.5% even after boost!
        ],
    }
    cn_extreme = rerank_zeroshot_from_cache(raw_cache_extreme, realm='east_asia', use_regional_prior=True)
    assert cn_extreme[0]['scientific'] == 'Cardinalis cardinalis'
    assert cn_extreme[0]['non_local_suspect'] is True

    # Case 4: Viewer image overlay NEVER stamps suspect/non-local/uncertain species onto the photo,
    # whereas confirmed local & manually chosen species DO show on the image pill; suspect stays in bird_list!
    app = QApplication.instance() or QApplication([])
    img = tmp_path / 'suspect_overlay.jpg'
    Image.new('RGB', (500, 360), (50, 70, 50)).save(img)
    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([img])
    wait(app, win)

    photo = win.photos[0]
    photo.location = resolve_location_query('浙江省')
    photo.birds = [
        {
            'box': [40, 40, 200, 220],
            'category': 'bird',
            'species': exc_label,  # 疑似：...（非本地） (all local < 1%)
            'score': 88.0,
            'focus_status': '合焦清晰',
            'candidates': exc_ordered,
        },
        {
            'box': [250, 40, 440, 220],
            'category': 'bird',
            'species': _decide_species_label(ordered, has_location=True),
            'score': 91.0,
            'focus_status': '合焦清晰',
            'candidates': ordered,  # non-local 80% > local #1 (5% >= 1%)
        },
    ]
    win.viewer.redraw_overlays()
    win.update_info()
    app.processEvents()

    pill_texts = [
        it.text() for it in win.viewer.scene().items()
        if isinstance(it, QGraphicsSimpleTextItem)
    ]
    # Subject #1 (all local < 1%, non-local suspect) must display ONLY "#1 · 88分" on image, NEVER suspect bird name!
    assert any(t == '#1 · 88分' for t in pill_texts), f'unexpected pills: {pill_texts}'
    assert not any('疑似' in t or '非本地' in t or '红雀' in t for t in pill_texts)
    # Subject #2 (non-local 80% > local #1 5% >= 1%) MUST continue showing #1 local species on image pill!
    assert any('#2 普通翠鸟 · 91分' in t for t in pill_texts), f'unexpected pills: {pill_texts}'

    # Meanwhile right-hand bird_list shows local candidates first and non-local suspect candidates after them
    item1_text = win.bird_list.item(1).text()
    assert '★本地' in item1_text and '[疑似·非本地]' in item1_text
    assert item1_text.index('★本地') < item1_text.index('[疑似·非本地]')
    win.close()


def test_v26_nonblocking_worker_sqlite_save_cooperative_cancel_and_responsive_close(tmp_path, monkeypatch):
    """Recognition must persist off the GUI thread, cancel cooperatively, and closeEvent must never hang."""
    import threading
    import time as _time
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QApplication
    from test_ui import wait
    import birdcull.birdid as birdid_mod
    from birdcull.location import empty_location
    from birdcull.ui.main_window import Window

    app = QApplication.instance() or QApplication([])
    p1 = tmp_path / 'resp_01.jpg'
    p2 = tmp_path / 'resp_02.jpg'
    Image.new('RGB', (400, 300), (60, 80, 90)).save(p1)
    Image.new('RGB', (400, 300), (80, 60, 90)).save(p2)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([p1, p2])
    wait(app, win)

    # 1. Idle closeEvent must NOT rewrite unchanged catalog via Library.save()
    save_calls: list[int] = []
    orig_save = win.library.save

    def _spy_save(photos):
        save_calls.append(len(list(photos)))
        return orig_save(photos)

    monkeypatch.setattr(win.library, 'save', _spy_save)
    idle_ev = QCloseEvent()
    win.closeEvent(idle_ev)
    assert idle_ev.isAccepted() is True
    assert save_calls == []  # ZERO unnecessary disk writes when nothing changed!

    # 2. Active non-blocking bg_decode (load_full) must NEVER block closeEvent!
    bg_gate = threading.Event()
    win._bg_jobs.add(object())
    ev_bg = QCloseEvent()
    win.closeEvent(ev_bg)
    assert ev_bg.isAccepted() is True
    win._bg_jobs.clear()
    win.cancelled = False
    win._close_after_cancel = False

    # 3. Worker thread persists analysis fields via save_analysis_fields (ZERO GUI Library.save during streaming)
    #    AND preserves live user mark edits!
    win.auto_advance.setChecked(False)
    first_photo = win.photos[0]
    first_photo.mark = 'pick'
    win.persist([first_photo])
    save_calls.clear()

    started = threading.Event()
    allow_finish = threading.Event()

    class _CoopCancelEngine:
        device = 'cpu'
        classifier_loaded = True

        def __init__(self, *args, **kwargs):
            pass

        def update_options(self, **kwargs):
            pass

        def analyze(self, photo, sub_progress=None, focus_mode='detected', classify_species=True, is_cancelled=None):
            if Path(photo.path).name == 'resp_01.jpg':
                photo.score = 87.5
                photo.focus_status = '合焦清晰'
                photo.ai_status = 'cpu · 检出 1 只鸟 · 合焦清晰'
                photo.birds = [{'box': [10, 10, 100, 100], 'category': 'bird', 'species': '普通翠鸟 / Common Kingfisher', 'score': 87.5, 'focus_status': '合焦清晰', 'candidates': []}]
                return
            # Second photo waits cooperatively so we can test responsive close-while-recognizing!
            started.set()
            for _ in range(100):
                if is_cancelled and is_cancelled():
                    raise InterruptedError('任务已取消')
                if allow_finish.is_set():
                    break
                _time.sleep(0.01)

    monkeypatch.setattr(birdid_mod, 'BirdAnalysisEngine', _CoopCancelEngine)
    plan = {'location': empty_location(), 'focus_mode': 'detected', 'override_loc': False, 'focus_only': False}
    win._start_analyze_targets(list(win.photos), plan)

    deadline = _time.monotonic() + 5.0
    while not started.is_set() and _time.monotonic() < deadline:
        app.processEvents()
        _time.sleep(0.01)
    assert started.is_set()

    # Photo 1 was already persisted off the GUI thread while preserving user's mark='pick'!
    assert save_calls == []  # GUI thread did ZERO Library.save() during streaming!
    rec1 = win.library.records[first_photo.signature]
    assert rec1['score'] == 87.5
    assert rec1['mark'] == 'pick'

    # First close request while task is running -> triggers cooperative cancel & auto-close once stopped!
    ev1 = QCloseEvent()
    win.closeEvent(ev1)
    assert ev1.isAccepted() is False
    assert win.cancelled is True
    assert win._close_after_cancel is True

    # Worker cancels promptly via is_cancelled, draining _task_jobs and auto-closing the window cleanly!
    deadline = _time.monotonic() + 5.0
    while (win._task_jobs or win.isVisible()) and _time.monotonic() < deadline:
        app.processEvents()
        _time.sleep(0.01)
    assert not win._task_jobs
    assert not win.isVisible()

    # Second close click while _close_after_cancel is already True forces immediate acceptance
    win._task_jobs.add(object())
    win._close_after_cancel = True
    ev2 = QCloseEvent()
    win.closeEvent(ev2)
    assert ev2.isAccepted() is True
    win._task_jobs.clear()
    bg_gate.set()


def test_v261_native_crash_hardening_and_diagnostics(tmp_path, monkeypatch, capsys):
    """Verify QRunnable autoDelete=False, Viewer parent-child overlay removal, rawpy serialization, dialog teardown safety, and NTSTATUS reporting."""
    import importlib.util
    import threading
    import time as _time
    from PySide6.QtWidgets import QApplication
    import birdcull.raw_io as raw_io_mod
    from birdcull.models import Photo
    from birdcull.ui.dialogs import LocationSearchWidget, _IPLocateJob, _OnlineSearchJob
    from birdcull.ui.main_window import Job, _install_crash_handlers
    from birdcull.ui.viewer import Viewer

    app = QApplication.instance() or QApplication([])

    # 1. All QRunnable subclasses MUST disable C++ autoDelete so Python ownership never double-frees
    assert Job(lambda p: None).autoDelete() is False
    assert _IPLocateJob().autoDelete() is False
    assert _OnlineSearchJob('杭州').autoDelete() is False

    # 2. Viewer.redraw_overlays() must only remove top-level items cleanly across many iterations
    viewer = Viewer()
    im = Image.new('RGB', (400, 300), (60, 80, 70))
    photo = Photo(
        path=str(tmp_path / 'a.jpg'),
        signature='sig-crash-test',
        timestamp=1700000000.0,
        preview='',
        time_source='',
        camera='',
        feature=[],
        width=400,
        height=300,
        preview_width=400,
        preview_height=300,
    )
    photo.exif = {'af_point': {'u': 0.5, 'v': 0.5, 'source': 'Sony AF'}}
    photo.birds = [
        {'box': [40, 40, 180, 180], 'category': 'bird', 'species': '普通翠鸟 / Common Kingfisher', 'score': 90.0, 'focus_point': [100, 100]},
        {'box': [200, 50, 340, 200], 'category': 'bird', 'species': '大白鹭 / Great Egret', 'score': 85.0, 'focus_point': [260, 110]},
    ]
    viewer.show_image(im, photo, full=False)
    base_count = len(viewer.scene().items())
    for _ in range(30):
        viewer.redraw_overlays()
    assert len(viewer.scene().items()) == base_count
    # Must survive show_image() after redraw_overlays() without Shiboken double-free segfault
    viewer.show_image(im, photo, full=False)
    assert len(viewer.scene().items()) == base_count
    viewer.close()

    # 3. _decode_raw_native serializes concurrent calls via _RAWPY_LOCK (never overlaps LibRaw calls!)
    active = 0
    max_concurrent = 0
    state_lock = threading.Lock()

    def _fake_unlocked(path, full=False):
        nonlocal active, max_concurrent
        with state_lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        _time.sleep(0.03)
        with state_lock:
            active -= 1
        return Image.new('RGB', (16, 16), (0, 0, 0))

    monkeypatch.setattr(raw_io_mod, '_decode_raw_native_unlocked', _fake_unlocked)
    threads = [threading.Thread(target=lambda: raw_io_mod._decode_raw_native(tmp_path / 'x.arw', full=True).close()) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_concurrent == 1

    # 4. Closing LocationSearchWidget while an async IP lookup is in flight must not crash
    gate = threading.Event()
    import birdcull.ui.dialogs as dlg_mod
    monkeypatch.setattr(dlg_mod, 'detect_location_by_ip', lambda: (gate.wait(2.0), {'region': '中国·浙江省', 'place': '杭州', 'source': 'IP'})[1])
    w = LocationSearchWidget()
    w.locate_by_ip()
    w.deleteLater()
    app.processEvents()
    gate.set()
    _time.sleep(0.05)
    app.processEvents()

    # 5. Crash handler writes crash.log and bootstrap decodes Win64 NTSTATUS 0xC0000005 cleanly (never -1)
    log_dir = tmp_path / 'logs'
    crash_file = _install_crash_handlers(log_dir=log_dir)
    assert crash_file is not None and crash_file.is_file()
    assert 'BirdCull session start' in crash_file.read_text('utf-8')

    spec = importlib.util.spec_from_file_location('bootstrap_diag', Path(__file__).parents[1] / 'bootstrap.py')
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    monkeypatch.setattr(bs, 'prepare_environment', lambda *a, **k: Path('python'))
    monkeypatch.setattr(bs.subprocess, 'call', lambda cmd: 0xC0000005)
    monkeypatch.setattr(bs.sys, 'argv', ['bootstrap.py'])
    rc = bs.main()
    err_out = capsys.readouterr().err
    assert rc == 1
    assert '0xC0000005' in err_out and 'STATUS_ACCESS_VIOLATION' in err_out


def test_v27_settings_runtime_reuse_diagnostics_and_mode_switching(tmp_path, monkeypatch):
    """Verify Settings -> 依赖与缓存路径 shows live reuse status and switches system <-> isolated in-place and on migration."""
    import subprocess
    import sys
    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
    from birdcull.app import Window
    from birdcull.runtime import configured_runtime, configured_runtime_mode, detect_runtime_mode
    from birdcull.ui.dialogs import Settings
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    src_env = tmp_path / 'venv-sys'
    subprocess.run(
        [sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(src_env)],
        check=True,
    )
    cfg_file = tmp_path / 'runtime-location.json'

    win = Window(tmp_path / 'cache')
    win.runtime_dir = src_env
    win.runtime_config = cfg_file
    win.runtime_mode = detect_runtime_mode(src_env)
    assert win.runtime_mode == 'system'

    info_messages: list[str] = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: (info_messages.append(str(a[2] if len(a) > 2 else '')), QMessageBox.StandardButton.Ok)[1])

    # 1. Settings dialog renders live reuse diagnostics and lets user switch in-place to isolated
    def pick_isolated_in_place(self):
        diag_text = self.runtime_status_label.text()
        assert '复用本地' in diag_text
        assert '基础 Python' in diag_text
        idx = self.runtime_mode.findData('isolated')
        assert idx >= 0
        self.runtime_mode.setCurrentIndex(idx)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(Settings, 'exec', pick_isolated_in_place)
    win.settings()
    wait(app, win)

    assert win.runtime_mode == 'isolated'
    assert detect_runtime_mode(src_env) == 'isolated'
    assert configured_runtime_mode(cfg_file) == 'isolated'
    assert any('独立隔离环境' in m for m in info_messages)

    # 2. Combined directory migration + switch back to system reuse mode
    dst_env = tmp_path / 'venv-migrated-sys'

    def pick_system_and_relocate(self):
        self.runtime_mode.setCurrentIndex(self.runtime_mode.findData('system'))
        self.runtime_path.setText(str(dst_env))
        self.migrate_runtime.setChecked(True)
        return QDialog.DialogCode.Accepted

    info_messages.clear()
    monkeypatch.setattr(Settings, 'exec', pick_system_and_relocate)
    win.settings()
    wait(app, win)

    assert win.runtime_dir == dst_env.resolve()
    assert win.runtime_mode == 'system'
    assert detect_runtime_mode(dst_env) == 'system'
    assert detect_runtime_mode(src_env) == 'isolated'  # old backup untouched
    assert configured_runtime(cfg_file, src_env) == dst_env.resolve()
    assert configured_runtime_mode(cfg_file) == 'system'
    assert any('迁移并切换模式' in m for m in info_messages)
    win.close()


# ---------------------------------------------------------------------------
# 20. v2.8.0 Features: Dual-Regime High-ISO Focus Engine + #1 Local Species
#     Overlay Even When Non-Local Probability Exceeds Local Probability
# ---------------------------------------------------------------------------

def test_v28_high_iso_dual_regime_focus_engine_accuracy_and_exif_wiring(tmp_path):
    """High-ISO RAW/JPEG+NR focus evaluation must score tack-sharp birds >= 68 and OOF/noise < 26,
    remain monotonic with blur, detect panning/back-focus at ISO 12800, and wire EXIF ISO in analyze()."""
    from PIL import ImageDraw
    from birdcull.birdid import BirdAnalysisEngine
    from birdcull.focus import assess_subject_focus
    from birdcull.models import Photo

    def _make_bird(*, dim: bool = True, shallow_eye: bool = False) -> Image.Image:
        W, H = 440, 320
        bg = np.full((H, W, 3), [35, 42, 32] if dim else [90, 110, 85], dtype=np.float32)
        im = Image.fromarray(bg.astype(np.uint8))
        d = ImageDraw.Draw(im)
        body_c = (72, 62, 54) if dim else (155, 130, 110)
        wing_c = (48, 40, 34) if dim else (95, 78, 62)
        d.ellipse((90, 75, 350, 245), fill=body_c, outline=(28, 24, 20) if dim else (60, 50, 40), width=2)
        for i in range(12):
            x = 125 + i * 16
            d.line((x, 110, x + 22, 215), fill=wing_c, width=2)
            d.line((x + 6, 120, x + 26, 210), fill=(95, 84, 72) if dim else (195, 172, 145), width=1)
        if shallow_eye:
            im = im.filter(ImageFilter.GaussianBlur(radius=4.0))
            d = ImageDraw.Draw(im)
        d.ellipse((288, 112, 316, 140), fill=(16, 14, 14), outline=(108, 98, 86) if dim else (215, 200, 180), width=2)
        d.ellipse((298, 118, 305, 125), fill=(180, 176, 170) if dim else (252, 250, 246))
        d.polygon([(336, 126), (382, 138), (336, 148)], fill=(35, 30, 26) if dim else (80, 70, 58))
        return im

    def _add_bayer_noise(im: Image.Image, sigma: float, seed: int = 42) -> Image.Image:
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.float32)
        n = rng.normal(0.0, sigma, arr.shape).astype(np.float32)
        im_n = Image.fromarray(np.clip(n + 128.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.65))
        nc = (np.asarray(im_n, dtype=np.float32) - 128.0) * 1.9 + rng.normal(0.0, sigma * 0.45, arr.shape)
        return Image.fromarray(np.clip(arr + nc, 0, 255).astype(np.uint8))

    def _add_clumpy_nr(im: Image.Image, sigma: float = 22.0, seed: int = 42) -> Image.Image:
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.float32)
        n = rng.normal(0.0, sigma, arr.shape).astype(np.float32)
        im_n = Image.fromarray(np.clip(n + 128.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.8))
        nc = (np.asarray(im_n, dtype=np.float32) - 128.0) * 3.2
        return Image.fromarray(np.clip(arr + nc, 0, 255).astype(np.uint8))

    # 1. Low-ISO clean stays in low_iso regime
    low_res = assess_subject_focus(_make_bird(dim=False), iso=200)
    assert low_res['focus_regime'] == 'low_iso'
    assert low_res['score'] >= 75.0 and low_res['focus_status'] == '合焦清晰'

    # 2. High-ISO dim-forest Bayer RAW (ISO 3200 / 6400 / 12800 / 25600) + JPEG+NR + shallow-DoF sharp eye
    for iso_val, sig in ((3200, 6.5), (6400, 10.0), (12800, 15.0), (25600, 22.0)):
        sharp_hi = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True), sig), iso=iso_val)
        oof_hi = assess_subject_focus(
            _add_bayer_noise(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(4.5)), sig),
            iso=iso_val,
        )
        assert sharp_hi['focus_regime'] == 'high_iso', f'ISO {iso_val} regime={sharp_hi["focus_regime"]}'
        assert sharp_hi['score'] >= 68.0 and sharp_hi['focus_status'] == '合焦清晰', (iso_val, sharp_hi)
        assert oof_hi['score'] < 20.0 and oof_hi['focus_status'] == '严重虚焦', (iso_val, oof_hi)

    # No EXIF ISO fallback still triggers high_iso purely from empirical Bayer noise
    no_exif_hi = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True), 15.0), iso=None)
    assert no_exif_hi['focus_regime'] == 'high_iso' and no_exif_hi['score'] >= 68.0

    # JPEG + NR + USM sharp vs OOF at ISO 12800
    jpeg_sharp = _add_bayer_noise(_make_bird(dim=True), 15.0).filter(ImageFilter.MedianFilter(3)).filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2)
    )
    jpeg_oof = _add_bayer_noise(
        _make_bird(dim=True).filter(ImageFilter.GaussianBlur(4.5)), 15.0
    ).filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))
    assert assess_subject_focus(jpeg_sharp, iso=12800)['score'] >= 68.0
    assert assess_subject_focus(jpeg_oof, iso=12800)['score'] < 20.0

    # Shallow-DoF sharp eye on blurry body at ISO 12800
    eye_hi = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True, shallow_eye=True), 15.0), iso=12800)
    assert eye_hi['score'] >= 68.0 and eye_hi['focus_status'] == '合焦清晰'

    # 3. Heavy clumpy camera NR & pure flat noise at ISO 25600 must NEVER falsely score sharp
    oof_clumpy = assess_subject_focus(
        _add_clumpy_nr(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(4.5)), 22.0),
        iso=25600,
    )
    flat_pure = assess_subject_focus(_add_bayer_noise(Image.new('RGB', (440, 320), (50, 50, 50)), 22.0), iso=25600)
    flat_clumpy = assess_subject_focus(_add_clumpy_nr(Image.new('RGB', (440, 320), (50, 50, 50)), 22.0), iso=25600)
    assert oof_clumpy['score'] < 20.0 and oof_clumpy['focus_status'] == '严重虚焦'
    assert flat_pure['score'] < 15.0 and flat_pure['focus_status'] == '严重虚焦'
    assert flat_clumpy['score'] < 15.0 and flat_clumpy['focus_status'] == '严重虚焦'

    # 4. Monotonic degradation + panning motion blur penalty at ISO 12800
    s0 = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True), 15.0), iso=12800)['score']
    s14 = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(1.4)), 15.0), iso=12800)['score']
    s24 = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(2.4)), 15.0), iso=12800)['score']
    s45 = assess_subject_focus(_add_bayer_noise(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(4.5)), 15.0), iso=12800)['score']
    assert s0 > s14 > s24 > s45, (s0, s14, s24, s45)

    arr_b = np.asarray(_make_bird(dim=True), dtype=np.float32)
    pan = np.mean([np.roll(arr_b, dx - 5, axis=1) for dx in range(11)], axis=0)
    pan_im = _add_bayer_noise(Image.fromarray(np.clip(pan, 0, 255).astype(np.uint8)), 15.0)
    assert assess_subject_focus(pan_im, iso=12800)['score'] < s0 - 25.0

    # 5. Back-focus miss detection works cleanly at ISO 12800 (same ISO regime on subject & ring)
    scene = Image.new('RGB', (700, 500), (40, 48, 36))
    sd = ImageDraw.Draw(scene)
    for x in range(10, 690, 12):
        sd.line((x, 0, x + 8, 500), fill=(115, 130, 88), width=2)
        sd.line((x + 5, 0, x - 4, 500), fill=(25, 32, 22), width=1)
    scene.paste(_make_bird(dim=True).filter(ImageFilter.GaussianBlur(4.5)), (130, 90))
    scene_hi = _add_bayer_noise(scene, 15.0)
    bf = assess_subject_focus(scene_hi.crop((130, 90, 570, 410)), context_image=scene_hi, context_box=(130, 90, 570, 410), iso=12800)
    assert '跑焦' in bf['focus_status'] and bf['bg_contrast'] < 0.55

    # 6. BirdAnalysisEngine.analyze() forwards photo.exif['iso'] and annotates 高ISO抗噪
    hi_path = tmp_path / 'high_iso_bird.png'
    hi_img = _add_bayer_noise(_make_bird(dim=True), 15.0)
    hi_img.save(hi_path)
    photo = Photo(
        path=str(hi_path),
        signature='sig-hi-iso',
        timestamp=1700000000.0,
        time_source='file',
        camera='TestCam',
        preview=str(hi_path),
        thumb=str(hi_path),
        feature=[],
        width=hi_img.width,
        height=hi_img.height,
        preview_width=hi_img.width,
        preview_height=hi_img.height,
        exif={'iso': '12800'},
    )
    engine = object.__new__(BirdAnalysisEngine)
    engine.device = 'cpu'
    engine.api_provider = None
    engine.detect_non_bird = True
    engine.use_camera_af = False
    engine.focus_mode = 'detected'
    engine.use_regional_prior = True
    engine.multi_bird_policy = 'primary'
    engine.bird_classes = [14]
    engine.predict_boxes = lambda image, classes=None, conf=0.35: [
        {'box': [40.0, 30.0, 400.0, 290.0], 'confidence': 0.95, 'category': 'bird', 'category_label': '鸟类'}
    ]
    engine.analyze(photo, classify_species=False)
    assert photo.score >= 68.0 and photo.focus_status == '合焦清晰'
    assert photo.birds[0]['focus_regime'] == 'high_iso'
    assert photo.birds[0]['iso_used'] == 12800
    assert '高ISO抗噪' in photo.birds[0]['focus_method']
    assert '高ISO抗噪' in photo.score_source


def test_v28_non_local_higher_than_local_still_shows_first_local_species_on_image(tmp_path):
    """When a non-local candidate has higher probability than local candidates (while local #1 >= 1%),
    _decide_species_label must not collapse local #1 into 待确认, and Viewer.draw_boxes MUST keep
    displaying candidate #1 (the #1 local bird) on the image overlay — even for legacy cached subjects."""
    from PySide6.QtWidgets import QApplication, QGraphicsSimpleTextItem
    from test_ui import wait
    from birdcull.bioclip import apply_local_first_ordering
    from birdcull.birdid import _decide_species_label
    from birdcull.location import resolve_location_query
    from birdcull.taxonomy import bilingual
    from birdcull.ui.main_window import Window

    # Non-local = 75% > Local #1 (普通翠鸟) = 12% >= 1%, Local #2 (树麻雀) = 3%
    raw_cands = [
        {**bilingual('Cardinalis cardinalis'), 'confidence': 0.75, 'regional_boost': False, 'score_type': 'zeroshot'},
        {**bilingual('Alcedo atthis'), 'confidence': 0.12, 'regional_boost': True, 'score_type': 'zeroshot'},
        {**bilingual('Passer montanus'), 'confidence': 0.03, 'regional_boost': True, 'score_type': 'zeroshot'},
    ]
    ordered = apply_local_first_ordering(raw_cands, has_location=True, top_k=5)
    assert ordered[0]['scientific'] == 'Alcedo atthis' and ordered[0]['regional_boost'] is True
    assert ordered[-1]['scientific'] == 'Cardinalis cardinalis' and ordered[-1]['non_local_suspect'] is True

    # Conditioned on remaining local mass (1 - 0.75 = 0.25), local #1 holds 48% vs 12% -> confirmed local label!
    lbl_zs = _decide_species_label(ordered, has_location=True)
    assert lbl_zs == '普通翠鸟 / Common Kingfisher', f'got {lbl_zs!r}'

    # Even when two local species are closely tied under high non-local mass (e.g. 6% vs 5% vs 82% non-local),
    # _decide_species_label preserves local #1 (疑似：普通翠鸟) instead of collapsing into 待确认!
    tied_local = apply_local_first_ordering(
        [
            {**bilingual('Cardinalis cardinalis'), 'confidence': 0.82, 'regional_boost': False, 'score_type': 'supervised'},
            {**bilingual('Alcedo atthis'), 'confidence': 0.06, 'regional_boost': True, 'score_type': 'supervised'},
            {**bilingual('Passer montanus'), 'confidence': 0.05, 'regional_boost': True, 'score_type': 'supervised'},
        ],
        has_location=True,
        top_k=5,
    )
    lbl_tied = _decide_species_label(tied_local, has_location=True)
    assert '普通翠鸟' in lbl_tied and '待确认' not in lbl_tied and '非本地' not in lbl_tied

    # Exception: ALL local < 1% -> non-local suspect is #1 and MUST stay hidden from photo overlay
    all_sub_1 = apply_local_first_ordering(
        [
            {**bilingual('Cardinalis cardinalis'), 'confidence': 0.94, 'regional_boost': False, 'score_type': 'zeroshot'},
            {**bilingual('Alcedo atthis'), 'confidence': 0.004, 'regional_boost': True, 'score_type': 'zeroshot'},
        ],
        has_location=True,
        top_k=5,
    )
    lbl_sub_1 = _decide_species_label(all_sub_1, has_location=True)
    assert lbl_sub_1.startswith('疑似：') and '（非本地）' in lbl_sub_1

    app = QApplication.instance() or QApplication([])
    img = tmp_path / 'local_first_pill.jpg'
    Image.new('RGB', (600, 360), (45, 65, 50)).save(img)
    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths([img])
    wait(app, win)

    photo = win.photos[0]
    photo.location = resolve_location_query('浙江省')
    photo.birds = [
        # Subject #1: Non-local 75% > Local #1 12% (fresh v2.8 label) -> shows #1 普通翠鸟 · 86分
        {
            'box': [20, 40, 180, 220],
            'category': 'bird',
            'species': lbl_zs,
            'score': 86.0,
            'focus_status': '合焦清晰',
            'candidates': ordered,
        },
        # Subject #2: Legacy cached subject whose species was saved as 待确认/疑似 while candidates[0] is local #1 >= 1%
        {
            'box': [210, 40, 380, 220],
            'category': 'bird',
            'species': '待确认 / Uncertain',
            'score': 82.0,
            'focus_status': '合焦清晰',
            'candidates': tied_local,
        },
        # Subject #3: Exception (ALL local < 1%) -> MUST NOT stamp non-local suspect name onto image
        {
            'box': [410, 40, 580, 220],
            'category': 'bird',
            'species': lbl_sub_1,
            'score': 79.0,
            'focus_status': '合焦清晰',
            'candidates': all_sub_1,
        },
    ]
    win.viewer.redraw_overlays()
    win.update_info()
    app.processEvents()

    pill_texts = [
        it.text() for it in win.viewer.scene().items()
        if isinstance(it, QGraphicsSimpleTextItem)
    ]
    assert any(t == '#1 普通翠鸟 · 86分' for t in pill_texts), f'unexpected pills: {pill_texts}'
    assert any(t == '#2 普通翠鸟 · 82分' for t in pill_texts), f'unexpected pills: {pill_texts}'
    assert any(t == '#3 · 79分' for t in pill_texts), f'unexpected pills: {pill_texts}'
    assert not any('红雀' in t or '非本地' in t or '疑似' in t or '待确认' in t for t in pill_texts)
    win.close()


def test_v281_high_iso_large_crop_fast_and_accurate():
    """Large high-ISO close-up crops + full-frame context must stay fast and separate sharp vs OOF cleanly."""
    import time as _time
    import numpy as np
    from PIL import ImageFilter
    from birdcull.focus import assess_subject_focus

    rng = np.random.default_rng(20261208)
    # Build 2000x2000 context with a 1500x1500 close-up bird crop (simulates 61MP close-up without OOM/hang)
    w, h = 2000, 2000
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.full((h, w, 3), 92.0, dtype=np.float32)
    # Sharp fine feather texture inside [250:1750, 250:1750]
    box = (250, 250, 1750, 1750)
    cx, cy = 1000.0, 1000.0
    r = np.hypot(xx - cx, yy - cy)
    feathers = (
        28.0 * np.sin(xx * 0.42 + 0.15 * np.sin(yy * 0.08))
        + 18.0 * np.cos(yy * 0.36 - 0.1 * xx)
    ) * (r < 620.0)
    # Dark glossy bird eye highlight
    eye = np.exp(-((xx - 860.0) ** 2 + (yy - 860.0) ** 2) / (2.0 * 14.0 ** 2)) * (-70.0)
    spec = np.exp(-((xx - 855.0) ** 2 + (yy - 855.0) ** 2) / (2.0 * 3.5 ** 2)) * 165.0
    sharp_clean = np.clip(base + (feathers + eye + spec)[..., None], 0, 255).astype(np.uint8)
    sharp_ctx_im = Image.fromarray(sharp_clean, mode='RGB')
    # Add heavy ISO 12800 sensor noise AFTER optical imaging
    noise = rng.normal(0.0, 15.0, size=(h, w, 3)).astype(np.float32)
    sharp_noisy = Image.fromarray(np.clip(sharp_clean.astype(np.float32) + noise, 0, 255).astype(np.uint8), mode='RGB')
    oof_blurred = np.asarray(sharp_ctx_im.filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=np.float32)
    oof_noisy = Image.fromarray(np.clip(oof_blurred + noise, 0, 255).astype(np.uint8), mode='RGB')
    sharp_ctx_im.close()

    t0 = _time.perf_counter()
    crop_s = sharp_noisy.crop(box)
    try:
        res_sharp = assess_subject_focus(crop_s, context_image=sharp_noisy, context_box=box, iso=12800)
    finally:
        crop_s.close()
        sharp_noisy.close()
    dt_sharp = _time.perf_counter() - t0

    crop_o = oof_noisy.crop(box)
    try:
        res_oof = assess_subject_focus(crop_o, context_image=oof_noisy, context_box=box, iso=12800)
    finally:
        crop_o.close()
        oof_noisy.close()

    assert res_sharp['focus_regime'] == 'high_iso'
    assert res_oof['focus_regime'] == 'high_iso'
    assert res_sharp['score'] >= res_oof['score'] + 20.0, (res_sharp, res_oof)
    assert dt_sharp < 8.0, f'Large high-ISO crop took too long: {dt_sharp:.2f}s'


def test_v281_offthread_full_decode_debounce_and_missing_preview_resilience(tmp_path, monkeypatch):
    """Rapid zoomed navigation must debounce full decodes, skip stale tokens, build QImage off-thread, and survive missing previews."""
    import time
    import birdcull.ui.main_window as mw_mod
    from birdcull.app import Window
    from PySide6.QtWidgets import QApplication
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    src = tmp_path / 'photos'
    src.mkdir()
    paths = []
    for i in range(3):
        p = src / f'p{i}.jpg'
        Image.new('RGB', (2800, 1800), (30 + i * 40, 90, 120)).save(p)
        paths.append(p)

    win = Window(tmp_path / 'cache')
    win.show()
    win.import_paths(paths)
    wait(app, win)
    assert len(win.photos) == 3

    # Track full-resolution read_image invocations
    decode_calls: list[str] = []
    orig_read_image = mw_mod.read_image

    def tracked_read(path, full=False):
        if full:
            decode_calls.append(Path(path).name)
        return orig_read_image(path, full=full)

    monkeypatch.setattr(mw_mod, 'read_image', tracked_read)

    # 1. Rapid flipping with keep_zoom=True must coalesce into a single debounced full decode for the final photo
    win.keep_zoom.setChecked(True)
    win.viewer.zoom(1.5)
    wait(app, win)
    decode_calls.clear()

    win.film.setCurrentRow(1)
    app.processEvents()
    win.film.setCurrentRow(2)
    app.processEvents()
    # Immediately after flipping, debounced decode has not even spawned yet!
    assert decode_calls == []
    # Wait past the 90ms debounce timer + worker completion
    deadline = time.time() + 5.0
    while (not decode_calls or win.jobs or win._full_decode_timer.isActive()) and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert decode_calls == ['p2.jpg'], f'expected single coalesced decode for final photo, got {decode_calls}'
    assert win.viewer.full and win.viewer.photo.signature == win.photos[2].signature

    # 2. Off-thread QImage build with non-zero EV must swap full-res cleanly
    win.set_exposure_ev(1.0, persist=False)
    win.film.setCurrentRow(0)
    app.processEvents()
    win.current.exposure_ev = 1.0
    win.load_full(1.5)
    wait(app, win)
    assert win.viewer.full and abs(win.viewer._exposure_ev - 1.0) < 1e-3

    # 3. Stale token passed to load_full must abort BEFORE calling read_image
    decode_calls.clear()
    win.film.setCurrentRow(1)
    app.processEvents()
    win._full_decode_timer.stop()
    win._pending_full_args = None
    win.load_full(1.5)
    # Immediately invalidate token before worker finishes (or starts)
    win.load_token += 1
    wait(app, win)
    assert not win.viewer.full

    # 4. Missing/deleted preview file must NOT crash select_photo
    missing_prev = Path(win.photos[0].preview)
    missing_prev.unlink()
    win.film.setCurrentRow(0)
    app.processEvents()
    assert win.viewer.pixmap is None
    assert '预览缓存缺失' in win.statusBar().currentMessage()
    win.close()


def test_v281_catalog_async_user_edits_and_immutable_snapshots(tmp_path, monkeypatch):
    """Photo.from_dict must deep-copy mutable fields, Library.save must skip unchanged rows, and live culling during analysis must not block GUI."""
    from birdcull.app import Window
    from birdcull.catalog import Library
    from birdcull.models import Photo
    from PySide6.QtWidgets import QApplication
    from test_ui import wait

    lib = Library(tmp_path / 'cache_lib')
    p_file = tmp_path / 'bird.jpg'
    Image.new('RGB', (400, 300), (50, 100, 70)).save(p_file)
    photo = lib.import_one(p_file)
    photo.birds = [{'species': '普通翠鸟', 'score': 88.0, 'box': [10, 10, 100, 100]}]
    photo.location = {'region': '浙江省', 'place': '西湖'}
    lib.save([photo])

    # 1. Photo.from_dict must isolate mutable nested fields from Library.records
    loaded = Photo.from_dict(lib.records[photo.signature])
    loaded.birds.append({'species': 'mutated'})
    loaded.location['place'] = 'MUTATED'
    assert len(lib.records[photo.signature]['birds']) == 1
    assert lib.records[photo.signature]['location']['place'] == '西湖'

    # 2. Library.save() must skip SQLite write when rows are completely unchanged
    saved_unchanged = Photo.from_dict(lib.records[photo.signature])
    connect_calls = []
    orig_connect = lib._connect

    def counted_connect():
        connect_calls.append(1)
        return orig_connect()

    monkeypatch.setattr(lib, '_connect', counted_connect)
    lib.save([saved_unchanged])
    assert connect_calls == [], 'Library.save() should skip SQLite transaction for unchanged rows'

    # 3. save_user_edits() must update mark/EV without overwriting concurrent analysis results
    analyzed = Photo.from_dict(lib.records[photo.signature])
    analyzed.score = 93.5
    analyzed.focus_status = '合焦清晰'
    analyzed.ai_status = 'cuda · 已识别'
    analyzed.birds = [{'species': '普通翠鸟', 'score': 93.5, 'box': [12, 12, 120, 120]}]
    lib.save_analysis_fields(analyzed)

    stale_ui_copy = Photo.from_dict(lib.records[photo.signature])
    stale_ui_copy.score = 0.0
    stale_ui_copy.birds = []
    stale_ui_copy.mark = 'pick'
    stale_ui_copy.exposure_ev = 1.5
    lib.save_user_edits([
        (stale_ui_copy.signature, stale_ui_copy.mark, stale_ui_copy.group, stale_ui_copy.exposure_ev, stale_ui_copy.to_dict())
    ])

    reloaded = Library(tmp_path / 'cache_lib').records[photo.signature]
    assert reloaded['mark'] == 'pick'
    assert reloaded['exposure_ev'] == pytest.approx(1.5)
    assert reloaded['score'] == pytest.approx(93.5)
    assert reloaded['focus_status'] == '合焦清晰'
    assert len(reloaded['birds']) == 1

    # 4. mark() during self.analyzing=True must NOT synchronously call self.persist() on the GUI thread
    app = QApplication.instance() or QApplication([])
    win = Window(tmp_path / 'cache_ui')
    win.show()
    win.import_paths([p_file])
    wait(app, win)
    win.analyzing = True
    sync_persist_calls = []
    monkeypatch.setattr(win, 'persist', lambda *a, **k: sync_persist_calls.append(1))
    win.mark('pick')
    assert sync_persist_calls == [], 'mark() must defer SQLite writes off GUI thread while analyzing'
    assert win.photos[0].signature in win._dirty_sigs
    assert win._dirty_persist_timer.isActive()
    # Flush async timer and verify persistence
    win._dirty_persist_timer.stop()
    win._flush_dirty_async()
    wait(app, win)
    assert Library(tmp_path / 'cache_ui').records[win.photos[0].signature]['mark'] == 'pick'
    win.analyzing = False
    win.close()


def test_v281_hang_watchdog_ntstatus_exiftool_cache_and_fast_close(tmp_path, monkeypatch):
    """Verify hang watchdog traceback dump, 0xCFFFFFFF diagnostics, cached exiftool lookup, and non-blocking closeEvent."""
    import threading
    import time
    import birdcull.af_point as af_mod
    import birdcull.ui.main_window as mw_mod
    from birdcull.app import Window
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QApplication
    from test_ui import wait

    # 1. Watchdog respects pause/resume and writes stack dump when heartbeats cease
    crash_file = tmp_path / 'crash.log'
    with crash_file.open('w+', encoding='utf-8') as fh:
        monkeypatch.setattr(mw_mod, '_CRASH_LOG_FH', fh)
        wd = mw_mod._MainThreadWatchdog(threshold_sec=0.15, check_interval_sec=0.03)
        wd.pause()
        wd.start()
        time.sleep(0.24)
        fh.seek(0)
        assert 'MAIN THREAD HANG DETECTED' not in fh.read()
        wd.resume()
        time.sleep(0.26)
        wd.stop()
    text = crash_file.read_text('utf-8')
    assert 'MAIN THREAD HANG DETECTED' in text
    assert 'Current thread' in text or 'Thread 0x' in text

    # 2. bootstrap.py decodes 0xCFFFFFFF & windows-bootstrap.ps1 uses --list-paths with UTF-8 BOM + CRLF
    root = Path(__file__).resolve().parent.parent
    boot_src = (root / 'bootstrap.py').read_text('utf-8')
    assert '0xCFFFFFFF' in boot_src and 'STATUS_APPLICATION_HANG' in boot_src
    ps1_raw = (root / 'windows-bootstrap.ps1').read_bytes()
    assert ps1_raw.startswith(b'\xef\xbb\xbf')
    assert b'\r\n' in ps1_raw
    ps1_text = ps1_raw.decode('utf-8-sig')
    assert '--list-paths' in ps1_text

    # 3. af_point._find_exiftool caches shutil.which and refreshes if shutil.which changes
    which_calls = []

    def fake_which_1(name):
        which_calls.append(name)
        return None

    monkeypatch.setattr(af_mod.shutil, 'which', fake_which_1)
    assert af_mod._find_exiftool() is None
    assert af_mod._find_exiftool() is None
    assert len(which_calls) == 1

    def fake_which_2(name):
        which_calls.append(('v2', name))
        return '/fake/exiftool' if name == 'exiftool' else None

    monkeypatch.setattr(af_mod.shutil, 'which', fake_which_2)
    assert af_mod._find_exiftool() == '/fake/exiftool'
    assert af_mod._find_exiftool() == '/fake/exiftool'
    assert len(which_calls) == 2

    # 4. closeEvent must stop all timers and return rapidly even if a background job is still busy
    app = QApplication.instance() or QApplication([])
    p_file = tmp_path / 'c.jpg'
    Image.new('RGB', (400, 300), (70, 80, 90)).save(p_file)
    win = Window(tmp_path / 'cache_close')
    win.import_paths([p_file])
    wait(app, win)
    win._full_decode_timer.start()
    win._ev_render_timer.start()
    win._dirty_persist_timer.start()

    blocker = threading.Event()
    win.run_job(lambda _p: blocker.wait(3.0), lambda _r: None, kind='bg_decode')
    time.sleep(0.03)
    t0 = time.monotonic()
    ev = QCloseEvent()
    win.closeEvent(ev)
    dt = time.monotonic() - t0
    blocker.set()
    win.pool.waitForDone(2000)

    assert ev.isAccepted()
    assert dt < 0.8, f'closeEvent stalled GUI thread for {dt:.2f}s'
    assert not win._full_decode_timer.isActive()
    assert not win._ev_render_timer.isActive()
    assert not win._dirty_persist_timer.isActive()


def test_v282_predict_boxes_multi_tile_no_unbound_results():
    """predict_boxes() must iterate all tiled YOLO results without raising UnboundLocalError on del results."""
    import numpy as np
    from birdcull.birdid import BirdAnalysisEngine

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def cpu(self):
            return self

        def tolist(self):
            return list(self._arr)

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls_ids):
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls_ids)

        def __len__(self):
            return len(self.xyxy._arr)

    class _FakeMasks:
        def __init__(self, polys):
            self.xy = polys

    class _FakeDetector:
        def predict(self, crops, **_kwargs):
            # Return non-empty bird detections across MULTIPLE tiles (full frame + quadrants)
            out = []
            for idx, crop in enumerate(crops):
                cw, ch = crop.size
                box = [cw * 0.25, ch * 0.25, cw * 0.65, ch * 0.65]
                poly = np.array(
                    [[cw * 0.25, ch * 0.25], [cw * 0.65, ch * 0.25], [cw * 0.65, ch * 0.65], [cw * 0.25, ch * 0.65]],
                    dtype=np.float32,
                )
                out.append(
                    SimpleNamespace(
                        boxes=_FakeBoxes([box], [0.85 - idx * 0.05], [14]),
                        masks=_FakeMasks([poly]),
                    )
                )
            return out

    eng = object.__new__(BirdAnalysisEngine)
    eng.detector = _FakeDetector()
    eng.device = 'cpu'
    eng.min_area = 0.0003
    eng.bird_classes = [14]
    eng.class_names = {14: 'bird'}

    # Image >= 1000px triggers full frame + 4 quadrant tiles (5 regions total)
    img = Image.new('RGB', (2000, 1400), (60, 80, 70))
    try:
        boxes = eng.predict_boxes(img, classes=[14], conf=0.35)
    finally:
        img.close()
    assert len(boxes) >= 1
    assert all(b['category'] == 'bird' and 'polygon' in b for b in boxes)


def test_v29_raw_16bit_preview_tone_matching_and_base_curve_fallback(tmp_path, monkeypatch):
    """16-bit RAW tone matching aligns dark DRO/daylight/bimodal RAWs to camera previews while keeping focus decode untouched."""
    import io
    import sys
    import types
    import numpy as np
    from birdcull.exposure import apply_lut16_rgb, build_base_curve_lut16, build_preview_matched_lut16
    from birdcull.raw_io import read_image

    rng = np.random.default_rng(20261209)

    # 1. Dark Sony DRO scene (-1.5 EV RAW + shadow lift in camera JPEG)
    raw_lin = np.clip(rng.beta(1.5, 5.0, (240, 320)), 0.0, 1.0) * 0.45
    raw_srgb = raw_lin ** (1.0 / 2.2)
    rgb16 = np.repeat(np.round(raw_srgb * 65535.0).astype(np.uint16)[..., None], 3, axis=2)
    jpg_lin = np.clip((raw_lin * 2.3) ** 0.85, 0.0, 1.0)
    jpg_u8 = np.repeat(np.round((jpg_lin ** (1.0 / 2.2)) * 255.0).astype(np.uint8)[..., None], 3, axis=2)
    ref_im = Image.fromarray(jpg_u8, mode='RGB')
    lut, est_ev = build_preview_matched_lut16(rgb16, ref_im)
    ref_im.close()

    assert lut.shape == (65536,) and lut.dtype == np.uint8
    assert lut[0] == 0 and lut[-1] == 255
    assert np.all(np.diff(lut.astype(np.int32)) >= 0), 'tone LUT must be strictly non-decreasing'
    assert est_ev > 0.8
    out8 = apply_lut16_rgb(rgb16, lut)
    assert abs(float(np.median(out8)) - float(np.median(jpg_u8))) <= 4.0
    assert abs(float(np.percentile(out8, 95)) - float(np.percentile(jpg_u8, 95))) <= 6.0

    # 2. Bimodal dark bird + bright sky: lifts dark bird WITHOUT blowing out bright sky
    bi_raw = np.concatenate([rng.uniform(0.06, 0.18, (200, 160)), rng.uniform(0.84, 0.96, (200, 160))], axis=1)
    bi_ref = np.concatenate([rng.uniform(0.13, 0.34, (200, 160)), rng.uniform(0.89, 0.98, (200, 160))], axis=1)
    bi_rgb16 = np.repeat(np.round(bi_raw * 65535.0).astype(np.uint16)[..., None], 3, axis=2)
    bi_ref_im = Image.fromarray(np.repeat(np.round(bi_ref * 255.0).astype(np.uint8)[..., None], 3, axis=2), mode='RGB')
    bi_lut, _ = build_preview_matched_lut16(bi_rgb16, bi_ref_im)
    bi_ref_im.close()
    bi_out8 = apply_lut16_rgb(bi_rgb16, bi_lut)
    assert abs(float(np.percentile(bi_out8, 25)) / 255.0 - float(np.percentile(bi_ref, 25))) < 0.025
    assert abs(float(np.percentile(bi_out8, 90)) / 255.0 - float(np.percentile(bi_ref, 90))) < 0.025

    # 3. Pitch-black lens-cap frame must NOT amplify noise; base curve fallback lifts midtones gently
    black16 = np.full((64, 64, 3), 200, dtype=np.uint16)
    bright_ref = Image.new('RGB', (64, 64), (160, 160, 160))
    blk_lut, blk_ev = build_preview_matched_lut16(black16, bright_ref)
    bright_ref.close()
    assert blk_ev == 0.0 and int(blk_lut[200]) <= 2

    base_lut = build_base_curve_lut16()
    assert base_lut[0] == 0 and base_lut[-1] == 255
    assert np.all(np.diff(base_lut.astype(np.int32)) >= 0)
    assert int(base_lut[32768]) > 142  # noticeably brighter than raw 128 mid-gray

    # 4. End-to-end read_image() on a fake ARW: default (focus) uses 8-bit raw; match_preview=True uses 16-bit matched/fallback
    arw_path = tmp_path / 'sony_dro.ARW'
    arw_path.write_bytes(b'fake-arw')
    buf = io.BytesIO()
    Image.fromarray(jpg_u8, mode='RGB').save(buf, format='JPEG', quality=95)
    jpeg_bytes = buf.getvalue()

    calls: list[int] = []
    state = {'has_thumb': True}

    class _NoThumb(Exception):
        pass

    class _FakeRaw:
        sizes = SimpleNamespace(
            width=320,
            height=240,
            iwidth=320,
            iheight=240,
            crop_width=320,
            crop_height=240,
            crop_left_margin=0,
            crop_top_margin=0,
            flip=0,
        )

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            if not state['has_thumb']:
                raise _NoThumb('no thumb')
            return SimpleNamespace(format='JPEG', data=jpeg_bytes)

        def postprocess(self, **kw):
            bps = int(kw.get('output_bps', 8))
            calls.append(bps)
            if bps == 16:
                return rgb16.copy()
            return (rgb16 >> 8).astype(np.uint8)

    fake_rawpy = types.SimpleNamespace(
        ThumbFormat=SimpleNamespace(JPEG='JPEG', BITMAP='BITMAP'),
        LibRawNoThumbnailError=_NoThumb,
        LibRawUnsupportedThumbnailError=_NoThumb,
        LibRawFileUnsupportedError=type('_E1', (Exception,), {}),
        LibRawNotImplementedError=type('_E2', (Exception,), {}),
        LibRawDataError=type('_E3', (Exception,), {}),
        imread=lambda _p: _FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, 'rawpy', fake_rawpy)

    # Default read_image(full=True) (used by focus engine) -> raw 8-bit, untouched
    raw_default = read_image(arw_path, full=True)
    try:
        assert calls[-1] == 8
        assert raw_default.info['decode_source'] == 'RAW 原生完整解码'
        med_raw_default = float(np.median(np.asarray(raw_default)))
    finally:
        raw_default.close()

    # Viewer display decode (match_preview=True) -> 16-bit matched to camera JPEG
    raw_matched = read_image(arw_path, full=True, match_preview=True)
    try:
        assert calls[-1] == 16
        assert raw_matched.info['decode_source'] == 'RAW 16-bit 机内亮度匹配'
        assert raw_matched.info['tone_matched'] is True
        med_matched = float(np.median(np.asarray(raw_matched)))
        assert med_matched > med_raw_default + 25.0
        assert abs(med_matched - float(np.median(jpg_u8))) <= 5.0
    finally:
        raw_matched.close()

    # Fallback when RAW contains no embedded thumbnail -> 16-bit base curve
    state['has_thumb'] = False
    raw_fallback = read_image(arw_path, full=True, match_preview=True)
    try:
        assert calls[-1] == 16
        assert raw_fallback.info['decode_source'] == 'RAW 16-bit 基础曲线'
        assert float(np.median(np.asarray(raw_fallback))) > med_raw_default + 8.0
    finally:
        raw_fallback.close()


def test_v29_ui_match_raw_preview_toggle_persists_and_refreshes_zoomed_raw(tmp_path, monkeypatch):
    """UI checkbox defaults to True, persists across restarts, passes match_preview only for RAW, and refreshes live zoom."""
    import birdcull.ui.main_window as mw_mod
    from birdcull.app import Window
    from PySide6.QtWidgets import QApplication
    from test_ui import wait

    app = QApplication.instance() or QApplication([])
    cache = tmp_path / 'cache'
    src = tmp_path / 'photos'
    src.mkdir()
    jpg_path = src / 'sample.jpg'
    Image.new('RGB', (1600, 1200), (80, 100, 90)).save(jpg_path)

    arw_path = src / 'bird.ARW'
    arw_path.write_bytes(b'raw-bytes')
    arw_prev = cache / 'arw_prev.jpg'
    cache.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (1200, 900), (140, 140, 140)).save(arw_prev)

    win = Window(cache)
    win.show()
    assert win.match_raw_preview is True
    assert win.match_raw_preview_cb.isChecked() is True

    # Import JPEG and inject a RAW photo record cleanly
    win.import_paths([jpg_path])
    wait(app, win)
    from birdcull.models import Photo
    arw_photo = Photo(
        signature='sig-arw-test',
        path=str(arw_path),
        preview=str(arw_prev),
        thumb=str(arw_prev),
        timestamp=win.photos[0].timestamp + 1.0,
        time_source='EXIF',
        camera='Sony|ILCE-7RM6',
        feature=[],
        width=2400,
        height=1800,
        preview_width=1200,
        preview_height=900,
        group=win.photos[0].group,
    )
    win.photos.append(arw_photo)
    win._rebuild_photo_index()
    win.refresh_groups()

    recorded: list[tuple[str, object]] = []
    orig_read = mw_mod.read_image

    def fake_read(path, full=False, **kw):
        recorded.append((Path(path).name, kw.get('match_preview', '__OMITTED__')))
        if Path(path).suffix.lower() == '.arw':
            val = 140 if kw.get('match_preview') else 85
            im = Image.new('RGB', (2400, 1800), (val, val, val))
            im.info['decode_source'] = 'RAW 16-bit 机内亮度匹配' if kw.get('match_preview') else 'RAW 原生完整解码'
            return im
        return orig_read(path, full=full)

    monkeypatch.setattr(mw_mod, 'read_image', fake_read)

    # 1. Zooming JPEG must NOT pass match_preview
    win.film.setCurrentRow(0)
    app.processEvents()
    win.load_full(1.5)
    wait(app, win)
    assert recorded[-1] == ('sample.jpg', '__OMITTED__')

    # 2. Zooming ARW with checkbox ON passes match_preview=True
    win.film.setCurrentRow(1)
    app.processEvents()
    win._full_decode_timer.stop()
    win.load_full(1.5)
    wait(app, win)
    assert recorded[-1] == ('bird.ARW', True)
    assert win.viewer.full and win.current.decode_source == 'RAW 16-bit 机内亮度匹配'

    # 3. Unchecking toggle while zoomed on ARW immediately re-decodes in place without match_preview
    win.match_raw_preview_cb.setChecked(False)
    wait(app, win)
    assert recorded[-1] == ('bird.ARW', '__OMITTED__')
    assert win.current.decode_source == 'RAW 原生完整解码'
    win.close()

    # 4. Preference persists across Window restarts
    win2 = Window(cache)
    assert win2.match_raw_preview is False
    assert win2.match_raw_preview_cb.isChecked() is False
    win2.close()








