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
    assert loc_used['lat'] == pytest.approx(36.89)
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
        'Staphida castaniceps',  # 栗耳凤鹛 (Himalayas to NW Thailand)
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



