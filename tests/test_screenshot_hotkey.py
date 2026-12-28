"""Tests for v2.10.0 global screenshot bird recognition, hotkey management, and local-default metadata editing."""
from __future__ import annotations

import os
import time
from datetime import date, datetime
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QDateTime, QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

from birdcull.birdid import BirdAnalysisEngine
from birdcull.catalog import Library
from birdcull.ebird import fetch_ebird_local_species
from birdcull.hotkey import (
    DEFAULT_SCREENSHOT_HOTKEY,
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    GlobalHotkeyManager,
    parse_hotkey,
)
from birdcull.location import (
    detect_local_location_offline,
    empty_location,
    location_to_species_realm,
    season_label_for_month,
)
from birdcull.ui.dialogs import Settings
from birdcull.ui.main_window import Window
from birdcull.ui.screenshot import ScreenSnipOverlay, qpixmap_to_pil


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_for(predicate, timeout: float = 5.0) -> None:
    app = _app()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.015)
    app.processEvents()
    assert predicate()


def test_parse_hotkey_normalization_and_validation():
    assert DEFAULT_SCREENSHOT_HOTKEY == 'Ctrl+Alt+Shift+B'
    canon, mods, vk = parse_hotkey('shift + alt + ctrl + b')
    assert canon == 'Ctrl+Alt+Shift+B'
    assert mods == (MOD_CONTROL | MOD_ALT | MOD_SHIFT)
    assert vk == ord('B')

    canon_f, mods_f, vk_f = parse_hotkey('ctrl+alt+f9')
    assert canon_f == 'Ctrl+Alt+F9'
    assert mods_f == (MOD_CONTROL | MOD_ALT)
    assert vk_f == 0x78  # VK_F9

    # Bare function key is permitted; bare typing keys are rejected
    assert parse_hotkey('f10')[0] == 'F10'
    for bad in ('', 'B', '9', 'Ctrl+Alt', 'Ctrl+A+B', 'Ctrl+UnknownKey'):
        with pytest.raises(ValueError):
            parse_hotkey(bad)


def test_global_hotkey_manager_lifecycle_trigger_conflict_and_stop():
    _app()
    created: list[dict] = []

    class FakeBackend:
        def __init__(self, mods, vk, on_trigger, *, succeed=True, err=''):
            self.mods = mods
            self.vk = vk
            self.on_trigger = on_trigger
            self.succeed = succeed
            self.err = err
            self.started = False
            self.stopped = False
            created.append({'backend': self})

        def start(self):
            self.started = True
            return self.succeed, self.err

        def stop(self):
            self.stopped = True

    mgr = GlobalHotkeyManager(backend_factory=lambda m, v, cb: FakeBackend(m, v, cb, succeed=True))
    fired: list[int] = []
    mgr.triggered.connect(lambda: fired.append(1))

    assert mgr.register('shift+ctrl+alt+b', enabled=True) is True
    assert mgr.hotkey == 'Ctrl+Alt+Shift+B'
    assert mgr.is_global is True
    assert '已生效' in mgr.status_summary()

    first_backend = created[-1]['backend']
    first_backend.on_trigger()
    _app().processEvents()
    assert fired == [1]

    # Re-registering cleanly stops the old backend
    assert mgr.register('Ctrl+Alt+F9', enabled=True) is True
    assert first_backend.stopped is True
    assert mgr.hotkey == 'Ctrl+Alt+F9'

    # Conflict / registration failure falls back gracefully with clear warning
    mgr_conflict = GlobalHotkeyManager(
        backend_factory=lambda m, v, cb: FakeBackend(m, v, cb, succeed=False, err='快捷键已被占用')
    )
    assert mgr_conflict.register('Ctrl+Alt+Shift+B', enabled=True) is False
    assert mgr_conflict.is_global is False
    assert '已被占用' in mgr_conflict.status_summary()

    # Stop releases backend
    mgr.stop()
    assert created[-2]['backend'].stopped is True
    assert mgr.is_global is False


def test_detect_local_location_offline_and_season_labels():
    cn = detect_local_location_offline(tz_name='Asia/Shanghai', utc_offset_hours=8.0, sys_locale='zh_CN')
    assert cn['region'] == '中国大陆'
    assert cn['country_code'] == 'CN'
    assert cn['source'] == '本地默认'

    jp = detect_local_location_offline(tz_name='Asia/Tokyo', utc_offset_hours=9.0, sys_locale='ja_JP')
    assert jp['country_code'] == 'JP'
    assert location_to_species_realm(jp) == 'japan'

    tw = detect_local_location_offline(tz_name='Asia/Taipei', utc_offset_hours=8.0, sys_locale='zh_TW')
    assert tw['region'] == '中国台湾'

    us = detect_local_location_offline(tz_name='America/Los_Angeles', utc_offset_hours=-8.0, sys_locale='en_US')
    assert us['region'] == '北美洲'

    eu = detect_local_location_offline(tz_name='Europe/London', utc_offset_hours=0.0, sys_locale='en_GB')
    assert eu['region'] == '欧洲'

    au = detect_local_location_offline(tz_name='Australia/Sydney', utc_offset_hours=10.0, sys_locale='en_AU')
    assert au['region'] == '大洋洲'

    # Hemisphere-aware seasons
    assert season_label_for_month(4, lat=39.9) == '春季'
    assert season_label_for_month(4, lat=-33.8) == '秋季'
    assert season_label_for_month(12, lat=39.9) == '冬季'
    assert season_label_for_month(12, lat=-33.8) == '夏季'


def test_ebird_fetch_historic_date_vs_recent(tmp_path: Path):
    calls: list[str] = []

    def fake_fetch(url: str, api_key: str, timeout: float):
        calls.append(url)
        return [{'sciName': 'Alcedo atthis'}, {'sciName': 'Passer montanus'}]

    loc = {'region': '中国大陆', 'place': '北京市', 'country_code': 'CN', 'lat': 39.9, 'lon': 116.4}

    # Historic date (> 30 days ago) hits eBird historic endpoint and caches on disk
    hist_date = date(2023, 4, 15)
    sp1 = fetch_ebird_local_species('test-key', loc, cache_dir=tmp_path, fetcher=fake_fetch, obs_date=hist_date)
    assert sp1 == {'alcedo atthis', 'passer montanus'}
    assert len(calls) == 1
    assert '/data/obs/CN/historic/2023/4/15?' in calls[0]

    # Second call with same historic date hits disk cache (no extra network call)
    sp2 = fetch_ebird_local_species('test-key', loc, cache_dir=tmp_path, fetcher=fake_fetch, obs_date=hist_date)
    assert sp2 == sp1
    assert len(calls) == 1

    # Recent date uses geo/recent endpoint
    sp3 = fetch_ebird_local_species('test-key', loc, cache_dir=tmp_path, fetcher=fake_fetch, obs_date=date.today())
    assert sp3 == sp1
    assert len(calls) == 2
    assert '/data/obs/geo/recent?' in calls[1]


def test_engine_identify_image_detected_and_whole_crop_fallback():
    class FakeBioCLIP:
        def classify_with_cache(self, crop, realm='', use_regional_prior=True, local_species=None, top_k=5):
            raw_cache = {
                'scale': 20.0,
                'entries': [
                    {
                        'name': '普通翠鸟 / Common Kingfisher',
                        'name_zh': '普通翠鸟',
                        'name_en': 'Common Kingfisher',
                        'scientific': 'Alcedo atthis',
                        'logit': 0.88,
                    },
                    {
                        'name': '主红雀 / Northern Cardinal',
                        'name_zh': '主红雀',
                        'name_en': 'Northern Cardinal',
                        'scientific': 'Cardinalis cardinalis',
                        'logit': 0.86,
                    },
                ],
            }
            cands = [
                {
                    'name': '普通翠鸟 / Common Kingfisher',
                    'name_zh': '普通翠鸟',
                    'name_en': 'Common Kingfisher',
                    'scientific': 'Alcedo atthis',
                    'confidence': 0.72,
                    'regional_boost': realm == 'east_asia',
                    'regional_source': 'IOC' if realm == 'east_asia' else '',
                }
            ]
            return cands, raw_cache

    eng = BirdAnalysisEngine.__new__(BirdAnalysisEngine)
    eng.use_regional_prior = True
    eng.api_config = {}
    eng.classifier_loaded = True
    eng.bioclip = FakeBioCLIP()
    eng.birdtrace = None
    eng.timm_model = None
    eng.api_provider = None
    eng.bird_classes = [14]

    img = Image.new('RGB', (200, 140), (80, 120, 90))
    loc_cn = {'region': '中国大陆', 'place': '北京市', 'country_code': 'CN'}

    # Case A: YOLO detects a bird box
    eng.predict_boxes = lambda im, classes=None, conf=0.25: [
        {'box': [20.0, 15.0, 160.0, 120.0], 'confidence': 0.91, 'category': 'bird', 'category_label': '鸟类'}
    ]
    res_det = eng.identify_image(img, location=loc_cn)
    assert len(res_det) == 1
    assert not res_det[0].get('whole_crop_fallback')
    assert 'raw_logits_cache' in res_det[0]
    assert '普通翠鸟' in res_det[0]['species']

    # Case B: YOLO detects 0 boxes on a tight user snip -> falls back to whole snipped region
    eng.predict_boxes = lambda im, classes=None, conf=0.25: []
    res_fb = eng.identify_image(img, location=loc_cn)
    assert len(res_fb) == 1
    assert res_fb[0].get('whole_crop_fallback') is True
    assert res_fb[0]['box'] == [0.0, 0.0, 200.0, 140.0]
    assert 'raw_logits_cache' in res_fb[0]


def test_qpixmap_to_pil_odd_stride_and_snip_overlay_hidpi():
    _app()

    # Non-multiple-of-4 width (153x101) tests bytesPerLine stride accuracy
    odd_pix = QPixmap(153, 101)
    odd_pix.fill(QColor(20, 40, 60))
    p = QPainter(odd_pix)
    p.fillRect(QRect(0, 0, 76, 50), QColor(200, 30, 40))
    p.fillRect(QRect(76, 50, 77, 51), QColor(30, 190, 50))
    p.end()

    pil_odd = qpixmap_to_pil(odd_pix)
    assert pil_odd.size == (153, 101)
    assert pil_odd.getpixel((10, 10)) == (200, 30, 40)
    assert pil_odd.getpixel((140, 90)) == (30, 190, 50)
    assert pil_odd.getpixel((140, 10)) == (20, 40, 60)

    # HiDPI pixmap: 300x200 physical pixels at 1.5 DPR -> 200x133 logical size
    hidpi = QPixmap(300, 200)
    hidpi.fill(QColor(10, 20, 30))
    p2 = QPainter(hidpi)
    p2.fillRect(QRect(30, 30, 150, 120), QColor(220, 150, 40))
    p2.end()
    hidpi.setDevicePixelRatio(1.5)

    ov = ScreenSnipOverlay(hidpi)
    assert ov.width() == 200
    assert ov.height() == 133

    # Tiny click is rejected
    assert ov.crop_logical_rect(QRect(10, 10, 4, 4)) is None

    # Drag selection emits exact physical pixel crop
    captured: list[Image.Image] = []
    ov.region_captured.connect(captured.append)

    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(20, 20),
        QPointF(20, 20),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(119, 99),
        QPointF(119, 99),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(119, 99),
        QPointF(119, 99),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    ov.mousePressEvent(press)
    ov.mouseMoveEvent(move)
    ov.mouseReleaseEvent(release)
    assert len(captured) == 1
    cropped = captured[0]
    assert 145 <= cropped.width <= 155
    assert 115 <= cropped.height <= 125
    assert cropped.getpixel((cropped.width // 2, cropped.height // 2)) == (220, 150, 40)
    ov.close()

    # Escape cancels overlay
    ov2 = ScreenSnipOverlay(hidpi)
    cancelled: list[bool] = []
    ov2.cancelled.connect(lambda: cancelled.append(True))
    esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    ov2.keyPressEvent(esc)
    assert cancelled == [True]
    ov2.close()


def test_screenshot_dialog_local_default_live_location_datetime_rerank_manual_and_save(tmp_path: Path):
    _app()
    cache_dir = tmp_path / 'cache'
    win = Window(cache=cache_dir)
    win.location = empty_location()

    # Fake resident engine returning dual-realm logits cache so location edits rerank in <1ms
    class FakeScreenshotEngine:
        device = 'cpu-test'
        classifier_loaded = True

        def __init__(self):
            self.calls = 0

        def update_options(self, **_kwargs):
            pass

        def identify_image(self, image, location=None, obs_date=None, sub_progress=None, is_cancelled=None):
            self.calls += 1
            if sub_progress:
                sub_progress(0.5, '测试识别中…')
            raw_logits = {
                'scale': 20.0,
                'entries': [
                    {
                        'name': '普通翠鸟 / Common Kingfisher',
                        'name_zh': '普通翠鸟',
                        'name_en': 'Common Kingfisher',
                        'scientific': 'Alcedo atthis',
                        'logit': 0.85,
                    },
                    {
                        'name': '主红雀 / Northern Cardinal',
                        'name_zh': '主红雀',
                        'name_en': 'Northern Cardinal',
                        'scientific': 'Cardinalis cardinalis',
                        'logit': 0.86,
                    },
                ],
            }
            return [
                {
                    'box': [10.0, 10.0, 110.0, 90.0],
                    'confidence': 0.94,
                    'category': 'bird',
                    'category_label': '鸟类',
                    'species': '主红雀 / Northern Cardinal',
                    'candidates': [
                        {
                            'name': '主红雀 / Northern Cardinal',
                            'name_zh': '主红雀',
                            'name_en': 'Northern Cardinal',
                            'scientific': 'Cardinalis cardinalis',
                            'confidence': 0.55,
                            'regional_boost': False,
                        },
                        {
                            'name': '普通翠鸟 / Common Kingfisher',
                            'name_zh': '普通翠鸟',
                            'name_en': 'Common Kingfisher',
                            'scientific': 'Alcedo atthis',
                            'confidence': 0.45,
                            'regional_boost': False,
                        },
                    ],
                    'raw_logits_cache': raw_logits,
                }
            ]

    fake_engine = FakeScreenshotEngine()
    win.engine = fake_engine
    win._engine_sig = win._engine_signature()
    win._engine_det_sig = win._engine_detector_signature()

    snip_img = Image.new('RGB', (160, 120), (40, 90, 130))
    win.start_screenshot_identify(test_image=snip_img, auto_ip_refine=False)
    dlg = win._screenshot_dialog
    assert dlg is not None
    # When main window is hidden/minimized, screenshot dialog stays un-owned top-level so Windows always surfaces it
    assert dlg.parent() is None

    # 1. Default location must be local (never '未指定')
    init_loc = dlg.current_location()
    assert init_loc['region'] != '未指定'

    # Wait for async recognition to finish
    _wait_for(lambda: (not win.analyzing) and len(dlg.current_birds()) == 1)
    assert fake_engine.calls == 1

    # 2. Switch shooting location to Beijing (East Asia) -> instant <1ms rerank puts Common Kingfisher #1!
    dlg.location_search.set_query('中国大陆 · 北京市')
    _app().processEvents()
    assert fake_engine.calls == 1  # Zero model re-runs!
    birds_cn = dlg.current_birds()
    assert birds_cn[0]['candidates'][0]['scientific'] == 'Alcedo atthis'
    assert birds_cn[0]['candidates'][0]['regional_boost'] is True
    assert '普通翠鸟' in birds_cn[0]['species']

    # 3. Switch shooting location to USA (North America) -> instant rerank puts Northern Cardinal #1!
    dlg.location_search.set_query('美国')
    _app().processEvents()
    assert fake_engine.calls == 1
    birds_us = dlg.current_birds()
    assert birds_us[0]['candidates'][0]['scientific'] == 'Cardinalis cardinalis'
    assert birds_us[0]['candidates'][0]['regional_boost'] is True
    assert '主红雀' in birds_us[0]['species']

    # 4. Edit shooting date & time -> season badge & formatted output update cleanly
    target_dt = datetime(2024, 5, 18, 7, 30, 0)
    dlg.datetime_edit.setDateTime(QDateTime(2024, 5, 18, 7, 30, 0))
    _app().processEvents()
    assert dlg.current_datetime() == target_dt
    assert '春季' in dlg.season_badge.text()

    # 5. Manual species override works
    assert dlg.apply_manual_species(
        0,
        {
            'name': '白鹡鸰 / White Wagtail',
            'name_zh': '白鹡鸰',
            'name_en': 'White Wagtail',
            'scientific': 'Motacilla alba',
        },
    )
    assert dlg.current_birds()[0]['manual_species'] is True
    assert '白鹡鸰' in dlg.primary_species_label.text()

    # Copy summary includes species, location, and edited timestamp
    summary_text = dlg.format_result_text()
    assert '白鹡鸰' in summary_text
    assert '2024-05-18 07:30:00' in summary_text

    # 6. Save to library persists exact edited date/time, location, and species into SQLite
    saved = dlg.save_to_library()
    assert saved is not None
    assert Path(saved.path).is_file()
    assert Path(saved.path).parent == cache_dir / 'screenshots'
    assert saved.timestamp == pytest.approx(target_dt.timestamp(), abs=1.0)
    assert saved.location['region'] == '北美洲'
    assert len(win.photos) == 1

    # 7. Editing date/time and saving again updates the same photo record in-place (no duplicates)
    updated_dt = datetime(2025, 10, 1, 9, 15, 0)
    dlg.datetime_edit.setDateTime(QDateTime(2025, 10, 1, 9, 15, 0))
    dlg.location_search.set_query('中国大陆 · 上海市')
    _app().processEvents()
    saved2 = dlg.save_to_library()
    assert saved2 is saved
    assert len(win.photos) == 1
    assert saved2.location['place'] == '上海市'
    assert saved2.timestamp == pytest.approx(updated_dt.timestamp(), abs=1.0)

    # 8. Restarting Library restores the saved screenshot with exact location & edited date/time!
    reloaded = Library(cache_dir).load_existing()
    assert len(reloaded) == 1
    assert reloaded[0].location['place'] == '上海市'
    assert reloaded[0].timestamp == pytest.approx(updated_dt.timestamp(), abs=1.0)
    assert '白鹡鸰' in reloaded[0].birds[0]['species']
    assert any(day == '2025-10-01' for day, _cnt in win.available_dates())
    assert any('白鹡鸰' in disp for _key, disp, _cnt in win.available_species())

    dlg.close()
    win.close()


def test_settings_hotkey_validation_persistence_and_clean_close(tmp_path: Path, monkeypatch):
    _app()
    cache_dir = tmp_path / 'cache'
    win = Window(cache=cache_dir)
    assert win.screenshot_hotkey == DEFAULT_SCREENSHOT_HOTKEY
    assert win.screenshot_hotkey_enabled is True

    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda _p, title, text: warnings.append(f'{title}: {text}'))

    # Settings dialog rejects bare typing key 'B'
    dlg = Settings(win)
    dlg.screenshot_hotkey_enabled.setChecked(True)
    dlg.screenshot_hotkey.setCurrentText('B')
    dlg.accept()
    assert warnings and '快捷键' in warnings[-1]
    assert dlg.result() == 0

    # Valid custom shortcut normalizes and saves cleanly
    dlg.screenshot_hotkey.setCurrentText('shift+ctrl+f10')
    dlg.accept()
    assert dlg.result() == 1
    assert dlg.screenshot_hotkey_text() == 'Ctrl+Shift+F10'

    win.screenshot_hotkey = dlg.screenshot_hotkey_text()
    win.screenshot_hotkey_enabled = False
    win._apply_screenshot_hotkey()
    win.save_preferences()
    win.close()
    assert win._hotkey_manager.is_global is False

    # Reloaded Window restores saved shortcut & enabled flag
    win2 = Window(cache=cache_dir)
    assert win2.screenshot_hotkey == 'Ctrl+Shift+F10'
    assert win2.screenshot_hotkey_enabled is False
    win2.close()
