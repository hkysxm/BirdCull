"""Deterministic checks for import, live editing and delayed worker completions."""
import io
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from urllib import request

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from birdcull.birdid import BirdAnalysisEngine, CustomBirdIDAPIProvider
from birdcull.catalog import Library
from birdcull.grouping import group_photos
from birdcull.models import Photo
from birdcull.ui import main_window as mw


def spin_until(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert predicate()


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'bird.jpg'
    Image.new('RGB', (320, 240), 'red').save(path)
    win = mw.Window(tmp_path / 'cache')
    win.show()
    errors = []
    monkeypatch.setattr(win, 'error', errors.append)
    win.import_paths([path])
    spin_until(lambda: not win.jobs)
    win.auto_advance.setChecked(False)
    yield win
    win.close()
    app.processEvents()
    assert not errors


def test_grouping_runs_on_worker_and_preserves_live_edits(window, tmp_path, monkeypatch):
    first = window.current
    first.group = 'manual'
    window.persist()
    other = tmp_path / 'other.jpg'
    Image.new('RGB', (320, 240), 'red').save(other)
    calls = []

    def grouping(photos, *args, **kwargs):
        calls.append(threading.current_thread())
        assert first is not next(p for p in photos if p.signature == first.signature)
        group_photos(photos, *args, **kwargs)

    monkeypatch.setattr(mw, 'group_photos', grouping)
    window.import_paths([other])
    window.set_exposure_ev(1.2)
    spin_until(lambda: not window.jobs)
    assert {p.group for p in window.photos} == {'manual'}
    assert first.exposure_ev == 1.2
    window.regroup()
    spin_until(lambda: not window.jobs)
    restored = Library(window.library.cache).load_existing()
    assert len(restored) == 2
    assert len({p.group for p in restored}) == 1 and restored[0].group != 'manual'
    assert next(p for p in restored if p.signature == first.signature).exposure_ev == 1.2
    assert len(calls) == 2 and threading.main_thread() not in calls


def test_grouping_tie_gap_and_legacy_features():
    def photo(n, t, value):
        return Photo(str(n), str(n), '', t, 'EXIF', 'camera', 100, 100, [value] * 288)

    photos = [photo(1, 0, 0), photo(2, 1, 0.25), photo(3, 2, 0.125), photo(4, 6, 0.25)]
    group_photos(photos, gap=3, threshold=0.125)
    assert [p.group for p in photos] == ['1', '2', '2', '4']
    photos.append(replace(photos[-1], signature='5', timestamp=7, feature=[]))
    group_photos(photos, gap=3, threshold=0.125)
    assert [p.group for p in photos] == ['1', '2', '2', '4', '5']


def test_delayed_reject_cannot_overwrite_pick_at_analysis_end(window, monkeypatch):
    started, finish_analysis = threading.Event(), threading.Event()
    saving, release = threading.Event(), threading.Event()
    writes = []
    save = window.library.save_user_edits

    def delayed(edits):
        writes.append(edits[0][1])
        saving.set()
        assert release.wait(5)
        save(edits)

    class Engine:
        device = 'cpu'

        def analyze(self, p):
            started.set()
            assert finish_analysis.wait(5)
            p.score = 85.0

    window.engine = Engine()
    monkeypatch.setattr(window.library, 'save_user_edits', delayed)
    window._start_analyze_targets(window.photos, {})
    try:
        assert started.wait(5)
        window.mark('reject')
        window._flush_dirty_async()
        assert saving.wait(5)
        window.mark('pick')
        window.set_exposure_ev(1.2)
        finish_analysis.set()
        spin_until(lambda: not window.analyzing)
        assert writes == ['reject']
        assert window.current.mark == 'pick'
    finally:
        finish_analysis.set()
        release.set()
    spin_until(lambda: not window.jobs)
    assert writes == ['reject', 'pick']
    restored, = Library(window.library.cache).load_existing()
    assert (restored.mark, restored.exposure_ev, restored.score) == ('pick', 1.2, 85.0)


def test_close_drains_edits_even_with_decode_pool_saturated(window, monkeypatch):
    busy = threading.Barrier(window.pool.maxThreadCount() + 1)
    decode_gate, save_gate = threading.Event(), threading.Event()
    saving = threading.Event()
    save = window.library.save_user_edits

    def decode(_progress):
        busy.wait(5)
        decode_gate.wait(5)

    def delayed(edits):
        saving.set()
        assert save_gate.wait(5)
        save(edits)

    monkeypatch.setattr(window.library, 'save_user_edits', delayed)
    for _ in range(window.pool.maxThreadCount()):
        window.run_job(decode, lambda _: None)
    try:
        busy.wait(5)
        window.set_analyzing(True)
        window.mark('reject')
        window._flush_dirty_async()
        assert saving.wait(2)
        window.set_analyzing(False)
        window.mark('pick')
        assert not window.close()
        assert not window.close()
        assert window.isVisible()
    finally:
        save_gate.set()
        decode_gate.set()
    spin_until(lambda: not window.isVisible())
    restored, = Library(window.library.cache).load_existing()
    assert restored.mark == 'pick'


@pytest.mark.parametrize('live', [False, True])
def test_disk_failure_retains_dirty_and_retries_latest_edits(window, monkeypatch, live):
    window.set_analyzing(live)
    signature = window.current.signature
    working = window.library._connect

    def disk_full():
        raise OSError('disk full')

    monkeypatch.setattr(window.library, '_connect', disk_full)
    window.set_exposure_ev(1.2, persist=False)
    window._flush_dirty()
    spin_until(lambda: not window.jobs)
    assert signature in window._dirty_sigs
    assert window._dirty_persist_timer.isActive()
    assert window._save_warning.isVisible()
    window.mark('pick')
    assert not window.close()
    spin_until(lambda: not window.jobs)
    assert window.isVisible() and not window._close_after_cancel
    monkeypatch.setattr(window.library, '_connect', working)
    spin_until(lambda: not window._dirty_sigs and not window.jobs)
    assert not window._save_warning.isVisible()
    restored, = Library(window.library.cache).load_existing()
    assert (restored.mark, restored.exposure_ev) == ('pick', 1.2)
    window.set_analyzing(False)


def test_replaced_path_never_restores_stale_preview_or_rejection(window):
    old = window.current
    old.birds = [{'species': 'old'}]
    window.mark('reject')
    path = Path(old.path)
    Image.new('RGB', (340, 240), 'blue').save(path)
    assert not Library(window.library.cache).load_existing()
    window.import_paths([path])
    spin_until(lambda: not window.jobs)
    window.mark('pick')
    window.close()
    current, = Library(window.library.cache).load_existing()
    assert current.signature != old.signature and current.mark == 'pick'
    assert not current.birds
    with Image.open(current.preview) as preview:
        assert preview.getpixel((0, 0))[2] > 240


def test_late_edit_does_not_recreate_forgotten_record(window):
    sig = window.current.signature
    window.library.forget([sig], remove_cache_files=False)
    window.library.save_user_edits([(sig, 'reject', 'old', 1.2, {})])
    assert sig not in Library(window.library.cache).records


def test_toggle_raw_matching_during_first_decode(window, monkeypatch):
    window.current.path = str(Path(window.current.path).with_suffix('.ARW'))
    started, release = threading.Event(), threading.Event()
    modes = []

    def decode(path, full, match_preview=False):
        modes.append(match_preview)
        if match_preview:
            started.set()
            assert release.wait(5)
        image = Image.new('RGB', (640, 480), 'red' if match_preview else 'blue')
        image.info['decode_source'] = 'matched' if match_preview else 'original'
        return image

    monkeypatch.setattr(mw, 'read_image', decode)
    window.load_full(1.5, (0.25, 0.75))
    try:
        assert started.wait(5) and not window.viewer.full
        window.match_raw_preview_cb.setChecked(False)
        assert window.full_pending[1:] == (1.5, (0.25, 0.75))
        spin_until(lambda: window.viewer.full)
    finally:
        release.set()
    spin_until(lambda: not window.jobs)
    assert modes == [True, False]
    assert window.current.decode_source == 'original'
    assert window.viewer._base_image.getpixel((0, 0)) == (0, 0, 255)


def test_custom_birdid_null_confidence_does_not_repeat_detection(window, monkeypatch):
    calls = []
    engine = BirdAnalysisEngine.__new__(BirdAnalysisEngine)
    engine.device = 'cpu'
    engine.api_config = {}
    engine.api_provider = CustomBirdIDAPIProvider('https://example.invalid/birdid')

    def detect(image):
        calls.append('detect')
        return [{'box': [40, 30, 220, 180], 'confidence': 0.9, 'category': 'bird'}]

    def response(*args, **kwargs):
        calls.append('request')
        return io.BytesIO(b'{"candidates":[{"label":"Unknown","confidence":null}]}')

    engine.predict_boxes = detect
    window.engine = engine
    monkeypatch.setattr(request, 'urlopen', response)
    window._start_analyze_targets(window.photos, {})
    spin_until(lambda: not window.jobs)
    assert calls == ['detect', 'request']
    subject, = window.current.birds
    assert not subject['candidates'] and '待确认' in subject['species']

    data = [{'confidence': ''}, {'score': 'nan'}, {'confidence': [], 'label': 'bad'},
            {'confidence': None, 'score': 93, 'label': 'Alcedo atthis'}]
    monkeypatch.setattr(request, 'urlopen', lambda *a, **kw: io.BytesIO(json.dumps(data).encode()))
    with Image.new('RGB', (50, 50)) as crop:
        candidate, = engine.api_provider.classify(crop)
    assert candidate['confidence'] == pytest.approx(0.93)


def test_internal_type_error_is_reported_once(window, monkeypatch):
    errors = []
    calls = []

    class Engine:
        device = 'cpu'

        def analyze(self, photo, **kwargs):
            calls.append(photo.signature)
            raise TypeError('bad detector output')

    monkeypatch.setattr(window, 'error', errors.append)
    window.engine = Engine()
    window._start_analyze_targets(window.photos, {})
    spin_until(lambda: not window.jobs)
    assert calls == [window.current.signature]
    assert len(errors) == 1 and 'bad detector output' in errors[0]


def test_cancel_mid_import_preserves_imported_photos_and_avoids_orphan_cache(tmp_path):
    app = QApplication.instance() or QApplication([])
    src = tmp_path / 'src'
    src.mkdir()
    paths = []
    for i in range(4):
        p = src / f'img_{i}.jpg'
        Image.new('RGB', (200, 150), (30 * i, 80, 120)).save(p)
        paths.append(p)

    cache = tmp_path / 'cache'
    win = mw.Window(cache)
    orig_import_one = win.library.import_one
    imported = 0

    def cancelling_import_one(path):
        nonlocal imported
        res = orig_import_one(path)
        imported += 1
        if imported == 2:
            win.cancel()
        return res

    win.library.import_one = cancelling_import_one
    win.import_paths(paths)
    spin_until(lambda: not win.jobs)
    assert imported == 2
    assert len(win.photos) == 2
    assert all(p.group for p in win.photos)

    reloaded = Library(cache).load_existing()
    assert len(reloaded) == 2
    assert {p.signature for p in reloaded} == {p.signature for p in win.photos}
    cached_previews = list(cache.glob('*.jpg'))
    assert len(cached_previews) == 2
    win.close()
    app.processEvents()


def test_reimport_replaced_path_prunes_old_record_and_preview_cache(window):
    old = window.current
    old_sig = old.signature
    old_preview = Path(old.preview)
    assert old_preview.is_file()

    path = Path(old.path)
    Image.new('RGB', (340, 240), 'blue').save(path)
    window.import_paths([path])
    spin_until(lambda: not window.jobs)

    assert len(window.photos) == 1
    assert window.photos[0].signature != old_sig
    assert not window.library.has_record(old_sig)
    assert not old_preview.exists()


def test_import_save_failure_skips_auto_analyze_and_force_close_commits_full_save(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    p1 = tmp_path / 'p1.jpg'
    Image.new('RGB', (200, 150), (80, 90, 70)).save(p1)
    cache = tmp_path / 'cache'
    win = mw.Window(cache)
    win.show()

    # 1. Import save failure must NOT chain into auto-analyze
    orig_save = win.library.save
    monkeypatch.setattr(win.library, 'save', lambda _photos: (_ for _ in ()).throw(OSError('disk full')))
    analyzed = []

    class FakeEng:
        device = 'cpu'

        def analyze(self, photo):
            analyzed.append(photo.signature)

    win.engine = FakeEng()
    win.import_paths(
        [p1],
        auto_analyze_plan={'location': {}, 'focus_mode': 'detected', 'override_loc': False, 'focus_only': True},
    )
    spin_until(lambda: not win._task_jobs)
    assert analyzed == []
    assert len(win._full_save_sigs) == 1
    assert win._save_warning.isVisible()

    # Restore disk, then simulate hung analysis worker while _full_save_sigs is still pending
    monkeypatch.setattr(win.library, 'save', orig_save)
    sig = win.photos[0].signature
    win.photos[0].mark = 'pick'
    win.photos[0].location = {'region': '浙江省', 'place': '西湖'}
    win._dirty_sigs.add(sig)
    win._full_save_sigs.add(sig)

    gate = threading.Event()
    started = threading.Event()

    class HungEngine:
        device = 'cpu'

        def analyze(self, photo):
            started.set()
            gate.wait(5.0)

    win.engine = HungEngine()
    win._start_analyze_targets(win.photos, {})
    assert started.wait(5.0)

    # Track _save_pool drain on close
    save_pool_waits = []
    orig_wait = win._save_pool.waitForDone

    def tracked_wait(ms=-1):
        save_pool_waits.append(ms)
        return orig_wait(ms)

    monkeypatch.setattr(win._save_pool, 'waitForDone', tracked_wait)

    try:
        # 1st close waits for task; 2nd close (force) commits full save via _save_pool and closes without deadlock
        assert not win.close()
        assert win.isVisible()
        win.close()
        spin_until(lambda: not win.isVisible(), timeout=5.0)
    finally:
        gate.set()
        win.pool.waitForDone(2000)
        win._save_pool.waitForDone(2000)

    assert save_pool_waits, '_save_pool.waitForDone must be called during closeEvent'
    restored, = Library(cache).load_existing()
    assert restored.mark == 'pick'
    assert restored.location == {'region': '浙江省', 'place': '西湖'}


def test_dongniao_api_skips_invalid_entries_and_null_or_nan_confidences(monkeypatch):
    from birdcull.birdid import DongniaoAPIProvider

    provider = DongniaoAPIProvider('fake-key')
    responses = iter([
        [1000, 'job-42'],
        [
            1000,
            [
                'not-a-dict',
                {'list': 'not-a-list'},
                {
                    'list': [
                        [None, 'Unknown'],
                        ['', 'Empty'],
                        ['nan', 'NaN Bird'],
                        [[], 'List Conf'],
                        [92.5, 'Alcedo atthis'],
                        ['0.65', 'Parus major'],
                    ]
                },
            ],
        ],
    ])
    monkeypatch.setattr(provider, '_post', lambda _body, _ctype: next(responses))
    monkeypatch.setattr('birdcull.birdid.time.sleep', lambda _s: None)
    with Image.new('RGB', (64, 64), 'green') as crop:
        cands = provider.classify(crop)
    assert len(cands) == 2
    assert cands[0]['confidence'] == pytest.approx(0.925)
    assert cands[1]['confidence'] == pytest.approx(0.65)

