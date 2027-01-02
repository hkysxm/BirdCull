"""Tests for v2.11.0 SD card safety protection, picked photo export, and fast AI model loading."""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QMessageBox

from birdcull.bioclip import (
    _find_local_openclip_checkpoint,
    _read_openclip_embed_dim,
    _resolve_openclip_source,
)
from birdcull.birdtrace import BirdTraceClassifier, _resolve_birdtrace_files
from birdcull.catalog import Library, export_picked_photos, is_removable_path, trash_photos
from birdcull.raw_io import discover
from birdcull.ui.main_window import Window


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


def test_discover_skips_sd_card_system_dirs_and_appledouble(tmp_path: Path):
    sd = tmp_path / 'sd_card'
    real_dir = sd / 'DCIM' / '100MSDCF'
    real_dir.mkdir(parents=True)
    real_photo = real_dir / 'DSC00001.JPG'
    Image.new('RGB', (120, 90), (40, 120, 80)).save(real_photo)

    # macOS AppleDouble hidden sidecar & hidden dotfile
    (real_dir / '._DSC00001.JPG').write_bytes(b'appledouble-garbage')
    (real_dir / '.hidden.jpg').write_bytes(b'hidden')

    # Camera / OS system folders that should never be scanned
    for sys_dir in ('AVF_INFO', 'PRIVATE/M4ROOT', 'System Volume Information', '$RECYCLE.BIN', '.Trashes', '__MACOSX'):
        d = sd / sys_dir
        d.mkdir(parents=True)
        Image.new('RGB', (64, 64), (10, 10, 10)).save(d / 'ignored.jpg')

    found = list(discover(sd))
    assert found == [real_photo]


def test_is_removable_path_and_trash_photos_protection(tmp_path: Path):
    # Drive type 2 = DRIVE_REMOVABLE (SD card), 3 = DRIVE_FIXED (local SSD)
    assert is_removable_path('J:\\DCIM\\DSC0001.ARW', _drive_type_getter=lambda r: 2 if r.startswith('J:') else 3) is True
    assert is_removable_path('D:\\Photos\\DSC0001.ARW', _drive_type_getter=lambda r: 2 if r.startswith('J:') else 3) is False

    lib = Library(tmp_path / 'cache')
    src = tmp_path / 'sd_photo.jpg'
    Image.new('RGB', (200, 150), (90, 130, 70)).save(src)
    photo = lib.import_one(src)
    photo.mark = 'reject'

    trashed_calls: list[str] = []

    def fake_trash(p: str):
        trashed_calls.append(p)
        Path(p).unlink()

    # Removable drive -> blocked cleanly, original stays untouched!
    removed, errors = trash_photos([photo], trash=fake_trash, removable_check=lambda _p: True)
    assert removed == []
    assert trashed_calls == []
    assert src.is_file()
    assert errors and '可移动磁盘' in errors[0]

    # Fixed local drive -> allowed cleanly
    removed_ok, errors_ok = trash_photos([photo], trash=fake_trash, removable_check=lambda _p: False)
    assert len(removed_ok) == 1
    assert errors_ok == []
    assert len(trashed_calls) == 1
    assert not src.exists()


def test_export_picked_photos_atomic_resume_collision_and_cancel(tmp_path: Path):
    lib = Library(tmp_path / 'cache')
    sd1 = tmp_path / 'sd1'
    sd2 = tmp_path / 'sd2'
    sd1.mkdir()
    sd2.mkdir()
    dest = tmp_path / 'local_ssd_export'

    p1_path = sd1 / 'BIRD_001.jpg'
    p2_path = sd1 / 'BIRD_002.jpg'
    p3_path = sd1 / 'REJECT_003.jpg'
    coll_path = sd2 / 'BIRD_001.jpg'  # Same filename, different size/content

    Image.new('RGB', (300, 200), (20, 110, 180)).save(p1_path, quality=95)
    Image.new('RGB', (320, 220), (190, 80, 30)).save(p2_path, quality=95)
    Image.new('RGB', (200, 150), (50, 50, 50)).save(p3_path, quality=85)
    Image.new('RGB', (500, 400), (240, 210, 40)).save(coll_path, quality=98)

    ph1 = lib.import_one(p1_path)
    ph2 = lib.import_one(p2_path)
    ph3 = lib.import_one(p3_path)
    ph_coll = lib.import_one(coll_path)
    ph1.mark = 'pick'
    ph2.mark = 'pick'
    ph3.mark = 'reject'
    ph_coll.mark = 'pick'

    # 1. First export copies ONLY picked photos, leaves no .birdcull_part files
    res1 = export_picked_photos([ph1, ph2, ph3], dest)
    assert len(res1['exported']) == 2
    assert res1['skipped'] == []
    assert res1['errors'] == []
    assert (dest / 'BIRD_001.jpg').read_bytes() == p1_path.read_bytes()
    assert (dest / 'BIRD_002.jpg').read_bytes() == p2_path.read_bytes()
    assert not (dest / 'REJECT_003.jpg').exists()
    assert not list(dest.glob('*.birdcull_part'))
    # Source files on SD card remain untouched
    assert p1_path.is_file() and p2_path.is_file()

    # 2. Re-running export skips already-exported identical files (fast resume)
    res2 = export_picked_photos([ph1, ph2, ph3], dest)
    assert res2['exported'] == []
    assert len(res2['skipped']) == 2

    # 3. Filename collision with distinct file auto-disambiguates without overwriting
    res3 = export_picked_photos([ph_coll], dest)
    assert len(res3['exported']) == 1
    assert (dest / 'BIRD_001_1.jpg').read_bytes() == coll_path.read_bytes()
    assert (dest / 'BIRD_001.jpg').read_bytes() == p1_path.read_bytes()

    # 4. Mid-copy cancellation cleans up partial temp file cleanly
    dest_cancel = tmp_path / 'cancel_export'
    chunks = {'n': 0}

    def cancel_after_one():
        chunks['n'] += 1
        return chunks['n'] > 1

    res_cancel = export_picked_photos([ph1], dest_cancel, is_cancelled=cancel_after_one, chunk_size=1024)
    assert res_cancel['cancelled'] is True
    assert not (dest_cancel / 'BIRD_001.jpg').exists()
    assert not list(dest_cancel.glob('*.birdcull_part'))


def test_window_sd_card_recycle_protection_export_and_preload_model(tmp_path: Path, monkeypatch):
    _app()
    import birdcull.birdid as birdid_mod
    import birdcull.ui.main_window as mw_mod

    sd_dir = tmp_path / 'sd_j' / 'DCIM'
    local_dir = tmp_path / 'local_ssd'
    export_dir = tmp_path / 'exported_picks'
    sd_dir.mkdir(parents=True)
    local_dir.mkdir(parents=True)

    sd_pick = sd_dir / 'SD_PICK.jpg'
    sd_rej = sd_dir / 'SD_REJ.jpg'
    local_rej = local_dir / 'LOCAL_REJ.jpg'
    Image.new('RGB', (240, 180), (40, 160, 90)).save(sd_pick)
    Image.new('RGB', (240, 180), (160, 50, 50)).save(sd_rej)
    Image.new('RGB', (240, 180), (90, 90, 160)).save(local_rej)

    # Mark anything inside sd_j as a removable SD card
    monkeypatch.setattr(mw_mod, 'is_removable_path', lambda p: 'sd_j' in str(p))
    import birdcull.catalog as cat_mod
    monkeypatch.setattr(cat_mod, 'is_removable_path', lambda p: 'sd_j' in str(p))

    win = Window(cache=tmp_path / 'cache')
    win.import_paths([sd_dir])
    _wait_for(lambda: (not win.busy) and len(win.photos) == 2)
    assert '可移动磁盘' in win.statusBar().currentMessage() or 'SD 卡' in win.statusBar().currentMessage()

    # Mark SD_PICK as pick and SD_REJ as reject via Window.mark
    for i in range(win.film.count()):
        item = win.film.item(i)
        p = win._photo_for_film_item(item)
        win.film.clearSelection()
        win.film.setCurrentRow(i)
        item.setSelected(True)
        if Path(p.path).name == 'SD_PICK.jpg':
            win.mark('pick')
        else:
            win.mark('reject')
    _app().processEvents()
    assert win.export_picked_button.isEnabled() is True
    assert '1 张' in win.export_picked_button.text()

    # Attempting to recycle SD card photos is intercepted cleanly (no deletion!)
    shown_dialogs: list[str] = []
    monkeypatch.setattr(QMessageBox, 'exec', lambda self: (shown_dialogs.append(self.windowTitle()), QMessageBox.StandardButton.Cancel)[1])
    win.recycle(all_rejected=True)
    assert any('SD 卡' in t for t in shown_dialogs)
    assert sd_rej.is_file()

    # Import a local fixed-disk rejected photo and verify mixed recycle ONLY trashes the local file
    win.import_paths([local_rej])
    _wait_for(lambda: (not win.busy) and len(win.photos) == 3)
    for p in win.photos:
        if Path(p.path).name == 'LOCAL_REJ.jpg':
            p.mark = 'reject'
    trashed: list[str] = []
    monkeypatch.setattr(
        mw_mod,
        'trash_photos',
        lambda targets: ([trashed.append(p.path) or p for p in targets], []),
    )
    monkeypatch.setattr(QMessageBox, 'exec', lambda self: QMessageBox.StandardButton.Yes)
    win.recycle(all_rejected=True)
    _wait_for(lambda: not win.busy)
    assert trashed == [str(local_rej.resolve())]
    assert sd_rej.is_file()  # SD card photo stayed protected!

    # Export picked photos safely copies SD_PICK.jpg to local SSD without altering SD card
    win.export_picked(destination=export_dir)
    _wait_for(lambda: not win.busy)
    assert (export_dir / 'SD_PICK.jpg').is_file()
    assert sd_pick.is_file()
    assert win._last_export_dir == str(export_dir)

    # Preload model warms up engine once and reuses it on repeat calls
    init_count = {'n': 0}

    class FakeFastEngine:
        def __init__(self, **kwargs):
            init_count['n'] += 1
            self.device = 'cuda:0'
            self.classifier_loaded = True
            self.load_seconds = 1.8
            self.classifier_load_mode = 'vision_fast'

        def update_options(self, **_kwargs):
            pass

    monkeypatch.setattr(birdid_mod, 'BirdAnalysisEngine', FakeFastEngine)
    win.preload_model()
    _wait_for(lambda: (not win.analyzing) and win.engine is not None)
    assert init_count['n'] == 1
    assert '视觉极速直载' in win.statusBar().currentMessage()

    # Second preload call reuses resident engine without re-initializing
    win.preload_model()
    assert init_count['n'] == 1

    win.close()


def test_bioclip_offline_snapshot_resolution(tmp_path: Path, monkeypatch):
    snap = tmp_path / 'hub' / 'models--imageomics--bioclip-2.5-vith14' / 'snapshots' / 'abc123'
    snap.mkdir(parents=True)
    cfg = {'model_cfg': {'embed_dim': 1024, 'vision_cfg': {}, 'text_cfg': {}}}
    cfg_file = snap / 'open_clip_config.json'
    cfg_file.write_text(json.dumps(cfg), encoding='utf-8')
    weights_file = snap / 'open_clip_model.safetensors'
    weights_file.write_bytes(b'dummy-safetensors')

    calls: list[tuple[str, str, bool]] = []
    fake_hf = types.ModuleType('huggingface_hub')

    def fake_download(repo_id, filename, cache_dir=None, local_files_only=False):
        calls.append((repo_id, filename, bool(local_files_only)))
        if filename == 'open_clip_config.json':
            return str(cfg_file)
        raise FileNotFoundError(filename)

    fake_hf.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, 'huggingface_hub', fake_hf)

    # Cached config + weights -> rewrites to local-dir with ZERO online calls!
    load_ref, local_dir, identity = _resolve_openclip_source('hf-hub:imageomics/bioclip-2.5-vith14', str(tmp_path / 'hub'))
    assert load_ref == 'local-dir:' + str(snap)
    assert local_dir == snap
    assert identity == 'hf-hub:imageomics/bioclip-2.5-vith14:abc123'
    assert calls == [('imageomics/bioclip-2.5-vith14', 'open_clip_config.json', True)]
    assert _find_local_openclip_checkpoint(snap) == weights_file
    assert _read_openclip_embed_dim(snap) == 1024

    # When weights are not downloaded yet -> keeps hf-hub: so first download works
    weights_file.unlink()
    load_ref2, local_dir2, _ = _resolve_openclip_source('hf-hub:imageomics/bioclip-2.5-vith14', str(tmp_path / 'hub'))
    assert load_ref2 == 'hf-hub:imageomics/bioclip-2.5-vith14'
    assert local_dir2 is None


def test_birdtrace_offline_first_and_onnx_opt_cache(tmp_path: Path, monkeypatch):
    snap = tmp_path / 'hub' / 'birdtrace_snap'
    snap.mkdir(parents=True)
    onnx_src = snap / 'model.onnx'
    onnx_src.write_bytes(b'fake-onnx-model-bytes')
    classes_src = snap / 'classes.json'
    classes_src.write_text(json.dumps([{'index': 0, 'species_name': 'Alcedo_atthis'}]), encoding='utf-8')
    cfg_src = snap / 'config.json'
    cfg_src.write_text(json.dumps({'input_size': [3, 384, 384]}), encoding='utf-8')

    hf_calls: list[tuple[str, bool]] = []
    fake_hf = types.ModuleType('huggingface_hub')

    def fake_dl(repo_id, filename, cache_dir=None, local_files_only=False):
        hf_calls.append((filename, bool(local_files_only)))
        return str(snap / filename)

    fake_hf.hf_hub_download = fake_dl
    monkeypatch.setitem(sys.modules, 'huggingface_hub', fake_hf)

    onnx_p, cls_p, cfg_p = _resolve_birdtrace_files('warden123/BirdTrace-FastViT-MA36-10K', cache_dir=tmp_path / 'hub')
    assert onnx_p == onnx_src and cls_p == classes_src and cfg_p == cfg_src
    # All 3 files resolved purely offline (local_files_only=True)
    assert all(local_only for _, local_only in hf_calls)

    # Verify ONNX Runtime optimized-graph disk cache on 1st vs 2nd BirdTraceClassifier init
    session_calls: list[tuple[str, str, str]] = []
    fake_ort = types.ModuleType('onnxruntime')
    fake_ort.__version__ = '1.20.0'

    class FakeOptLevel:
        ORT_ENABLE_ALL = 'ALL'
        ORT_DISABLE_ALL = 'DISABLE'

    class FakeSessionOptions:
        def __init__(self):
            self.graph_optimization_level = None
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1
            self.optimized_model_filepath = ''

    class FakeIO:
        def __init__(self, name):
            self.name = name

    class FakeInferenceSession:
        def __init__(self, model_path, sess_options=None, providers=None):
            opt_out = getattr(sess_options, 'optimized_model_filepath', '')
            session_calls.append((str(model_path), str(sess_options.graph_optimization_level), str(opt_out)))
            if opt_out:
                Path(opt_out).write_bytes(b'optimized-onnx-graph')

        def get_inputs(self):
            return [FakeIO('image')]

        def get_outputs(self):
            return [FakeIO('visual_logits')]

        def get_providers(self):
            return ['CPUExecutionProvider']

        def run(self, _outputs, _inputs):
            return [np.array([[3.5]], dtype=np.float32)]

    fake_ort.GraphOptimizationLevel = FakeOptLevel
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.InferenceSession = FakeInferenceSession
    fake_ort.get_available_providers = lambda: ['CPUExecutionProvider']
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake_ort)

    # 1st load: optimizes original model.onnx and writes cached optimized graph
    bt1 = BirdTraceClassifier('cpu', cache_dir=tmp_path / 'hub', model_id=str(snap))
    assert bt1.used_opt_cache is False
    assert session_calls[0][0] == str(onnx_src)
    assert session_calls[0][1] == 'ALL'
    assert session_calls[0][2].endswith('.onnx') and Path(session_calls[0][2]).is_file()

    # 2nd load: loads cached optimized graph directly with ORT_DISABLE_ALL!
    bt2 = BirdTraceClassifier('cpu', cache_dir=tmp_path / 'hub', model_id=str(snap))
    assert bt2.used_opt_cache is True
    assert session_calls[1][0] == session_calls[0][2]
    assert session_calls[1][1] == 'DISABLE'


def test_try_fast_load_openclip_vision_only_skips_text_weights(tmp_path: Path, monkeypatch):
    from birdcull.bioclip import _try_fast_load_openclip

    ckpt = tmp_path / 'open_clip_model.safetensors'
    ckpt.write_bytes(b'fake-st')

    class FakeDevice:
        def __init__(self, spec: str):
            self.spec = str(spec)
            self.type = self.spec.split(':')[0]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def __eq__(self, other):
            return isinstance(other, FakeDevice) and self.spec == other.spec

    class FakeTensor:
        def __init__(self, shape, device='meta', dtype='float32'):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.device = FakeDevice(device)
            self.dtype = dtype

        def float(self):
            return FakeTensor(self.shape, self.device.spec, 'float32')

        def to(self, dev):
            spec = dev.spec if isinstance(dev, FakeDevice) else str(dev)
            return FakeTensor(self.shape, spec, self.dtype)

        def reshape(self, shape):
            return FakeTensor(shape, self.device.spec, self.dtype)

    class FakeVisual:
        output_dim = 64

        def __init__(self):
            self._params = {'proj': FakeTensor((32, 64), 'meta')}

        def named_parameters(self):
            return list(self._params.items())

        def parameters(self):
            return list(self._params.values())

        def buffers(self):
            return []

        def state_dict(self):
            return dict(self._params)

        def load_state_dict(self, sd, strict=False, assign=False):
            assert assign is True
            self._params.update(sd)

    class FakeCLIPModel:
        def __init__(self):
            self.visual = FakeVisual()
            self.logit_scale = FakeTensor((), 'meta')
            self.text_weight = FakeTensor((100, 64), 'meta')
            self.eval_called = False

        def named_parameters(self):
            return [
                ('visual.proj', self.visual._params['proj']),
                ('logit_scale', self.logit_scale),
                ('text.weight', self.text_weight),
            ]

        def parameters(self):
            return [self.visual._params['proj'], self.logit_scale, self.text_weight]

        def buffers(self):
            return []

        def state_dict(self):
            return {
                'visual.proj': self.visual._params['proj'],
                'logit_scale': self.logit_scale,
                'text.weight': self.text_weight,
            }

        def load_state_dict(self, sd, strict=False, assign=False):
            self.visual._params['proj'] = sd['visual.proj']
            self.logit_scale = sd['logit_scale']
            self.text_weight = sd['text.weight']

        def eval(self):
            self.eval_called = True
            return self

    fake_torch = types.SimpleNamespace(
        device=FakeDevice,
        float32='float32',
        nn=types.SimpleNamespace(Parameter=lambda val, requires_grad=False: val),
    )
    def fake_create(ref, device='cpu', load_weights=True, cache_dir=None):
        assert device == 'meta'
        assert load_weights is False
        return FakeCLIPModel(), None, 'preprocess'

    fake_oc = types.SimpleNamespace(create_model_and_transforms=fake_create)

    read_keys: list[str] = []
    shapes = {
        'visual.proj': (32, 64),
        'logit_scale': (1,),
        'text.weight': (100, 64),
    }

    class FakeSlice:
        def __init__(self, shape):
            self._shape = shape

        def get_shape(self):
            return self._shape

    class FakeSafeOpen:
        def __init__(self, _path, framework='pt', device='cpu'):
            self._dev = device

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def keys(self):
            return list(shapes.keys())

        def get_slice(self, k):
            return FakeSlice(shapes[k])

        def get_tensor(self, k):
            read_keys.append(k)
            return FakeTensor(shapes[k], self._dev, 'float16')

    fake_st = types.ModuleType('safetensors')
    fake_st.safe_open = FakeSafeOpen
    monkeypatch.setitem(sys.modules, 'safetensors', fake_st)

    # Vision-only mode MUST skip reading 'text.weight' and reshape 1D logit_scale -> 0D cleanly
    res = _try_fast_load_openclip(
        fake_oc, fake_torch, 'local-dir:/fake', ckpt, '/cache', 'cpu', vision_only=True
    )
    assert res is not None
    model, preprocess, mode = res
    assert mode == 'vision_fast'
    assert preprocess == 'preprocess'
    assert model.eval_called is True
    assert 'text.weight' not in read_keys
    assert set(read_keys) == {'visual.proj', 'logit_scale'}
    assert model.visual._params['proj'].dtype == 'float32'
    assert model.visual._params['proj'].device.type == 'cpu'
    assert model.logit_scale.shape == ()

    # Shape mismatch triggers instant None fallback before reading any weights
    read_keys.clear()
    shapes['visual.proj'] = (16, 64)
    res_bad = _try_fast_load_openclip(
        fake_oc, fake_torch, 'local-dir:/fake', ckpt, '/cache', 'cpu', vision_only=True
    )
    assert res_bad is None
    assert read_keys == []

