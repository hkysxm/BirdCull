import json
from pathlib import Path
import pytest
from PIL import Image
from birdcull.cache import relocate_cache, configured_cache, save_cache_location
from birdcull.core import Library


def library_with_photo(tmp_path):
    source = tmp_path/'original.jpg'
    Image.new('RGB', (80, 60), 'green').save(source)
    library = Library(tmp_path/'old')
    photo = library.import_one(source); photo.mark = 'pick'; photo.group = 'manual-group'
    photo.birds = [{'score': 80, 'candidates': [{'name': 'test'}]}]
    library.save([photo])
    model = library.cache/'huggingface'/'hub'/'model.bin'
    model.parent.mkdir(parents=True); model.write_bytes(b'model weights')
    return library, photo, source


def test_migration_preserves_original_catalog_models_and_rewrites_preview(tmp_path):
    old, photo, original = library_with_photo(tmp_path)
    before = original.read_bytes(); progress=[]
    target = relocate_cache(old.cache, tmp_path/'新缓存', progress=lambda *x: progress.append(x))
    new = Library(target); record = new.records[photo.signature]
    assert record['mark'] == 'pick' and record['group'] == 'manual-group' and record['birds'] == photo.birds
    assert record['path'] == str(original.resolve()) and original.read_bytes() == before
    assert Path(record['preview']).parent == target and Path(record['preview']).exists()
    assert (target/'huggingface/hub/model.bin').read_bytes() == b'model weights'
    assert Path(photo.preview).exists() and Library(old.cache).records[photo.signature]['preview'] == photo.preview
    assert progress
    config = tmp_path/'settings/location.json'; save_cache_location(config, target)
    assert configured_cache(config, old.cache) == target


@pytest.mark.parametrize('kind', ['nested', 'parent', 'populated'])
def test_unsafe_destinations_are_not_modified(tmp_path, kind):
    old, _, _ = library_with_photo(tmp_path)
    target = {'nested': old.cache/'child', 'parent': tmp_path, 'populated': tmp_path/'occupied'}[kind]
    if kind == 'populated': target.mkdir(); (target/'user-file').write_text('keep')
    with pytest.raises(ValueError): relocate_cache(old.cache, target)
    assert (old.cache/'catalog.sqlite3').exists()
    if kind == 'populated': assert (target/'user-file').read_text() == 'keep'


def test_copy_failure_keeps_old_cache_and_cleans_staging(tmp_path, monkeypatch):
    old, photo, _ = library_with_photo(tmp_path)
    original_open = Path.open
    def failing_open(path, *args, **kwargs):
        if '.birdcull-migrate-' in str(path) and args and args[0] == 'wb': raise OSError('simulated full disk')
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', failing_open)
    with pytest.raises(OSError): relocate_cache(old.cache, tmp_path/'new')
    assert Path(photo.preview).exists() and not (tmp_path/'new').exists()
    assert not list(tmp_path.glob('.birdcull-migrate-*'))


def test_without_migration_leaves_old_catalog_and_creates_empty_cache(tmp_path):
    old, photo, _ = library_with_photo(tmp_path)
    new = Library(relocate_cache(old.cache, tmp_path/'empty', migrate=False))
    assert not new.records and photo.signature in Library(old.cache).records


def test_window_switches_cache_and_keeps_selected_library(tmp_path):
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window, Settings
    from test_ui import wait
    app = QApplication.instance() or QApplication([])
    old, photo, _ = library_with_photo(tmp_path)
    window = Window(old.cache); window.photos = [photo]; window.refresh_groups(); wait(app, window)
    dialog = Settings(window)
    assert dialog.migrate_cache.isChecked() and dialog.cache_path.text() == str(old.cache)
    target = tmp_path/'new'
    window.change_cache(target); wait(app, window)
    assert window.isEnabled() and window.library.cache == target
    assert window.photos[0].mark == 'pick' and Path(window.photos[0].preview).parent == target
    assert configured_cache(window.cache_config, old.cache) == target
    window.change_cache(tmp_path/'blank', migrate=False); wait(app, window)
    assert window.photos == [] and not window.library.records
    window.close()
