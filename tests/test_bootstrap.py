from pathlib import Path
import importlib.util
import pytest

spec = importlib.util.spec_from_file_location('bootstrap', Path(__file__).parents[1] / 'bootstrap.py')
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


def test_no_compatible_python_keeps_existing_environment(tmp_path, monkeypatch):
    env = tmp_path / '.venv'; env.mkdir()
    marker = env / 'keep.txt'; marker.write_text('existing environment')
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)
    monkeypatch.setattr(bootstrap, 'supported', lambda executable: False)
    def unavailable():
        raise RuntimeError('Python 3.12 required')
    monkeypatch.setattr(bootstrap, 'find_python', unavailable)
    with pytest.raises(RuntimeError):
        bootstrap.prepare_environment()
    assert marker.read_text() == 'existing environment'
    assert not list(tmp_path.glob('.venv.backup-*'))


def test_explicit_unsupported_python_reports_clear_error(monkeypatch):
    monkeypatch.setenv('BIRDCULL_PYTHON', '/unsupported/python')
    monkeypatch.setattr(bootstrap, 'supported', lambda executable: False)
    with pytest.raises(RuntimeError, match='Python 3.10 or newer'):
        bootstrap.find_python()
