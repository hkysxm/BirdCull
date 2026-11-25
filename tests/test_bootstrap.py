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


@pytest.mark.parametrize(
    'driver, expected',
    [
        ('570.65', 'cuda'),
        ('580.88', 'cuda'),
        ('572.16\n\n', 'cuda'),
        ('566.36', 'cuda-cu126'),
        ('535.98', 'cuda-cu121'),
        ('510.00', 'cpu'),
        ('', 'cpu'),
    ],
)
def test_windows_driver_selection(monkeypatch, driver, expected):
    from types import SimpleNamespace
    monkeypatch.setattr(bootstrap.sys, 'platform', 'win32')
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout=driver))
    assert bootstrap.select_accelerator('auto') == expected


def test_missing_nvidia_driver_uses_cpu(monkeypatch):
    monkeypatch.setattr(bootstrap.sys, 'platform', 'win32')
    def missing(*a, **k): raise FileNotFoundError()
    monkeypatch.setattr(bootstrap.subprocess, 'run', missing)
    assert bootstrap.select_accelerator('auto') == 'cpu'
    assert bootstrap.select_accelerator('cuda') == 'cuda'


def test_external_environment_backup_stays_beside_environment(tmp_path, monkeypatch):
    env = tmp_path / 'user data' / 'venv'; env.mkdir(parents=True)
    (env / 'keep').write_text('old')
    monkeypatch.setenv('BIRDCULL_ENV_DIR', str(env))
    monkeypatch.setattr(bootstrap, 'supported', lambda p: False)
    monkeypatch.setattr(bootstrap, 'find_python', lambda: 'python')
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda *a, **k: None)
    monkeypatch.setattr(bootstrap, 'install_dependencies', lambda *a: None)
    bootstrap.prepare_environment()
    assert next(env.parent.glob('venv.backup-*')).joinpath('keep').read_text() == 'old'


def test_install_cache_repairs_missing_imports_and_skips_torch_on_code_edit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    (tmp_path / 'pyproject.toml').write_text('requirements')
    (tmp_path / 'bootstrap.py').write_text('bootstrap')
    pkg = tmp_path / 'birdcull'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('__version__ = "2.0.0"')
    env = tmp_path / 'env'; env.mkdir()
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)
    calls = []
    broken = False
    def run(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=int(broken and '-c' in args), stdout='cpu')
    monkeypatch.setattr(bootstrap.subprocess, 'run', run)
    bootstrap.install_dependencies('python', env, False, 'cpu')
    assert any('--force-reinstall' in c for c in calls)
    # Second run unchanged: probe only!
    calls.clear()
    bootstrap.install_dependencies('python', env, False, 'cpu')
    assert len(calls) == 1
    # Code edit only: fast --no-deps reinstall, NEVER re-downloads torch!
    (pkg / '__init__.py').write_text('__version__ = "2.0.1"')
    calls.clear()
    bootstrap.install_dependencies('python', env, False, 'cpu')
    assert any('--no-deps' in c for c in calls)
    assert not any('--force-reinstall' in c for c in calls)
    # Broken import triggers full repair
    broken = True
    calls.clear()
    bootstrap.install_dependencies('python', env, True, 'auto')
    assert any('install' in c for c in calls)


def test_macos_uses_native_pypi_build(monkeypatch):
    monkeypatch.setattr(bootstrap.sys, 'platform', 'darwin')
    assert bootstrap.select_accelerator('auto') == 'native'
    with pytest.raises(RuntimeError, match='macOS'):
        bootstrap.select_accelerator('cuda')
    with pytest.raises(RuntimeError, match='macOS'):
        bootstrap.select_accelerator('cpu')


@pytest.mark.parametrize('architecture, expected', [('x86_64', False), ('arm64', True)])
def test_apple_silicon_interpreter_architecture(monkeypatch, architecture, expected):
    real_run = bootstrap.subprocess.run
    monkeypatch.setattr(bootstrap, 'requires_arm64', lambda: True)
    def probe(args, **kwargs):
        code = args[-1].replace('platform.machine()', repr(architecture))
        return real_run([bootstrap.sys.executable, '-c', code], **kwargs)
    monkeypatch.setattr(bootstrap.subprocess, 'run', probe)
    assert bootstrap.supported('candidate-python') is expected


def test_apple_silicon_detected_under_rosetta(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(bootstrap.sys, 'platform', 'darwin')
    monkeypatch.setattr(bootstrap.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='1\n'))
    assert bootstrap.requires_arm64()
