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


def test_prepare_environment_uses_system_site_packages_and_persists_env_dir(tmp_path, monkeypatch):
    cfg_file = tmp_path / 'config' / 'runtime-location.json'
    monkeypatch.setattr(bootstrap, 'runtime_config_file', lambda: cfg_file)
    monkeypatch.delenv('BIRDCULL_ENV_DIR', raising=False)
    monkeypatch.delenv('BIRDCULL_ISOLATED', raising=False)
    monkeypatch.setattr(bootstrap, 'supported', lambda p: False)
    monkeypatch.setattr(bootstrap, 'find_python', lambda: '/usr/bin/python3.12')

    venv_cmds = []
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda cmd, **k: venv_cmds.append(cmd))
    monkeypatch.setattr(bootstrap, 'install_dependencies', lambda *a, **k: None)

    custom_env = tmp_path / 'custom-deps' / 'birdcull-env'
    bootstrap.prepare_environment(base_only=True, env_dir=custom_env)
    assert any('--system-site-packages' in cmd for cmd in venv_cmds)
    assert cfg_file.is_file()
    # Subsequent lookup without CLI arg resolves to the saved custom directory!
    assert bootstrap.resolve_env_dir() == custom_env.resolve()

    # --isolated explicitly opts out of --system-site-packages
    venv_cmds.clear()
    bootstrap.prepare_environment(base_only=True, env_dir=tmp_path / 'iso-env', isolate=True)
    assert venv_cmds and '--system-site-packages' not in venv_cmds[0]


def test_install_dependencies_reuses_system_components_and_skips_torch_download(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / 'pyproject.toml').write_text('requirements')
    (tmp_path / 'bootstrap.py').write_text('bootstrap')
    pkg = tmp_path / 'birdcull'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('__version__ = "2.1.0"')
    env = tmp_path / 'env'
    env.mkdir()
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)

    # Case 1: ALL components already present in system site-packages -> zero dep downloads!
    monkeypatch.setattr(
        bootstrap,
        'probe_environment_components',
        lambda py, base, sel: {
            'present': ['PySide6', 'PIL', 'numpy', 'rawpy', 'exifread', 'send2trash', 'torch', 'torchvision', 'ultralytics', 'transformers', 'open_clip', 'timm'],
            'missing': [],
            'qt_ok': True,
            'torch_ok': True,
            'device': 'cuda',
        },
    )
    calls = []
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda args, **k: (calls.append(args), SimpleNamespace(returncode=0, stdout='cuda'))[1])
    bootstrap.install_dependencies('python', env, False, 'cuda')
    assert any('--no-deps' in c for c in calls)
    assert not any('--force-reinstall' in c for c in calls)
    assert not any(str(tmp_path) + '[ai]' in c for c in calls)

    # Case 2: torch+torchvision already present matching CUDA, only timm missing -> skip torch download!
    (env / 'birdcull-install.json').unlink()
    monkeypatch.setattr(
        bootstrap,
        'probe_environment_components',
        lambda py, base, sel: {
            'present': ['PySide6', 'PIL', 'numpy', 'rawpy', 'exifread', 'send2trash', 'torch', 'torchvision'],
            'missing': ['timm'],
            'qt_ok': True,
            'torch_ok': True,
            'device': 'cuda',
        },
    )
    calls.clear()
    bootstrap.install_dependencies('python', env, False, 'cuda')
    assert not any('--force-reinstall' in c for c in calls)
    assert any(str(tmp_path) + '[ai]' in c for c in calls)


def test_find_python_prefers_candidate_with_preinstalled_components(monkeypatch):
    monkeypatch.delenv('BIRDCULL_PYTHON', raising=False)
    monkeypatch.setattr(bootstrap.sys, 'executable', '/usr/bin/python3.12')
    monkeypatch.setattr(bootstrap, '_conda_and_env_candidates', lambda: ['/opt/conda/bin/python3'])
    monkeypatch.setattr(bootstrap.shutil, 'which', lambda name: None)
    monkeypatch.setattr(bootstrap, 'supported', lambda exe: exe in ('/usr/bin/python3.12', '/opt/conda/bin/python3'))
    monkeypatch.setattr(
        bootstrap,
        '_score_python_reuse',
        lambda exe: 10 if 'conda' in exe else 0,
    )
    assert bootstrap.find_python() == '/opt/conda/bin/python3'


def test_relocate_runtime_migrates_venv_rewrites_pth_and_preserves_backup(tmp_path):
    import subprocess
    import sys
    from birdcull.runtime import _find_site_packages, configured_runtime, relocate_runtime, save_runtime_location

    src_env = tmp_path / 'old-env'
    subprocess.run(
        [sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(src_env)],
        check=True,
    )
    sp = _find_site_packages(src_env)
    assert sp is not None
    (sp / 'sample_mod.py').write_text('VALUE = 42\n', encoding='utf-8')
    (sp / 'custom_link.pth').write_text(str(src_env / 'extra_dir') + '\n', encoding='utf-8')
    (src_env / 'birdcull-install.json').write_text('{"profile": "base"}', encoding='utf-8')

    dst_env = tmp_path / 'moved-env'
    moved = relocate_runtime(src_env, dst_env, migrate=True)
    assert moved == dst_env.resolve()
    # Old environment preserved untouched as backup
    assert (src_env / 'birdcull-install.json').is_file()
    assert (dst_env / 'birdcull-install.json').is_file()
    # System-site-packages setting preserved
    assert 'include-system-site-packages = true' in (dst_env / 'pyvenv.cfg').read_text('utf-8').lower()
    # .pth rewritten to destination path
    dst_sp = _find_site_packages(dst_env)
    assert dst_sp is not None
    assert str(dst_env) in (dst_sp / 'custom_link.pth').read_text('utf-8')
    assert str(src_env) not in (dst_sp / 'custom_link.pth').read_text('utf-8')
    # Migrated interpreter runs and imports migrated module
    dst_py = dst_env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    check = subprocess.run([str(dst_py), '-c', 'import sample_mod; print(sample_mod.VALUE)'], capture_output=True, text=True, check=True)
    assert check.stdout.strip() == '42'

    # Config persistence round-trip
    cfg = tmp_path / 'runtime-location.json'
    save_runtime_location(cfg, dst_env)
    assert configured_runtime(cfg, src_env) == dst_env.resolve()

    # Unsafe destinations rejected cleanly
    with pytest.raises(ValueError):
        relocate_runtime(dst_env, dst_env / 'nested', migrate=True)
    populated = tmp_path / 'nonempty'
    populated.mkdir()
    (populated / 'existing.txt').write_text('keep')
    with pytest.raises(ValueError):
        relocate_runtime(dst_env, populated, migrate=True)


def test_install_root_and_off_system_drive_pip_staging_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    # 1. BIRDCULL_INSTALL_ROOT resolves both venv and cache under the chosen root
    custom_root = tmp_path / 'D_Drive' / 'BirdCullData'
    monkeypatch.delenv('BIRDCULL_ENV_DIR', raising=False)
    monkeypatch.delenv('BIRDCULL_CACHE_DIR', raising=False)
    monkeypatch.setenv('BIRDCULL_INSTALL_ROOT', str(custom_root))
    assert bootstrap.resolve_env_dir() == (custom_root / 'venv').resolve()
    assert bootstrap.resolve_cache_dir() == (custom_root / 'cache').resolve()

    # Explicit --env-dir / --cache-dir override install_root
    override_env = tmp_path / 'explicit-env'
    override_cache = tmp_path / 'explicit-cache'
    assert bootstrap.resolve_env_dir(cli_env_dir=override_env) == override_env.resolve()
    assert bootstrap.resolve_cache_dir(cli_cache_dir=override_cache) == override_cache.resolve()

    # 2. install_dependencies redirects TMP/TEMP/TMPDIR & PIP_CACHE_DIR onto env.parent and cleans up on success!
    (tmp_path / 'pyproject.toml').write_text('requirements')
    (tmp_path / 'bootstrap.py').write_text('bootstrap')
    pkg = tmp_path / 'birdcull'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('__version__ = "2.2.0"')
    env = custom_root / 'venv'
    env.mkdir(parents=True)
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)
    monkeypatch.delenv('PIP_CACHE_DIR', raising=False)

    seen_pip_envs = []

    def fake_run(args, **kwargs):
        if 'pip' in args and 'install' in args:
            seen_pip_envs.append(dict(kwargs.get('env') or {}))
            # Verify staging directories exist on env.parent while pip runs
            assert (env.parent / '.birdcull-tmp').is_dir()
            assert (env.parent / '.birdcull-pip-cache').is_dir()
        return SimpleNamespace(returncode=0, stdout='cpu')

    monkeypatch.setattr(bootstrap.subprocess, 'run', fake_run)
    bootstrap.install_dependencies('python', env, False, 'cpu')

    assert seen_pip_envs, 'Expected pip install to receive custom staging env'
    for e in seen_pip_envs:
        assert Path(e['TEMP']) == env.parent / '.birdcull-tmp'
        assert Path(e['TMP']) == env.parent / '.birdcull-tmp'
        assert Path(e['TMPDIR']) == env.parent / '.birdcull-tmp'
        assert Path(e['PIP_CACHE_DIR']) == env.parent / '.birdcull-pip-cache'

    # Both temp and wheel cache cleaned up after successful install (zero wasted GB!)
    assert not (env.parent / '.birdcull-tmp').exists()
    assert not (env.parent / '.birdcull-pip-cache').exists()


def test_launcher_scripts_encoding_and_custom_install_vars():
    repo = Path(__file__).parents[1]
    win_cmd = repo / '启动-Windows.cmd'
    win_ps1 = repo / 'windows-bootstrap.ps1'
    mac_cmd = repo / '启动-macOS.command'

    # Windows .cmd MUST NOT have UTF-8 BOM (cmd.exe chokes on BOM), and MUST expose custom path variables
    cmd_bytes = win_cmd.read_bytes()
    assert not cmd_bytes.startswith(b'\xef\xbb\xbf')
    cmd_text = cmd_bytes.decode('utf-8')
    assert 'BIRDCULL_INSTALL_ROOT' in cmd_text
    assert 'BIRDCULL_ENV_DIR' in cmd_text
    assert 'BIRDCULL_CACHE_DIR' in cmd_text

    # Windows PowerShell 5.1 script with Chinese text MUST have UTF-8 BOM so any Windows locale parses it cleanly
    ps1_bytes = win_ps1.read_bytes()
    assert ps1_bytes.startswith(b'\xef\xbb\xbf')
    ps1_text = ps1_bytes.decode('utf-8-sig')
    assert '[string]$InstallRoot' in ps1_text
    assert '[switch]$ChooseDir' in ps1_text
    assert 'Select-InstallRootInteractive' in ps1_text
    assert 'Write-JsonNoBom' in ps1_text

    # macOS launcher must expose BIRDCULL_INSTALL_ROOT and use LF line endings
    mac_bytes = mac_cmd.read_bytes()
    assert b'\r\n' not in mac_bytes
    assert 'BIRDCULL_INSTALL_ROOT' in mac_bytes.decode('utf-8')


def test_setuptools_pinned_below_82_for_torch_compatibility(tmp_path, monkeypatch):
    """Ensure bootstrap never upgrades setuptools to >=82 (incompatible with torch 2.11+) and heals existing envs."""
    from types import SimpleNamespace

    repo = Path(__file__).parents[1]
    pyproject_text = (repo / 'pyproject.toml').read_text('utf-8')
    assert 'setuptools>=68,<82' in pyproject_text

    (tmp_path / 'pyproject.toml').write_text('requirements')
    (tmp_path / 'bootstrap.py').write_text('bootstrap')
    pkg = tmp_path / 'birdcull'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('__version__ = "2.6.0"')
    env = tmp_path / 'env'
    env.mkdir()
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)

    # 1. Full install path MUST pass pinned setuptools>=68,<82 (never unpinned 'setuptools')
    calls = []
    monkeypatch.setattr(bootstrap, 'probe_environment_components', lambda *a: None)
    monkeypatch.setattr(
        bootstrap.subprocess,
        'run',
        lambda args, **k: (calls.append(args), SimpleNamespace(returncode=0, stdout='cpu'))[1],
    )
    bootstrap.install_dependencies('python', env, False, 'cpu')
    upgrade_cmds = [c for c in calls if 'pip' in c and '--upgrade' in c and 'wheel' in c]
    assert upgrade_cmds, 'Expected pip toolchain upgrade call'
    assert bootstrap.SETUPTOOLS_SPEC in upgrade_cmds[0]
    assert 'setuptools' not in upgrade_cmds[0]

    # 2. Fast-reuse path with setuptools>=82 already installed MUST auto-heal setuptools<82 without re-downloading torch
    (env / 'birdcull-install.json').unlink()
    monkeypatch.setattr(
        bootstrap,
        'probe_environment_components',
        lambda py, base, sel: {
            'present': ['PySide6', 'PIL', 'numpy', 'rawpy', 'exifread', 'send2trash', 'torch', 'torchvision', 'ultralytics', 'transformers', 'open_clip', 'timm', 'onnxruntime'],
            'missing': [],
            'qt_ok': True,
            'torch_ok': True,
            'setuptools_ok': False,
            'device': 'cuda',
        },
    )
    calls.clear()
    bootstrap.install_dependencies('python', env, False, 'cuda')
    assert any(bootstrap.SETUPTOOLS_SPEC in c for c in calls)
    assert any('--no-deps' in c for c in calls)
    assert not any('--force-reinstall' in c for c in calls)



