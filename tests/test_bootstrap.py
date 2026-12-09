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

    # Windows .cmd MUST NOT have UTF-8 BOM (cmd.exe chokes on BOM), and MUST expose custom path & runtime mode variables
    cmd_bytes = win_cmd.read_bytes()
    assert not cmd_bytes.startswith(b'\xef\xbb\xbf')
    cmd_text = cmd_bytes.decode('utf-8')
    assert 'BIRDCULL_INSTALL_ROOT' in cmd_text
    assert 'BIRDCULL_ENV_DIR' in cmd_text
    assert 'BIRDCULL_CACHE_DIR' in cmd_text
    assert 'BIRDCULL_RUNTIME_MODE' in cmd_text
    assert '-SwitchMode' in cmd_text
    assert '-CheckReuse' in cmd_text

    # Windows PowerShell 5.1 script with Chinese text MUST have UTF-8 BOM + CRLF so any Windows locale parses it cleanly
    ps1_bytes = win_ps1.read_bytes()
    assert ps1_bytes.startswith(b'\xef\xbb\xbf')
    assert b'\r\n' in ps1_bytes
    ps1_text = ps1_bytes.decode('utf-8-sig')
    assert '[string]$InstallRoot' in ps1_text
    assert '[switch]$ChooseDir' in ps1_text
    assert '[string]$RuntimeMode' in ps1_text
    assert '[switch]$Isolated' in ps1_text
    assert '[string]$SwitchMode' in ps1_text
    assert '[switch]$CheckReuse' in ps1_text
    assert 'Select-InstallRootInteractive' in ps1_text
    assert 'Select-RuntimeModeInteractive' in ps1_text
    assert 'Update-JsonFields' in ps1_text
    assert 'Write-JsonNoBom' in ps1_text
    assert 'BIRDCULL_LAUNCHER_PYTHON' in ps1_text

    # macOS launcher must expose BIRDCULL_INSTALL_ROOT & BIRDCULL_RUNTIME_MODE and use LF line endings
    mac_bytes = mac_cmd.read_bytes()
    assert b'\r\n' not in mac_bytes
    mac_text = mac_bytes.decode('utf-8')
    assert 'BIRDCULL_INSTALL_ROOT' in mac_text
    assert 'BIRDCULL_RUNTIME_MODE' in mac_text
    assert '--runtime-mode' in mac_text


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
    (pkg / '__init__.py').write_text('__version__ = "2.7.0"')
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


def test_conda_envs_and_launcher_python_discovery_preserve_reuse_scoring(tmp_path, monkeypatch):
    """Ensure Conda base, envs/*, and ~/.conda/environments.txt are all discovered and not masked by BIRDCULL_LAUNCHER_PYTHON."""
    fake_home = tmp_path / 'home'
    py_sub = Path('python.exe') if bootstrap.sys.platform == 'win32' else Path('bin/python3')

    # Create fake Conda base + envs/pytorch + external env registered in ~/.conda/environments.txt
    conda_base_py = fake_home / 'miniconda3' / py_sub
    conda_base_py.parent.mkdir(parents=True)
    conda_base_py.write_text('py', encoding='utf-8')

    conda_sub_py = fake_home / 'miniconda3' / 'envs' / 'pytorch' / py_sub
    conda_sub_py.parent.mkdir(parents=True)
    conda_sub_py.write_text('py', encoding='utf-8')

    ext_env = tmp_path / 'D_Conda' / 'envs' / 'bird_ai'
    ext_py = ext_env / py_sub
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text('py', encoding='utf-8')

    env_txt = fake_home / '.conda' / 'environments.txt'
    env_txt.parent.mkdir(parents=True)
    env_txt.write_text(str(ext_env) + '\n', encoding='utf-8')

    launcher_py = tmp_path / 'plain_python' / py_sub
    launcher_py.parent.mkdir(parents=True)
    launcher_py.write_text('py', encoding='utf-8')

    monkeypatch.setattr(bootstrap.Path, 'home', staticmethod(lambda: fake_home))
    monkeypatch.delenv('CONDA_PREFIX', raising=False)
    monkeypatch.delenv('VIRTUAL_ENV', raising=False)
    monkeypatch.delenv('BIRDCULL_PYTHON', raising=False)
    monkeypatch.delenv('BIRDCULL_ISOLATED', raising=False)
    monkeypatch.setenv('BIRDCULL_LAUNCHER_PYTHON', str(launcher_py))
    monkeypatch.setenv('BIRDCULL_RUNTIME_MODE', 'system')

    discovered = bootstrap._conda_and_env_candidates()
    assert str(conda_base_py) in discovered
    assert str(conda_sub_py) in discovered
    assert str(ext_py) in discovered

    # find_python in 'system' mode scores all candidates and selects bird_ai (score=14) over plain launcher_py (score=0)
    monkeypatch.setattr(bootstrap.shutil, 'which', lambda name: None)
    monkeypatch.setattr(bootstrap, 'supported', lambda exe: Path(exe).is_file())
    monkeypatch.setattr(
        bootstrap,
        '_score_python_reuse',
        lambda exe: 14 if 'bird_ai' in str(exe) else (6 if 'pytorch' in str(exe) else 0),
    )
    assert Path(bootstrap.find_python()).resolve() == ext_py.resolve()

    # In 'isolated' mode, find_python does NOT prefer a Conda sub-env just for its packages -> picks launcher_py cleanly
    monkeypatch.setenv('BIRDCULL_RUNTIME_MODE', 'isolated')
    assert Path(bootstrap.find_python()).resolve() == launcher_py.resolve()


def test_switch_runtime_mode_in_place_and_cross_directory_migration(tmp_path):
    """Verify post-install system <-> isolated switching works both in-place and with cross-directory migration."""
    import subprocess
    import sys
    from birdcull.runtime import (
        _find_site_packages,
        configured_runtime,
        configured_runtime_mode,
        detect_runtime_mode,
        inspect_runtime_status,
        switch_runtime_mode,
    )

    cfg = tmp_path / 'runtime-location.json'
    src_env = tmp_path / 'birdcull-venv'
    subprocess.run(
        [sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(src_env)],
        check=True,
    )
    sp = _find_site_packages(src_env)
    assert sp is not None
    (sp / 'local_probe_mod.py').write_text('FLAG = "ok"\n', encoding='utf-8')
    stamp = src_env / 'birdcull-install.json'
    stamp.write_text('{"profile": "cpu", "runtime_mode": "system"}', encoding='utf-8')

    assert detect_runtime_mode(src_env) == 'system'
    st = inspect_runtime_status(src_env)
    assert st['mode'] == 'system'
    assert st['is_venv'] is True
    assert st['base_python']

    # 1. In-place switch: system -> isolated
    res1 = switch_runtime_mode(src_env, 'isolated', config_file=cfg)
    assert res1['relocated'] is False
    assert res1['mode'] == 'isolated'
    assert res1['needs_restart'] is True
    assert detect_runtime_mode(src_env) == 'isolated'
    assert 'include-system-site-packages = false' in (src_env / 'pyvenv.cfg').read_text('utf-8').lower()
    # Stale install stamp invalidated so next launch fills missing isolated deps
    assert not stamp.exists()
    assert configured_runtime(cfg, tmp_path / 'fallback') == src_env.resolve()
    assert configured_runtime_mode(cfg) == 'isolated'

    # 2. In-place switch back: isolated -> system
    stamp.write_text('{"profile": "cpu", "runtime_mode": "isolated"}', encoding='utf-8')
    res2 = switch_runtime_mode(src_env, 'system', config_file=cfg)
    assert res2['mode'] == 'system'
    assert detect_runtime_mode(src_env) == 'system'
    assert 'include-system-site-packages = true' in (src_env / 'pyvenv.cfg').read_text('utf-8').lower()
    assert not stamp.exists()
    assert configured_runtime_mode(cfg) == 'system'

    # 3. Combined cross-directory migration + mode switch: system -> isolated at new directory
    stamp.write_text('{"profile": "cpu", "runtime_mode": "system"}', encoding='utf-8')
    dst_env = tmp_path / 'D_Drive' / 'isolated-venv'
    res3 = switch_runtime_mode(src_env, 'isolated', destination=dst_env, migrate=True, config_file=cfg)
    assert res3['relocated'] is True
    assert res3['runtime_dir'] == dst_env.resolve()
    assert res3['mode'] == 'isolated'
    assert detect_runtime_mode(dst_env) == 'isolated'
    assert 'include-system-site-packages = false' in (dst_env / 'pyvenv.cfg').read_text('utf-8').lower()
    # Old environment preserved untouched as backup (with original stamp & mode)
    assert detect_runtime_mode(src_env) == 'system'
    assert stamp.is_file()
    # New isolated env dropped stale system stamp and retained migrated site-packages module
    assert not (dst_env / 'birdcull-install.json').exists()
    dst_py = dst_env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    probe = subprocess.run([str(dst_py), '-c', 'import local_probe_mod; print(local_probe_mod.FLAG)'], capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == 'ok'
    assert configured_runtime(cfg, src_env) == dst_env.resolve()
    assert configured_runtime_mode(cfg) == 'isolated'


def test_prepare_environment_reconciles_existing_venv_mode_and_preserves_config(tmp_path, monkeypatch):
    """Existing venvs must automatically reconcile pyvenv.cfg when runtime_mode changes."""
    import subprocess
    import sys

    cfg_file = tmp_path / 'config' / 'runtime-location.json'
    monkeypatch.setattr(bootstrap, 'runtime_config_file', lambda: cfg_file)
    monkeypatch.delenv('BIRDCULL_ENV_DIR', raising=False)
    monkeypatch.delenv('BIRDCULL_ISOLATED', raising=False)
    monkeypatch.delenv('BIRDCULL_RUNTIME_MODE', raising=False)
    monkeypatch.setattr(bootstrap, 'install_dependencies', lambda *a: None)

    env = tmp_path / 'existing-venv'
    subprocess.run(
        [sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(env)],
        check=True,
    )
    stamp = env / 'birdcull-install.json'
    stamp.write_text('{"profile": "base"}', encoding='utf-8')
    monkeypatch.setattr(bootstrap, 'supported', lambda p: True)

    # Switching existing system venv to isolated updates pyvenv.cfg, clears stamp, and saves runtime_mode
    bootstrap.prepare_environment(base_only=True, env_dir=env, runtime_mode='isolated')
    assert bootstrap._detect_env_mode(env) == 'isolated'
    assert not stamp.exists()
    saved = bootstrap._read_json_dict(cfg_file)
    assert saved['runtime_mode'] == 'isolated'
    assert Path(saved['runtime_directory']) == env.resolve()

    # Switching back to system updates pyvenv.cfg to true and persists runtime_mode='system'
    stamp.write_text('{"profile": "base"}', encoding='utf-8')
    bootstrap.prepare_environment(base_only=True, env_dir=env, runtime_mode='system')
    assert bootstrap._detect_env_mode(env) == 'system'
    assert not stamp.exists()
    assert bootstrap._read_json_dict(cfg_file)['runtime_mode'] == 'system'


def test_verify_pip_check_filters_unrelated_host_conflicts_in_system_mode(monkeypatch):
    """In system-reuse mode, unrelated host/Conda conflicts warn instead of crashing; BirdCull conflicts still fail."""
    import subprocess
    from types import SimpleNamespace

    # 1. Unrelated third-party package conflict in system mode -> non-fatal!
    monkeypatch.setattr(
        bootstrap.subprocess,
        'run',
        lambda *a, **k: SimpleNamespace(
            returncode=1,
            stdout='gradio 4.44.0 requires fastapi<0.110, but you have fastapi 0.115.0.\njupyter-server 2.1 requires anyio<4, which is not installed.\n',
            stderr='',
        ),
    )
    bootstrap._verify_pip_check('python', {}, 'system')

    # Same conflict in isolated mode -> strict failure!
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap._verify_pip_check('python', {}, 'isolated')

    # 2. BirdCull core/AI dependency conflict (e.g. torch + setuptools) -> ALWAYS fatal even in system mode!
    monkeypatch.setattr(
        bootstrap.subprocess,
        'run',
        lambda *a, **k: SimpleNamespace(
            returncode=1,
            stdout='torch 2.11.0+cu128 has requirement setuptools<82, but you have setuptools 84.2.1.\n',
            stderr='',
        ),
    )
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap._verify_pip_check('python', {}, 'system')


def test_probe_environment_components_executes_real_subprocess_without_syntax_error():
    """Real subprocess execution guards against SyntaxError in inline probe_code (regression for v2.9.1)."""
    import sys

    res = bootstrap.probe_environment_components(sys.executable, base_only=True, selected='base')
    assert isinstance(res, dict), 'probe_environment_components must execute cleanly and return a dict'
    expected_mods = {'PySide6', 'PIL', 'numpy', 'rawpy', 'exifread', 'send2trash'}
    assert set(res['present']) | set(res['missing']) == expected_mods
    assert isinstance(res['qt_ok'], bool)
    assert res['torch_ok'] is True
    assert isinstance(res['setuptools_ok'], bool)


def test_inspect_runtime_status_executes_real_cross_venv_probe(tmp_path):
    """Real cross-venv probe in runtime.inspect_runtime_status must populate module lists (no SyntaxError)."""
    import subprocess
    import sys
    from birdcull.runtime import CORE_REUSE_PROBE_MODULES, inspect_runtime_status

    other_venv = tmp_path / 'probe-venv'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(other_venv)], check=True)
    st = inspect_runtime_status(other_venv)
    probed = set(st['system_reused']) | set(st['venv_installed']) | set(st['missing'])
    assert probed == set(CORE_REUSE_PROBE_MODULES)


def test_deps_fingerprint_ignores_version_and_bootstrap_edits_but_tracks_dependencies(tmp_path, monkeypatch):
    """Version bumps or bootstrap.py copy edits must keep deps_fingerprint stable and skip PyTorch downloads."""
    from types import SimpleNamespace

    pyproject_v1 = (
        '[build-system]\n'
        'requires = ["setuptools>=68,<82"]\n'
        'build-backend = "setuptools.build_meta"\n\n'
        '[project]\n'
        'name = "birdcull"\n'
        'version = "2.9.0"\n'
        'description = "First description"\n'
        'requires-python = ">=3.10"\n'
        'dependencies = ["Pillow>=10", "numpy>=1.26,<3"]\n\n'
        '[project.optional-dependencies]\n'
        'ai = ["torch>=2.4", "torchvision>=0.19"]\n'
        'dev = ["pytest>=8"]\n'
    )
    (tmp_path / 'pyproject.toml').write_text(pyproject_v1, encoding='utf-8')
    (tmp_path / 'bootstrap.py').write_text('# bootstrap v1\n', encoding='utf-8')
    pkg = tmp_path / 'birdcull'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('__version__ = "2.9.0"\n', encoding='utf-8')
    monkeypatch.setattr(bootstrap, 'ROOT', tmp_path)

    deps_v1, code_v1 = bootstrap._compute_fingerprints('cuda')

    # 1. Bump version + description + dev extra + bootstrap.py comment -> deps_fp MUST NOT change!
    pyproject_v2 = pyproject_v1.replace('2.9.0', '2.9.1').replace('First description', 'Updated description').replace('pytest>=8', 'pytest>=8.3')
    (tmp_path / 'pyproject.toml').write_text(pyproject_v2, encoding='utf-8')
    (tmp_path / 'bootstrap.py').write_text('# bootstrap v2 with extra diagnostics\n', encoding='utf-8')
    deps_v2, code_v2 = bootstrap._compute_fingerprints('cuda')
    assert deps_v2 == deps_v1
    assert code_v2 != code_v1  # version change still refreshes installed package metadata via fast --no-deps path

    # 2. Verify install_dependencies takes fast --no-deps path on version bump (never re-downloads PyTorch)
    env = tmp_path / 'env'
    env.mkdir()
    (env / 'birdcull-install.json').write_text(
        bootstrap.json.dumps({
            'deps_fingerprint': deps_v1,
            'code_fingerprint': code_v1,
            'runtime_mode': 'system',
        }),
        encoding='utf-8',
    )
    calls = []
    monkeypatch.setattr(
        bootstrap.subprocess,
        'run',
        lambda args, **k: (calls.append(args), SimpleNamespace(returncode=0, stdout='cuda'))[1],
    )
    bootstrap.install_dependencies('python', env, False, 'cuda')
    assert any('--no-deps' in c for c in calls)
    assert not any('--force-reinstall' in c for c in calls)

    # 3. Real runtime dependency change MUST invalidate deps_fingerprint
    pyproject_v3 = pyproject_v2.replace('"torchvision>=0.19"', '"torchvision>=0.20"')
    (tmp_path / 'pyproject.toml').write_text(pyproject_v3, encoding='utf-8')
    deps_v3, _ = bootstrap._compute_fingerprints('cuda')
    assert deps_v3 != deps_v2





