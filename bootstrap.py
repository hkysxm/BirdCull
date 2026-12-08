"""Cross-platform automatic dependency bootstrap for BirdCull (Windows RTX / Apple Silicon / CPU).

Key capabilities in v2.1:
1. Automatically detects and reuses system/conda/host-installed Python components
   (PySide6, PyTorch/CUDA/MPS, rawpy, ultralytics, transformers, open_clip, timm, etc.)
   via --system-site-packages and per-component probes — avoiding redundant downloads.
2. Supports specifying & safely relocating BOTH the dependency installation directory
   (--env-dir / --move-env / BIRDCULL_ENV_DIR / runtime-location.json) AND the software
   cache directory (--cache-dir / --move-cache / BIRDCULL_CACHE_DIR / cache-location.json)
   both BEFORE and AFTER installation.
3. Splits dependency fingerprint from BirdCull code fingerprint so code updates take ~1s.
4. Multi-tier NVIDIA CUDA wheel selection (cu128 / cu126 / cu121) for Windows RTX GPUs
   and native arm64 MPS support for Apple Silicon Macs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MIN_VERSION = (3, 10)
MAX_VERSION_EXCL = (3, 14)
# PyTorch 2.11+ requires setuptools<82 (setuptools 82+ removed legacy pkg_resources APIs).
SETUPTOOLS_SPEC = 'setuptools>=68,<82'


def _app_data_root() -> Path:
    if sys.platform == 'win32':
        base = os.environ.get('LOCALAPPDATA') or str(Path.home() / 'AppData' / 'Local')
        return Path(base) / 'BirdCull'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'BirdCull'
    xdg = os.environ.get('XDG_DATA_HOME')
    if xdg:
        return Path(xdg) / 'BirdCull'
    return Path.home() / '.local' / 'share' / 'BirdCull'


def runtime_config_file() -> Path:
    return _app_data_root() / 'runtime-location.json'


def cache_config_file() -> Path:
    return _app_data_root() / 'cache-location.json'


def _read_location_json(config_file: Path, key: str, default: Path) -> Path:
    try:
        value = json.loads(config_file.read_text('utf-8'))[key]
        if isinstance(value, str) and Path(value).is_absolute():
            return Path(value).resolve()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return default.resolve()


def _write_location_json(config_file: Path, key: str, directory: str | Path) -> Path:
    target = Path(directory).expanduser().resolve()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{config_file.stem}-', dir=config_file.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({key: str(target)}, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, config_file)
    finally:
        Path(name).unlink(missing_ok=True)
    return target


def resolve_install_root(cli_install_root: str | Path | None = None) -> Path | None:
    raw = cli_install_root or os.environ.get('BIRDCULL_INSTALL_ROOT')
    if not raw:
        return None
    text = str(raw).strip().strip('"').strip("'")
    if not text:
        return None
    # Convenience: allow single Windows drive letter like "D" or "D:" -> "D:\BirdCullData"
    if len(text) in (1, 2) and text[0].isalpha() and (len(text) == 1 or text[1] == ':'):
        text = f'{text[0].upper()}:\\BirdCullData'
    return Path(text).expanduser().resolve()


def resolve_env_dir(
    cli_env_dir: str | Path | None = None,
    cli_install_root: str | Path | None = None,
) -> Path:
    """Resolve dependency installation directory: CLI --env-dir > BIRDCULL_ENV_DIR > install-root/venv > config > default."""
    if cli_env_dir:
        return Path(cli_env_dir).expanduser().resolve()
    env_var = os.environ.get('BIRDCULL_ENV_DIR')
    if env_var:
        return Path(env_var).expanduser().resolve()
    install_root = resolve_install_root(cli_install_root)
    if install_root is not None:
        return (install_root / 'venv').resolve()
    # Qt on macOS can classify plugins beneath a dot-directory as hidden.
    default_env = ROOT / ('venv-macos' if sys.platform == 'darwin' else '.venv')
    return _read_location_json(runtime_config_file(), 'runtime_directory', default_env)


def resolve_cache_dir(
    cli_cache_dir: str | Path | None = None,
    cli_install_root: str | Path | None = None,
) -> Path | None:
    """Resolve explicit custom cache directory from CLI, env var, or install-root/cache."""
    if cli_cache_dir:
        return Path(cli_cache_dir).expanduser().resolve()
    env_var = os.environ.get('BIRDCULL_CACHE_DIR')
    if env_var:
        return Path(env_var).expanduser().resolve()
    install_root = resolve_install_root(cli_install_root)
    if install_root is not None:
        return (install_root / 'cache').resolve()
    return None


@contextmanager
def _pip_staging_env(env: Path):
    """Redirect pip wheel downloads and temp unpacking onto the SAME drive as ``env``.

    Prevents large wheels (e.g. PyTorch CUDA 2.8 GB -> ~7 GB unpacked) from filling up
    the system C: drive's ``%TEMP%`` or ``%LOCALAPPDATA%\\pip\\cache`` when the user
    installs BirdCull onto another drive such as D: or E:.
    """
    staging_parent = env.parent
    tmp_dir = staging_parent / '.birdcull-tmp'
    pip_cache_dir = staging_parent / '.birdcull-pip-cache'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pip_cache_dir.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    child_env['TMP'] = str(tmp_dir)
    child_env['TEMP'] = str(tmp_dir)
    child_env['TMPDIR'] = str(tmp_dir)
    # Keep user-explicit PIP_CACHE_DIR only if explicitly overridden; otherwise stay on target drive
    owns_cache = not bool(os.environ.get('PIP_CACHE_DIR'))
    if owns_cache:
        child_env['PIP_CACHE_DIR'] = str(pip_cache_dir)

    succeeded = False
    try:
        yield child_env
        succeeded = True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        # Clean up wheel archive cache once installation succeeds so we don't waste 3-4 GB
        if succeeded and owns_cache:
            shutil.rmtree(pip_cache_dir, ignore_errors=True)


def requires_arm64() -> bool:
    if sys.platform != 'darwin':
        return False
    if platform.machine() == 'arm64':
        return True
    try:
        result = subprocess.run(
            ['/usr/sbin/sysctl', '-n', 'hw.optional.arm64'],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and result.stdout.strip() == '1'
    except (OSError, subprocess.TimeoutExpired):
        return False


def supported(executable) -> bool:
    arm = requires_arm64()
    try:
        return (
            subprocess.run(
                [
                    str(executable),
                    '-c',
                    'import sys,struct,platform; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,14) '
                    'and struct.calcsize("P")==8 and ('
                    + repr(not arm)
                    + ' or platform.machine()=="arm64") else 1)',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _score_python_reuse(executable: str) -> int:
    """Fast find_spec probe counting how many BirdCull components are already installed."""
    code = (
        'import importlib.util as u; '
        'w={"torch":4,"PySide6":3,"rawpy":2,"ultralytics":2,"transformers":2,"open_clip":2,"timm":2,"onnxruntime":1,'
        '"torchvision":1,"PIL":1,"numpy":1,"exifread":1,"send2trash":1}; '
        'print(sum(v for k,v in w.items() if u.find_spec(k) is not None))'
    )
    try:
        proc = subprocess.run([str(executable), '-c', code], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip())
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return 0


def _conda_and_env_candidates() -> list[str]:
    out: list[str] = []
    py_rel = ('python.exe', 'Scripts/python.exe') if sys.platform == 'win32' else ('bin/python3', 'bin/python')
    for var in ('CONDA_PREFIX', 'VIRTUAL_ENV'):
        val = os.environ.get(var)
        if val:
            for rel in py_rel:
                p = Path(val) / rel
                if p.is_file():
                    out.append(str(p))
    home = Path.home()
    roots = [home / name for name in ('miniconda3', 'anaconda3', 'miniforge3', 'mambaforge')]
    if sys.platform == 'win32' and os.name == 'nt':
        prog = os.environ.get('ProgramData', r'C:\ProgramData')
        roots += [Path(prog) / name for name in ('miniconda3', 'anaconda3', 'miniforge3')]
    for r in roots:
        for rel in py_rel:
            p = r / rel
            if p.is_file():
                out.append(str(p))
    return out


def find_python() -> str:
    override = os.environ.get('BIRDCULL_PYTHON')
    if override:
        if supported(override):
            return override
        raise RuntimeError(
            'BIRDCULL_PYTHON must point to Python 3.10 or newer (64-bit, 3.10-3.13; native arm64 on Apple Silicon).'
        )
    candidates = [sys.executable]
    candidates += _conda_and_env_candidates()
    for name in ('python3.12', 'python3.11', 'python3.13', 'python3.10', 'python3', 'python'):
        try:
            executable = shutil.which(name)
        except AttributeError:
            executable = None
        if executable:
            candidates.append(executable)
    if sys.platform == 'darwin':
        for version in ('3.12', '3.11', '3.13', '3.10'):
            candidates += [
                f'/opt/homebrew/bin/python{version}',
                f'/Library/Frameworks/Python.framework/Versions/{version}/bin/python3',
            ]
    if sys.platform == 'win32':
        for version in ('3.12', '3.11', '3.13', '3.10'):
            try:
                result = subprocess.run(
                    ['py', '-' + version, '-c', 'import sys; print(sys.executable)'],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if result.returncode == 0 and result.stdout.strip():
                    candidates.append(result.stdout.strip())
            except (OSError, subprocess.TimeoutExpired):
                pass

    valid = [exe for exe in dict.fromkeys(candidates) if supported(exe)]
    if not valid:
        raise RuntimeError(
            'Python 3.10+ is required. Please install Python 3.12 (64-bit) from '
            'https://www.python.org/downloads/ and run this launcher again. '
            'Apple Silicon requires native arm64 Python; macOS system Python 3.9 is not supported.'
        )

    # Prefer a compatible Python that already has BirdCull components (PyTorch / PySide6 / rawpy) installed
    if len(valid) > 1:
        scored = [(_score_python_reuse(exe), idx, exe) for idx, exe in enumerate(valid)]
        best_score, _, best_exe = max(scored, key=lambda item: (item[0], -item[1]))
        if best_score > 0:
            print(f'Selected system Python with pre-installed components (score={best_score}): {best_exe}', flush=True)
            return best_exe
    return valid[0]


@contextmanager
def installation_lock(env: Path):
    env.parent.mkdir(parents=True, exist_ok=True)
    with env.with_name(env.name + '.install.lock').open('a+b') as handle:
        handle.seek(0)
        handle.write(b'0')
        handle.flush()
        handle.seek(0)
        if sys.platform == 'win32':
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    print('Another BirdCull installer is running; waiting...', flush=True)
                    time.sleep(2)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if sys.platform == 'win32':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _find_nvidia_smi() -> str:
    try:
        found = shutil.which('nvidia-smi')
    except AttributeError:
        found = None
    if found:
        return found
    if sys.platform == 'win32' and os.name == 'nt':
        system_root = os.environ.get('SystemRoot', r'C:\Windows')
        program_files = os.environ.get('ProgramFiles', r'C:\Program Files')
        for candidate in (
            Path(system_root) / 'System32' / 'nvidia-smi.exe',
            Path(program_files) / 'NVIDIA Corporation' / 'NVSMI' / 'nvidia-smi.exe',
        ):
            if candidate.is_file():
                return str(candidate)
    return 'nvidia-smi'


def _parse_driver_versions(stdout: str) -> list[tuple[int, ...]]:
    versions: list[tuple[int, ...]] = []
    for line in stdout.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        match = re.match(r'^(\d+(?:\.\d+)+)$', cleaned)
        if match:
            versions.append(tuple(int(n) for n in match.group(1).split('.')))
    return versions


def cuda_channel_for_accelerator(selected: str) -> str | None:
    mapping = {
        'cuda': 'cu128',
        'cuda-cu128': 'cu128',
        'cuda-cu126': 'cu126',
        'cuda-cu121': 'cu121',
        'cpu': 'cpu',
    }
    return mapping.get(selected)


def select_accelerator(requested: str) -> str:
    if sys.platform == 'darwin':
        if requested != 'auto':
            raise RuntimeError(
                'On macOS use --accelerator auto: the native PyPI build supports MPS and CPU; '
                'CUDA/CPU wheel indexes are Windows options.'
            )
        return 'native'
    if requested != 'auto':
        return requested
    if sys.platform != 'win32':
        return 'native'
    try:
        smi = _find_nvidia_smi()
        result = subprocess.run(
            [smi, '--query-gpu=driver_version', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=10,
        )
        versions = _parse_driver_versions(result.stdout) if result.returncode == 0 else []
        if versions:
            oldest = min(versions)
            if oldest >= (570, 65):
                return 'cuda'
            if oldest >= (550, 54):
                print(
                    f'Detected NVIDIA driver {".".join(map(str, oldest))}; selecting CUDA 12.6 wheel index.',
                    flush=True,
                )
                return 'cuda-cu126'
            if oldest >= (525, 60):
                print(
                    f'Detected NVIDIA driver {".".join(map(str, oldest))}; selecting CUDA 12.1 wheel index.',
                    flush=True,
                )
                return 'cuda-cu121'
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    print('Compatible NVIDIA CUDA driver not detected; installing CPU inference.', flush=True)
    return 'cpu'


def _compute_fingerprints(selected: str) -> tuple[str, str]:
    deps_hash = hashlib.sha256(
        (ROOT / 'pyproject.toml').read_bytes()
        + (ROOT / 'bootstrap.py').read_bytes()
        + selected.encode('utf-8')
    ).hexdigest()

    pkg_dir = ROOT / 'birdcull'
    code_digest = hashlib.sha256()
    if pkg_dir.is_dir():
        for p in sorted(pkg_dir.rglob('*')):
            if p.is_file() and p.suffix in ('.py', '.json'):
                code_digest.update(p.relative_to(ROOT).as_posix().encode('utf-8'))
                code_digest.update(p.read_bytes())
    return deps_hash, code_digest.hexdigest()


def probe_environment_components(python, base_only: bool, selected: str) -> dict | None:
    """Inspect which BirdCull components are already importable (including system site-packages)."""
    modules = ['PySide6', 'PIL', 'numpy', 'rawpy', 'exifread', 'send2trash']
    if not base_only:
        modules += ['torch', 'torchvision', 'ultralytics', 'transformers', 'open_clip', 'timm', 'onnxruntime']
    probe_code = (
        'import importlib, json; '
        f'mods={modules!r}; sel={selected!r}; base_only={base_only!r}; '
        'present=[]; missing=[]; '
        'for m in mods:\n'
        '    try:\n'
        '        importlib.import_module(m); present.append(m)\n'
        '    except Exception:\n'
        '        missing.append(m)\n'
        'qt_ok=False\n'
        'if "PySide6" in present:\n'
        '    try:\n'
        '        from PySide6.QtWidgets import QApplication\n'
        '        _q = QApplication(["BirdCull-probe", "-platform", "offscreen"])\n'
        '        qt_ok = True\n'
        '    except Exception:\n'
        '        qt_ok = False\n'
        'torch_ok = bool(base_only)\n'
        'device = "not installed"\n'
        'if not base_only and "torch" in present and "torchvision" in present:\n'
        '    import torch\n'
        '    device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")\n'
        '    if sel.startswith("cuda"):\n'
        '        torch_ok = (torch.version.cuda is not None and device == "cuda")\n'
        '    elif sel == "cpu":\n'
        '        torch_ok = (torch.version.cuda is None)\n'
        '    else:\n'
        '        torch_ok = True\n'
        'setuptools_ok = True\n'
        'try:\n'
        '    import importlib.metadata as _im\n'
        '    _st_major = int(str(_im.version("setuptools")).split(".", 1)[0])\n'
        '    if _st_major >= 82:\n'
        '        setuptools_ok = False\n'
        'except Exception:\n'
        '    setuptools_ok = True\n'
        'print(json.dumps({"present": present, "missing": missing, "qt_ok": qt_ok, "torch_ok": torch_ok, "setuptools_ok": setuptools_ok, "device": device}))'
    )
    try:
        proc = subprocess.run([str(python), '-c', probe_code], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return None
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        data = json.loads(lines[-1])
        if isinstance(data, dict) and 'missing' in data and 'torch_ok' in data and 'qt_ok' in data:
            return data
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError):
        pass
    return None


def _write_install_stamp(stamp: Path, record: dict) -> None:
    temporary = stamp.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), 'utf-8')
    os.replace(temporary, stamp)


def install_dependencies(python, env: Path, base_only: bool, accelerator: str) -> None:
    selected = 'base' if base_only else select_accelerator(accelerator)
    deps_fp, code_fp = _compute_fingerprints(selected)
    stamp = env / 'birdcull-install.json'

    imports = 'import PySide6, PIL, numpy, rawpy, exifread, send2trash'
    if not base_only:
        imports += (
            '; import torch, torchvision, ultralytics, open_clip, timm, onnxruntime'
            '; from transformers import AutoImageProcessor, AutoModelForImageClassification'
        )
    if selected.startswith('cuda'):
        imports += '; assert torch.version.cuda is not None, "CUDA wheel missing"'
    elif selected == 'cpu':
        imports += '; assert torch.version.cuda is None, "Expected CPU wheel"'
    imports += (
        "; from PySide6.QtWidgets import QApplication"
        "; _qt_check = QApplication(['BirdCull-install-check', '-platform', 'offscreen'])"
    )

    current = {}
    if stamp.exists():
        try:
            current = json.loads(stamp.read_text('utf-8'))
        except (ValueError, OSError):
            current = {}

    probe = subprocess.run([str(python), '-c', imports], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if current.get('deps_fingerprint') == deps_fp and probe.returncode == 0:
        if current.get('code_fingerprint') == code_fp:
            print('Dependencies ready (' + selected + ').', flush=True)
            return
        # Fast path: only BirdCull source files changed — update package without touching PyTorch!
        print('Updating BirdCull package code (reusing installed AI/CUDA dependencies)...', flush=True)
        with _pip_staging_env(env) as pip_env:
            subprocess.run(
                [str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', str(ROOT)],
                env=pip_env,
                check=True,
            )
        current['code_fingerprint'] = code_fp
        _write_install_stamp(stamp, current)
        print('BirdCull package updated (' + selected + ').', flush=True)
        return

    # Check whether system/host Python (via --system-site-packages) or this env already provides components!
    comp = probe_environment_components(python, base_only, selected)
    if comp is not None and comp['present']:
        print('Detected pre-installed components (reusing directly): ' + ', '.join(comp['present']), flush=True)

    # Full reuse fast-path: ALL required components are already installed in system/host environment!
    if comp is not None and not comp['missing'] and comp['qt_ok'] and (base_only or comp['torch_ok']):
        print('All required components already installed; installing BirdCull package only (no re-download).', flush=True)
        pip_ok = subprocess.run([str(python), '-m', 'pip', '--version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if pip_ok:
            with _pip_staging_env(env) as pip_env:
                if not base_only and not comp.get('setuptools_ok', True):
                    print('Aligning setuptools (<82) for PyTorch compatibility...', flush=True)
                    subprocess.run(
                        [str(python), '-m', 'pip', 'install', '--upgrade', SETUPTOOLS_SPEC],
                        env=pip_env,
                        check=True,
                    )
                subprocess.run(
                    [str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', str(ROOT)],
                    env=pip_env,
                    check=True,
                )
        else:
            # Offline fallback when pip itself isn't present: register ROOT via a .pth file
            sp_probe = subprocess.run(
                [str(python), '-c', 'import site; print(site.getsitepackages()[0])'],
                capture_output=True,
                text=True,
                check=True,
            )
            sp_dir = Path(sp_probe.stdout.strip())
            (sp_dir / 'birdcull-local.pth').write_text(str(ROOT) + '\n', encoding='utf-8')
        record = {
            'deps_fingerprint': deps_fp,
            'code_fingerprint': code_fp,
            'fingerprint': deps_fp,
            'profile': selected,
            'device': comp['device'],
            'reused_components': comp['present'],
        }
        _write_install_stamp(stamp, record)
        print('Dependencies ready via system reuse. Inference device: ' + comp['device'], flush=True)
        return

    pip = [str(python), '-m', 'pip']
    pip_check = subprocess.run(pip + ['--version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with _pip_staging_env(env) as pip_env:
        if pip_check.returncode != 0:
            subprocess.run([str(python), '-m', 'ensurepip', '--upgrade'], env=pip_env, check=True)
        subprocess.run(pip + ['install', '--upgrade', 'pip', SETUPTOOLS_SPEC, 'wheel'], env=pip_env, check=True)

        channel = cuda_channel_for_accelerator(selected)
        reuse_torch = bool(
            comp is not None
            and comp['torch_ok']
            and 'torch' in comp['present']
            and 'torchvision' in comp['present']
        )
        if channel is not None and not reuse_torch:
            print('Installing PyTorch from official ' + channel + ' wheel index...', flush=True)
            subprocess.run(
                pip
                + [
                    'install',
                    '--upgrade',
                    '--force-reinstall',
                    'torch',
                    'torchvision',
                    '--index-url',
                    'https://download.pytorch.org/whl/' + channel,
                ],
                env=pip_env,
                check=True,
            )
        elif reuse_torch:
            print(f'Reusing existing PyTorch/torchvision matching {selected} ({comp["device"]}); skipping download.', flush=True)

        # With --system-site-packages, pip automatically skips any already-satisfied system components.
        target = str(ROOT) if base_only else str(ROOT) + '[ai]'
        subprocess.run(pip + ['install', target], env=pip_env, check=True)
        subprocess.run(pip + ['check'], env=pip_env, check=True)
    subprocess.run([str(python), '-c', imports], check=True)

    device = 'not installed'
    if not base_only:
        probe_dev = subprocess.run(
            [
                str(python),
                '-c',
                'import torch; print("cuda" if torch.cuda.is_available() else '
                '"mps" if torch.backends.mps.is_available() else "cpu")',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        device = probe_dev.stdout.strip()
        if selected.startswith('cuda') and device != 'cuda':
            raise RuntimeError(
                'CUDA wheels installed, but GPU is unavailable. Update the NVIDIA driver '
                'or restart with --accelerator cpu.'
            )

    record = {
        'deps_fingerprint': deps_fp,
        'code_fingerprint': code_fp,
        'fingerprint': deps_fp,  # backward-compatible key
        'profile': selected,
        'device': device,
        'reused_components': comp['present'] if comp is not None else [],
    }
    _write_install_stamp(stamp, record)
    print('Dependencies installed. Inference device: ' + device, flush=True)


def prepare_environment(
    base_only: bool = False,
    accelerator: str = 'auto',
    env_dir: str | Path | None = None,
    isolate: bool = False,
    install_root: str | Path | None = None,
) -> Path:
    env = resolve_env_dir(env_dir, cli_install_root=install_root)
    if env_dir is not None or install_root is not None or os.environ.get('BIRDCULL_INSTALL_ROOT'):
        _write_location_json(runtime_config_file(), 'runtime_directory', env)
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    use_system_sp = not (isolate or os.environ.get('BIRDCULL_ISOLATED') == '1')
    with installation_lock(env):
        if not supported(python):
            base_python = find_python()
            if env.exists():
                backup = env.with_name(env.name + '.backup-' + str(time.time_ns()))
                env.rename(backup)
                print('Preserved previous environment:', backup, flush=True)
            venv_cmd = [base_python, '-m', 'venv']
            if use_system_sp:
                venv_cmd.append('--system-site-packages')
            venv_cmd.append(str(env))
            subprocess.run(venv_cmd, check=True)
        install_dependencies(python, env, base_only, accelerator)
    return python


def _cli_move_env(destination: str) -> None:
    sys.path.insert(0, str(ROOT))
    from birdcull.runtime import relocate_runtime

    current = resolve_env_dir()
    target = Path(destination).expanduser().resolve()
    print(f'Relocating BirdCull dependency environment:\n  From: {current}\n  To:   {target}', flush=True)
    moved = relocate_runtime(current, target, migrate=current.is_dir(), progress=lambda n, t, m: print(f'  [{n}/{t}] {m}', flush=True))
    _write_location_json(runtime_config_file(), 'runtime_directory', moved)
    print(f'Dependency environment relocated to {moved} (old directory kept as backup).', flush=True)


def _cli_move_cache(destination: str) -> None:
    sys.path.insert(0, str(ROOT))
    from birdcull.cache import relocate_cache

    default_cache = _app_data_root() / 'cache'
    current = _read_location_json(cache_config_file(), 'cache_directory', default_cache)
    target = Path(destination).expanduser().resolve()
    print(f'Relocating BirdCull cache directory:\n  From: {current}\n  To:   {target}', flush=True)
    moved = relocate_cache(current, target, migrate=current.is_dir(), progress=lambda n, t, m: print(f'  [{n}/{t}] {m}', flush=True))
    _write_location_json(cache_config_file(), 'cache_directory', moved)
    print(f'Cache directory relocated to {moved} (old directory kept as backup).', flush=True)


def main() -> int:
    os.chdir(ROOT)
    try:
        parser = argparse.ArgumentParser(description='Install BirdCull dependencies (reusing system components) and launch.')
        parser.add_argument('--base-only', action='store_true', help='Skip AI dependencies')
        parser.add_argument('--install-only', action='store_true', help='Install/check without opening a window')
        parser.add_argument('--accelerator', choices=['auto', 'cpu', 'cuda'], default='auto')
        parser.add_argument('--install-root', default=None, help='Unified custom directory for dependencies, cache, and temp files')
        parser.add_argument('--env-dir', default=None, help='Custom dependency installation directory (pre/post-install)')
        parser.add_argument('--cache-dir', default=None, help='Custom software cache directory (pre/post-install)')
        parser.add_argument('--move-env', default=None, help='Safely relocate installed dependency environment to a new directory')
        parser.add_argument('--move-cache', default=None, help='Safely relocate software cache directory to a new directory')
        parser.add_argument('--isolated', action='store_true', help='Do not inherit system site-packages')
        parser.add_argument('photos', nargs='*')
        args = parser.parse_args()

        if args.move_env:
            _cli_move_env(args.move_env)
        if args.move_cache:
            _cli_move_cache(args.move_cache)
        if (args.move_env or args.move_cache) and args.install_only and not (args.env_dir or args.install_root):
            return 0

        chosen_cache = resolve_cache_dir(args.cache_dir, args.install_root)
        if chosen_cache is not None:
            saved_cache = _write_location_json(cache_config_file(), 'cache_directory', chosen_cache)
            os.environ['BIRDCULL_CACHE_DIR'] = str(saved_cache)

        python = prepare_environment(
            args.base_only,
            args.accelerator,
            env_dir=args.env_dir,
            isolate=args.isolated,
            install_root=args.install_root,
        )
        if args.install_only:
            return 0

        cmd = [str(python), '-m', 'birdcull']
        if chosen_cache is not None:
            cmd += ['--cache-dir', str(chosen_cache)]
        cmd += args.photos
        rc = subprocess.call(cmd)
        if rc != 0:
            code_u32 = rc & 0xFFFFFFFF
            ntstatus_names = {
                0xC0000005: 'STATUS_ACCESS_VIOLATION (内存访问冲突)',
                0xC0000409: 'STATUS_STACK_BUFFER_OVERRUN (堆栈/Qt 致命中止)',
                0xC0000374: 'STATUS_HEAP_CORRUPTION (原生堆损坏)',
                0xC00000FD: 'STATUS_STACK_OVERFLOW (栈溢出)',
                0xE06D7363: 'MSVC C++ 未捕获异常',
            }
            hint = ntstatus_names.get(code_u32, '')
            hex_tag = f'0x{code_u32:08X}' + (f' {hint}' if hint else '')
            crash_log = _app_data_root() / 'logs' / 'crash.log'
            print(
                f'\nBirdCull exited abnormally: code={rc} ({hex_tag}).\n'
                f'Crash log (if captured): {crash_log}',
                file=sys.stderr,
                flush=True,
            )
            return rc if 0 < rc <= 0x7FFFFFFF else 1
        return 0
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print('\nBirdCull startup failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
