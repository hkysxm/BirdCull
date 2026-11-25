"""Cross-platform automatic dependency bootstrap for BirdCull (Windows RTX / Apple Silicon / CPU).

Key improvements in v2:
1. Splits dependency fingerprint from BirdCull code fingerprint so editing Python
   code updates the package in ~1s without re-downloading 2.5GB of PyTorch CUDA.
2. Searches Windows System32/NVSMI paths for nvidia-smi and ignores blank lines.
3. Multi-tier CUDA wheel selection (cu128 / cu126 / cu121) so RTX users with
   drivers 525-569 still get GPU acceleration instead of falling back to CPU.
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
import time

ROOT = Path(__file__).resolve().parent
MIN_VERSION = (3, 10)
MAX_VERSION_EXCL = (3, 14)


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


def find_python() -> str:
    override = os.environ.get('BIRDCULL_PYTHON')
    if override:
        if supported(override):
            return override
        raise RuntimeError(
            'BIRDCULL_PYTHON must point to Python 3.10 or newer (64-bit, 3.10-3.13; native arm64 on Apple Silicon).'
        )
    candidates = [sys.executable]
    for name in ('python3.12', 'python3.11', 'python3.13', 'python3.10', 'python3', 'python'):
        executable = shutil.which(name)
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
    for executable in dict.fromkeys(candidates):
        if supported(executable):
            return executable
    raise RuntimeError(
        'Python 3.10+ is required. Please install Python 3.12 (64-bit) from '
        'https://www.python.org/downloads/ and run this launcher again. '
        'Apple Silicon requires native arm64 Python; macOS system Python 3.9 is not supported.'
    )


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


def install_dependencies(python, env: Path, base_only: bool, accelerator: str) -> None:
    selected = 'base' if base_only else select_accelerator(accelerator)
    deps_fp, code_fp = _compute_fingerprints(selected)
    stamp = env / 'birdcull-install.json'

    imports = 'import PySide6, PIL, numpy, rawpy, exifread, send2trash'
    if not base_only:
        imports += (
            '; import torch, torchvision, ultralytics, open_clip, timm'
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
        subprocess.run(
            [str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', str(ROOT)],
            check=True,
        )
        current['code_fingerprint'] = code_fp
        temporary = stamp.with_suffix('.tmp')
        temporary.write_text(json.dumps(current, indent=2), 'utf-8')
        os.replace(temporary, stamp)
        print('BirdCull package updated (' + selected + ').', flush=True)
        return

    pip = [str(python), '-m', 'pip']
    pip_check = subprocess.run(pip + ['--version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if pip_check.returncode != 0:
        subprocess.run([str(python), '-m', 'ensurepip', '--upgrade'], check=True)
    subprocess.run(pip + ['install', '--upgrade', 'pip', 'setuptools', 'wheel'], check=True)

    channel = cuda_channel_for_accelerator(selected)
    if channel is not None:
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
            check=True,
        )

    target = str(ROOT) if base_only else str(ROOT) + '[ai]'
    subprocess.run(pip + ['install', target], check=True)
    subprocess.run(pip + ['check'], check=True)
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
    }
    temporary = stamp.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), 'utf-8')
    os.replace(temporary, stamp)
    print('Dependencies installed. Inference device: ' + device, flush=True)


def prepare_environment(base_only: bool = False, accelerator: str = 'auto') -> Path:
    # Qt on macOS can classify plugins beneath a dot-directory as hidden.
    default_env = ROOT / ('venv-macos' if sys.platform == 'darwin' else '.venv')
    env = Path(os.environ.get('BIRDCULL_ENV_DIR', default_env))
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    with installation_lock(env):
        if not supported(python):
            base_python = find_python()
            if env.exists():
                backup = env.with_name(env.name + '.backup-' + str(time.time_ns()))
                env.rename(backup)
                print('Preserved previous environment:', backup, flush=True)
            subprocess.run([base_python, '-m', 'venv', str(env)], check=True)
        install_dependencies(python, env, base_only, accelerator)
    return python


def main() -> int:
    os.chdir(ROOT)
    try:
        parser = argparse.ArgumentParser(description='Install BirdCull dependencies and launch.')
        parser.add_argument('--base-only', action='store_true', help='Skip AI dependencies')
        parser.add_argument('--install-only', action='store_true', help='Install/check without opening a window')
        parser.add_argument('--accelerator', choices=['auto', 'cpu', 'cuda'], default='auto')
        parser.add_argument('photos', nargs='*')
        args = parser.parse_args()
        python = prepare_environment(args.base_only, args.accelerator)
        if args.install_only:
            return 0
        return subprocess.call([str(python), '-m', 'birdcull', *args.photos])
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print('\nBirdCull startup failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
