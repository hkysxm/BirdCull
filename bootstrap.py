"""Bootstrap with Python 3.9+, without requiring modern pip in the host Python."""
import argparse
import hashlib
import json
from contextlib import contextmanager
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MIN_VERSION = (3, 10)


def requires_arm64():
    if sys.platform != 'darwin':
        return False
    if platform.machine() == 'arm64':
        return True
    try:
        result = subprocess.run(['/usr/sbin/sysctl', '-n', 'hw.optional.arm64'],
                                capture_output=True, text=True, timeout=5)
        return result.returncode == 0 and result.stdout.strip() == '1'
    except (OSError, subprocess.TimeoutExpired):
        return False


def supported(executable):
    arm = requires_arm64()
    try:
        return subprocess.run([str(executable), '-c',
            'import sys,struct,platform; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) '
            'and struct.calcsize("P")==8 and (' + repr(not arm) + ' or platform.machine()=="arm64") else 1)'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_python():
    override = os.environ.get('BIRDCULL_PYTHON')
    if override:
        if supported(override):
            return override
        raise RuntimeError('BIRDCULL_PYTHON must point to Python 3.10 or newer (64-bit, up to 3.12; native arm64 on Apple Silicon).')
    candidates = [sys.executable]
    for name in ('python3.12', 'python3.11', 'python3.10', 'python3', 'python'):
        executable = shutil.which(name)
        if executable:
            candidates.append(executable)
    if sys.platform == 'darwin':
        for version in ('3.12', '3.11', '3.10'):
            candidates += [f'/opt/homebrew/bin/python{version}',
                           f'/Library/Frameworks/Python.framework/Versions/{version}/bin/python3']
    if sys.platform == 'win32':
        for version in ('3.12', '3.11', '3.10'):
            try:
                result = subprocess.run(['py', '-' + version, '-c', 'import sys; print(sys.executable)'],
                                        capture_output=True, text=True, timeout=15)
                if result.returncode == 0:
                    candidates.append(result.stdout.strip())
            except (OSError, subprocess.TimeoutExpired):
                pass
    for executable in dict.fromkeys(candidates):
        if supported(executable):
            return executable
    raise RuntimeError('Python 3.10+ is required. Please install Python 3.12 (64-bit) from '
                       'https://www.python.org/downloads/ and run this launcher again. '
                       'Apple Silicon requires native arm64 Python; macOS system Python 3.9 is not supported.')


@contextmanager
def installation_lock(env):
    # OS locks are released even when an installer process crashes.
    env.parent.mkdir(parents=True, exist_ok=True)
    with env.with_name(env.name + '.install.lock').open('a+b') as handle:
        handle.seek(0)
        handle.write(b'0'); handle.flush(); handle.seek(0)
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


def select_accelerator(requested):
    if sys.platform == 'darwin':
        if requested != 'auto':
            raise RuntimeError('On macOS use --accelerator auto: the native PyPI build supports MPS and CPU; CUDA/CPU wheel indexes are Windows options.')
        return 'native'
    if requested != 'auto':
        return requested
    if sys.platform != 'win32':
        return 'native'
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=10)
        versions = [tuple(int(n) for n in line.strip().split('.')) for line in result.stdout.splitlines()]
        if result.returncode == 0 and versions and min(versions) >= (570, 65):
            return 'cuda'
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    print('CUDA 12.8 compatible NVIDIA driver not detected; installing CPU inference.', flush=True)
    return 'cpu'


def install_dependencies(python, env, base_only, accelerator):
    selected = 'base' if base_only else select_accelerator(accelerator)
    # Include installation policy and project requirements so upgrades repair stale environments.
    fingerprint = hashlib.sha256((ROOT / 'pyproject.toml').read_bytes() +
                                 (ROOT / 'bootstrap.py').read_bytes() +
                                 b''.join(p.read_bytes() for p in sorted((ROOT / 'birdcull').rglob('*')) if p.suffix in ('.py', '.json')) + selected.encode()).hexdigest()
    stamp = env / 'birdcull-install.json'
    imports = 'import PySide6, PIL, numpy, rawpy, exifread, send2trash'
    if not base_only:
        imports += '; import torch, torchvision, ultralytics, open_clip; from transformers import AutoImageProcessor, AutoModelForImageClassification'
    if selected == 'cuda':
        imports += '; assert torch.version.cuda is not None, "CUDA wheel missing"'
    elif selected == 'cpu':
        imports += '; assert torch.version.cuda is None, "Expected CPU wheel"'
    imports += "; from PySide6.QtWidgets import QApplication; _qt_check = QApplication(['BirdCull-install-check', '-platform', 'offscreen'])"
    current = {}
    if stamp.exists():
        try: current = json.loads(stamp.read_text('utf-8'))
        except (ValueError, OSError): pass
    probe = subprocess.run([str(python), '-c', imports], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if current.get('fingerprint') == fingerprint and probe.returncode == 0:
        print('Dependencies ready (' + selected + ').', flush=True)
        return
    pip = [str(python), '-m', 'pip']
    subprocess.run([str(python), '-m', 'ensurepip', '--upgrade'], check=True)
    subprocess.run(pip + ['install', '--upgrade', 'pip', 'setuptools', 'wheel'], check=True)
    if selected in ('cuda', 'cpu'):
        channel = 'cu128' if selected == 'cuda' else 'cpu'
        print('Installing PyTorch from official ' + channel + ' wheel index...', flush=True)
        subprocess.run(pip + ['install', '--upgrade', '--force-reinstall', 'torch', 'torchvision', '--index-url',
                             'https://download.pytorch.org/whl/' + channel], check=True)
    target = str(ROOT) if base_only else str(ROOT) + '[ai]'
    subprocess.run(pip + ['install', target], check=True)
    subprocess.run(pip + ['check'], check=True)
    subprocess.run([str(python), '-c', imports], check=True)
    device = 'not installed'
    if not base_only:
        probe = subprocess.run([str(python), '-c',
            'import torch; print("cuda" if torch.cuda.is_available() else '
            '"mps" if torch.backends.mps.is_available() else "cpu")'], capture_output=True, text=True, check=True)
        device = probe.stdout.strip()
        if selected == 'cuda' and device != 'cuda':
            raise RuntimeError('CUDA wheels installed, but GPU is unavailable. Update the NVIDIA driver '
                               'or restart with --accelerator cpu.')
    record = {'fingerprint': fingerprint, 'profile': selected, 'device': device}
    temporary = stamp.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), 'utf-8')
    os.replace(temporary, stamp)
    print('Dependencies installed. Inference device: ' + device, flush=True)


def prepare_environment(base_only=False, accelerator="auto"):
    # Qt on macOS can classify plugins beneath a dot-directory as hidden.
    # Keep the default runtime in a visible directory so Qt discovers its plugins.
    default_env = ROOT / ("venv-macos" if sys.platform == "darwin" else ".venv")
    env = Path(os.environ.get("BIRDCULL_ENV_DIR", default_env))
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


def main():
    os.chdir(ROOT)
    try:
        parser = argparse.ArgumentParser(description='Install BirdCull dependencies and launch.')
        parser.add_argument('--base-only', action='store_true', help='Skip AI dependencies')
        parser.add_argument('--install-only', action='store_true', help='Install/check without opening a window')
        parser.add_argument('--accelerator', choices=['auto','cpu','cuda'], default='auto')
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
