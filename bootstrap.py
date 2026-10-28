"""Bootstrap with Python 3.9+, without requiring modern pip in the host Python."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MIN_VERSION = (3, 10)


def supported(executable):
    try:
        return subprocess.run([str(executable), '-c',
            'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_python():
    override = os.environ.get('BIRDCULL_PYTHON')
    if override:
        if supported(override):
            return override
        raise RuntimeError('BIRDCULL_PYTHON must point to Python 3.10 or newer.')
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
                       'macOS system Python 3.9 is not supported.')


def prepare_environment():
    env = ROOT / '.venv'
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not supported(python):
        base_python = find_python()  # Check before moving an existing environment.
        if env.exists():
            backup = ROOT / ('.venv.backup-' + str(time.time_ns()))
            env.rename(backup)
            print('Preserved previous environment:', backup, flush=True)
        subprocess.run([base_python, '-m', 'venv', str(env)], check=True)
    check = subprocess.run([str(python), '-c',
        'import PySide6, PIL, numpy, rawpy, exifread, send2trash'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if check.returncode:
        subprocess.run([str(python), '-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel'], check=True)
        # Normal PEP 517 installation avoids legacy editable-install limitations.
        subprocess.run([str(python), '-m', 'pip', 'install', str(ROOT)], check=True)
    return python


def main():
    os.chdir(ROOT)
    try:
        python = prepare_environment()
        return subprocess.call([str(python), '-m', 'birdcull', *sys.argv[1:]])
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print('\nBirdCull startup failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
