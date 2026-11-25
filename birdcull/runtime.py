"""Relocatable dependency runtime configuration and safe post-install environment migration.

Allows configuring the dependency installation directory BOTH before installation
(via ``runtime-location.json``, ``--env-dir``, or ``BIRDCULL_ENV_DIR``) and after
installation (via verified site-packages migration to a new venv at the target
path, keeping the old environment intact as a backup so locked DLLs on Windows
never break a running session).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def app_data_root() -> Path:
    """Platform-native user AppLocalData directory for BirdCull configuration files."""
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
    return app_data_root() / 'runtime-location.json'


def cache_config_file() -> Path:
    return app_data_root() / 'cache-location.json'


def configured_runtime(config_file: str | Path, default: str | Path) -> Path:
    try:
        value = json.loads(Path(config_file).read_text('utf-8'))['runtime_directory']
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError('依赖环境路径无效')
        return Path(value).resolve()
    except FileNotFoundError:
        return Path(default).resolve()


def save_runtime_location(config_file: str | Path, directory: str | Path) -> None:
    config_file = Path(config_file)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.runtime-location-', dir=config_file.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({'runtime_directory': str(Path(directory).resolve())}, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, config_file)
    finally:
        Path(name).unlink(missing_ok=True)


def detect_current_runtime_dir(default_root: Path | None = None) -> Path:
    """Return the active virtualenv directory if running inside one, else the configured default."""
    if sys.prefix != sys.base_prefix:
        return Path(sys.prefix).resolve()
    env_override = os.environ.get('BIRDCULL_ENV_DIR')
    if env_override:
        return Path(env_override).expanduser().resolve()
    fallback = (
        app_data_root() / 'venv'
        if sys.platform == 'win32'
        else ((default_root or Path.cwd()) / ('venv-macos' if sys.platform == 'darwin' else '.venv'))
    )
    return configured_runtime(runtime_config_file(), fallback)


def _find_site_packages(env_dir: Path) -> Path | None:
    win_sp = env_dir / 'Lib' / 'site-packages'
    if win_sp.is_dir():
        return win_sp
    lib_dir = env_dir / 'lib'
    if lib_dir.is_dir():
        for candidate in sorted(lib_dir.glob('python*/site-packages')):
            if candidate.is_dir():
                return candidate
    return None


def _read_pyvenv_cfg(env_dir: Path) -> dict[str, str]:
    cfg_path = env_dir / 'pyvenv.cfg'
    out: dict[str, str] = {}
    if not cfg_path.is_file():
        return out
    for line in cfg_path.read_text('utf-8', errors='replace').splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            out[k.strip().lower()] = v.strip()
    return out


def _resolve_base_python(source_env: Path) -> str:
    cfg = _read_pyvenv_cfg(source_env)
    exe = cfg.get('executable')
    if exe and Path(exe).is_file():
        return exe
    home = cfg.get('home')
    if home:
        for name in ('python.exe', 'python3', 'python'):
            cand = Path(home) / name
            if cand.is_file():
                return str(cand)
    base_exe = getattr(sys, '_base_executable', None)
    if base_exe and Path(base_exe).is_file():
        return str(base_exe)
    return sys.executable


def _env_python(env_dir: Path) -> Path:
    win = env_dir / 'Scripts' / 'python.exe'
    if win.exists() or sys.platform == 'win32':
        return win
    return env_dir / 'bin' / 'python'


def _rename_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            src.rename(dst)
            return
        except OSError as exc:
            last_exc = exc
            time.sleep(0.15 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def relocate_runtime(
    source: str | Path,
    destination: str | Path,
    migrate: bool = True,
    progress=None,
) -> Path:
    """Safely relocate a Python dependency environment to ``destination``.

    Unlike naive ``shutil.move``, creates a fresh venv structure at ``destination``
    (so interpreter paths and launcher shims are valid) and copies ``site-packages``
    plus ``birdcull-install.json`` with path rewriting and import self-check.
    The source environment is preserved untouched as a backup (essential when
    relocating from inside a running process on Windows).
    """
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if source == destination:
        return destination
    if source in destination.parents or destination in source.parents:
        raise ValueError('新旧依赖安装目录不能互相包含。')
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError('请选择空目录或尚不存在的新目录；不会覆盖已有文件。')

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.birdcull-env-migrate-', dir=destination.parent))
    try:
        if migrate and source.is_dir():
            src_sp = _find_site_packages(source)
            is_venv = (source / 'pyvenv.cfg').is_file()
            if src_sp is None or not is_venv:
                # Source is not a relocatable venv (e.g. system/conda Python): create a fresh
                # --system-site-packages venv at destination that reuses system components.
                if progress:
                    progress(1, 2, '正在新位置初始化复用系统组件的 Python 环境…')
                subprocess.run(
                    [_resolve_base_python(source), '-m', 'venv', '--system-site-packages', str(stage)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            else:
                cfg = _read_pyvenv_cfg(source)
                use_sys_sp = cfg.get('include-system-site-packages', 'true').lower() == 'true'
                base_py = _resolve_base_python(source)

                all_entries = [p for p in src_sp.rglob('*') if p.is_file() or p.is_symlink()]
                total_bytes = sum(p.stat().st_size for p in all_entries if not p.is_symlink() and p.is_file())
                if shutil.disk_usage(stage).free < total_bytes + 64 * 1024 * 1024:
                    raise OSError('目标磁盘可用空间不足，无法迁移依赖环境。')

                if progress:
                    progress(0, max(1, len(all_entries)), '正在新位置初始化 Python 虚拟环境结构…')

                venv_cmd = [base_py, '-m', 'venv']
                if use_sys_sp:
                    venv_cmd.append('--system-site-packages')
                if (src_sp / 'pip').is_dir():
                    venv_cmd.append('--without-pip')
                venv_cmd.append(str(stage))
                subprocess.run(venv_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

                dst_sp = _find_site_packages(stage)
                if dst_sp is None:
                    raise OSError('无法在新虚拟环境中定位 site-packages 目录。')

                old_str = str(source)
                new_str = str(destination)
                total_count = max(1, len(all_entries))
                for idx, src_file in enumerate(all_entries):
                    rel = src_file.relative_to(src_sp)
                    dst_file = dst_sp / rel
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    if src_file.is_symlink():
                        link_target = os.readlink(src_file)
                        if not os.path.isabs(link_target) or Path(link_target).is_relative_to(source):
                            rewritten = link_target.replace(old_str, new_str)
                            if dst_file.exists() or dst_file.is_symlink():
                                dst_file.unlink()
                            os.symlink(rewritten, dst_file)
                    elif src_file.suffix in ('.pth', '.egg-link'):
                        text = src_file.read_text('utf-8', errors='replace')
                        dst_file.write_text(text.replace(old_str, new_str), 'utf-8')
                    else:
                        shutil.copy2(src_file, dst_file)
                    if progress and (idx % 40 == 0 or idx == len(all_entries) - 1):
                        progress(idx + 1, total_count, f'迁移依赖文件 {idx + 1}/{total_count} · {rel.name}')

                stamp = source / 'birdcull-install.json'
                if stamp.is_file():
                    shutil.copy2(stamp, stage / 'birdcull-install.json')

        if destination.exists():
            destination.rmdir()
        _rename_with_retry(stage, destination)

        if migrate and source.is_dir():
            # Verify migrated interpreter can run cleanly
            dst_py = _env_python(destination)
            if dst_py.is_file():
                probe = subprocess.run(
                    [str(dst_py), '-c', 'import sys; print(sys.prefix)'],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if probe.returncode != 0:
                    raise OSError(f'迁移后的依赖环境自检失败：{probe.stderr.strip()}')

        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
