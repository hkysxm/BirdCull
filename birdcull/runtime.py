"""Relocatable dependency runtime configuration, system-reuse diagnostics, and mode switching.

Supports BOTH install-time and post-install management of:
1. Dependency installation directory (``runtime-location.json``, ``--env-dir``, ``BIRDCULL_ENV_DIR``).
2. Runtime isolation mode:
   - ``'system'``: reuse local system / Conda Python packages (``include-system-site-packages = true``)
   - ``'isolated'``: fully isolated virtual environment (``include-system-site-packages = false``)
3. Safe in-place switching and cross-directory migration between ``system`` and ``isolated``
   modes while preserving the old environment as backup on Windows.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

RUNTIME_MODES: tuple[tuple[str, str], ...] = (
    ('复用本地 / 系统环境（自动复用系统或 Conda 已装组件，省空间）', 'system'),
    ('独立隔离环境（完全隔离系统包，互不干扰）', 'isolated'),
)

CORE_REUSE_PROBE_MODULES: tuple[str, ...] = (
    'PySide6',
    'PIL',
    'numpy',
    'rawpy',
    'exifread',
    'send2trash',
    'torch',
    'torchvision',
    'ultralytics',
    'transformers',
    'open_clip',
    'timm',
    'onnxruntime',
)


def normalize_runtime_mode(mode: str | None, default: str = 'system') -> str:
    val = str(mode or '').strip().lower()
    if val in ('isolated', 'isolate', 'venv', 'standalone', 'private', '1', 'true'):
        return 'isolated'
    if val in ('system', 'reuse', 'shared', 'host', 'local', '0', 'false'):
        return 'system'
    return default if default in ('system', 'isolated') else 'system'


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


def load_runtime_config(config_file: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_file) if config_file is not None else runtime_config_file()
    try:
        data = json.loads(path.read_text('utf-8'))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_runtime_config(
    config_file: str | Path,
    *,
    directory: str | Path | None = None,
    mode: str | None = None,
    base_python: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically save runtime directory, isolation mode, and optional base Python."""
    cfg_path = Path(config_file)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = load_runtime_config(cfg_path)
    if directory is not None:
        payload['runtime_directory'] = str(Path(directory).expanduser().resolve())
    if mode is not None:
        payload['runtime_mode'] = normalize_runtime_mode(mode)
    if base_python is not None:
        cleaned = str(base_python).strip()
        if cleaned:
            payload['base_python'] = str(Path(cleaned).expanduser().resolve())
        else:
            payload.pop('base_python', None)
    fd, name = tempfile.mkstemp(prefix='.runtime-location-', dir=cfg_path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, cfg_path)
    finally:
        Path(name).unlink(missing_ok=True)
    return payload


def configured_runtime(config_file: str | Path, default: str | Path) -> Path:
    try:
        value = json.loads(Path(config_file).read_text('utf-8'))['runtime_directory']
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError('依赖环境路径无效')
        return Path(value).resolve()
    except (FileNotFoundError, KeyError):
        return Path(default).resolve()


def configured_runtime_mode(
    config_file: str | Path | None = None,
    default: str = 'system',
) -> str:
    cfg = load_runtime_config(config_file)
    if 'runtime_mode' in cfg:
        return normalize_runtime_mode(cfg.get('runtime_mode'), default=default)
    return normalize_runtime_mode(default)


def save_runtime_location(
    config_file: str | Path,
    directory: str | Path,
    *,
    mode: str | None = None,
    base_python: str | Path | None = None,
) -> None:
    save_runtime_config(config_file, directory=directory, mode=mode, base_python=base_python)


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


def detect_runtime_mode(env_dir: str | Path | None = None) -> str:
    """Inspect ``pyvenv.cfg`` of ``env_dir`` (or current interpreter) to detect ``'system'`` vs ``'isolated'``."""
    target = Path(env_dir).expanduser().resolve() if env_dir is not None else detect_current_runtime_dir()
    cfg = _read_pyvenv_cfg(target)
    if 'include-system-site-packages' in cfg:
        return 'system' if cfg['include-system-site-packages'].lower() == 'true' else 'isolated'
    # Not a venv (running directly in a system/Conda interpreter) -> system mode
    if target.is_dir() and not (target / 'pyvenv.cfg').is_file():
        return 'system'
    return configured_runtime_mode()


def set_venv_system_site_packages(env_dir: str | Path, include_system: bool) -> bool:
    """Atomically toggle ``include-system-site-packages`` in an existing venv's ``pyvenv.cfg``."""
    target = Path(env_dir).expanduser().resolve()
    cfg_path = target / 'pyvenv.cfg'
    if not cfg_path.is_file():
        raise ValueError(f'目录不是有效的 Python 虚拟环境（缺少 pyvenv.cfg）：{target}')

    desired_val = 'true' if include_system else 'false'
    lines = cfg_path.read_text('utf-8', errors='replace').splitlines()
    changed = False
    found = False
    new_lines: list[str] = []
    for line in lines:
        if '=' in line and line.split('=', 1)[0].strip().lower() == 'include-system-site-packages':
            found = True
            old_val = line.split('=', 1)[1].strip().lower()
            if old_val != desired_val:
                changed = True
            new_lines.append(f'include-system-site-packages = {desired_val}')
        else:
            new_lines.append(line)
    if not found:
        new_lines.append(f'include-system-site-packages = {desired_val}')
        changed = True

    if changed:
        fd, tmp_name = tempfile.mkstemp(prefix='.pyvenv-', dir=cfg_path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write('\n'.join(new_lines) + '\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, cfg_path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)
    return changed


def inspect_runtime_status(env_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect active runtime mode, base interpreter, and which components come from system vs venv."""
    target = Path(env_dir).expanduser().resolve() if env_dir is not None else detect_current_runtime_dir()
    is_venv = (target / 'pyvenv.cfg').is_file()
    mode = detect_runtime_mode(target)
    base_py = _resolve_base_python(target) if target.is_dir() else sys.executable

    system_reused: list[str] = []
    venv_installed: list[str] = []
    missing: list[str] = []

    active_prefix = Path(sys.prefix).resolve()
    active_base = Path(sys.base_prefix).resolve()
    same_env = os.path.normcase(str(target)) == os.path.normcase(str(active_prefix))

    if same_env:
        for mod in CORE_REUSE_PROBE_MODULES:
            try:
                spec = importlib.util.find_spec(mod)
            except Exception:
                spec = None
            if spec is None:
                missing.append(mod)
                continue
            origin = spec.origin
            if not origin and spec.submodule_search_locations:
                locs = list(spec.submodule_search_locations)
                origin = locs[0] if locs else None
            if origin and is_venv:
                try:
                    resolved_origin = Path(origin).resolve()
                    if resolved_origin.is_relative_to(active_prefix):
                        venv_installed.append(mod)
                    else:
                        system_reused.append(mod)
                except (OSError, ValueError):
                    venv_installed.append(mod)
            elif is_venv:
                venv_installed.append(mod)
            else:
                system_reused.append(mod)
    else:
        py = _env_python(target)
        if py.is_file():
            probe_script = (
                'import importlib.util, json, pathlib, sys; '
                f'mods={list(CORE_REUSE_PROBE_MODULES)!r}; '
                'pref=pathlib.Path(sys.prefix).resolve(); '
                'sys_r=[]; venv_r=[]; miss=[]; '
                'for m in mods:\n'
                '    try:\n'
                '        sp=importlib.util.find_spec(m)\n'
                '    except Exception:\n'
                '        sp=None\n'
                '    if sp is None:\n'
                '        miss.append(m); continue\n'
                '    orig=sp.origin or (list(sp.submodule_search_locations)[0] if sp.submodule_search_locations else "")\n'
                '    try:\n'
                '        in_v=bool(orig) and pathlib.Path(orig).resolve().is_relative_to(pref)\n'
                '    except Exception:\n'
                '        in_v=True\n'
                '    (venv_r if in_v else sys_r).append(m)\n'
                'print(json.dumps({"system_reused": sys_r, "venv_installed": venv_r, "missing": miss}))'
            )
            try:
                probe_kwargs: dict[str, Any] = {'capture_output': True, 'text': True, 'timeout': 15}
                no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                if no_win:
                    probe_kwargs['creationflags'] = no_win
                proc = subprocess.run([str(py), '-c', probe_script], **probe_kwargs)
                if proc.returncode == 0:
                    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                    if lines:
                        parsed = json.loads(lines[-1])
                        system_reused = list(parsed.get('system_reused', []))
                        venv_installed = list(parsed.get('venv_installed', []))
                        missing = list(parsed.get('missing', []))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    return {
        'runtime_dir': str(target),
        'is_venv': is_venv,
        'mode': mode,
        'base_python': base_py,
        'base_prefix': str(active_base),
        'system_reused': system_reused,
        'venv_installed': venv_installed,
        'missing': missing,
    }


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
    *,
    target_mode: str | None = None,
    base_python: str | Path | None = None,
) -> Path:
    """Safely relocate a Python dependency environment to ``destination``.

    Unlike naive ``shutil.move``, creates a fresh venv structure at ``destination``
    (so interpreter paths and launcher shims are valid) and copies ``site-packages``
    plus ``birdcull-install.json`` with path rewriting and import self-check.
    The source environment is preserved untouched as a backup (essential when
    relocating from inside a running process on Windows).

    When ``target_mode`` is specified (``'system'`` or ``'isolated'``), the migrated
    venv is created with the requested ``--system-site-packages`` setting.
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
        resolved_base = (
            str(Path(base_python).expanduser().resolve())
            if base_python and str(base_python).strip()
            else _resolve_base_python(source)
        )
        old_mode = detect_runtime_mode(source) if source.is_dir() else 'system'
        desired_mode = normalize_runtime_mode(target_mode, default=old_mode) if target_mode is not None else old_mode
        use_sys_sp = desired_mode == 'system'

        if migrate and source.is_dir():
            src_sp = _find_site_packages(source)
            is_venv = (source / 'pyvenv.cfg').is_file()
            if src_sp is None or not is_venv:
                # Source is not a relocatable venv (e.g. system/conda Python): create a fresh
                # venv at destination with the requested isolation mode.
                if progress:
                    lbl = '复用系统组件的' if use_sys_sp else '独立隔离的'
                    progress(1, 2, f'正在新位置初始化{lbl} Python 环境…')
                venv_cmd = [resolved_base, '-m', 'venv']
                if use_sys_sp:
                    venv_cmd.append('--system-site-packages')
                venv_cmd.append(str(stage))
                no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                venv_kw: dict[str, Any] = {'check': True, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.PIPE, 'timeout': 180}
                if no_win:
                    venv_kw['creationflags'] = no_win
                subprocess.run(venv_cmd, **venv_kw)
            else:
                all_entries = [p for p in src_sp.rglob('*') if p.is_file() or p.is_symlink()]
                total_bytes = sum(p.stat().st_size for p in all_entries if not p.is_symlink() and p.is_file())
                if shutil.disk_usage(stage).free < total_bytes + 64 * 1024 * 1024:
                    raise OSError('目标磁盘可用空间不足，无法迁移依赖环境。')

                if progress:
                    progress(0, max(1, len(all_entries)), '正在新位置初始化 Python 虚拟环境结构…')

                venv_cmd = [resolved_base, '-m', 'venv']
                if use_sys_sp:
                    venv_cmd.append('--system-site-packages')
                if (src_sp / 'pip').is_dir():
                    venv_cmd.append('--without-pip')
                venv_cmd.append(str(stage))
                no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                venv_kw = {'check': True, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.PIPE, 'timeout': 180}
                if no_win:
                    venv_kw['creationflags'] = no_win
                subprocess.run(venv_cmd, **venv_kw)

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

                # Preserve install stamp ONLY when mode stayed unchanged (mode switches refresh metadata & fill missing deps)
                stamp = source / 'birdcull-install.json'
                if stamp.is_file() and old_mode == desired_mode:
                    shutil.copy2(stamp, stage / 'birdcull-install.json')
        elif not migrate:
            # Clean fresh venv at destination in requested mode (bootstrap will fill missing packages on restart)
            if progress:
                lbl = '复用系统组件的' if use_sys_sp else '独立隔离的'
                progress(1, 2, f'正在新位置创建全新{lbl} Python 环境…')
            venv_cmd = [resolved_base, '-m', 'venv']
            if use_sys_sp:
                venv_cmd.append('--system-site-packages')
            venv_cmd.append(str(stage))
            no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            venv_kw = {'check': True, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.PIPE, 'timeout': 180}
            if no_win:
                venv_kw['creationflags'] = no_win
            subprocess.run(venv_cmd, **venv_kw)

        if destination.exists():
            destination.rmdir()
        _rename_with_retry(stage, destination)

        # Verify migrated/created interpreter can run cleanly
        dst_py = _env_python(destination)
        if dst_py.is_file():
            probe_kw: dict[str, Any] = {'capture_output': True, 'text': True, 'timeout': 30}
            no_win = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            if no_win:
                probe_kw['creationflags'] = no_win
            probe = subprocess.run([str(dst_py), '-c', 'import sys; print(sys.prefix)'], **probe_kw)
            if probe.returncode != 0:
                raise OSError(f'迁移后的依赖环境自检失败：{probe.stderr.strip()}')

        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def switch_runtime_mode(
    source: str | Path,
    target_mode: str,
    *,
    destination: str | Path | None = None,
    base_python: str | Path | None = None,
    migrate: bool = True,
    config_file: str | Path | None = None,
    progress=None,
) -> dict[str, Any]:
    """Switch between ``'system'`` (reuse local/Conda packages) and ``'isolated'`` (standalone venv).

    - When ``destination`` is omitted or equals ``source``:
      toggles ``include-system-site-packages`` in ``pyvenv.cfg`` safely in-place and invalidates
      ``birdcull-install.json`` when switching to ``isolated`` so next launch automatically fills
      only the packages that were previously borrowed from the host system.
    - When ``destination`` differs from ``source``:
      performs a verified migration into ``destination`` with ``target_mode`` applied while
      keeping ``source`` untouched as a backup.
    """
    src = Path(source).expanduser().resolve()
    dst = Path(destination).expanduser().resolve() if destination else src
    mode = normalize_runtime_mode(target_mode)
    cfg_target = Path(config_file) if config_file is not None else runtime_config_file()

    if dst != src:
        final_dir = relocate_runtime(
            src,
            dst,
            migrate=migrate,
            progress=progress,
            target_mode=mode,
            base_python=base_python,
        )
        save_runtime_config(cfg_target, directory=final_dir, mode=mode, base_python=base_python)
        return {
            'runtime_dir': final_dir,
            'mode': mode,
            'relocated': True,
            'needs_restart': True,
        }

    # In-place switch on existing venv
    if not (src / 'pyvenv.cfg').is_file():
        raise ValueError(
            '当前运行在系统/Conda 根环境中，无法原地修改为独立隔离环境；'
            '请在“依赖安装位置”选择一个空目录以迁移/创建新的独立环境。'
        )
    if progress:
        lbl = '复用本地/系统环境' if mode == 'system' else '独立隔离环境'
        progress(1, 2, f'正在切换环境模式为：{lbl}…')

    old_mode = detect_runtime_mode(src)
    set_venv_system_site_packages(src, include_system=(mode == 'system'))
    # When switching to isolated (or changing mode), drop stamp so next launch verifies & fills any missing deps!
    stamp = src / 'birdcull-install.json'
    if stamp.is_file() and old_mode != mode:
        stamp.unlink(missing_ok=True)
    save_runtime_config(cfg_target, directory=src, mode=mode, base_python=base_python)
    if progress:
        progress(2, 2, '环境模式配置已更新')
    return {
        'runtime_dir': src,
        'mode': mode,
        'relocated': False,
        'needs_restart': old_mode != mode,
    }
