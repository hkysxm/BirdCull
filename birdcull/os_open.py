"""Cross-platform OS file explorer reveal and 'Open With...' helpers for BirdCull."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath


def _fmt_path(path: str | Path, plat: str) -> str:
    raw = str(path)
    if plat == 'win32':
        return raw.replace('/', '\\')
    return raw.replace('\\', '/')


def build_reveal_command(path: str | Path, platform_name: str | None = None) -> list[str]:
    """Build the OS command to reveal and highlight ``path`` in the system file manager."""
    plat = platform_name or sys.platform
    formatted = _fmt_path(path, plat)
    if plat == 'win32':
        # Windows Explorer requires `/select,<path>` with backslashes as a single argument
        return ['explorer.exe', f'/select,{formatted}']
    if plat == 'darwin':
        return ['open', '-R', formatted]
    return ['xdg-open', str(PurePosixPath(formatted).parent)]


def build_open_default_command(path: str | Path, platform_name: str | None = None) -> list[str]:
    """Build the OS command to open ``path`` in the system default application."""
    plat = platform_name or sys.platform
    target = _fmt_path(path, plat)
    if plat == 'win32':
        return ['cmd', '/c', 'start', '', target]
    if plat == 'darwin':
        return ['open', target]
    return ['xdg-open', target]


def build_open_with_command(
    path: str | Path,
    platform_name: str | None = None,
    app_path: str | Path | None = None,
) -> list[str]:
    """Build the OS command to launch the 'Open With...' picker or a chosen application."""
    plat = platform_name or sys.platform
    target = _fmt_path(path, plat)
    app = _fmt_path(app_path, plat) if app_path else ''
    if plat == 'win32':
        if app:
            return [app, target]
        # Native Windows "Open With" system dialog (Lightroom, Photoshop, FastRawViewer, etc.)
        return ['rundll32.exe', 'shell32.dll,OpenAs_RunDLL', target]
    if plat == 'darwin':
        if app:
            return ['open', '-a', app, target]
        return ['open', target]
    if app:
        return [app, target]
    return ['xdg-open', target]


def reveal_in_file_manager(path: str | Path, runner=None) -> list[str]:
    """Open Windows Explorer / macOS Finder / Linux File Manager highlighting ``path``."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f'原文件不存在或已被移动：{target}')
    cmd = build_reveal_command(target)
    launch = runner or subprocess.Popen
    launch(cmd)
    return cmd


def open_with_default_app(path: str | Path, runner=None) -> list[str] | None:
    """Open ``path`` with the operating system's default registered application."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f'原文件不存在或已被移动：{target}')
    if sys.platform == 'win32' and runner is None and hasattr(os, 'startfile'):
        os.startfile(str(target))
        return None
    cmd = build_open_default_command(target)
    launch = runner or subprocess.Popen
    launch(cmd)
    return cmd


def open_with_dialog(
    path: str | Path,
    parent=None,
    runner=None,
    app_picker=None,
) -> list[str] | None:
    """Trigger native 'Open With...' dialog on Windows or app selector on macOS/Linux."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f'原文件不存在或已被移动：{target}')
    launch = runner or subprocess.Popen

    if sys.platform == 'win32':
        cmd = build_open_with_command(target, platform_name='win32')
        launch(cmd)
        return cmd

    chosen_app: str = ''
    if app_picker is not None:
        chosen_app = str(app_picker() or '').strip()
    else:
        from PySide6.QtWidgets import QFileDialog

        if sys.platform == 'darwin':
            chosen_app = QFileDialog.getExistingDirectory(
                parent, '选择打开方式（选择 /Applications 中的 .app 应用程序）', '/Applications'
            )
        else:
            chosen_app, _ = QFileDialog.getOpenFileName(
                parent, '选择打开方式（选择图像查看/修图程序）', '/usr/bin'
            )
    if not chosen_app:
        return None
    cmd = build_open_with_command(target, app_path=chosen_app)
    launch(cmd)
    return cmd
