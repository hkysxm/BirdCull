"""Cross-platform global hotkey parsing and Windows native RegisterHotKey listener.

Uses pure Python ``ctypes`` against ``user32.dll`` on Windows (zero extra dependencies)
so the screenshot bird-recognition hotkey works system-wide even when BirdCull is
minimized or behind other applications. On macOS/Linux, exposes normalized Qt shortcut
strings so the main window falls back cleanly to an in-app ``QShortcut``.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from typing import Callable

from PySide6.QtCore import QObject, Signal

DEFAULT_SCREENSHOT_HOTKEY = 'Ctrl+Alt+Shift+B'

HOTKEY_PRESETS: tuple[tuple[str, str], ...] = (
    ('Ctrl+Alt+Shift+B（默认 · 极低冲突）', 'Ctrl+Alt+Shift+B'),
    ('Ctrl+Alt+Shift+S', 'Ctrl+Alt+Shift+S'),
    ('Ctrl+Alt+F9', 'Ctrl+Alt+F9'),
    ('Ctrl+Shift+F10', 'Ctrl+Shift+F10'),
    ('Alt+Shift+F9', 'Alt+Shift+F9'),
    ('Ctrl+Alt+Shift+F8', 'Ctrl+Alt+Shift+F8'),
)

# Win32 RegisterHotKey modifier bitmasks
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_MODIFIER_ALIASES: dict[str, tuple[str, int]] = {
    'ctrl': ('Ctrl', MOD_CONTROL),
    'control': ('Ctrl', MOD_CONTROL),
    'alt': ('Alt', MOD_ALT),
    'option': ('Alt', MOD_ALT),
    'shift': ('Shift', MOD_SHIFT),
    'win': ('Meta', MOD_WIN),
    'meta': ('Meta', MOD_WIN),
    'super': ('Meta', MOD_WIN),
    'cmd': ('Meta', MOD_WIN),
}

_MODIFIER_ORDER = ('Ctrl', 'Alt', 'Shift', 'Meta')

_SPECIAL_VKS: dict[str, tuple[str, int]] = {
    **{f'f{n}': (f'F{n}', 0x6F + n) for n in range(1, 13)},
    'print': ('Print', 0x2C),
    'printscreen': ('Print', 0x2C),
    'prtsc': ('Print', 0x2C),
    'insert': ('Insert', 0x2D),
    'ins': ('Insert', 0x2D),
    'pause': ('Pause', 0x13),
    'space': ('Space', 0x20),
}


def parse_hotkey(spec: str) -> tuple[str, int, int]:
    """Validate and normalize a shortcut string into ``(canonical_qt_seq, win_mods, win_vk)``.

    Raises ``ValueError`` with a user-facing Chinese error message on invalid or unsafe
    shortcuts (such as bare letter keys without any modifier).
    """
    raw = str(spec or '').strip()
    if not raw:
        raise ValueError('快捷键不能为空，例如 Ctrl+Alt+Shift+B 或 Ctrl+Alt+F9。')

    tokens = [tok.strip() for tok in raw.split('+') if tok.strip()]
    if not tokens:
        raise ValueError('快捷键格式无效，例如 Ctrl+Alt+Shift+B。')

    mod_names: set[str] = set()
    mod_bits = 0
    key_name = ''
    key_vk = 0

    for tok in tokens:
        low = tok.lower()
        if low in _MODIFIER_ALIASES:
            canon_mod, bit = _MODIFIER_ALIASES[low]
            mod_names.add(canon_mod)
            mod_bits |= bit
            continue
        if key_name:
            raise ValueError(f'快捷键只能包含一个主键，无法解析：{raw}')
        if len(tok) == 1 and tok.isascii() and tok.isalnum():
            ch = tok.upper()
            key_name = ch
            key_vk = ord(ch)
        elif low in _SPECIAL_VKS:
            key_name, key_vk = _SPECIAL_VKS[low]
        else:
            raise ValueError(f'不支持的快捷键按键「{tok}」（支持 A-Z、0-9、F1-F12、Insert、Pause、Print）。')

    if not key_name or not key_vk:
        raise ValueError(f'快捷键缺少主键（仅包含修饰键）：{raw}')

    is_function_key = key_name.startswith('F') and key_name[1:].isdigit()
    if not mod_names and not is_function_key:
        raise ValueError('全局快捷键必须包含修饰键（Ctrl / Alt / Shift）或使用功能键（F1-F12），避免干扰正常打字。')

    ordered_mods = [m for m in _MODIFIER_ORDER if m in mod_names]
    canonical = '+'.join([*ordered_mods, key_name])
    return canonical, mod_bits, key_vk


class _Win32HotkeyBackend:
    """Native Win32 message-pump backend running RegisterHotKey on a dedicated daemon thread."""

    def __init__(self, mods: int, vk: int, on_trigger: Callable[[], None]):
        self.mods = int(mods)
        self.vk = int(vk)
        self.on_trigger = on_trigger
        self._hotkey_id = 0x4243  # 'BC'
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._ok = False
        self._err_msg = ''
        self._stop_requested = threading.Event()

    def start(self) -> tuple[bool, str]:
        if sys.platform != 'win32':
            return False, '当前平台非 Windows，自动回退为软件内快捷键。'
        self._ready.clear()
        self._stop_requested.clear()
        self._thread = threading.Thread(target=self._run, name='birdcull-global-hotkey', daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.5)
        return self._ok, self._err_msg

    def stop(self) -> None:
        self._stop_requested.set()
        tid = self._thread_id
        if sys.platform == 'win32' and tid:
            try:
                user32 = ctypes.WinDLL('user32', use_last_error=True)
                user32.PostThreadMessageW.argtypes = [
                    ctypes.c_uint32,
                    ctypes.c_uint,
                    ctypes.c_size_t,
                    ctypes.c_ssize_t,
                ]
                user32.PostThreadMessageW.restype = ctypes.c_int
                user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = None

    def _run(self) -> None:
        from ctypes import wintypes

        class POINT(ctypes.Structure):
            _fields_ = [('x', wintypes.LONG), ('y', wintypes.LONG)]

        class MSG(ctypes.Structure):
            _fields_ = [
                ('hwnd', wintypes.HWND),
                ('message', wintypes.UINT),
                ('wParam', wintypes.WPARAM),
                ('lParam', wintypes.LPARAM),
                ('time', wintypes.DWORD),
                ('pt', POINT),
            ]

        user32 = ctypes.WinDLL('user32', use_last_error=True)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)

        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        user32.PeekMessageW.argtypes = [ctypes.POINTER(MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
        user32.PeekMessageW.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL

        self._thread_id = int(kernel32.GetCurrentThreadId())
        msg = MSG()
        # Force message queue creation before RegisterHotKey so PostThreadMessageW can always wake us
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)

        ctypes.set_last_error(0)
        registered = bool(user32.RegisterHotKey(None, self._hotkey_id, self.mods | MOD_NOREPEAT, self.vk))
        if not registered:
            err = ctypes.get_last_error()
            if err == ERROR_HOTKEY_ALREADY_REGISTERED:
                self._err_msg = '该全局快捷键已被其他程序占用，请在设置中更换其他组合键。'
            else:
                self._err_msg = f'系统全局快捷键注册失败（Win32 错误码 {err}），已回退为软件内快捷键。'
            self._ok = False
            self._ready.set()
            return

        self._ok = True
        self._err_msg = ''
        self._ready.set()
        try:
            while not self._stop_requested.is_set():
                ret = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                if ret <= 0:
                    break
                if msg.message == WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
                    try:
                        self.on_trigger()
                    except Exception:
                        pass
        finally:
            try:
                user32.UnregisterHotKey(None, self._hotkey_id)
            except Exception:
                pass


class GlobalHotkeyManager(QObject):
    """Manage a single configurable system-wide hotkey and emit ``triggered`` safely onto Qt GUI thread."""

    triggered = Signal()

    def __init__(self, parent=None, *, backend_factory=None):
        super().__init__(parent)
        self._backend_factory = backend_factory or _Win32HotkeyBackend
        self._backend = None
        self.hotkey: str = DEFAULT_SCREENSHOT_HOTKEY
        self.enabled: bool = False
        self.is_global: bool = False
        self.last_error: str = ''

    def register(self, spec: str, *, enabled: bool = True) -> bool:
        """Validate ``spec``, stop any previous registration, and activate the new global hotkey."""
        self.stop()
        canonical, mods, vk = parse_hotkey(spec)
        self.hotkey = canonical
        self.enabled = bool(enabled)
        self.is_global = False
        self.last_error = ''
        if not self.enabled:
            return False

        backend = self._backend_factory(mods, vk, self._emit_triggered)
        ok, err = backend.start()
        if ok:
            self._backend = backend
            self.is_global = True
            self.last_error = ''
            return True
        try:
            backend.stop()
        except Exception:
            pass
        self.is_global = False
        self.last_error = err
        return False

    def _emit_triggered(self) -> None:
        self.triggered.emit()

    def status_summary(self) -> str:
        if not self.enabled:
            return f'已停用全局快捷键（当前配置：{self.hotkey}）'
        if self.is_global:
            return f'✓ 系统全局快捷键已生效：{self.hotkey}（任意窗口按下即可框选识鸟）'
        if self.last_error:
            return f'⚠ {self.last_error}（软件内仍可用 {self.hotkey}）'
        return f'软件内快捷键：{self.hotkey}'

    def stop(self) -> None:
        backend = self._backend
        self._backend = None
        self.is_global = False
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                pass
