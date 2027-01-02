"""Main desktop culling workspace for BirdCull v2.6."""
from __future__ import annotations

import argparse
import ctypes
import faulthandler
import gc
import inspect
import json
import math
import os
import sys
import threading
import time
import traceback
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRunnable,
    QStandardPaths,
    QStringListModel,
    QThreadPool,
    QTimer,
    Qt,
    QtMsgType,
    Signal,
    qInstallMessageHandler,
)
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ..birdid import (
    DEFAULT_FOCUS_MODE,
    FOCUS_MODES,
    FOCUS_MODE_SHORT,
    _decide_species_label,
    analyze_non_bird_focus,
    normalize_focus_mode,
    rerank_photo_for_location,
)
from ..cache import configured_cache, relocate_cache, save_cache_location
from ..catalog import Library, export_picked_photos, is_removable_path, trash_photos
from ..ebird import fetch_ebird_local_species
from ..exposure import MAX_EV, MIN_EV, apply_exposure_ev, clamp_ev
from ..focus import aggregate_subject_scores, assess_subject_focus
from ..grouping import group_photos, scene_feature
from ..hotkey import DEFAULT_SCREENSHOT_HOTKEY, GlobalHotkeyManager, parse_hotkey
from ..location import (
    detect_local_location_offline,
    empty_location,
    format_location,
    location_to_species_realm,
    normalize_location,
)
from ..models import DEFAULT_CLASSIFIER, DEFAULT_DETECTOR, Photo
from ..os_open import open_with_default_app, open_with_dialog, reveal_in_file_manager
from ..raw_io import RAW_EXTENSIONS, SUPPORTED, discover, read_image, signature
from ..runtime import (
    detect_current_runtime_dir,
    detect_runtime_mode,
    load_runtime_config,
    normalize_runtime_mode,
    relocate_runtime,
    runtime_config_file,
    save_runtime_location,
    switch_runtime_mode,
)
from ..taxonomy import bilingual, is_species_in_realm
from .dialogs import AnalyzeConfirmDialog, SetLocationDialog, Settings, SpeciesPickerDialog
from .filmstrip import FilmStrip
from .screenshot import ScreenCaptureSession, ScreenshotIdentifyDialog
from .theme import STYLE
from .viewer import Viewer, pil_to_qimage

_CRASH_LOG_FH = None


class _MainThreadWatchdog:
    """Lightweight daemon watchdog that dumps all-thread Python stacks to crash.log if the Qt GUI thread hangs."""

    def __init__(self, threshold_sec: float = 8.0, check_interval_sec: float = 1.0):
        self.threshold_sec = max(0.1, float(threshold_sec))
        self.check_interval_sec = max(0.02, float(check_interval_sec))
        self._last_beat = time.monotonic()
        self._paused_depth = 0
        self._dumped_for_current_stall = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._last_beat = time.monotonic()
            self._dumped_for_current_stall = False
            self._thread = threading.Thread(target=self._run, name='birdcull-hang-watchdog', daemon=True)
            self._thread.start()

    def beat(self) -> None:
        with self._lock:
            self._last_beat = time.monotonic()
            self._dumped_for_current_stall = False

    def pause(self) -> None:
        with self._lock:
            self._paused_depth += 1

    def resume(self) -> None:
        with self._lock:
            self._paused_depth = max(0, self._paused_depth - 1)
            self._last_beat = time.monotonic()
            self._dumped_for_current_stall = False

    def stop(self) -> None:
        self._stop_event.set()

    def _run(self) -> None:
        while not self._stop_event.wait(self.check_interval_sec):
            with self._lock:
                paused = self._paused_depth > 0
                stalled_for = time.monotonic() - self._last_beat
                already_dumped = self._dumped_for_current_stall
                if not paused and stalled_for >= self.threshold_sec and not already_dumped:
                    self._dumped_for_current_stall = True
                    should_dump = True
                else:
                    should_dump = False
            if should_dump:
                fh = _CRASH_LOG_FH
                if fh is not None and not fh.closed:
                    try:
                        stamp = datetime.now().isoformat(timespec='seconds')
                        fh.write(
                            f'\n[{stamp}] MAIN THREAD HANG DETECTED ({stalled_for:.1f}s without Qt heartbeat)\n'
                        )
                        faulthandler.dump_traceback(file=fh, all_threads=True)
                        fh.flush()
                    except Exception:
                        pass


def _set_win_thread_below_normal(enabled: bool) -> bool:
    """Lower OS priority of the current worker thread on Windows without wrapping QThreadPoolThread."""
    if sys.platform != 'win32':
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentThread()
        # THREAD_PRIORITY_BELOW_NORMAL = -1, THREAD_PRIORITY_NORMAL = 0
        return bool(kernel32.SetThreadPriority(handle, -1 if enabled else 0))
    except Exception:
        return False


class Signals(QObject):
    done = Signal(object)
    error = Signal(str)
    progress = Signal(int, int, str)
    item_done = Signal(object)
    cancelled = Signal()
    finished = Signal()


class Job(QRunnable):
    def __init__(self, work, pass_item_done: bool = False, low_priority: bool = False):
        super().__init__()
        # Python owns Job lifetime via Window.jobs; disabling C++ autoDelete prevents Shiboken
        # use-after-free / heap corruption crashes when QThreadPoolThread finishes on Windows.
        self.setAutoDelete(False)
        self.work = work
        self.pass_item_done = pass_item_done
        self.low_priority = low_priority
        self.signals = Signals()

    def run(self) -> None:
        lowered = _set_win_thread_below_normal(True) if self.low_priority else False
        try:
            if self.pass_item_done:
                result = self.work(self.signals.progress, self.signals.item_done)
            else:
                result = self.work(self.signals.progress)
            self.signals.done.emit(result)
        except InterruptedError:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.error.emit(f'{type(exc).__name__}: {exc}')
        finally:
            if lowered:
                _set_win_thread_below_normal(False)
            self.signals.finished.emit()


def _format_ev(ev: float) -> str:
    ev = clamp_ev(ev)
    if abs(ev) < 1e-3:
        return '0.00 EV'
    return f'{ev:+.2f} EV'


def photo_date_key(photo: Photo) -> str:
    """Return local calendar capture date string ``YYYY-MM-DD`` for a photo."""
    return datetime.fromtimestamp(float(photo.timestamp)).strftime('%Y-%m-%d')


def _supported_kwargs(func, **options) -> dict:
    """Adapt to older engines before invoking them. Never retry an internal TypeError."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return options
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return options
    return {k: v for k, v in options.items() if k in params and params[k].kind != inspect.Parameter.POSITIONAL_ONLY}


class Window(QMainWindow):
    def __init__(self, cache=None, *, initial_paths=None):
        super().__init__()
        self._base_window_title = 'BirdCull · 鸟类与通用摄影快速选片'
        self.setWindowTitle(self._base_window_title)
        init_w, init_h = 1480, 950
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() > 0 and avail.height() > 0:
                init_w = min(1480, max(960, avail.width() - 40))
                init_h = min(950, max(620, avail.height() - 60))
        self.resize(init_w, init_h)
        self.setMinimumSize(860, 560)
        self.setAcceptDrops(True)

        data_root = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        env_cache = os.environ.get('BIRDCULL_CACHE_DIR')
        explicit_cache = cache if cache is not None else (Path(env_cache) if env_cache else None)
        self.cache_config = (Path(explicit_cache).parent if explicit_cache is not None else data_root) / 'cache-location.json'
        resolved_cache = (
            Path(explicit_cache).expanduser().resolve()
            if explicit_cache is not None
            else configured_cache(self.cache_config, data_root / 'cache')
        )
        self.library = Library(resolved_cache)
        self.configure_model_cache()

        self.runtime_config = runtime_config_file()
        self.runtime_dir = detect_current_runtime_dir()
        self.runtime_mode = detect_runtime_mode(self.runtime_dir)

        self.photos: list[Photo] = []
        self._photo_by_sig: dict[str, Photo] = {}
        self._film_row_by_sig: dict[str, int] = {}
        self._dirty_sigs: set[str] = set()
        self._full_save_sigs: set[str] = set()
        self._save_job: Job | None = None
        self._save_pool = QThreadPool(self)
        self._save_pool.setMaxThreadCount(1)
        self.current: Photo | None = None
        self.mode = '@all'
        self.selected_date = ''
        self.selected_species = ''
        self.sort_mode = 'score_desc'
        self.jobs: set[Job] = set()
        self._task_jobs: set[Job] = set()
        self._bg_jobs: set[Job] = set()
        self._close_after_cancel = False
        self._force_close_requested = False
        self.busy = False
        self.analyzing = False
        self.cancelled = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.load_token = 0
        self.full_pending: tuple | None = None
        self._sticky_zoom: tuple[float, tuple[float, float]] | None = None

        # Fullscreen & responsive layout stabilization state
        self.is_fullscreen = False
        self._was_maximized = False
        self._saved_splitter_sizes: list[int] | None = None
        self._last_progress_pct: float = 0.0
        self._last_report_ts: float = 0.0
        self._last_report_pct: float = -10.0
        self._pending_grp_updates: set[str] = set()
        self._info_collapsed: bool = False
        self._right_splitter_user_moved: bool = False
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.setInterval(40)
        self._layout_timer.timeout.connect(self._stabilize_layout)
        self._grp_flush_timer = QTimer(self)
        self._grp_flush_timer.setSingleShot(True)
        self._grp_flush_timer.setInterval(220)
        self._grp_flush_timer.timeout.connect(self._flush_pending_group_labels)

        # Coalesce continuous EV slider drags on huge full-res images so GUI thread never freezes
        self._pending_ev_render: float | None = None
        self._ev_render_timer = QTimer(self)
        self._ev_render_timer.setSingleShot(True)
        self._ev_render_timer.setInterval(35)
        self._ev_render_timer.timeout.connect(self._apply_pending_ev_render)

        # Debounce auto full-res RAW decodes during rapid photo flipping with keep_zoom enabled
        self._pending_full_args: tuple[float, tuple[float, float] | None] | None = None
        self._full_decode_timer = QTimer(self)
        self._full_decode_timer.setSingleShot(True)
        self._full_decode_timer.setInterval(90)
        self._full_decode_timer.timeout.connect(self._run_debounced_full_decode)

        # Offload live culling mark/EV saves off the GUI thread while AI recognition holds SQLite lock
        self._dirty_persist_timer = QTimer(self)
        self._dirty_persist_timer.setSingleShot(True)
        self._dirty_persist_timer.setInterval(220)
        self._dirty_persist_timer.timeout.connect(self._flush_dirty_async)

        # GUI main-thread hang watchdog (captures stack traces to crash.log before Windows 0xCFFFFFFF)
        self._hang_watchdog: _MainThreadWatchdog | None = None
        self._watchdog_timer = QTimer(self)
        self._watchdog_timer.setInterval(1000)
        if _CRASH_LOG_FH is not None:
            self._hang_watchdog = _MainThreadWatchdog(threshold_sec=8.0, check_interval_sec=1.0)
            self._watchdog_timer.timeout.connect(self._hang_watchdog.beat)
            self._hang_watchdog.start()
            self._watchdog_timer.start()

        # User preferences (all persisted to preferences.json!)
        self.gap = 20
        self.burst_gap = 0.65
        self.distance = 0.09
        self.detector = DEFAULT_DETECTOR
        self.classifier = DEFAULT_CLASSIFIER
        self.imported_models: list[str] = []
        self.location: dict[str, Any] = empty_location()
        self.use_regional_prior = True
        self.min_bird_area = 0.0003
        self.detect_non_bird = True
        self.focus_mode: str = DEFAULT_FOCUS_MODE  # First-run default: 'detected' (视觉识别焦点)
        self.use_camera_af = self.focus_mode in ('linked', 'camera_af')
        self.multi_bird_policy = 'primary'
        self.api_config: dict[str, Any] = {}
        self._pref_auto_advance = True
        self._pref_keep_zoom = True
        self.match_raw_preview = True
        self.screenshot_hotkey: str = DEFAULT_SCREENSHOT_HOTKEY
        self.screenshot_hotkey_enabled: bool = True
        self._cached_local_location: dict[str, Any] | None = None
        self._capture_session: ScreenCaptureSession | None = None
        self._screenshot_dialog: ScreenshotIdentifyDialog | None = None
        self._screenshot_hidden_main: bool = False
        self._screenshot_job_token: int = 0
        self._screenshot_fallback_shortcut: QShortcut | None = None
        self._tray_icon: QSystemTrayIcon | None = None
        self._tray_snip_action: QAction | None = None
        self._last_export_dir: str = ''
        self.load_preferences()
        self.engine = None
        self._engine_sig: tuple | None = None
        self._engine_det_sig: tuple | None = None

        self._build_ui()
        self._bind_shortcuts()
        self._hotkey_manager = GlobalHotkeyManager(self)
        self._hotkey_manager.triggered.connect(self._on_global_screenshot_hotkey)
        self._setup_tray_icon()
        self._apply_screenshot_hotkey()
        self._save_warning = QLabel('照片库保存失败，正在重试…')
        self._save_warning.hide()
        self.statusBar().addPermanentWidget(self._save_warning)

        # Automatically restore previously imported photos whose files still exist
        self.photos = self.library.load_existing()
        self._rebuild_photo_index()
        self.refresh_groups()
        self.statusBar().showMessage(
            f'已恢复 {len(self.photos)} 张本地照片库记录 · 拖放或点击导入（绝不复制原件）'
            if self.photos
            else '准备就绪 · 支持导入文件夹 / 选择部分照片 / 一键导入并识别 · 绝不复制原件'
        )
        if initial_paths:
            self.import_paths(initial_paths)
        elif any(not p.group for p in self.photos):
            self.regroup(preserve_existing=True)

    def _build_ui(self) -> None:
        base = QWidget()
        self.setCentralWidget(base)
        self.outer_layout = QVBoxLayout(base)
        self.outer_layout.setContentsMargins(14, 10, 14, 6)
        self.outer_layout.setSpacing(8)

        # ---- Header ----
        self.header_widget = QWidget()
        header = QHBoxLayout(self.header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        brand = QLabel('BirdCull')
        brand.setObjectName('brand')
        header.addWidget(brand)
        subtitle = QLabel('鸟类 & 通用摄影 · 焦点评估与极速选片')
        subtitle.setObjectName('muted')
        subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.header_subtitle = subtitle
        header.addWidget(subtitle, 1)

        self.import_button = self.button('＋ 导入文件夹', self.import_folder, header, 'primary')
        self.import_files_button = self.button('＋ 选照片', self.import_files, header)

        self.import_and_analyze_button = QPushButton('导入并识别 ▾')
        self.import_and_analyze_button.setObjectName('primary')
        self.import_and_analyze_button.setToolTip('导入后立即自动衔接识别或极速测焦，无需等待导入完再手动点击')
        ia_menu = QMenu(self)
        act_ia_folder = QAction('导入文件夹并自动识别（鸟种 + 合焦）…', self)
        act_ia_folder.triggered.connect(lambda: self.import_and_analyze_folder(focus_only=False))
        act_ia_files = QAction('选择部分照片并自动识别（鸟种 + 合焦）…', self)
        act_ia_files.triggered.connect(lambda: self.import_and_analyze_files(focus_only=False))
        ia_menu.addAction(act_ia_folder)
        ia_menu.addAction(act_ia_files)
        ia_menu.addSeparator()
        act_ia_folder_fast = QAction('⚡ 导入文件夹并极速测焦（仅测合焦，不辨鸟种）…', self)
        act_ia_folder_fast.triggered.connect(lambda: self.import_and_analyze_folder(focus_only=True))
        act_ia_files_fast = QAction('⚡ 选择照片并极速测焦（仅测合焦，不辨鸟种）…', self)
        act_ia_files_fast.triggered.connect(lambda: self.import_and_analyze_files(focus_only=True))
        ia_menu.addAction(act_ia_folder_fast)
        ia_menu.addAction(act_ia_files_fast)
        self.import_and_analyze_button.setMenu(ia_menu)
        header.addWidget(self.import_and_analyze_button)

        self.ai_button = self.button('识别所选', lambda: self.analyze('selected'), header, 'accent')

        self.ai_more_button = QPushButton('更多识别 ▾')
        ai_menu = QMenu(self)
        ai_menu.aboutToShow.connect(self._refresh_ai_menu_labels)
        act_group = QAction('识别当前组', self)
        act_group.triggered.connect(lambda: self.analyze('group'))
        self.act_analyze_same_day = QAction('📅 识别同一天全部照片', self)
        self.act_analyze_same_day.triggered.connect(lambda: self.analyze('same_day'))
        act_unanalyzed = QAction('仅识别未分析 / 未辨种照片', self)
        act_unanalyzed.triggered.connect(lambda: self.analyze('unanalyzed'))
        act_visible = QAction('识别当前视图全部', self)
        act_visible.triggered.connect(lambda: self.analyze('visible'))
        ai_menu.addAction(act_group)
        ai_menu.addAction(self.act_analyze_same_day)
        ai_menu.addAction(act_unanalyzed)
        ai_menu.addAction(act_visible)

        ai_menu.addSeparator()
        act_focus_sel = QAction('⚡ 极速仅测焦 · 所选（不辨鸟种）', self)
        act_focus_sel.triggered.connect(lambda: self.analyze('selected', focus_only=True))
        self.act_focus_only_same_day = QAction('⚡ 极速仅测焦 · 同一天全部（不辨鸟种）', self)
        self.act_focus_only_same_day.triggered.connect(lambda: self.analyze('same_day', focus_only=True))
        act_focus_vis = QAction('⚡ 极速仅测焦 · 当前视图全部（不辨鸟种）', self)
        act_focus_vis.triggered.connect(lambda: self.analyze('visible', focus_only=True))
        ai_menu.addAction(act_focus_sel)
        ai_menu.addAction(self.act_focus_only_same_day)
        ai_menu.addAction(act_focus_vis)

        ai_menu.addSeparator()
        focus_submenu = ai_menu.addMenu('默认焦点方式（切换即保存）')
        self.focus_mode_group = QActionGroup(self)
        self.focus_mode_group.setExclusive(True)
        self.focus_mode_actions: dict[str, QAction] = {}
        for label, value in FOCUS_MODES:
            act = QAction(label, self)
            act.setCheckable(True)
            act.setChecked(value == self.focus_mode)
            act.triggered.connect(lambda checked, m=value: self.set_focus_mode(m, persist=True) if checked else None)
            self.focus_mode_group.addAction(act)
            focus_submenu.addAction(act)
            self.focus_mode_actions[value] = act

        ai_menu.addSeparator()
        self.act_screenshot_id = QAction(f'📷 全局截图识鸟（{self.screenshot_hotkey}）…', self)
        self.act_screenshot_id.triggered.connect(lambda: self.start_screenshot_identify(hide_window=True))
        ai_menu.addAction(self.act_screenshot_id)

        self.act_preload_model = QAction('⚡ 预加载 AI 模型到显存 / 内存（加速首次识别）', self)
        self.act_preload_model.triggered.connect(self.preload_model)
        ai_menu.addAction(self.act_preload_model)

        ai_menu.addSeparator()
        act_quick_focus = QAction('普通照片前景主体测焦（无需 AI 模型）', self)
        act_quick_focus.triggered.connect(lambda: self.quick_focus_selected(use_camera_af=False))
        act_quick_af = QAction('使用相机拍摄对焦点测焦（备选 · 无需 AI 模型）', self)
        act_quick_af.triggered.connect(lambda: self.quick_focus_selected(use_camera_af=True))
        ai_menu.addAction(act_quick_focus)
        ai_menu.addAction(act_quick_af)
        self.ai_more_button.setMenu(ai_menu)
        header.addWidget(self.ai_more_button)

        self.ai_all_button = self.button('识别当前视图', lambda: self.analyze('visible'), header)
        self.screenshot_button = self.button(
            '截图识鸟',
            lambda: self.start_screenshot_identify(hide_window=True),
            header,
            'accent',
        )
        self.screenshot_button.setToolTip(
            f'框选屏幕任意区域即时识别鸟种（默认地址为本地，可改地点与拍摄时间 · 全局快捷键：{self.screenshot_hotkey}）'
        )
        self.settings_button = self.button('设置', self.settings, header)
        self.cancel_button = self.button('停止', self.cancel, header, 'danger')
        self.cancel_button.hide()
        self.outer_layout.addWidget(self.header_widget)

        # ---- Continuous 0.1%-precision progress strip ----
        self.progress_wrap = QWidget()
        self.progress_wrap.setObjectName('progressWrap')
        pw_layout = QHBoxLayout(self.progress_wrap)
        pw_layout.setContentsMargins(10, 5, 10, 5)
        pw_layout.setSpacing(10)
        self.progress_msg = QLabel('准备中…')
        self.progress_msg.setObjectName('muted')
        self.progress_msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress_msg.setMinimumWidth(80)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress_pct = QLabel('0.0%')
        self.progress_pct.setObjectName('progressPct')
        self.progress_pct.setFixedWidth(56)
        self.progress_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        pw_layout.addWidget(self.progress_msg, 2)
        pw_layout.addWidget(self.progress, 3)
        pw_layout.addWidget(self.progress_pct)
        self.progress_wrap.hide()
        self.outer_layout.addWidget(self.progress_wrap)

        # ---- Main 3-Pane Splitter ----
        self.main_splitter = QSplitter()
        self.main_splitter.setChildrenCollapsible(False)
        self.outer_layout.addWidget(self.main_splitter, 1)

        # Left sidebar: Library & Burst Groups
        self.left_pane = QWidget()
        left_layout = QVBoxLayout(self.left_pane)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(6)
        lbl = QLabel('照片库与连拍分组')
        lbl.setObjectName('heading')
        left_layout.addWidget(lbl)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText('搜索鸟种（中/英/学名）/ 地点 / 文件名')
        self.search.setToolTip('支持按鸟种中文名、英文名、拉丁学名、拍摄地点或文件名即时筛选照片')
        self._species_completer_model = QStringListModel(self)
        self._species_completer = QCompleter(self._species_completer_model, self)
        self._species_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._species_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.search.setCompleter(self._species_completer)
        self.search.textChanged.connect(self._on_search_changed)
        left_layout.addWidget(self.search)

        self.species_filter = QComboBox()
        self.species_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.species_filter.setMinimumContentsLength(8)
        self.species_filter.addItem('全部鸟种', '')
        self.species_filter.setToolTip('按已识别出的鸟种快速筛选并展示所有对应照片')
        self.species_filter.currentIndexChanged.connect(self._on_species_filter_changed)
        left_layout.addWidget(self.species_filter)

        self.date_filter = QComboBox()
        self.date_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.date_filter.setMinimumContentsLength(8)
        self.date_filter.addItem('全部拍摄日期', '')
        self.date_filter.setToolTip('按拍摄日期快速筛选，列表与缩略图联动更新（仅展示该日期分组与照片）')
        self.date_filter.currentIndexChanged.connect(self._on_date_filter_changed)
        left_layout.addWidget(self.date_filter)

        self.groups = QListWidget()
        self.groups.currentItemChanged.connect(self.select_group)
        left_layout.addWidget(self.groups, 1)
        self.regroup_button = self.button('重新自动分组', self.regroup, left_layout)
        grp_row = QHBoxLayout()
        grp_row.setSpacing(4)
        self.merge_button = self.button('合并所选', self.merge, grp_row)
        self.split_button = self.button('独立分组', self.split_selected, grp_row)
        left_layout.addLayout(grp_row)
        self.export_picked_button = self.button('导出已保留原片…', self.export_picked, left_layout, 'primary')
        self.export_picked_button.setToolTip(
            '将已标记「✓ 保留 (P)」的原片安全复制到本地硬盘目录（SD 卡全程只读，绝不改动或删除卡内原件，支持断点跳过已导出文件）'
        )
        self.export_picked_button.setEnabled(False)
        self.main_splitter.addWidget(self.left_pane)

        # Center workspace: Fullscreen HUD + Toolbar + Viewer + Controls/Exposure + Filmstrip
        middle = QWidget()
        self.middle_pane = middle
        self.middle_pane.setMinimumWidth(360)
        ml = QVBoxLayout(middle)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)

        # Minimal Fullscreen HUD (shown ONLY in fullscreen mode)
        self.fullscreen_hud = QWidget()
        self.fullscreen_hud.setObjectName('fullscreenHud')
        fs_layout = QHBoxLayout(self.fullscreen_hud)
        fs_layout.setContentsMargins(14, 6, 14, 6)
        fs_layout.setSpacing(10)
        self.fs_title = QLabel('')
        self.fs_title.setObjectName('heading')
        self.fs_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.fs_focus = QLabel('')
        self.fs_focus.setObjectName('badgeNeutral')
        self.fs_zoom = QLabel('适应窗口')
        self.fs_zoom.setObjectName('badgeNeutral')
        self.fs_ev = QLabel('0.00 EV')
        self.fs_ev.setObjectName('badgeNeutral')
        self.fs_mark = QLabel('')
        self.fs_mark.setObjectName('badgeNeutral')
        fs_layout.addWidget(self.fs_title, 1)
        fs_layout.addWidget(self.fs_focus)
        fs_layout.addWidget(self.fs_zoom)
        fs_layout.addWidget(self.fs_ev)
        fs_layout.addWidget(self.fs_mark)
        self.button('适应 F', lambda: self.viewer.fit(), fs_layout)
        self.button('100%', lambda: self.viewer.zoom(1.0), fs_layout)
        self.button('200%', lambda: self.viewer.zoom(2.0), fs_layout)
        self.button('退出全屏 Esc', lambda: self.toggle_fullscreen(False), fs_layout, 'accent')
        self.fullscreen_hud.hide()
        ml.addWidget(self.fullscreen_hud)

        self.toolbar_widget = QWidget()
        toolbar = QHBoxLayout(self.toolbar_widget)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(5)
        self.title = QLabel('导入照片，开始挑选')
        self.title.setObjectName('heading')
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title.setMinimumWidth(60)
        toolbar.addWidget(self.title, 1)

        self.sort_combo = QComboBox()
        self.sort_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sort_combo.setMinimumContentsLength(7)
        self.sort_combo.addItem('焦点评分降序', 'score_desc')
        self.sort_combo.addItem('拍摄时间升序', 'time_asc')
        self.sort_combo.addItem('拍摄时间降序', 'time_desc')
        self.sort_combo.addItem('文件名', 'name_asc')
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        toolbar.addWidget(self.sort_combo)

        self.overlay_button = QPushButton('主体框 B')
        self.overlay_button.setCheckable(True)
        self.overlay_button.setChecked(True)
        self.overlay_button.toggled.connect(lambda checked: self.viewer.set_overlays_visible(checked))
        toolbar.addWidget(self.overlay_button)

        self.af_jump_button = self.button('焦点 A', self.jump_to_camera_af, toolbar)
        self.af_jump_button.setToolTip('若照片含相机拍摄对焦点（Sony/富士/EXIF/ExifTool），一键放大 100% 对准该焦点')

        self.roi_button = QPushButton('测焦 R')
        self.roi_button.setCheckable(True)
        self.roi_button.setToolTip('在画面任意位置拖动矩形，立即评估该局部 1:1 焦点清晰度（适用于鸟眼或非鸟类主体）')
        self.roi_button.toggled.connect(self._toggle_roi_mode)
        toolbar.addWidget(self.roi_button)

        self.button('适应 F', lambda: self.viewer.fit(), toolbar)
        self.button('100%', lambda: self.viewer.zoom(1.0), toolbar)
        self.button('200%', lambda: self.viewer.zoom(2.0), toolbar)

        self.fullscreen_button = QPushButton('全屏 F11')
        self.fullscreen_button.setCheckable(True)
        self.fullscreen_button.setToolTip('切换全屏看图模式（F11 切换，Esc 退出）')
        self.fullscreen_button.clicked.connect(lambda checked: self.toggle_fullscreen(checked))
        toolbar.addWidget(self.fullscreen_button)
        ml.addWidget(self.toolbar_widget)

        self.viewer = Viewer()
        self.viewer.show_camera_af = self.focus_mode != 'detected'
        self.viewer.needs_full.connect(self.load_full)
        self.viewer.roi_selected.connect(self._evaluate_manual_roi)
        self.viewer.subject_clicked.connect(self._on_viewer_subject_clicked)
        ml.addWidget(self.viewer, 1)

        # Bottom controls panel: Row 1 (Zoom + Focus + Cull marks) & Row 2 (Non-destructive Preview Exposure)
        self.controls_widget = QWidget()
        controls_outer = QVBoxLayout(self.controls_widget)
        controls_outer.setContentsMargins(0, 0, 0, 0)
        controls_outer.setSpacing(5)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(6)
        self.zoom_label = QLabel('适应窗口')
        self.zoom_label.setObjectName('badgeNeutral')
        self.zoom_label.setMinimumWidth(88)
        self.viewer.zoom_changed.connect(self._on_zoom_text_changed)
        controls.addWidget(self.zoom_label)

        self.focus_badge = QLabel('焦点：待评估')
        self.focus_badge.setObjectName('badgeNeutral')
        controls.addWidget(self.focus_badge)
        controls.addStretch()

        self.button('✓ 保留 P', lambda: self.mark('pick'), controls)
        self.button('× 待删除 X', lambda: self.mark('reject'), controls)
        self.button('取消标记 U', lambda: self.mark(''), controls)
        controls_outer.addLayout(controls)

        # Non-destructive preview exposure bar (single photo / same group, never touches originals)
        ev_bar = QHBoxLayout()
        ev_bar.setContentsMargins(0, 0, 0, 0)
        ev_bar.setSpacing(5)
        ev_title = QLabel('预览曝光')
        ev_title.setObjectName('muted')
        ev_title.setToolTip('仅调整软件预览亮度，绝不修改原始 RAW / JPEG 文件（快捷键 [ / ] / \\）')
        ev_bar.addWidget(ev_title)

        self.ev_minus_button = self.button('-0.5', lambda: self.nudge_exposure_ev(-0.5), ev_bar)
        self.ev_minus_button.setToolTip('预览曝光 -0.5 EV（快捷键 [）')

        self.ev_slider = QSlider(Qt.Orientation.Horizontal)
        self.ev_slider.setRange(int(MIN_EV * 100), int(MAX_EV * 100))
        self.ev_slider.setSingleStep(10)
        self.ev_slider.setPageStep(50)
        self.ev_slider.setValue(0)
        self.ev_slider.setMinimumWidth(90)
        self.ev_slider.setMaximumWidth(160)
        self.ev_slider.setToolTip('预览曝光微调 (-3.0 ~ +3.0 EV)，绝不修改原文件')
        self.ev_slider.valueChanged.connect(self._on_ev_slider_changed)
        self.ev_slider.sliderReleased.connect(self._persist_current_ev)
        ev_bar.addWidget(self.ev_slider)

        self.ev_plus_button = self.button('+0.5', lambda: self.nudge_exposure_ev(0.5), ev_bar)
        self.ev_plus_button.setToolTip('预览曝光 +0.5 EV（快捷键 ]）')

        self.ev_label = QLabel('0.00 EV')
        self.ev_label.setObjectName('badgeNeutral')
        self.ev_label.setFixedWidth(78)
        self.ev_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ev_bar.addWidget(self.ev_label)

        self.ev_reset_button = self.button('重置', lambda: self.set_exposure_ev(0.0), ev_bar)
        self.ev_reset_button.setToolTip('将当前照片预览曝光重置为 0.00 EV（快捷键 \\）')
        self.ev_group_button = self.button('应用到同组', self.apply_exposure_to_group, ev_bar)
        self.ev_group_button.setToolTip('将当前预览曝光同步应用到同一连拍组的所有照片（仅影响预览，不改动原文件）')

        self.match_raw_preview_cb = QCheckBox('RAW匹配机内亮度')
        self.match_raw_preview_cb.setChecked(self.match_raw_preview)
        self.match_raw_preview_cb.setToolTip(
            '放大至 1:1 解码 RAW 时，以 16-bit 影调曲线自动对齐相机机内预览亮度'
            '（还原 Sony DRO / Nikon ADL / Canon ALO 等暗部提亮，不影响测焦评分，绝不改动原文件）；'
            '取消勾选可查看原始未提亮 RAW 曝光'
        )
        self.match_raw_preview_cb.toggled.connect(self._on_match_raw_preview_toggled)
        ev_bar.addWidget(self.match_raw_preview_cb)
        ev_bar.addStretch()

        ev_hint = QLabel('仅预览生效 · 绝不改动原文件')
        ev_hint.setObjectName('muted')
        self.ev_hint = ev_hint
        ev_bar.addWidget(ev_hint)
        controls_outer.addLayout(ev_bar)

        ml.addWidget(self.controls_widget)

        # Horizontal-only thumbnail filmstrip (wheel scrolls left/right, no vertical jitter!)
        self.film = FilmStrip()
        self.film.horizontalScrollBar().valueChanged.connect(self.load_visible_icons)
        self.loaded_icons: set[int] = set()
        self.film.currentItemChanged.connect(self.select_photo)
        self.film.itemSelectionChanged.connect(self._update_trash_buttons)
        self.film.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.film.customContextMenuRequested.connect(self._show_film_context_menu)
        ml.addWidget(self.film)
        self.main_splitter.addWidget(middle)

        # Right inspector: prioritize vertical height for bird_list via vertical splitter + collapsible scroll info
        self.right_pane = QWidget()
        rl = QVBoxLayout(self.right_pane)
        rl.setContentsMargins(6, 0, 0, 0)
        rl.setSpacing(5)

        info_header = QHBoxLayout()
        info_header.setContentsMargins(0, 0, 0, 0)
        info_header.setSpacing(6)
        rlbl = QLabel('照片详情与焦点')
        rlbl.setObjectName('heading')
        info_header.addWidget(rlbl)
        info_header.addStretch()
        self.toggle_info_button = QPushButton('收起 ▴')
        self.toggle_info_button.setObjectName('compactBtn')
        self.toggle_info_button.setToolTip('折叠或展开照片详情区，为下方鸟类预选列表留出更大空间')
        self.toggle_info_button.clicked.connect(self._toggle_info_panel)
        info_header.addWidget(self.toggle_info_button)
        rl.addLayout(info_header)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setHandleWidth(5)
        self.right_splitter.splitterMoved.connect(self._on_right_splitter_moved)

        self.info_scroll = QScrollArea()
        self.info_scroll.setObjectName('infoScroll')
        self.info_scroll.setWidgetResizable(True)
        self.info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.info_scroll.setMinimumHeight(64)
        info_inner = QWidget()
        info_inner_layout = QVBoxLayout(info_inner)
        info_inner_layout.setContentsMargins(8, 6, 8, 6)
        info_inner_layout.setSpacing(0)
        self.info = QLabel(
            '支持 RAW (含 Sony A7R6) / JPEG / TIFF\n'
            '← → 切图 · P 保留 · X 待删 · F/1/2 缩放 · F11 全屏\n'
            'A 对准拍摄焦点 · R 框选测焦 · [ / ] / \\ 预览曝光\n'
            '右键缩略图可在资源管理器打开或选择打开方式'
        )
        self.info.setObjectName('metaInfo')
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        info_inner_layout.addWidget(self.info)
        info_inner_layout.addStretch()
        self.info_scroll.setWidget(info_inner)
        self.right_splitter.addWidget(self.info_scroll)

        bird_panel = QWidget()
        bird_layout = QVBoxLayout(bird_panel)
        bird_layout.setContentsMargins(0, 4, 0, 0)
        bird_layout.setSpacing(4)
        slbl = QLabel('检测主体与鸟种预选（点图框定位 · 双击/右键改种）')
        slbl.setObjectName('muted')
        slbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        bird_layout.addWidget(slbl)
        self.bird_list = QListWidget()
        self.bird_list.setWordWrap(True)
        self.bird_list.setUniformItemSizes(False)
        self.bird_list.setMinimumHeight(180)
        self.bird_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.bird_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bird_list.currentRowChanged.connect(self.focus_bird)
        self.bird_list.itemDoubleClicked.connect(lambda _: self.open_species_picker())
        self.bird_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.bird_list.customContextMenuRequested.connect(self._show_bird_list_context_menu)
        bird_layout.addWidget(self.bird_list, 1)
        self.right_splitter.addWidget(bird_panel)

        self.right_splitter.setStretchFactor(0, 0)
        self.right_splitter.setStretchFactor(1, 1)
        rl.addWidget(self.right_splitter, 1)

        file_row = QHBoxLayout()
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.setSpacing(4)
        reveal_lbl = '在访达中显示' if sys.platform == 'darwin' else '打开所在位置'
        self.reveal_button = self.button(reveal_lbl, lambda: self.reveal_photo_in_explorer(self.current), file_row, 'compactBtn')
        self.reveal_button.setToolTip('在系统文件管理器中打开并高亮定位当前原图文件')
        self.open_with_button = self.button('打开方式…', lambda: self.open_photo_with(self.current), file_row, 'compactBtn')
        self.open_with_button.setToolTip('选择 Lightroom / Photoshop / 看图软件等打开当前原图')
        rl.addLayout(file_row)

        bird_row = QHBoxLayout()
        bird_row.setContentsMargins(0, 0, 0, 0)
        bird_row.setSpacing(4)
        self.choose_species_button = self.button('选择备选鸟种…', self.open_species_picker, bird_row, 'compactBtn')
        self.choose_species_button.setToolTip('手动切换当前选中主体的备选鸟种，或搜索全部 11,150 种鸟类进行修正')
        self.remove_bird_button = self.button('删除误检框', self.remove_bird, bird_row, 'compactBtn')
        rl.addLayout(bird_row)

        loc_row = QHBoxLayout()
        loc_row.setContentsMargins(0, 0, 0, 0)
        loc_row.setSpacing(4)
        self.location_button = self.button('修改拍摄地点…', lambda: self.open_set_location_dialog('selected'), loc_row, 'compactBtn')
        self.location_button.setToolTip('修改所选/同组/当天照片的拍摄地点，已识别鸟种免重跑模型即时重排')
        self.same_day_loc_button = self.button('当天同地点…', lambda: self.open_set_location_dialog('same_day'), loc_row, 'compactBtn')
        self.same_day_loc_button.setToolTip('将与当前照片同一天拍摄的全部照片一次性设为同一地点，并即时重排已识别鸟种')
        rl.addLayout(loc_row)

        opts_row = QHBoxLayout()
        opts_row.setContentsMargins(0, 0, 0, 0)
        opts_row.setSpacing(6)
        self.auto_advance = QCheckBox('自动下一张')
        self.auto_advance.setToolTip('标记保留/待删除后自动切换到下一张照片')
        self.auto_advance.setChecked(self._pref_auto_advance)
        self.auto_advance.toggled.connect(lambda _: self.save_preferences())
        opts_row.addWidget(self.auto_advance)

        self.keep_zoom = QCheckBox('切图保持缩放')
        self.keep_zoom.setToolTip('切换照片时保持当前放大倍率与查看位置')
        self.keep_zoom.setChecked(self._pref_keep_zoom)
        self.keep_zoom.toggled.connect(lambda _: self.save_preferences())
        opts_row.addWidget(self.keep_zoom)
        opts_row.addStretch()
        rl.addLayout(opts_row)

        self.recycle_button = self.button('移入系统回收站（所选）', self.recycle, rl, 'danger')
        self.recycle_button.hide()
        self.recycle_all_button = self.button('一键全部移入回收站', lambda: self.recycle(all_rejected=True), rl, 'danger')
        self.recycle_all_button.hide()
        self.main_splitter.addWidget(self.right_pane)

        self.left_pane.setMinimumWidth(180)
        self.left_pane.setMaximumWidth(300)
        self.right_pane.setMinimumWidth(250)
        self.right_pane.setMaximumWidth(400)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)

        init_left = 225
        init_right = 310
        init_mid = max(360, self.width() - init_left - init_right - 36)
        self.main_splitter.setSizes([init_left, init_mid, init_right])
        self._apply_right_splitter_ratio(force=True)

    def _bind_shortcuts(self) -> None:
        self.shortcuts = []
        bindings = [
            ('P', lambda: self.mark('pick')),
            ('X', lambda: self.mark('reject')),
            ('U', lambda: self.mark('')),
            ('F', lambda: self.viewer.fit()),
            ('1', lambda: self.viewer.zoom(1.0)),
            ('2', lambda: self.viewer.zoom(2.0)),
            ('B', lambda: self.overlay_button.toggle()),
            ('A', self.jump_to_camera_af),
            ('R', lambda: self.roi_button.toggle()),
            ('F11', lambda: self.toggle_fullscreen()),
            ('Escape', self._on_escape),
            ('[', lambda: self.nudge_exposure_ev(-0.5)),
            (']', lambda: self.nudge_exposure_ev(0.5)),
            ('\\', lambda: self.set_exposure_ev(0.0)),
            ('Right', lambda: self.move(1)),
            ('Left', lambda: self.move(-1)),
        ]
        for key, fn in bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda f=fn: f() if not self.search.hasFocus() else None)
            self.shortcuts.append(shortcut)

    def _on_escape(self) -> None:
        if self.roi_button.isChecked():
            self.roi_button.setChecked(False)
        elif self.is_fullscreen:
            self.toggle_fullscreen(False)

    def _on_zoom_text_changed(self, text: str) -> None:
        self.zoom_label.setText(text)
        self.fs_zoom.setText(text)

    # ---- Responsive Layout & Right-Pane Space Priority ----
    def _toggle_info_panel(self) -> None:
        self._info_collapsed = not self._info_collapsed
        if self._info_collapsed:
            self.info_scroll.hide()
            self.toggle_info_button.setText('展开 ▾')
        else:
            self.info_scroll.show()
            self.toggle_info_button.setText('收起 ▴')
            self._right_splitter_user_moved = False
            self._apply_right_splitter_ratio(force=True)
        QTimer.singleShot(0, self._stabilize_layout)

    def _on_right_splitter_moved(self, _pos: int, _index: int) -> None:
        self._right_splitter_user_moved = True

    def _apply_right_splitter_ratio(self, force: bool = False) -> None:
        if not hasattr(self, 'right_splitter') or self._info_collapsed:
            return
        total_h = self.right_splitter.height()
        if total_h <= 0:
            total_h = max(360, self.height() - 260)
        if self._right_splitter_user_moved and not force:
            cur = self.right_splitter.sizes()
            if len(cur) == 2 and sum(cur) > 0:
                min_bird = min(180, max(120, total_h - 68))
                if cur[1] < min_bird:
                    self.right_splitter.setSizes([max(64, total_h - min_bird), min_bird])
            return
        # Always prioritize bird_list (~73-78% of right splitter height), capping photo info cleanly
        max_info = min(155, max(64, int(total_h * 0.27)))
        min_bird = min(180, max(120, total_h - 64))
        info_h = max(64, min(max_info, total_h - min_bird))
        bird_h = max(120, total_h - info_h)
        self.right_splitter.setSizes([info_h, bird_h])

    def _stabilize_layout(self) -> None:
        if not hasattr(self, 'main_splitter'):
            return
        if self.is_fullscreen:
            if self.viewer.fitted and self.viewer.pixmap:
                self.viewer.fit()
            return

        w = self.width()
        if hasattr(self, 'header_subtitle'):
            self.header_subtitle.setVisible(w >= 1260)

        sizes = self.main_splitter.sizes()
        total = sum(sizes)
        if len(sizes) == 3 and total > 0:
            left_w, mid_w, right_w = sizes
            min_l, max_l = self.left_pane.minimumWidth(), self.left_pane.maximumWidth()
            min_r, max_r = self.right_pane.minimumWidth(), self.right_pane.maximumWidth()
            min_m = self.middle_pane.minimumWidth()
            clamped_l = max(min_l, min(max_l, left_w if left_w > 0 else 225))
            clamped_r = max(min_r, min(max_r, right_w if right_w > 0 else 310))
            clamped_m = total - clamped_l - clamped_r
            if clamped_m < min_m:
                deficit = min_m - clamped_m
                can_l = max(0, clamped_l - min_l)
                cut_l = min(can_l, deficit // 2 + (deficit % 2))
                clamped_l -= cut_l
                deficit -= cut_l
                can_r = max(0, clamped_r - min_r)
                cut_r = min(can_r, deficit)
                clamped_r -= cut_r
                clamped_m = max(120, total - clamped_l - clamped_r)
            if [clamped_l, clamped_m, clamped_r] != sizes:
                self.main_splitter.setSizes([clamped_l, clamped_m, clamped_r])

        if hasattr(self, 'ev_hint') and hasattr(self, 'middle_pane'):
            mid_actual = self.middle_pane.width() or max(360, w - 540)
            self.ev_hint.setVisible(mid_actual >= 680)

        self._apply_right_splitter_ratio(force=False)
        if hasattr(self, 'film'):
            self.film.relayout_strip()
            self.load_visible_icons()
        if hasattr(self, 'viewer') and self.viewer.fitted and self.viewer.pixmap:
            self.viewer.fit()

    def _restore_after_fullscreen(self) -> None:
        if self.is_fullscreen:
            return
        if self._saved_splitter_sizes and len(self._saved_splitter_sizes) == 3:
            self.main_splitter.setSizes(self._saved_splitter_sizes)
        self._stabilize_layout()

    # ---- Fullscreen Viewing ----
    def toggle_fullscreen(self, enabled: bool | None = None) -> None:
        target = (not self.is_fullscreen) if enabled is None else bool(enabled)
        if target == self.is_fullscreen:
            return
        self.is_fullscreen = target
        self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(target)
        self.fullscreen_button.blockSignals(False)

        if target:
            self._was_maximized = self.isMaximized()
            self._saved_splitter_sizes = self.main_splitter.sizes()
            self.header_widget.hide()
            self.left_pane.hide()
            self.right_pane.hide()
            self.toolbar_widget.hide()
            self.controls_widget.hide()
            self.film.hide()
            self.statusBar().hide()
            self.outer_layout.setContentsMargins(0, 0, 0, 0)
            self.outer_layout.setSpacing(0)
            self.fullscreen_hud.show()
            self._update_fullscreen_hud()
            self.showFullScreen()
            QTimer.singleShot(0, lambda: self.viewer.fit() if self.viewer.fitted and self.viewer.pixmap else None)
        else:
            self.fullscreen_hud.hide()
            self.header_widget.show()
            self.left_pane.show()
            self.right_pane.show()
            self.toolbar_widget.show()
            self.controls_widget.show()
            self.film.show()
            self.statusBar().show()
            self.outer_layout.setContentsMargins(14, 10, 14, 6)
            self.outer_layout.setSpacing(8)
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
            # Apply immediately for synchronous callers and again on next tick after OS geometry settles
            self._restore_after_fullscreen()
            QTimer.singleShot(0, self._restore_after_fullscreen)

    def _update_fullscreen_hud(self) -> None:
        p = self.current
        if not p:
            self.fs_title.setText('当前无照片')
            self.fs_focus.setText('焦点：—')
            self.fs_ev.setText('0.00 EV')
            self.fs_mark.setText('')
            return
        idx = self.film.currentRow() + 1
        total = self.film.count()
        self.fs_title.setText(f'{idx}/{total} · {Path(p.path).name}')
        self.fs_focus.setText(f'焦点：{p.focus_status} ({p.score:.1f}分)' if p.score > 0 else f'焦点：{p.focus_status}')
        self.fs_ev.setText(f'曝光 {_format_ev(p.exposure_ev)}')
        mark_map = {'pick': '✓ 已保留', 'reject': '× 待删除', '': '○ 未标记'}
        self.fs_mark.setText(mark_map.get(p.mark, ''))

    # ---- Non-Destructive Preview Exposure ----
    def _sync_exposure_controls(self, photo: Photo | None) -> None:
        ev = clamp_ev(photo.exposure_ev) if photo else 0.0
        self.ev_slider.blockSignals(True)
        self.ev_slider.setValue(int(round(ev * 100)))
        self.ev_slider.blockSignals(False)
        self.ev_label.setText(_format_ev(ev))
        has_photo = photo is not None
        self.ev_slider.setEnabled(has_photo)
        self.ev_minus_button.setEnabled(has_photo)
        self.ev_plus_button.setEnabled(has_photo)
        self.ev_reset_button.setEnabled(has_photo)
        self.ev_group_button.setEnabled(has_photo)

    def _on_ev_slider_changed(self, raw_val: int) -> None:
        if not self.current:
            return
        ev = clamp_ev(raw_val / 100.0)
        self.current.exposure_ev = ev
        self._dirty_sigs.add(self.current.signature)
        self._schedule_dirty_persist_async()
        self.ev_label.setText(_format_ev(ev))
        # On 45-61MP full-res images, coalesce continuous slider drags so GUI thread stays responsive
        base = getattr(self.viewer, '_base_image', None)
        is_huge = base is not None and (base.width * base.height) > 8_000_000
        if is_huge:
            self._pending_ev_render = ev
            if not self._ev_render_timer.isActive():
                self._ev_render_timer.start()
        else:
            self._pending_ev_render = None
            self.viewer.set_exposure_ev(ev)
        if self.is_fullscreen:
            self._update_fullscreen_hud()

    def _apply_pending_ev_render(self) -> None:
        ev = self._pending_ev_render
        self._pending_ev_render = None
        if ev is not None and self.current is not None:
            self.viewer.set_exposure_ev(ev)

    def _persist_current_ev(self) -> None:
        if self._ev_render_timer.isActive():
            self._ev_render_timer.stop()
        self._apply_pending_ev_render()
        if self.current:
            self._persist_edits([self.current])
            self.statusBar().showMessage(
                f'预览曝光已调整为 {_format_ev(self.current.exposure_ev)}（仅预览，绝不改动原文件）'
            )

    def set_exposure_ev(self, ev: float, persist: bool = True) -> None:
        if not self.current:
            return
        ev = clamp_ev(ev)
        self.current.exposure_ev = ev
        self._dirty_sigs.add(self.current.signature)
        self._sync_exposure_controls(self.current)
        self.viewer.set_exposure_ev(ev)
        if persist:
            self._persist_edits([self.current])
        if self.is_fullscreen:
            self._update_fullscreen_hud()
        self.statusBar().showMessage(f'预览曝光：{_format_ev(ev)}（仅软件预览，未改动原文件）')

    def nudge_exposure_ev(self, delta: float) -> None:
        if not self.current:
            return
        self.set_exposure_ev(self.current.exposure_ev + delta, persist=True)

    def apply_exposure_to_group(self) -> None:
        """Apply current photo's preview EV to all photos in the same burst group (originals untouched)."""
        if not self.current:
            return
        ev = clamp_ev(self.current.exposure_ev)
        gid = self.current.group
        if gid:
            targets = [p for p in self.photos if p.group == gid]
        else:
            targets = self.selected_photos() or [self.current]
        for photo in targets:
            photo.exposure_ev = ev
        self._persist_edits(targets)
        self.viewer.set_exposure_ev(ev)
        self.statusBar().showMessage(
            f'已将预览曝光 {_format_ev(ev)} 同步应用到同组 {len(targets)} 张照片（仅预览，未改动任何原文件）'
        )

    def _on_match_raw_preview_toggled(self, checked: bool) -> None:
        """Toggle 16-bit camera-preview brightness matching for 1:1 RAW display (originals & focus scoring untouched)."""
        self.match_raw_preview = bool(checked)
        self.save_preferences()
        mode_desc = '已开启 1:1 RAW 机内亮度匹配（16-bit 平滑影调对齐）' if self.match_raw_preview else '已切换为 1:1 原始线性 RAW 曝光'
        self.statusBar().showMessage(mode_desc)
        if (
            self.current is not None
            and (self.viewer.full or self.full_pending is not None)
            and Path(self.current.path).suffix.lower() in RAW_EXTENSIONS
        ):
            if self.full_pending is not None:
                _, zoom, center = self.full_pending
            else:
                zoom = max(0.1, self.viewer.current_true_zoom())
                center = self.viewer.current_normalized_center()
            self.load_token += 1
            self.full_pending = None
            self.load_full(zoom, center)

    def jump_to_camera_af(self) -> None:
        if not self.current:
            return
        if self.viewer.focus_camera_af():
            src = (self.current.exif or {}).get('af_point', {}).get('source', '相机拍摄对焦点')
            self.statusBar().showMessage(f'已放大至{src}')
        else:
            self.statusBar().showMessage('该照片未检出相机拍摄对焦点（Sony/富士原生支持；佳能/尼康可安装系统 ExifTool 自动识别）')

    # ---- Drag-and-drop import ----
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self.busy or self.analyzing:
            return
        urls = event.mimeData().urls()
        dropped = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        if dropped:
            self.import_paths(dropped)
            event.acceptProposedAction()

    def button(self, text, callback, layout, name=None) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(callback)
        if name:
            button.setObjectName(name)
        layout.addWidget(button)
        return button

    def _on_job_finished(self, job: Job) -> None:
        self.jobs.discard(job)
        self._task_jobs.discard(job)
        self._bg_jobs.discard(job)
        can_stop = not self._task_jobs or (self._force_close_requested and not self._full_save_sigs)
        if self._close_after_cancel and not self._save_job and can_stop:
            QTimer.singleShot(0, lambda: self._close_after_cancel and self.close())

    def _on_job_cancelled(self) -> None:
        if not self._close_after_cancel:
            self.statusBar().showMessage('任务已安全停止')

    def run_job(
        self,
        work,
        done,
        blocking: bool = False,
        item_done=None,
        analyzing: bool = False,
        kind: str | None = None,
    ) -> Job:
        job_kind = kind or ('task' if (blocking or analyzing) else 'bg_decode')
        job = Job(work, pass_item_done=(item_done is not None), low_priority=(job_kind == 'task'))
        self.jobs.add(job)
        if job_kind == 'task':
            self._task_jobs.add(job)
        else:
            self._bg_jobs.add(job)
        job.signals.done.connect(done)
        job.signals.error.connect(self.error)
        job.signals.cancelled.connect(self._on_job_cancelled)
        job.signals.progress.connect(self.report)
        if item_done is not None:
            job.signals.item_done.connect(item_done)
        job.signals.finished.connect(lambda j=job: self._on_job_finished(j))
        if analyzing:
            self.set_analyzing(True)
            job.signals.finished.connect(lambda: self.set_analyzing(False))
        elif blocking:
            self.set_busy(True)
            job.signals.finished.connect(lambda: self.set_busy(False))
        self.pool.start(job)
        return job

    def report(self, n: int, total: int, message: str) -> None:
        pct = max(0.0, min(100.0, (float(n) / float(max(1, total))) * 100.0))
        self._last_progress_pct = pct
        now = time.monotonic()
        # Throttle ultra-rapid sub-1% progress ticks (~20 Hz) to keep the GUI event loop silky smooth
        # while always letting 0%, 100%, and meaningful (>=1.0%) fractional steps render immediately.
        if (
            0.0 < pct < 100.0
            and abs(pct - self._last_report_pct) < 1.0
            and (now - self._last_report_ts) < 0.05
        ):
            return
        self._last_report_ts = now
        self._last_report_pct = pct
        self.progress.setRange(0, 1000)
        self.progress.setValue(int(round(pct * 10.0)))
        self.progress_pct.setText(f'{pct:.1f}%')
        self.progress_msg.setText(message)
        self.statusBar().showMessage(f'[{pct:.1f}%] {message}')
        if self.is_fullscreen:
            self._update_fullscreen_hud()

    def _sync_action_enabled_state(self) -> None:
        locked = self.busy or self.analyzing
        batch_widgets = (
            self.choose_species_button,
            self.remove_bird_button,
            self.location_button,
            self.same_day_loc_button,
            self.import_files_button,
            self.import_and_analyze_button,
            self.ai_all_button,
            self.ai_more_button,
            self.screenshot_button,
            self.import_button,
            self.ai_button,
            self.settings_button,
            self.regroup_button,
            self.merge_button,
            self.split_button,
            self.export_picked_button,
            self.recycle_button,
            self.recycle_all_button,
            self.roi_button,
            self.species_filter,
            self.date_filter,
        )
        for w in batch_widgets:
            w.setEnabled(not locked)
        self.progress_wrap.setVisible(locked)
        self.cancel_button.setVisible(locked)
        if not locked:
            self._update_trash_buttons()
        if self.is_fullscreen:
            self._update_fullscreen_hud()

    def set_busy(self, value: bool) -> None:
        self.busy = value
        if value:
            self.cancelled = False
            self._last_report_ts = 0.0
            self._last_report_pct = -10.0
            self.report(0, 1000, '准备任务…')
        self._sync_action_enabled_state()

    def set_analyzing(self, value: bool) -> None:
        self.analyzing = value
        if value:
            self.cancelled = False
            self._last_report_ts = 0.0
            self._last_report_pct = -10.0
            self.report(0, 1000, '正在准备识别…')
        elif self._full_save_sigs:
            self._schedule_dirty_persist_async()
        self._sync_action_enabled_state()

    def cancel(self) -> None:
        self.cancelled = True
        self.statusBar().showMessage('正在安全停止当前任务…')

    def error(self, message: str) -> None:
        if not self._close_after_cancel:
            QMessageBox.warning(self, '处理未完成', message)

    def configure_model_cache(self) -> None:
        os.environ['HF_HOME'] = str(self.library.cache / 'huggingface')
        os.environ['YOLO_CONFIG_DIR'] = str(self.library.cache / 'ultralytics')
        os.environ['TORCH_HOME'] = str(self.library.cache / 'torch')

    def set_focus_mode(self, mode: str, persist: bool = True) -> None:
        normalized = normalize_focus_mode(mode)
        self.focus_mode = normalized
        self.use_camera_af = normalized in ('linked', 'camera_af')
        if hasattr(self, 'focus_mode_actions'):
            act = self.focus_mode_actions.get(normalized)
            if act is not None and not act.isChecked():
                act.blockSignals(True)
                act.setChecked(True)
                act.blockSignals(False)
        if hasattr(self, 'viewer'):
            self.viewer.set_camera_af_visible(normalized != 'detected')
        if self.engine is not None and hasattr(self.engine, 'focus_mode'):
            self.engine.focus_mode = normalized
            self.engine.use_camera_af = self.use_camera_af
        if persist:
            self.save_preferences()
            self.statusBar().showMessage(
                f'默认焦点方式已切换为：{FOCUS_MODE_SHORT.get(normalized, normalized)}'
            )
        if self.current is not None and hasattr(self, 'info'):
            self.update_info()

    def load_preferences(self) -> None:
        try:
            config = json.loads((self.library.cache / 'preferences.json').read_text('utf-8'))
            self.location = normalize_location(config.get('location'))
            self.detector = str(config.get('detector', self.detector))
            self.classifier = str(config.get('classifier', self.classifier))
            if not config.get('model_selection_version') and self.classifier == 'dima806/bird_species_image_detection':
                self.classifier = DEFAULT_CLASSIFIER
            self.imported_models = [p for p in config.get('imported_models', []) if isinstance(p, str)][:10]
            self.min_bird_area = float(config.get('min_bird_area', self.min_bird_area))
            self.gap = int(config.get('gap', self.gap))
            self.burst_gap = float(config.get('burst_gap', self.burst_gap))
            self.distance = float(config.get('distance', self.distance))
            self.use_regional_prior = bool(config.get('use_regional_prior', self.use_regional_prior))
            self.detect_non_bird = bool(config.get('detect_non_bird', self.detect_non_bird))
            self.focus_mode = normalize_focus_mode(
                config.get('focus_mode'),
                legacy_use_camera_af=config.get('use_camera_af') if 'focus_mode' not in config else None,
            )
            self.use_camera_af = self.focus_mode in ('linked', 'camera_af')
            self.multi_bird_policy = str(config.get('multi_bird_policy', self.multi_bird_policy))
            self.api_config = dict(config.get('api_config', {})) if isinstance(config.get('api_config'), dict) else {}
            self._pref_auto_advance = bool(config.get('auto_advance', True))
            self._pref_keep_zoom = bool(config.get('keep_zoom', True))
            self.match_raw_preview = bool(config.get('match_raw_preview', True))
            self.screenshot_hotkey_enabled = bool(config.get('screenshot_hotkey_enabled', True))
            raw_hk = str(config.get('screenshot_hotkey', self.screenshot_hotkey) or '').strip()
            if raw_hk:
                try:
                    self.screenshot_hotkey, _, _ = parse_hotkey(raw_hk)
                except ValueError:
                    self.screenshot_hotkey = DEFAULT_SCREENSHOT_HOTKEY
            cached_local = config.get('cached_local_location')
            if isinstance(cached_local, dict):
                norm_local = normalize_location(cached_local)
                if norm_local.get('region', '未指定') != '未指定' or norm_local.get('place'):
                    self._cached_local_location = norm_local
            self._last_export_dir = str(config.get('last_export_dir', '') or '').strip()
        except (OSError, ValueError, TypeError):
            pass

    def save_preferences(self) -> None:
        payload = {
            'location': self.location,
            'detector': self.detector,
            'classifier': self.classifier,
            'min_bird_area': self.min_bird_area,
            'gap': self.gap,
            'burst_gap': self.burst_gap,
            'distance': self.distance,
            'use_regional_prior': self.use_regional_prior,
            'detect_non_bird': self.detect_non_bird,
            'focus_mode': self.focus_mode,
            'use_camera_af': self.focus_mode in ('linked', 'camera_af'),
            'multi_bird_policy': self.multi_bird_policy,
            'api_config': self.api_config,
            'auto_advance': self.auto_advance.isChecked() if hasattr(self, 'auto_advance') else self._pref_auto_advance,
            'keep_zoom': self.keep_zoom.isChecked() if hasattr(self, 'keep_zoom') else self._pref_keep_zoom,
            'match_raw_preview': (
                self.match_raw_preview_cb.isChecked()
                if hasattr(self, 'match_raw_preview_cb')
                else self.match_raw_preview
            ),
            'screenshot_hotkey': self.screenshot_hotkey,
            'screenshot_hotkey_enabled': self.screenshot_hotkey_enabled,
            'cached_local_location': self._cached_local_location,
            'last_export_dir': self._last_export_dir,
            'model_selection_version': 2,
            'imported_models': self.imported_models,
        }
        (self.library.cache / 'preferences.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), 'utf-8'
        )

    def _engine_detector_signature(self) -> tuple:
        """Detector + cache fingerprint used to reuse YOLO across focus-only and full modes."""
        return (
            str(self.detector or '').strip(),
            str((self.library.cache / 'bioclip').resolve()),
        )

    def _engine_signature(self) -> tuple:
        """Identity fingerprint of the heavy AI weights currently required.

        Changing shooting location, focus mode, grouping thresholds, min bird area,
        non-bird detection, regional prior toggle, or eBird API key does NOT change
        this signature, allowing the loaded model to stay resident in GPU/RAM.
        """
        cls = str(self.classifier or '').strip()
        api_sig: tuple[str, ...] = ()
        if cls.lower() == 'api:dongniao':
            api_sig = (str(self.api_config.get('dongniao_api_key', '')).strip(),)
        elif cls.lower() == 'api:custom':
            api_sig = (
                str(self.api_config.get('custom_endpoint', '')).strip(),
                str(self.api_config.get('custom_api_key', '')).strip(),
            )
        return (
            str(self.detector or '').strip(),
            cls,
            str((self.library.cache / 'bioclip').resolve()),
            api_sig,
        )

    def _sync_engine_options(self, focus_mode: str | None = None) -> None:
        """Apply updated lightweight options onto an already-loaded engine in-place."""
        if self.engine is None:
            return
        if hasattr(self.engine, 'update_options'):
            self.engine.update_options(
                min_area=self.min_bird_area,
                detect_non_bird=self.detect_non_bird,
                use_regional_prior=self.use_regional_prior,
                multi_bird_policy=self.multi_bird_policy,
                focus_mode=focus_mode or self.focus_mode,
                api_config=self.api_config,
            )

    def _rebuild_photo_index(self) -> None:
        self._photo_by_sig = {p.signature: p for p in self.photos}

    def _photo_by_signature(self, sig: str | None) -> Photo | None:
        if not sig:
            return None
        match = self._photo_by_sig.get(sig)
        if match is not None:
            return match
        # Fallback if a test mutated self.photos directly without refreshing the index
        for p in self.photos:
            if p.signature == sig:
                self._photo_by_sig[sig] = p
                return p
        return None

    def _photo_for_film_item(self, item: QListWidgetItem | None) -> Photo | None:
        if item is None:
            return None
        return self._photo_by_signature(item.data(Qt.ItemDataRole.UserRole))

    def reveal_photo_in_explorer(self, photo: Photo | None = None) -> None:
        target = photo or self.current
        if target is None:
            self.statusBar().showMessage('请先选择一张照片')
            return
        try:
            reveal_in_file_manager(target.path)
            self.statusBar().showMessage(f'已在文件管理器中定位：{Path(target.path).name}')
        except Exception as exc:
            self.error(f'无法打开所在位置：{exc}')

    def open_photo_default(self, photo: Photo | None = None) -> None:
        target = photo or self.current
        if target is None:
            self.statusBar().showMessage('请先选择一张照片')
            return
        try:
            open_with_default_app(target.path)
            self.statusBar().showMessage(f'已使用系统默认程序打开：{Path(target.path).name}')
        except Exception as exc:
            self.error(f'无法使用默认程序打开：{exc}')

    def open_photo_with(self, photo: Photo | None = None) -> None:
        target = photo or self.current
        if target is None:
            self.statusBar().showMessage('请先选择一张照片')
            return
        try:
            cmd = open_with_dialog(target.path, parent=self)
            if cmd is not None:
                self.statusBar().showMessage(f'已启动外部打开方式：{Path(target.path).name}')
        except Exception as exc:
            self.error(f'无法启动打开方式：{exc}')

    def copy_photo_path(self, photo: Photo | None = None) -> None:
        target = photo or self.current
        if target is None:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(str(target.path))
        self.statusBar().showMessage(f'已复制原文件路径：{target.path}')

    def _build_film_context_menu(self, photo: Photo) -> QMenu:
        menu = QMenu(self)
        reveal_text = '在访达 (Finder) 中显示原图' if sys.platform == 'darwin' else '在资源管理器中打开所在位置'
        act_reveal = QAction(reveal_text, menu)
        act_reveal.triggered.connect(lambda: self.reveal_photo_in_explorer(photo))
        menu.addAction(act_reveal)

        act_default = QAction('使用默认程序打开原图', menu)
        act_default.triggered.connect(lambda: self.open_photo_default(photo))
        menu.addAction(act_default)

        act_open_with = QAction('打开方式…', menu)
        act_open_with.triggered.connect(lambda: self.open_photo_with(photo))
        menu.addAction(act_open_with)

        act_copy = QAction('复制原文件路径', menu)
        act_copy.triggered.connect(lambda: self.copy_photo_path(photo))
        menu.addAction(act_copy)

        menu.addSeparator()
        locked = self.busy or self.analyzing
        day_str = photo_date_key(photo)
        day_count = len(self.photos_on_date(day_str))

        act_analyze = QAction('识别所选照片（鸟种 + 合焦）', menu)
        act_analyze.setEnabled(not locked)
        act_analyze.triggered.connect(lambda: self.analyze('selected'))
        menu.addAction(act_analyze)

        act_focus_only = QAction('⚡ 仅测算合焦精度（所选 · 极速，不辨鸟种）', menu)
        act_focus_only.setEnabled(not locked)
        act_focus_only.triggered.connect(lambda: self.analyze('selected', focus_only=True))
        menu.addAction(act_focus_only)

        act_day_analyze = QAction(f'📅 识别同一天全部照片 ({day_str} · {day_count} 张)', menu)
        act_day_analyze.setEnabled(not locked and day_count > 0)
        act_day_analyze.triggered.connect(lambda: self.analyze('same_day', date_str=day_str))
        menu.addAction(act_day_analyze)

        act_day_focus = QAction(f'⚡ 仅测焦同一天全部照片 ({day_str} · {day_count} 张)', menu)
        act_day_focus.setEnabled(not locked and day_count > 0)
        act_day_focus.triggered.connect(lambda: self.analyze('same_day', focus_only=True, date_str=day_str))
        menu.addAction(act_day_focus)

        menu.addSeparator()
        act_loc_sel = QAction('📍 修改所选照片拍摄地点…（免重跑模型即时重排）', menu)
        act_loc_sel.setEnabled(not locked)
        act_loc_sel.triggered.connect(lambda: self.open_set_location_dialog('selected', anchor_photo=photo))
        menu.addAction(act_loc_sel)

        act_loc_day = QAction(f'📍 将当天全部照片设为同一地点 ({day_str} · {day_count} 张)…', menu)
        act_loc_day.setEnabled(not locked and day_count > 0)
        act_loc_day.triggered.connect(lambda: self.open_set_location_dialog('same_day', anchor_photo=photo))
        menu.addAction(act_loc_day)

        pick_count = sum(1 for p in self.photos if p.mark == 'pick')
        act_export_picked = QAction(f'💾 导出已保留原片到本地目录… ({pick_count} 张)', menu)
        act_export_picked.setEnabled(not locked and pick_count > 0)
        act_export_picked.triggered.connect(lambda: self.export_picked())
        menu.addAction(act_export_picked)

        menu.addSeparator()
        act_pick = QAction('✓ 标记为保留 (P)', menu)
        act_pick.setEnabled(not self.busy)
        act_pick.triggered.connect(lambda: self.mark('pick'))
        menu.addAction(act_pick)

        act_reject = QAction('× 标记为待删除 (X)', menu)
        act_reject.setEnabled(not self.busy)
        act_reject.triggered.connect(lambda: self.mark('reject'))
        menu.addAction(act_reject)

        act_unmark = QAction('取消标记 (U)', menu)
        act_unmark.setEnabled(not self.busy)
        act_unmark.triggered.connect(lambda: self.mark(''))
        menu.addAction(act_unmark)
        return menu

    def _show_film_context_menu(self, pos) -> None:
        item = self.film.itemAt(pos)
        if item is None:
            return
        if not item.isSelected():
            self.film.setCurrentItem(item)
        photo = self._photo_for_film_item(item)
        if photo is None:
            return
        menu = self._build_film_context_menu(photo)
        menu.exec(self.film.viewport().mapToGlobal(pos))

    def change_cache(self, target, migrate: bool = True) -> None:
        target = Path(target).expanduser().resolve()
        if target == self.library.cache.resolve():
            return
        if self.jobs:
            self.error('请等待当前导入、预览或识别任务结束后再迁移缓存。')
            return
        if not self.persist():
            return
        active_ids = [p.signature for p in self.photos]
        old_root = self.library.cache.resolve()

        def work(progress):
            destination = relocate_cache(old_root, target, migrate, progress.emit)
            library = Library(destination)
            save_cache_location(self.cache_config, destination)
            return library

        def done(library: Library):
            self.library = library
            self.photos = (
                [Photo.from_dict(library.records[sig]) for sig in active_ids if sig in library.records]
                if migrate
                else []
            )
            self._rebuild_photo_index()
            self._dirty_sigs.clear()
            self._full_save_sigs.clear()
            self.current = None
            self.load_token += 1
            self.full_pending = None
            self._release_engine()
            for attr in ('detector', 'classifier'):
                path = Path(getattr(self, attr))
                if migrate and path.is_absolute() and path.resolve().is_relative_to(old_root):
                    setattr(self, attr, str(target / path.resolve().relative_to(old_root)))
            self.configure_model_cache()
            self.save_preferences()
            self.refresh_groups()
            self.statusBar().showMessage(f'缓存已切换到 {target}；旧目录保留为备份')

        self.setEnabled(False)
        job = self.run_job(work, done, blocking=True)
        job.signals.finished.connect(lambda: self.setEnabled(True))

    def change_runtime(
        self,
        target,
        migrate: bool = True,
        *,
        target_mode: str | None = None,
        base_python: str | None = None,
    ) -> None:
        """Safely switch runtime isolation mode (system <-> isolated) and/or relocate the Python environment."""
        target = Path(target).expanduser().resolve()
        old_root = Path(self.runtime_dir).expanduser().resolve()
        old_mode = normalize_runtime_mode(getattr(self, 'runtime_mode', detect_runtime_mode(old_root)))
        desired_mode = normalize_runtime_mode(target_mode, default=old_mode) if target_mode is not None else old_mode
        cleaned_base = str(base_python).strip() if base_python is not None else None
        saved_base = str(load_runtime_config(self.runtime_config).get('base_python') or '').strip()

        dir_changed = target != old_root
        mode_changed = desired_mode != old_mode
        base_changed = cleaned_base is not None and cleaned_base != saved_base
        if not (dir_changed or mode_changed or base_changed):
            return
        if self.jobs:
            self.error('请等待当前后台任务结束后再更改依赖环境设置。')
            return

        def work(progress):
            return switch_runtime_mode(
                old_root,
                desired_mode,
                destination=target if dir_changed else None,
                base_python=cleaned_base if base_changed else None,
                migrate=migrate,
                config_file=self.runtime_config,
                progress=progress.emit,
            )

        def done(result: dict):
            destination = Path(result['runtime_dir'])
            new_mode = str(result['mode'])
            relocated = bool(result.get('relocated'))
            self.runtime_dir = destination
            self.runtime_mode = new_mode
            mode_zh = '独立隔离环境 (isolated)' if new_mode == 'isolated' else '复用本地 / 系统环境 (system)'
            if relocated and mode_changed:
                status_msg = f'依赖环境已迁移至 {destination} 并切换为 {mode_zh}（下次启动生效）'
                detail = (
                    f'Python 依赖环境已安全迁移并切换模式：\n'
                    f'• 新位置：{destination}\n'
                    f'• 新模式：{mode_zh}\n\n'
                    '旧环境保留为备份；下次启动 BirdCull 时将自动启用新环境。'
                )
            elif relocated:
                status_msg = f'依赖安装位置已切换到 {destination}（旧目录保留备份，下次启动自动使用新位置）'
                detail = (
                    f'Python 依赖环境已安全配置到：\n{destination}\n'
                    f'环境模式：{mode_zh}\n\n'
                    '旧环境保留为备份；下次启动 BirdCull 时将自动使用新位置的依赖。'
                )
            else:
                status_msg = f'环境隔离模式已切换为 {mode_zh}（下次启动自动生效）'
                detail = (
                    f'环境隔离模式已原地切换为：{mode_zh}\n'
                    f'环境目录：{destination}\n\n'
                    '下次启动 BirdCull 时生效。'
                )
            if new_mode == 'isolated' and mode_changed:
                detail += '\n提示：切换为独立隔离环境后，下次启动会自动补齐此前从系统/Conda 复用的组件（已有包无需重复下载）。'
            elif base_changed and cleaned_base:
                detail += f'\n提示：已指定基础 Python（{cleaned_base}），下次启动将按新解释器重建环境并保留旧环境备份。'
            self.statusBar().showMessage(status_msg)
            QMessageBox.information(self, '依赖环境设置已更新', detail)

        self.setEnabled(False)
        job = self.run_job(work, done, blocking=True)
        job.signals.finished.connect(lambda: self.setEnabled(True))

    def settings(self) -> None:
        dialog = Settings(self)
        if dialog.exec():
            before_sig = self._engine_sig or self._engine_signature()
            self.imported_models = dialog.imported_models
            self.gap = dialog.gap.value()
            self.burst_gap = dialog.burst_gap.value()
            self.distance = dialog.distance.value()
            self.detector = dialog.detector.text().strip()
            self.classifier = dialog.classifier.text().strip()
            self.location = dialog.location_payload()
            self.use_regional_prior = dialog.use_regional_prior.isChecked()
            self.detect_non_bird = dialog.detect_non_bird.isChecked()
            chosen_focus = str(dialog.focus_mode.currentData() or DEFAULT_FOCUS_MODE)
            self.set_focus_mode(chosen_focus, persist=False)
            self.multi_bird_policy = str(dialog.multi_bird_policy.currentData() or 'primary')
            self.min_bird_area = dialog.min_area.value() / 100.0
            prev_hk = (self.screenshot_hotkey, self.screenshot_hotkey_enabled)
            self.screenshot_hotkey_enabled = dialog.screenshot_hotkey_enabled.isChecked()
            self.screenshot_hotkey = dialog.screenshot_hotkey_text()
            self.api_config = {
                'ebird_api_key': dialog.ebird_api_key.text().strip(),
                'dongniao_api_key': dialog.dongniao_api_key.text().strip(),
                'custom_endpoint': dialog.custom_endpoint.text().strip(),
                'custom_api_key': dialog.custom_api_key.text().strip(),
            }
            try:
                self.save_preferences()
                if (self.screenshot_hotkey, self.screenshot_hotkey_enabled) != prev_hk:
                    self._apply_screenshot_hotkey()
                    self.statusBar().showMessage(self._hotkey_manager.status_summary())
                new_sig = self._engine_signature()
                if self.engine is not None:
                    if new_sig != before_sig:
                        # Only drop loaded weights when model/detector/cache/API endpoint actually changed!
                        self._release_engine()
                    else:
                        self._sync_engine_options()
                new_cache = dialog.cache_path.text().strip()
                new_runtime = dialog.runtime_path.text().strip()
                new_mode = normalize_runtime_mode(
                    dialog.runtime_mode.currentData(),
                    default=getattr(self, 'runtime_mode', 'system'),
                )
                new_base_python = dialog.base_python.text().strip()
                saved_base = str(load_runtime_config(self.runtime_config).get('base_python') or '').strip()
                if not new_cache:
                    raise ValueError('缓存路径不能为空')
                cache_changed = Path(new_cache).expanduser().resolve() != self.library.cache.resolve()
                runtime_dir_changed = bool(new_runtime) and (
                    Path(new_runtime).expanduser().resolve() != Path(self.runtime_dir).expanduser().resolve()
                )
                runtime_mode_changed = new_mode != normalize_runtime_mode(
                    getattr(self, 'runtime_mode', detect_runtime_mode(self.runtime_dir))
                )
                base_python_changed = new_base_python != saved_base
                runtime_changed = runtime_dir_changed or runtime_mode_changed or base_python_changed
                if cache_changed and runtime_changed:
                    self.error('请分两次保存：先迁移软件缓存目录，再更改依赖环境设置。')
                    self.change_cache(new_cache, dialog.migrate_cache.isChecked())
                elif cache_changed:
                    self.change_cache(new_cache, dialog.migrate_cache.isChecked())
                elif runtime_changed:
                    self.change_runtime(
                        new_runtime or self.runtime_dir,
                        dialog.migrate_runtime.isChecked(),
                        target_mode=new_mode,
                        base_python=new_base_python if base_python_changed else None,
                    )
            except (OSError, ValueError) as exc:
                self.error(str(exc))

    @staticmethod
    def _expand_source_paths(sources) -> list[Path]:
        raw_list = [sources] if isinstance(sources, (str, Path)) else list(sources)
        expanded: list[Path] = []
        for item in raw_list:
            p = Path(item)
            if p.is_dir():
                expanded.extend(discover(p))
            elif p.is_file() and not p.is_symlink() and p.suffix.lower() in SUPPORTED:
                expanded.append(p)
        return list(dict.fromkeys(p.resolve() for p in expanded))

    def _release_engine(self) -> None:
        """Explicitly drop resident AI weights and reclaim CUDA VRAM when switching models or caches."""
        old = self.engine
        self.engine = None
        self._engine_sig = None
        self._engine_det_sig = None
        if old is not None:
            torch_mod = getattr(old, 'torch', None)
            dev = str(getattr(old, 'device', ''))
            del old
            gc.collect()
            if torch_mod is not None and dev.startswith('cuda'):
                try:
                    torch_mod.cuda.empty_cache()
                except Exception:
                    pass

    def _pause_watchdog(self) -> None:
        if self._hang_watchdog is not None:
            self._hang_watchdog.pause()

    def _resume_watchdog(self) -> None:
        if self._hang_watchdog is not None:
            self._hang_watchdog.resume()

    def import_files(self) -> None:
        self._pause_watchdog()
        try:
            names, _ = QFileDialog.getOpenFileNames(
                self,
                '选择需要导入的部分照片（可多选，不复制原件）',
                '',
                '照片 (' + ' '.join('*' + ext for ext in sorted(SUPPORTED)) + ')',
            )
        finally:
            self._resume_watchdog()
        if names:
            self.import_paths([Path(name) for name in names])

    def import_folder(self) -> None:
        self._pause_watchdog()
        try:
            folder = QFileDialog.getExistingDirectory(self, '选择照片文件夹（绝不复制原件）')
        finally:
            self._resume_watchdog()
        if folder:
            self.import_path(Path(folder))

    def import_and_analyze_files(self, focus_only: bool = False) -> None:
        self._pause_watchdog()
        try:
            names, _ = QFileDialog.getOpenFileNames(
                self,
                '选择照片并导入后立即识别（可多选，不复制原件）',
                '',
                '照片 (' + ' '.join('*' + ext for ext in sorted(SUPPORTED)) + ')',
            )
        finally:
            self._resume_watchdog()
        if names:
            self.import_and_analyze_paths([Path(name) for name in names], focus_only=focus_only)

    def import_and_analyze_folder(self, focus_only: bool = False) -> None:
        self._pause_watchdog()
        try:
            folder = QFileDialog.getExistingDirectory(self, '选择文件夹并导入后立即识别（绝不复制原件）')
        finally:
            self._resume_watchdog()
        if folder:
            self.import_and_analyze_paths(Path(folder), focus_only=focus_only)

    def import_and_analyze_paths(
        self,
        sources,
        *,
        focus_only: bool = False,
        plan: dict[str, Any] | None = None,
    ) -> None:
        """Import files/folder and automatically start recognition/focus analysis right after import completes."""
        if self.busy or self.analyzing:
            return
        paths = self._expand_source_paths(sources)
        if not paths:
            self.statusBar().showMessage('所选路径下未找到可导入的照片文件')
            return

        if plan is None:
            dialog = AnalyzeConfirmDialog(
                self,
                '待导入的',
                len(paths),
                default_focus_only=focus_only,
                is_import_and_analyze=True,
            )
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            plan = self._extract_analyze_plan(dialog)

        self.import_paths(paths, auto_analyze_plan=plan)

    def import_path(self, root: Path) -> None:
        self.import_paths(root)

    def import_paths(self, sources, *, auto_analyze_plan: dict[str, Any] | None = None) -> None:
        if self.busy or self.analyzing:
            return
        existing = {p.path: p.signature for p in self.photos}
        snapshots = [replace(p) for p in self.photos]
        grouping = (self.gap * 60, self.distance, self.burst_gap)
        default_loc = dict(self.location)
        if auto_analyze_plan is not None and not auto_analyze_plan.get('focus_only'):
            plan_loc = auto_analyze_plan.get('location')
            if isinstance(plan_loc, dict) and (
                plan_loc.get('region', '未指定') != '未指定' or plan_loc.get('place')
            ):
                default_loc = dict(plan_loc)

        def work(progress):
            paths = self._expand_source_paths(sources)
            resolved_strs = [str(p) for p in paths]
            added: list[Photo] = []
            errors: list[str] = []
            cancelled_mid_import = False
            for n, path in enumerate(paths):
                if self.cancelled:
                    cancelled_mid_import = True
                    break
                try:
                    if existing.get(str(path.resolve())) != signature(path):
                        photo = self.library.import_one(path)
                        if not photo.location or (
                            photo.location.get('region', '未指定') == '未指定' and not photo.location.get('place')
                        ):
                            photo.location = dict(default_loc)
                        added.append(photo)
                except Exception as exc:
                    errors.append(f'{path.name}: {exc}')
                progress.emit(n + 1, max(1, len(paths)), f'导入 {n + 1}/{len(paths)} · {path.name}')
            replaced_paths = {p.path for p in added}
            kept = [p for p in snapshots if p.path not in replaced_paths]
            if added:
                progress.emit(1, 1, f'正在为 {len(kept) + len(added)} 张照片分组…')
                try:
                    self._group_snapshots(
                        kept + added,
                        grouping,
                        preserve_existing=True,
                        cancellable=not cancelled_mid_import,
                    )
                except InterruptedError:
                    # Keep already-imported photos valid instead of discarding them & orphaning cache files.
                    for p in added:
                        if not p.group:
                            p.group = p.signature[:12]
            elif not self.cancelled and any(not p.group for p in kept):
                progress.emit(1, 1, f'正在为 {len(kept)} 张照片分组…')
                self._group_snapshots(kept, grouping, preserve_existing=True)
            # Only newly imported records belong to this worker. Existing photos
            # may have live GUI edits and must never be replaced by their snapshots.
            save_error = None
            if added:
                try:
                    self.library.save(added)
                except Exception as exc:
                    save_error = str(exc)
            return added, kept, errors, resolved_strs, save_error, cancelled_mid_import

        def done(result):
            added, kept, errors, resolved_strs, save_error, cancelled_mid_import = result
            replaced_paths = {p.path for p in added}
            added_sigs = {p.signature for p in added}
            replaced_old_sigs = [
                p.signature for p in self.photos
                if p.path in replaced_paths and p.signature not in added_sigs
            ]
            self.photos = [p for p in self.photos if p.path not in replaced_paths] + added
            self._rebuild_photo_index()
            self._dirty_sigs.intersection_update(self._photo_by_sig)
            self._full_save_sigs.intersection_update(self._photo_by_sig)
            if save_error is None and replaced_old_sigs:
                self.library.forget(replaced_old_sigs, remove_cache_files=True)
            self._apply_groups(kept)
            self.refresh_groups()
            if cancelled_mid_import:
                self.statusBar().showMessage(f'已停止导入（已保留已导入的 {len(added)} 张，失败 {len(errors)} 张）')
            elif added and any(is_removable_path(p.path) for p in added):
                self.statusBar().showMessage(
                    f'已从可移动磁盘 / SD 卡只读导入 {len(added)} 张（已开启防永久删保护，选片后请点「导出已保留原片」拷到本地盘）'
                )
            else:
                self.statusBar().showMessage(f'已导入 {len(added)} 张（原件未复制），失败 {len(errors)} 张')
            if save_error is not None:
                self._save_failed(added_sigs, save_error, full=True)
            if errors:
                self.error('\n'.join(errors[:20]))

            # Seamlessly chain into recognition inside done() before finished clears self.jobs
            if (
                auto_analyze_plan is not None
                and save_error is None
                and not self.cancelled
                and not self._close_after_cancel
            ):
                target_set = set(resolved_strs)
                targets = sorted(
                    (p for p in self.photos if p.path in target_set),
                    key=lambda p: (p.timestamp, p.path),
                )
                if targets:
                    self._start_analyze_targets(targets, auto_analyze_plan)

        self.run_job(work, done, blocking=True)

    def persist(self, photos: list[Photo] | None = None) -> bool:
        batch = self.photos if photos is None else photos
        if not batch:
            return True
        sigs = {p.signature for p in batch}
        if self._save_job or self.analyzing:
            # Never let a synchronous full-row save overtake an older edit or
            # overwrite recognition fields whose GUI notification is still queued.
            self._dirty_sigs.update(sigs)
            self._full_save_sigs.update(sigs)
            self._schedule_dirty_persist_async()
            return False
        try:
            self.library.save(batch)
        except Exception as exc:
            self._save_failed(sigs, str(exc), full=True)
            return False
        self._dirty_sigs.difference_update(sigs)
        self._full_save_sigs.difference_update(sigs)
        if not self._dirty_sigs:
            self._save_warning.hide()
        return True

    def _save_failed(self, sigs: set[str], message: str, *, full: bool = False) -> None:
        self._dirty_sigs.update(sigs)
        if full:
            self._full_save_sigs.update(sigs)
        self._save_warning.setToolTip(message)
        self._save_warning.show()
        self._dirty_persist_timer.start(2000)
        if self._close_after_cancel:
            self._close_after_cancel = self._force_close_requested = False
            self.setWindowTitle(self._base_window_title)
            self.statusBar().showMessage(f'保存失败，已取消关闭。请检查磁盘后重试：{message}')

    def _schedule_dirty_persist_async(self) -> None:
        if self._dirty_sigs and not self._dirty_persist_timer.isActive():
            self._dirty_persist_timer.start(220)

    def _persist_edits(self, photos: list[Photo]) -> None:
        if self.analyzing or self.busy or self._save_job:
            self._dirty_sigs.update(p.signature for p in photos)
            self._schedule_dirty_persist_async()
        else:
            self.persist(photos)

    def _flush_dirty_async(self, *, allow_full_during_force_close: bool = False) -> None:
        """One edit batch in flight. Coalesce subsequent edits until it commits."""
        self._dirty_sigs.intersection_update(self._photo_by_sig)
        self._full_save_sigs.intersection_update(self._photo_by_sig)
        if not self._dirty_sigs or self._save_job:
            return
        if self._full_save_sigs and not self.analyzing:
            self._flush_dirty()
            return
        self._dirty_persist_timer.stop()
        lib = self.library
        commit_full = bool((allow_full_during_force_close or self._force_close_requested) and self._full_save_sigs)
        full_rows: dict[str, dict] = {}
        full_marks: dict[str, tuple[str, str, float]] = {}
        edits = []
        for sig in self._dirty_sigs:
            p = self._photo_by_signature(sig)
            if p is None:
                continue
            if commit_full and sig in self._full_save_sigs:
                full_rows[sig] = p.to_dict()
                full_marks[sig] = (p.mark, p.group, float(p.exposure_ev))
            else:
                # Existing rows need only three fields, not a GUI-thread deep
                # copy of every feature and classifier result in the selection.
                fallback = {} if lib.has_record(sig) else p.to_dict()
                edits.append((sig, p.mark, p.group, float(p.exposure_ev), fallback))
        if not full_rows and not edits:
            return

        def save(_progress):
            if full_rows:
                lib.save_dicts(full_rows)
            if edits:
                lib.save_user_edits(edits)

        def saved(_result):
            self._dirty_persist_timer.stop()
            for sig, snap in full_marks.items():
                self._full_save_sigs.discard(sig)
                p = self._photo_by_signature(sig)
                if p is None or (p.mark, p.group, float(p.exposure_ev)) == snap:
                    self._dirty_sigs.discard(sig)
            for sig, mark, group, ev, _ in edits:
                p = self._photo_by_signature(sig)
                if sig not in self._full_save_sigs and p and (p.mark, p.group, float(p.exposure_ev)) == (mark, group, ev):
                    self._dirty_sigs.discard(sig)
            if not self._dirty_sigs:
                self._save_warning.hide()

        def failed(message):
            failed_full = {sig for sig in full_rows if sig in self._photo_by_sig}
            failed_edits = {e[0] for e in edits if e[0] in self._photo_by_sig}
            if failed_full:
                self._save_failed(failed_full, message, full=True)
            if failed_edits:
                self._save_failed(failed_edits, message, full=False)

        def finished():
            completed = self._save_job
            self._save_job = None
            if not self._dirty_persist_timer.isActive():
                if self._force_close_requested and self._full_save_sigs:
                    self._flush_dirty_async(allow_full_during_force_close=True)
                elif self._dirty_sigs - self._full_save_sigs:
                    self._flush_dirty_async()
                elif self._full_save_sigs and not self.analyzing:
                    self._schedule_dirty_persist_async()
            self._on_job_finished(completed)

        job = Job(save)
        self._save_job = job
        self.jobs.add(job)
        job.signals.done.connect(saved)
        job.signals.error.connect(failed)
        job.signals.cancelled.connect(lambda: failed('照片库写入中断'))
        job.signals.finished.connect(finished)
        self._save_pool.start(job)

    def _flush_dirty(self) -> bool:
        self._dirty_persist_timer.stop()
        self._dirty_sigs.intersection_update(self._photo_by_sig)
        self._full_save_sigs.intersection_update(self._photo_by_sig)
        if self._save_job:
            return False
        if not self._dirty_sigs:
            return True
        if self.analyzing:
            self._flush_dirty_async(allow_full_during_force_close=self._force_close_requested)
            return False
        return self.persist([p for p in self.photos if p.signature in self._dirty_sigs])

    def available_dates(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        for p in self.photos:
            d = photo_date_key(p)
            counts[d] = counts.get(d, 0) + 1
        return sorted(counts.items(), key=lambda kv: kv[0], reverse=True)

    def photos_on_date(self, date_str: str) -> list[Photo]:
        if not date_str:
            return []
        return sorted(
            (p for p in self.photos if photo_date_key(p) == date_str),
            key=lambda p: (p.timestamp, p.path),
        )

    def current_date_key(self, anchor_photo: Photo | None = None) -> str:
        ref = anchor_photo or self.current
        if ref is not None:
            return photo_date_key(ref)
        if self.selected_date:
            return self.selected_date
        dates = self.available_dates()
        return dates[0][0] if dates else ''

    def _refresh_ai_menu_labels(self) -> None:
        day = self.current_date_key()
        cnt = len(self.photos_on_date(day)) if day else 0
        if day and cnt:
            self.act_analyze_same_day.setText(f'📅 识别同一天全部照片 ({day} · {cnt} 张)')
            self.act_analyze_same_day.setEnabled(True)
            self.act_focus_only_same_day.setText(f'⚡ 极速仅测焦 · 同一天全部 ({day} · {cnt} 张)')
            self.act_focus_only_same_day.setEnabled(True)
        else:
            self.act_analyze_same_day.setText('📅 识别同一天全部照片')
            self.act_analyze_same_day.setEnabled(False)
            self.act_focus_only_same_day.setText('⚡ 极速仅测焦 · 同一天全部（不辨鸟种）')
            self.act_focus_only_same_day.setEnabled(False)

    @staticmethod
    def _clean_species_name(label: str) -> str:
        s = str(label or '').strip()
        if s.startswith('疑似：'):
            s = s.removeprefix('疑似：').strip()
        if s.endswith('（非本地）'):
            s = s.removesuffix('（非本地）').strip()
        return s

    @classmethod
    def _photo_species_entries(cls, photo: Photo) -> list[tuple[str, str]]:
        """Return unique ``(filter_key, display_name)`` pairs for identified birds in ``photo``."""
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for b in photo.birds:
            if not isinstance(b, dict) or b.get('category', 'bird') != 'bird':
                continue
            raw_sp = str(b.get('species', '')).strip()
            if not raw_sp or '未辨种' in raw_sp or '待确认' in raw_sp:
                continue
            clean_sp = cls._clean_species_name(raw_sp)
            if not clean_sp:
                continue
            cands = b.get('candidates') or []
            top = cands[0] if (isinstance(cands, list) and cands and isinstance(cands[0], dict)) else {}
            sci = str(top.get('scientific') or '').strip()
            key = f'sci:{sci.casefold()}' if sci else f'name:{clean_sp.casefold()}'
            if key not in seen:
                seen.add(key)
                out.append((key, clean_sp))
        return out

    @classmethod
    def _photo_matches_species_filter(cls, photo: Photo, spec_key: str) -> bool:
        if not spec_key:
            return True
        if spec_key == '@suspect':
            return any(
                isinstance(b, dict)
                and b.get('category', 'bird') == 'bird'
                and ('疑似' in str(b.get('species', '')) or '待确认' in str(b.get('species', '')))
                for b in photo.birds
            )
        if spec_key == '@unidentified':
            if photo.ai_status == '未分析' or not photo.birds:
                return True
            return any(
                isinstance(b, dict)
                and b.get('category', 'bird') == 'bird'
                and ('未辨种' in str(b.get('species', '')) or '待确认' in str(b.get('species', '')))
                for b in photo.birds
            )
        return any(k == spec_key for k, _ in cls._photo_species_entries(photo))

    @staticmethod
    def _photo_matches_search(photo: Photo, query: str) -> bool:
        q = str(query or '').strip().casefold()
        if not q:
            return True
        haystack = [
            Path(photo.path).name,
            str(photo.location.get('place', '')),
            str(photo.location.get('region', '')),
        ]
        for b in photo.birds:
            if not isinstance(b, dict):
                continue
            haystack.append(str(b.get('species', '')))
            cands = b.get('candidates') or []
            for idx, c in enumerate(cands):
                if not isinstance(c, dict):
                    continue
                # Always match top candidate (primary ID, including English & scientific names),
                # plus strong secondary candidates (>= 15% confidence) without tail-noise pollution.
                if idx == 0 or float(c.get('confidence', 0.0) or 0.0) >= 0.15:
                    haystack.append(str(c.get('name', '')))
                    haystack.append(str(c.get('name_zh', '')))
                    haystack.append(str(c.get('name_en', '')))
                    haystack.append(str(c.get('scientific', '')))
        joined = ' '.join(haystack).casefold()
        tokens = [t for t in q.split() if t]
        return all(tok in joined for tok in tokens)

    def _base_filtered_photos(
        self,
        *,
        include_species: bool = True,
        include_search: bool = True,
    ) -> list[Photo]:
        """Photos matching active date, species dropdown, and text search filters (before sidebar group mode)."""
        query = self.search.text().strip() if include_search else ''
        spec_key = self.selected_species if include_species else ''
        out: list[Photo] = []
        for p in self.photos:
            if self.selected_date and photo_date_key(p) != self.selected_date:
                continue
            if spec_key and not self._photo_matches_species_filter(p, spec_key):
                continue
            if query and not self._photo_matches_search(p, query):
                continue
            out.append(p)
        return out

    def available_species(self, photos: list[Photo] | None = None) -> list[tuple[str, str, int]]:
        """Return ``(filter_key, display_name, photo_count)`` for all identified species in ``photos``."""
        pool = self.photos if photos is None else photos
        counts: dict[str, int] = {}
        labels: dict[str, str] = {}
        for p in pool:
            for key, disp in self._photo_species_entries(p):
                counts[key] = counts.get(key, 0) + 1
                if key not in labels:
                    labels[key] = disp
        items = [(k, labels[k], cnt) for k, cnt in counts.items()]
        items.sort(key=lambda row: (-row[2], row[1]))
        return items

    def _rebuild_species_filter_and_completer(self) -> None:
        date_scoped = self._base_filtered_photos(include_species=False, include_search=False)
        species_items = self.available_species(date_scoped)
        suspect_cnt = sum(1 for p in date_scoped if self._photo_matches_species_filter(p, '@suspect'))
        unid_cnt = sum(1 for p in date_scoped if self._photo_matches_species_filter(p, '@unidentified'))

        prev_sp = self.selected_species
        self.species_filter.blockSignals(True)
        self.species_filter.clear()
        head_text = (
            f'全部鸟种（已辨种 {len(species_items)} 种）'
            if species_items
            else '全部鸟种（暂无已辨种）'
        )
        self.species_filter.addItem(head_text, '')
        chosen_idx = 0
        for key, disp, cnt in species_items:
            short = disp.split(' / ')[0]
            en_part = disp.split(' / ')[1] if ' / ' in disp else ''
            label = f'{short} ({cnt} 张)' if not en_part or len(disp) > 26 else f'{disp} ({cnt} 张)'
            self.species_filter.addItem(label, key)
            if key == prev_sp:
                chosen_idx = self.species_filter.count() - 1
        if suspect_cnt > 0:
            self.species_filter.addItem(f'疑似 / 待确认鸟种 ({suspect_cnt} 张)', '@suspect')
            if prev_sp == '@suspect':
                chosen_idx = self.species_filter.count() - 1
        if unid_cnt > 0:
            self.species_filter.addItem(f'未辨种 / 未分析 ({unid_cnt} 张)', '@unidentified')
            if prev_sp == '@unidentified':
                chosen_idx = self.species_filter.count() - 1
        self.species_filter.setCurrentIndex(chosen_idx)
        self.selected_species = str(self.species_filter.currentData() or '')
        self.species_filter.blockSignals(False)

        # Populate search autocomplete with all recognized Chinese, English, and scientific names
        suggestions: list[str] = []
        seen_sug: set[str] = set()
        for p in self.photos:
            for b in p.birds:
                if not isinstance(b, dict) or b.get('category', 'bird') != 'bird':
                    continue
                sp = self._clean_species_name(str(b.get('species', '')))
                if sp and '未辨种' not in sp and '待确认' not in sp:
                    parts = [s.strip() for s in sp.split(' / ') if s.strip()]
                    for token in parts:
                        if token.casefold() not in seen_sug:
                            seen_sug.add(token.casefold())
                            suggestions.append(token)
                cands = b.get('candidates') or []
                if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                    sci = str(cands[0].get('scientific') or '').strip()
                    if sci and sci.casefold() not in seen_sug:
                        seen_sug.add(sci.casefold())
                        suggestions.append(sci)
        self._species_completer_model.setStringList(sorted(suggestions))

    def _on_date_filter_changed(self) -> None:
        self.selected_date = str(self.date_filter.currentData() or '')
        self._rebuild_species_filter_and_completer()
        self.refresh_groups(rebuild_filters=False)

    def _on_species_filter_changed(self) -> None:
        self.selected_species = str(self.species_filter.currentData() or '')
        self.refresh_groups(rebuild_filters=False)

    def _on_search_changed(self) -> None:
        self.refresh_groups(rebuild_filters=False)

    def _on_sort_changed(self) -> None:
        self.sort_mode = str(self.sort_combo.currentData() or 'score_desc')
        self.refresh_film()

    def _group_label(self, index: int, grp_photos: list[Photo]) -> str:
        best = max((p.score for p in grp_photos), default=0.0)
        top_sp = ''
        for p in grp_photos:
            for b in p.birds:
                sp = str(b.get('species', ''))
                if (
                    sp
                    and '待确认' not in sp
                    and '未辨种' not in sp
                    and not sp.startswith('疑似：')
                    and '非本地' not in sp
                ):
                    top_sp = self._clean_species_name(sp).split(' / ')[0]
                    break
            if top_sp:
                break
        extra = f' · {top_sp}' if top_sp else (f' · 最高 {best:.0f}分' if best > 0 else '')
        return f'组 {index:02d}  ({len(grp_photos)} 张){extra}\n{datetime.fromtimestamp(grp_photos[0].timestamp):%m-%d %H:%M}'

    def refresh_groups(self, *, rebuild_filters: bool = True) -> None:
        if rebuild_filters:
            # Refresh shooting-date dropdown from ALL photos so user can freely switch between dates
            dates = self.available_dates()
            prev_date = self.selected_date
            self.date_filter.blockSignals(True)
            self.date_filter.clear()
            self.date_filter.addItem(f'全部拍摄日期（{len(self.photos)} 张）', '')
            chosen_date_idx = 0
            for idx, (day_str, cnt) in enumerate(dates, 1):
                self.date_filter.addItem(f'{day_str}  ({cnt} 张)', day_str)
                if day_str == prev_date:
                    chosen_date_idx = idx
            self.date_filter.setCurrentIndex(chosen_date_idx)
            self.selected_date = str(self.date_filter.currentData() or '')
            self.date_filter.blockSignals(False)

            self._rebuild_species_filter_and_completer()

        base = self._base_filtered_photos()
        mode = self.mode
        self.groups.blockSignals(True)
        self.groups.clear()

        entries = [
            ('@all', f'全部照片    {len(base)}'),
            ('@pick', f'✓ 已保留    {sum(p.mark == "pick" for p in base)}'),
            ('@reject', f'× 待删除    {sum(p.mark == "reject" for p in base)}'),
            ('@unmarked', f'○ 未标记    {sum(not p.mark for p in base)}'),
        ]
        counts: dict[str, list[Photo]] = {}
        for p in sorted(base, key=lambda item: item.timestamp):
            counts.setdefault(p.group, []).append(p)
        for n, (gid, grp_photos) in enumerate(counts.items(), 1):
            entries.append((gid, self._group_label(n, grp_photos)))

        # If previously selected burst group no longer exists under active date/species/search filter,
        # automatically fall back to '@all' so matching photos appear immediately (never a black screen!).
        selected = 0
        for idx, (gid, label) in enumerate(entries):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, gid)
            self.groups.addItem(item)
            if gid == mode:
                selected = idx
        self.groups.setCurrentRow(selected)
        self.groups.blockSignals(False)
        self.mode = entries[selected][0]
        self.refresh_film()

    def _schedule_group_label_update(self, gid: str) -> None:
        if not gid:
            return
        self._pending_grp_updates.add(gid)
        if not self._grp_flush_timer.isActive():
            self._grp_flush_timer.start()

    def _flush_pending_group_labels(self) -> None:
        if not self._pending_grp_updates:
            return
        gids = set(self._pending_grp_updates)
        self._pending_grp_updates.clear()
        base = self._base_filtered_photos()
        by_gid: dict[str, list[Photo]] = {}
        for p in base:
            if p.group in gids:
                by_gid.setdefault(p.group, []).append(p)
        for row in range(4, self.groups.count()):
            item = self.groups.item(row)
            if item is None:
                continue
            gid = item.data(Qt.ItemDataRole.UserRole)
            if gid in by_gid:
                grp_photos = sorted(by_gid[gid], key=lambda item_p: item_p.timestamp)
                item.setText(self._group_label(row - 3, grp_photos))

    def _update_group_sidebar_label(self, gid: str) -> None:
        """Update a single group's sidebar label in-place without resetting view."""
        if not gid:
            return
        base = self._base_filtered_photos()
        grp_photos = sorted((p for p in base if p.group == gid), key=lambda item: item.timestamp)
        if not grp_photos:
            return
        for row in range(4, self.groups.count()):
            item = self.groups.item(row)
            if item and item.data(Qt.ItemDataRole.UserRole) == gid:
                item.setText(self._group_label(row - 3, grp_photos))
                break

    def select_group(self, item, previous) -> None:
        if item:
            self.mode = item.data(Qt.ItemDataRole.UserRole)
            self.refresh_film()

    def visible_photos(self) -> list[Photo]:
        base = self._base_filtered_photos()
        filtered = []
        for p in base:
            if self.mode == '@all':
                pass
            elif self.mode == '@pick' and p.mark != 'pick':
                continue
            elif self.mode == '@reject' and p.mark != 'reject':
                continue
            elif self.mode == '@unmarked' and p.mark != '':
                continue
            elif not self.mode.startswith('@') and p.group != self.mode:
                continue
            filtered.append(p)

        if self.sort_mode == 'time_asc':
            return sorted(filtered, key=lambda p: (p.timestamp, p.path))
        if self.sort_mode == 'time_desc':
            return sorted(filtered, key=lambda p: (-p.timestamp, p.path))
        if self.sort_mode == 'name_asc':
            return sorted(filtered, key=lambda p: Path(p.path).name.casefold())
        return sorted(filtered, key=lambda p: (-p.score, p.timestamp, p.path))

    def _film_item_text(self, p: Photo) -> str:
        mark = {'pick': '✓ ', 'reject': '× '}.get(p.mark, '')
        name = Path(p.path).name
        if p.ai_status != '未分析':
            if p.bird_count:
                tag = '测焦' if '仅测焦' in p.ai_status else f'{p.bird_count}只鸟'
                sub = f'{p.score:.1f}分 · {tag}'
            elif p.subject_count:
                sub = f'{p.score:.1f}分 · 通用主体'
            else:
                sub = f'{p.score:.1f}分 · 无主体'
        else:
            sub = '未分析'
        return f'{mark}{name}\n{sub}'

    def refresh_film(self) -> None:
        current_sig = self.current.signature if self.current else None
        self.film.blockSignals(True)
        self.film.clear()
        self.loaded_icons.clear()
        self._film_row_by_sig.clear()

        visible = self.visible_photos()
        selected = 0
        for i, p in enumerate(visible):
            item = QListWidgetItem(self._film_item_text(p))
            item.setData(Qt.ItemDataRole.UserRole, p.signature)
            thumb_src = p.thumb if (p.thumb and Path(p.thumb).is_file()) else p.preview
            item.setData(Qt.ItemDataRole.UserRole + 1, thumb_src)
            item.setToolTip(p.path)
            self.film.addItem(item)
            self._film_row_by_sig[p.signature] = i
            if p.signature == current_sig:
                selected = i
        self.film.blockSignals(False)
        self.film.relayout_strip()

        self._update_trash_buttons()
        sort_label = self.sort_combo.currentText()
        filter_tags: list[str] = []
        if self.selected_date:
            filter_tags.append(f'日期 {self.selected_date}')
        if self.selected_species:
            sp_label = self.species_filter.currentText().split(' (')[0]
            filter_tags.append(f'鸟种 {sp_label}')
        q_text = self.search.text().strip()
        if q_text:
            filter_tags.append(f'搜索 "{q_text}"')
        tag_str = (' · ' + ' · '.join(filter_tags)) if filter_tags else ''
        full_title = f'{len(visible)} 张照片{tag_str} · {sort_label}'
        self.title.setText(full_title)
        self.title.setToolTip(full_title)

        if visible:
            self.film.setCurrentRow(selected)
            self.film.scrollToItem(self.film.currentItem())
            QTimer.singleShot(0, self.load_visible_icons)
        else:
            self.current = None
            self.load_token += 1
            self.viewer.clear_view()
            self._sync_exposure_controls(None)
            self.info.setText('当前筛选条件下没有匹配的照片')
            self.focus_badge.setText('焦点：—')
            self.focus_badge.setObjectName('badgeNeutral')
            self.focus_badge.style().polish(self.focus_badge)
            self.bird_list.clear()
            if self.is_fullscreen:
                self._update_fullscreen_hud()

    def _update_trash_buttons(self) -> None:
        locked = self.busy or self.analyzing
        in_reject = self.mode == '@reject'
        self.recycle_button.setVisible(in_reject)
        self.recycle_all_button.setVisible(in_reject)
        if in_reject:
            sel_count = sum(1 for p in self.selected_photos() if p.mark == 'reject')
            total_rej = sum(1 for p in self.photos if p.mark == 'reject')
            self.recycle_button.setText(f'移入回收站（所选 {sel_count} 张）')
            self.recycle_button.setEnabled(sel_count > 0 and not locked)
            self.recycle_all_button.setText(f'一键全部移入回收站（共 {total_rej} 张）')
            self.recycle_all_button.setEnabled(total_rej > 0 and not locked)
        if hasattr(self, 'export_picked_button'):
            pick_count = sum(1 for p in self.photos if p.mark == 'pick')
            self.export_picked_button.setText(
                f'导出已保留原片（{pick_count} 张）…' if pick_count > 0 else '导出已保留原片…'
            )
            self.export_picked_button.setEnabled(pick_count > 0 and not locked)

    def load_visible_icons(self) -> None:
        first = max(0, self.film.horizontalScrollBar().value() // 184 - 2)
        last = min(self.film.count(), first + self.film.viewport().width() // 184 + 6)
        wanted = set(range(first, last))
        for row in self.loaded_icons - wanted:
            item = self.film.item(row)
            if item:
                item.setIcon(QIcon())
        for row in wanted - self.loaded_icons:
            item = self.film.item(row)
            thumb = item.data(Qt.ItemDataRole.UserRole + 1) if item else None
            if thumb and Path(thumb).is_file():
                icon = QPixmap(thumb).scaled(
                    150, 100, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                item.setIcon(QIcon(icon))
        self.loaded_icons = wanted

    def select_photo(self, item, previous) -> None:
        if not item:
            return
        zoom = None
        center = None
        if self.keep_zoom.isChecked() and self.viewer.pixmap and not self.viewer.fitted:
            zoom = self.viewer.current_true_zoom()
            center = self.viewer.current_normalized_center()
            self._sticky_zoom = (zoom, center)
        elif self.keep_zoom.isChecked() and self._sticky_zoom is not None and not self.viewer.fitted:
            zoom, center = self._sticky_zoom
        else:
            self._sticky_zoom = None

        sig = item.data(Qt.ItemDataRole.UserRole)
        match = self._photo_by_signature(sig)
        if match is None:
            return
        self.current = match
        self.load_token += 1
        self.full_pending = None
        self._pending_full_args = None
        if self._full_decode_timer.isActive():
            self._full_decode_timer.stop()
        self._pending_ev_render = None
        if self._ev_render_timer.isActive():
            self._ev_render_timer.stop()
        self.viewer.zoom_anchor = None
        if self.roi_button.isChecked():
            self.roi_button.setChecked(False)

        try:
            with Image.open(self.current.preview) as im:
                self.viewer.show_image(im.convert('RGB'), self.current, full=False)
        except OSError as exc:
            self.viewer.clear_view()
            self._sync_exposure_controls(self.current)
            self.update_info()
            self.statusBar().showMessage(f'预览缓存缺失或无法读取：{Path(self.current.path).name} ({exc})')
            return

        self._sync_exposure_controls(self.current)
        self.update_info()
        if self.is_fullscreen:
            self._update_fullscreen_hud()

        if zoom and zoom > 0.05 and self.viewer.pixmap is not None:
            u, v = center if center else (0.5, 0.5)
            sz = self.viewer.pixmap.pixmap().size()
            vp_center = self.viewer.viewport().rect().center()
            self.viewer.apply_zoom(zoom, vp_center, QPointF(u * sz.width(), v * sz.height()))
            self._schedule_full_decode(zoom, center)

    def _style_focus_badge(self, status: str, score: float) -> None:
        if '合焦清晰' in status:
            obj = 'badgeSharp'
        elif '基本合焦' in status:
            obj = 'badgeMid'
        elif '虚焦' in status or '跑焦' in status:
            obj = 'badgeSoft'
        else:
            obj = 'badgeNeutral'
        self.focus_badge.setText(f'焦点：{status} ({score:.1f}分)' if score > 0 else f'焦点：{status}')
        self.focus_badge.setObjectName(obj)
        self.focus_badge.style().unpolish(self.focus_badge)
        self.focus_badge.style().polish(self.focus_badge)

    def update_info(self) -> None:
        p = self.current
        if not p:
            return
        exif = p.exif if isinstance(p.exif, dict) else {}
        specs = ' · '.join(
            x for x in (
                exif.get('aperture', ''),
                f'{exif["shutter"]}s' if exif.get('shutter') else '',
                f'ISO {exif["iso"]}' if exif.get('iso') else '',
                f'{exif["focal_mm"]:.0f}mm' if exif.get('focal_mm') else '',
            )
            if x
        )
        cam_line = ' '.join(x for x in (exif.get('body', ''), exif.get('lens', '')) if x) or p.camera.replace('|', ' ').strip()
        af = exif.get('af_point')
        af_line = f'拍摄焦点：{af.get("source", "已读取")} ({af["u"]:.2f}, {af["v"]:.2f})' if isinstance(af, dict) and 'u' in af else ''
        ev_line = f'预览曝光：{_format_ev(p.exposure_ev)}（未改动原件）' if abs(p.exposure_ev) >= 1e-3 else ''
        focus_mode_line = f'默认焦点：{FOCUS_MODE_SHORT.get(self.focus_mode, self.focus_mode)}'

        info_lines = [
            f'{Path(p.path).name}  ({p.width} × {p.height})',
            f'{datetime.fromtimestamp(p.timestamp):%Y-%m-%d %H:%M:%S} · {p.time_source}',
        ]
        if cam_line:
            info_lines.append(cam_line)
        if specs:
            info_lines.append(specs)
        info_lines.append(f'焦点 {p.score:.1f}/100 ({p.focus_status}) · 细节 {p.sharpness:.1f} · 曝光 {p.exposure:.1f}%')
        if p.score_source:
            info_lines.append(p.score_source)
        if af_line:
            info_lines.append(af_line)
        if ev_line:
            info_lines.append(ev_line)
        info_lines.append(f'状态：{p.ai_status}')
        info_lines.append(f'{focus_mode_line} · 解码：{p.decode_source or "预览"}')
        info_lines.append(f'地点：{format_location(p.location)}')
        self.info.setText('\n'.join(info_lines))
        self._style_focus_badge(p.focus_status, p.score)
        self.af_jump_button.setEnabled(isinstance(af, dict) and 'u' in af)

        self.bird_list.blockSignals(True)
        self.bird_list.clear()
        photo_realm = location_to_species_realm(p.location)
        has_loc_realm = bool(self.use_regional_prior and photo_realm)
        for n, subj in enumerate(p.birds, 1):
            bg_c = subj.get('bg_contrast')
            bg_str = f' · 焦外对比 {bg_c:.1f}x' if isinstance(bg_c, (int, float)) and bg_c != 1.0 else ''
            fusion_state = str(subj.get('af_fusion_state', ''))
            if fusion_state.startswith('linked_'):
                af_tag = ' ◎智能联动'
            elif subj.get('is_camera_af_target'):
                af_tag = ' ◎相机焦点'
            else:
                af_tag = ''
            manual_tag = ' ✓人工指定' if subj.get('manual_species') else ''
            lines = [
                f'{n}. {subj.get("species", "主体")} · {subj.get("score", 0.0):.1f}分{af_tag}{manual_tag}',
                f'{subj.get("focus_status", "待评估")}{bg_str}',
            ]
            for c in subj.get('candidates', []):
                sci = f' ({c["scientific"]})' if c.get('scientific') else ''
                if c.get('regional_source') == 'eBird':
                    reg_tag = ' ★eBird本地'
                elif c.get('regional_boost'):
                    reg_tag = ' ★本地'
                elif has_loc_realm or c.get('non_local_suspect'):
                    reg_tag = ' [疑似·非本地]'
                else:
                    reg_tag = ''
                if c.get('manual_selected'):
                    conf_str = '人工指定'
                else:
                    conf = float(c.get('confidence', 0.0))
                    conf_str = f'{conf:.1%}' if 0.0 < conf < 0.01 else f'{conf:.0%}'
                lines.append(f'  • {c["name"]}{sci}  {conf_str}{reg_tag}')
            self.bird_list.addItem('\n'.join(lines))
        if 0 <= self.viewer.highlighted_subject < self.bird_list.count():
            self.bird_list.setCurrentRow(self.viewer.highlighted_subject)
        self.bird_list.blockSignals(False)
        if hasattr(self, 'choose_species_button'):
            has_bird_subj = any(
                isinstance(b, dict) and b.get('category', 'bird') == 'bird'
                for b in p.birds
            )
            self.choose_species_button.setEnabled(has_bird_subj and not (self.busy or self.analyzing))

        if self.is_fullscreen:
            self._update_fullscreen_hud()

    def _schedule_full_decode(self, factor: float, center: tuple[float, float] | None = None) -> None:
        self._pending_full_args = (factor, center)
        self._full_decode_timer.start()

    def _run_debounced_full_decode(self) -> None:
        args = self._pending_full_args
        self._pending_full_args = None
        if args is None or not self.current or self._close_after_cancel or self.viewer.full:
            return
        factor, center = args
        self.load_full(factor, center)

    def load_full(self, factor: float, center: tuple[float, float] | None = None) -> None:
        if not self.current or self._close_after_cancel:
            return
        self._pending_full_args = None
        if self._full_decode_timer.isActive():
            self._full_decode_timer.stop()
        token = self.load_token
        photo = self.current
        if self.full_pending and self.full_pending[0] == token:
            self.full_pending = (token, factor, center)
            return
        self.full_pending = (token, factor, center)
        ev_snapshot = float(photo.exposure_ev)
        match_raw = bool(self.match_raw_preview) and (Path(photo.path).suffix.lower() in RAW_EXTENSIONS)
        self.statusBar().showMessage('正在后台解码完整分辨率…')

        def work(_progress):
            # Abort immediately if user already flipped away or closed the window before queued decode started
            if token != self.load_token or self._close_after_cancel:
                return None
            options = _supported_kwargs(read_image, match_preview=True) if match_raw else {}
            try:
                image = read_image(Path(photo.path), full=True, **options)
            except Exception:
                if token != self.load_token or self._close_after_cancel:
                    return None
                raise
            if token != self.load_token or self._close_after_cancel:
                image.close()
                return None
            decode_src = image.info.get('decode_source', photo.decode_source)
            fw, fh = image.width, image.height
            rgb = image if image.mode == 'RGB' else image.convert('RGB')
            if rgb is not image:
                image.close()
            try:
                if abs(ev_snapshot) >= 1e-3:
                    adjusted = apply_exposure_ev(rgb, ev_snapshot)
                    try:
                        qimg = pil_to_qimage(adjusted)
                    finally:
                        adjusted.close()
                else:
                    qimg = pil_to_qimage(rgb)
            except Exception:
                rgb.close()
                raise
            if token != self.load_token or self._close_after_cancel:
                rgb.close()
                return None
            return rgb, qimg, ev_snapshot, decode_src, fw, fh

        def done(payload):
            if payload is None:
                if self.full_pending and self.full_pending[0] == token:
                    self.full_pending = None
                return
            image, qimg, ev_used, decode_src, fw, fh = payload
            taken = False
            try:
                if (
                    not self._close_after_cancel
                    and token == self.load_token
                    and self.current
                    and self.current.signature == photo.signature
                ):
                    photo.decode_source = decode_src
                    photo.width, photo.height = fw, fh
                    self.viewer.swap_full_image(
                        image,
                        photo,
                        prebuilt_qimage=qimg,
                        prebuilt_ev=ev_used,
                        take_ownership=True,
                    )
                    taken = True
                    self.update_info()
                    self.full_pending = None
                    self.statusBar().showMessage(
                        f'{photo.decode_source} {fw} × {fh} · 滚轮围绕鼠标缩放（最大 200%）/ 左键拖动'
                    )
            finally:
                if not taken:
                    image.close()

        job = self.run_job(work, done, kind='bg_decode')
        job.signals.finished.connect(
            lambda t=token: setattr(self, 'full_pending', None)
            if (self.full_pending and self.full_pending[0] == t)
            else None
        )

    def focus_bird(self, row: int) -> None:
        if self.current and 0 <= row < len(self.current.birds):
            self.viewer.focus_bird(self.current.birds[row], index=row)

    def _on_viewer_subject_clicked(self, index: int) -> None:
        """Jump & scroll the right-hand bird list directly to the clicked bird box on the image."""
        if not self.current or not (0 <= index < len(self.current.birds)):
            return
        self.viewer.highlighted_subject = index
        self.viewer.redraw_overlays()
        if 0 <= index < self.bird_list.count():
            self.bird_list.blockSignals(True)
            self.bird_list.setCurrentRow(index)
            item = self.bird_list.item(index)
            if item is not None:
                self.bird_list.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            self.bird_list.blockSignals(False)
        subj = self.current.birds[index]
        sp = str(subj.get('species', f'主体 #{index + 1}'))
        self.statusBar().showMessage(f'已定位至鸟种列表第 {index + 1} 项：{sp}（双击或点击「选择备选鸟种…」可手动修正）')

    def _toggle_roi_mode(self, checked: bool) -> None:
        if checked and not self.current:
            self.roi_button.setChecked(False)
            return
        self.viewer.set_roi_mode(checked)
        if checked:
            self.statusBar().showMessage('框选测焦模式：在照片上拖动一个矩形框，立即在原图 1:1 评估该区域焦点锐度')

    def _evaluate_manual_roi(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.roi_button.setChecked(False)
        if not self.current or self.busy or self.analyzing:
            return
        photo = self.current

        def work(progress):
            progress.emit(250, 1000, '正在原图 1:1 评估手动框选区域焦点…')
            full = read_image(Path(photo.path), full=True)
            try:
                pw = photo.preview_width or 1
                ph = photo.preview_height or 1
                if pw <= 1 or ph <= 1:
                    with Image.open(photo.preview) as pi:
                        pw, ph = pi.size
                sx, sy = full.width / float(pw), full.height / float(ph)
                bounds = (
                    max(0, int(x1 * sx)),
                    max(0, int(y1 * sy)),
                    min(full.width, math.ceil(x2 * sx)),
                    min(full.height, math.ceil(y2 * sy)),
                )
                crop = full.crop(bounds)
                photo_iso = photo.exif.get('iso') if isinstance(photo.exif, dict) else None
                try:
                    metrics = assess_subject_focus(
                        crop,
                        polygon=None,
                        context_image=full,
                        context_box=bounds,
                        iso=photo_iso,
                    )
                finally:
                    crop.close()
                decode_src = full.info.get('decode_source', photo.decode_source)
                fw, fh = full.width, full.height
            finally:
                full.close()

            progress.emit(1000, 1000, '手动测焦完成')
            fp = metrics.get('focus_point')
            preview_fp = [round((bounds[0] + fp[0]) / sx, 1), round((bounds[1] + fp[1]) / sy, 1)] if fp else None
            regime_tag = ' · 高ISO抗噪' if metrics.get('focus_regime') == 'high_iso' else ''
            subj = {
                'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                'confidence': 1.0,
                'category': 'manual',
                'category_label': '手动对焦测焦区',
                'species': '手动框选主体',
                'candidates': [],
                **metrics,
                'focus_point': preview_fp,
                'focus_method': f'原图 1:1 手动框选测焦{regime_tag}',
            }
            return photo.signature, subj, decode_src, fw, fh

        def done(result):
            sig, subj, decode_src, fw, fh = result
            target = next((p for p in self.photos if p.signature == sig), None)
            if not target:
                return
            target.decode_source = decode_src
            target.width, target.height = fw, fh
            target.birds.append(subj)
            agg = aggregate_subject_scores(target.birds, policy=self.multi_bird_policy)
            target.sharpness = agg['sharpness']
            target.exposure = agg['exposure']
            target.score = agg['score']
            target.focus_status = agg['focus_status']
            target.score_source = '原图 1:1 手动框选焦点评估'
            target.ai_status = f'手动测焦 · {subj["focus_status"]}'
            self.persist([target])
            if self.current is not None and self.current.signature == sig:
                self.viewer.redraw_overlays()
                self.update_info()
            self.statusBar().showMessage(
                f'手动测焦完成：{subj["focus_status"]} ({subj["score"]:.1f} 分，峰值锐度 {subj["peak_sharpness"]:.1f})'
            )

        self.run_job(work, done, blocking=True)

    def set_location_for_targets(
        self,
        targets: list[Photo],
        location: dict[str, Any],
        *,
        scope_label: str = '',
    ) -> dict[str, int]:
        """Assign location to targets and instantly re-rank already-recognized birds with ZERO model invocation."""
        if not targets:
            return {'updated': 0, 'reranked': 0, 'legacy_updated': 0}

        norm_loc = normalize_location(location)
        local_species: set[str] | None = None
        ebird_key = str((self.api_config or {}).get('ebird_api_key', '') or '').strip()
        if ebird_key and self.use_regional_prior:
            try:
                local_species = fetch_ebird_local_species(
                    ebird_key, norm_loc, cache_dir=self.library.cache, timeout=3.5
                )
            except Exception:
                local_species = None

        total_reranked = 0
        total_legacy = 0
        affected_groups: set[str] = set()
        for photo in targets:
            stats = rerank_photo_for_location(
                photo,
                location,
                use_regional_prior=self.use_regional_prior,
                local_species=local_species,
            )
            total_reranked += stats['reranked']
            total_legacy += stats['legacy_updated']
            if photo.group:
                affected_groups.add(photo.group)

        self.persist(targets)
        for photo in targets:
            self._update_film_item_text(photo)
        for gid in affected_groups:
            self._update_group_sidebar_label(gid)
        self._rebuild_species_filter_and_completer()
        if self.current is not None and any(p.signature == self.current.signature for p in targets):
            self.viewer.redraw_overlays()
        self.update_info()

        loc_text = format_location(norm_loc)
        prefix = f'已将{scope_label} {len(targets)} 张照片拍摄地点设为「{loc_text}」（未改写原件）'
        if total_reranked > 0 and total_legacy > 0:
            msg = f'{prefix} · 已即时重排 {total_reranked} 只鸟种（免重跑模型），另 {total_legacy} 只旧记录已刷新本地标记'
        elif total_reranked > 0:
            msg = f'{prefix} · 已即时重排 {total_reranked} 只已识别鸟种（无需重新调用模型）'
        elif total_legacy > 0:
            msg = f'{prefix} · 已刷新 {total_legacy} 只旧记录本地标记（旧缓存无原始特征，如需重算候选种可重新识别）'
        else:
            msg = prefix
        self.statusBar().showMessage(msg)
        return {'updated': len(targets), 'reranked': total_reranked, 'legacy_updated': total_legacy}

    def open_set_location_dialog(
        self,
        default_scope: str = 'selected',
        anchor_photo: Photo | None = None,
    ) -> None:
        if self.busy or self.analyzing:
            return
        if not self.photos:
            self.statusBar().showMessage('请先导入照片')
            return

        anchor = anchor_photo or self.current or (self.selected_photos()[0] if self.selected_photos() else None)
        selected_targets = self.selected_photos() or ([anchor] if anchor else [])
        group_targets = (
            [p for p in self.photos if p.group == anchor.group]
            if (anchor is not None and anchor.group)
            else []
        )
        day_str = self.current_date_key(anchor)
        day_targets = self.photos_on_date(day_str) if day_str else []
        visible_targets = self.visible_photos()

        initial_loc = (
            anchor.location
            if (anchor is not None and (anchor.location.get('region', '未指定') != '未指定' or anchor.location.get('place')))
            else self.location
        )
        dialog = SetLocationDialog(
            self,
            initial_loc,
            selected_count=len(selected_targets),
            group_count=len(group_targets),
            same_day_date=day_str,
            same_day_count=len(day_targets),
            visible_count=len(visible_targets),
            default_scope=default_scope,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        chosen_loc = dialog.location_payload()
        scope = dialog.selected_scope()
        if dialog.should_save_default():
            self.location = dict(chosen_loc)
            self.save_preferences()

        if scope == 'same_day':
            self.set_location_for_targets(day_targets, chosen_loc, scope_label=f'{day_str} 当天全部')
        elif scope == 'group':
            self.set_location_for_targets(group_targets, chosen_loc, scope_label='当前组全部')
        elif scope == 'visible':
            self.set_location_for_targets(visible_targets, chosen_loc, scope_label='当前视图全部')
        else:
            self.set_location_for_targets(selected_targets, chosen_loc, scope_label='所选')

    def apply_location(self) -> None:
        if self.busy or self.analyzing:
            return
        targets = self.selected_photos()
        if not targets:
            return
        self.set_location_for_targets(targets, self.location, scope_label='所选')

    def _resolve_target_bird_row(self, row: int | None = None) -> int:
        if not self.current or not self.current.birds:
            return -1
        idx = self.bird_list.currentRow() if row is None else int(row)
        if 0 <= idx < len(self.current.birds):
            return idx
        # Convenience: when user clicks "选择备选鸟种…" without clicking a row first, pick the first bird!
        for i, subj in enumerate(self.current.birds):
            if isinstance(subj, dict) and subj.get('category', 'bird') == 'bird':
                return i
        return 0

    def apply_manual_species(
        self,
        photo: Photo,
        index: int,
        species_info: dict[str, Any],
    ) -> bool:
        """Manually assign/override a detected bird's species, keeping AI candidates intact for future reference."""
        if not (0 <= index < len(photo.birds)):
            return False
        subj = photo.birds[index]
        if not isinstance(subj, dict):
            return False

        sci = str(species_info.get('scientific') or '').strip()
        raw_name = str(species_info.get('name') or '').strip()
        info = bilingual(sci or raw_name) if (not raw_name or not species_info.get('name_en')) else species_info
        final_sci = sci or str(info.get('scientific') or '').strip()
        final_name = str(species_info.get('name') or info.get('name') or raw_name or '未知 / Unknown')
        realm = location_to_species_realm(photo.location)
        is_local = (
            bool(species_info['regional_boost'])
            if 'regional_boost' in species_info and not realm
            else (is_species_in_realm(final_sci, realm) if (self.use_regional_prior and realm and final_sci) else False)
        )
        reg_src = str(species_info.get('regional_source') or ('IOC' if is_local else ''))

        chosen_entry: dict[str, Any] = {
            'name': final_name,
            'name_zh': str(species_info.get('name_zh') or info.get('name_zh') or ''),
            'name_en': str(species_info.get('name_en') or info.get('name_en') or ''),
            'scientific': final_sci,
            'confidence': float(species_info.get('confidence', 1.0) or 1.0),
            'score_type': str(species_info.get('score_type') or 'manual'),
            'uncalibrated': False,
            'regional_boost': is_local,
            'regional_source': reg_src if is_local else '',
            'manual_selected': True,
        }

        existing = [
            {**c, 'manual_selected': False}
            for c in (subj.get('candidates') or [])
            if isinstance(c, dict)
            and (str(c.get('scientific') or c.get('name') or '').strip().casefold() != (final_sci or final_name).casefold())
        ]
        subj['candidates'] = [chosen_entry] + existing[:4]
        subj['species'] = final_name
        subj['manual_species'] = True

        self.persist([photo])
        self._update_film_item_text(photo)
        self._update_group_sidebar_label(photo.group)
        self._rebuild_species_filter_and_completer()
        if self.current and self.current.signature == photo.signature:
            self.viewer.highlighted_subject = index
            self.viewer.redraw_overlays()
            self.update_info()
        self.statusBar().showMessage(f'已手动指定主体 #{index + 1} 为：{final_name}（已保存至本地目录库）')
        return True

    def restore_auto_species(self, photo: Photo, index: int) -> bool:
        """Clear manual species override on ``photo.birds[index]`` and restore AI + location ranking."""
        if not (0 <= index < len(photo.birds)):
            return False
        subj = photo.birds[index]
        if not isinstance(subj, dict):
            return False
        subj.pop('manual_species', None)
        cands = subj.get('candidates')
        if isinstance(cands, list):
            for c in cands:
                if isinstance(c, dict):
                    c.pop('manual_selected', None)
        rerank_photo_for_location(
            photo,
            photo.location,
            use_regional_prior=self.use_regional_prior,
        )
        # Fallback if bird had neither raw_logits_cache nor candidates
        if not subj.get('candidates'):
            subj['species'] = '待确认 / Uncertain'
        else:
            realm = location_to_species_realm(photo.location)
            subj['species'] = _decide_species_label(
                subj['candidates'],
                has_location=bool(self.use_regional_prior and realm),
            )

        self.persist([photo])
        self._update_film_item_text(photo)
        self._update_group_sidebar_label(photo.group)
        self._rebuild_species_filter_and_completer()
        if self.current and self.current.signature == photo.signature:
            self.viewer.highlighted_subject = index
            self.viewer.redraw_overlays()
            self.update_info()
        self.statusBar().showMessage(f'已恢复主体 #{index + 1} 的 AI 自动鸟种判定：{subj.get("species", "")}')
        return True

    def open_species_picker(self, row: int | None = None) -> None:
        if self.busy or self.analyzing or not self.current:
            return
        idx = self._resolve_target_bird_row(row)
        if not (0 <= idx < len(self.current.birds)):
            self.statusBar().showMessage('当前照片暂无可指定鸟种的主体')
            return
        subj = self.current.birds[idx]
        if subj.get('category', 'bird') != 'bird':
            self.statusBar().showMessage('仅支持为鸟类主体手动指定或切换鸟种')
            return

        dlg = SpeciesPickerDialog(
            self,
            subj,
            subject_index=idx,
            location=self.current.location,
            use_regional_prior=self.use_regional_prior,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.should_restore_auto():
            self.restore_auto_species(self.current, idx)
            return
        chosen = dlg.selected_species()
        if chosen:
            self.apply_manual_species(self.current, idx, chosen)

    def _build_bird_list_context_menu(self, photo: Photo, row: int) -> QMenu:
        menu = QMenu(self)
        subj = photo.birds[row]
        is_bird = subj.get('category', 'bird') == 'bird'
        photo_realm = location_to_species_realm(photo.location)
        has_loc_realm = bool(self.use_regional_prior and photo_realm)

        if is_bird:
            cands = subj.get('candidates') or []
            if cands:
                for cand in cands:
                    if not isinstance(cand, dict):
                        continue
                    if cand.get('regional_boost'):
                        tag = ' ★本地'
                    elif has_loc_realm or cand.get('non_local_suspect'):
                        tag = ' [疑似·非本地]'
                    else:
                        tag = ''
                    conf = float(cand.get('confidence', 0.0) or 0.0)
                    conf_str = '人工' if cand.get('manual_selected') else f'{conf:.0%}'
                    act = menu.addAction(f'选为：{cand.get("name", "")} ({conf_str}{tag})')
                    act.triggered.connect(
                        lambda _=False, p=photo, idx=row, c=dict(cand): self.apply_manual_species(p, idx, c)
                    )
                menu.addSeparator()
            act_pick = menu.addAction('搜索 / 选择更多备选鸟种…')
            act_pick.triggered.connect(lambda _=False, idx=row: self.open_species_picker(idx))
            if subj.get('manual_species'):
                act_reset = menu.addAction('恢复 AI 自动鸟种判定')
                act_reset.triggered.connect(lambda _=False, p=photo, idx=row: self.restore_auto_species(p, idx))
            menu.addSeparator()

        act_zoom = menu.addAction('放大对准此主体')
        act_zoom.triggered.connect(lambda _=False, idx=row: self.focus_bird(idx))
        act_del = menu.addAction('删除此误检框')
        act_del.triggered.connect(lambda _=False, idx=row: (self.bird_list.setCurrentRow(idx), self.remove_bird()))
        return menu

    def _show_bird_list_context_menu(self, pos) -> None:
        if self.busy or self.analyzing or not self.current:
            return
        item = self.bird_list.itemAt(pos)
        if item is None:
            return
        row = self.bird_list.row(item)
        if not (0 <= row < len(self.current.birds)):
            return
        self.bird_list.blockSignals(True)
        self.bird_list.setCurrentRow(row)
        self.bird_list.blockSignals(False)
        menu = self._build_bird_list_context_menu(self.current, row)
        menu.exec(self.bird_list.viewport().mapToGlobal(pos))

    def remove_bird(self) -> None:
        if self.busy or self.analyzing or not self.current:
            return
        row = self.bird_list.currentRow()
        if not 0 <= row < len(self.current.birds):
            return
        p = self.current
        del p.birds[row]
        if p.birds:
            agg = aggregate_subject_scores(p.birds, policy=self.multi_bird_policy)
            p.sharpness, p.exposure, p.score, p.focus_status = (
                agg['sharpness'],
                agg['exposure'],
                agg['score'],
                agg['focus_status'],
            )
        else:
            p.sharpness = p.exposure = p.score = 0.0
            p.focus_status = '待评估'
            p.score_source = '无主体（已人工移除误检）'
        p.ai_status = f'人工复核 · {len(p.birds)} 个主体'
        self.persist([p])
        self.viewer.redraw_overlays()
        self.update_info()
        self._update_film_item_text(p)
        self._rebuild_species_filter_and_completer()

    def _update_film_item_text(self, photo: Photo) -> None:
        row = self._film_row_by_sig.get(photo.signature)
        if row is not None and 0 <= row < self.film.count():
            it = self.film.item(row)
            if it and it.data(Qt.ItemDataRole.UserRole) == photo.signature:
                it.setText(self._film_item_text(photo))
                return
        for i in range(self.film.count()):
            it = self.film.item(i)
            if it and it.data(Qt.ItemDataRole.UserRole) == photo.signature:
                self._film_row_by_sig[photo.signature] = i
                it.setText(self._film_item_text(photo))
                break

    def selected_photos(self) -> list[Photo]:
        ids = {i.data(Qt.ItemDataRole.UserRole) for i in self.film.selectedItems()}
        return [p for p in self.photos if p.signature in ids]

    def mark(self, mark: str) -> None:
        # Allowed even while background AI recognition is streaming results!
        if self.busy:
            return
        selected = self.selected_photos()
        if not selected:
            return
        row = self.film.currentRow()
        for p in selected:
            p.mark = mark
        self._persist_edits(selected)

        if self.mode in ('@pick', '@reject', '@unmarked'):
            self.refresh_groups(rebuild_filters=False)
            if self.auto_advance.isChecked() and len(selected) == 1 and self.film.count() > 0:
                self.film.setCurrentRow(min(row, self.film.count() - 1))
        else:
            base = self._base_filtered_photos()
            self.groups.item(1).setText(f'✓ 已保留    {sum(p.mark == "pick" for p in base)}')
            self.groups.item(2).setText(f'× 待删除    {sum(p.mark == "reject" for p in base)}')
            self.groups.item(3).setText(f'○ 未标记    {sum(not p.mark for p in base)}')
            by_id = {p.signature: p for p in selected}
            for item in self.film.selectedItems():
                p = by_id.get(item.data(Qt.ItemDataRole.UserRole))
                if p is not None:
                    item.setText(self._film_item_text(p))
            if self.auto_advance.isChecked() and len(selected) == 1 and self.film.count() > 0:
                self.film.setCurrentRow(min(row + 1, self.film.count() - 1))
        self._update_trash_buttons()
        if self.is_fullscreen:
            self._update_fullscreen_hud()

    def move(self, step: int) -> None:
        if self.film.count():
            self.film.setCurrentRow(max(0, min(self.film.count() - 1, self.film.currentRow() + step)))

    def _group_snapshots(
        self,
        photos: list[Photo],
        grouping: tuple,
        preserve_existing: bool,
        *,
        cancellable: bool = True,
    ) -> None:
        old_groups = {p.signature: p.group for p in photos if p.group} if preserve_existing else {}
        group_photos(photos, *grouping, is_cancelled=(lambda: self.cancelled) if cancellable else None)
        if old_groups:
            retained: dict[str, set[str]] = {}
            for p in photos:
                if p.signature in old_groups:
                    retained.setdefault(p.group, set()).add(old_groups[p.signature])
            for p in photos:
                if p.signature in old_groups:
                    p.group = old_groups[p.signature]
                elif len(retained.get(p.group, ())) == 1:
                    p.group = next(iter(retained[p.group]))

    def _apply_groups(self, snapshots: list[Photo]) -> None:
        for snapshot in snapshots:
            p = self._photo_by_sig.get(snapshot.signature)
            if p and p.group != snapshot.group:
                p.group = snapshot.group
                self._dirty_sigs.add(p.signature)
        self._flush_dirty_async()

    def regroup(self, *, preserve_existing: bool = False) -> None:
        if self.busy or self.analyzing or not self.photos:
            return
        snapshots = [replace(p) for p in self.photos]
        grouping = (self.gap * 60, self.distance, self.burst_gap)

        def work(progress):
            progress.emit(0, 1, f'正在为 {len(snapshots)} 张照片分组…')
            self._group_snapshots(snapshots, grouping, preserve_existing)
            return snapshots

        def done(result):
            self._apply_groups(result)
            self.refresh_groups()
            self.statusBar().showMessage('分组完成')

        self.run_job(work, done, blocking=True)

    def merge(self) -> None:
        if self.busy or self.analyzing:
            return
        selected = self.selected_photos()
        if len(selected) < 2:
            return
        gid = 'manual-' + selected[0].signature[:12]
        for p in selected:
            p.group = gid
        self.persist(selected)
        self.refresh_groups()

    def split_selected(self) -> None:
        if self.busy or self.analyzing:
            return
        selected = self.selected_photos()
        if not selected:
            return
        for p in selected:
            p.group = 'single-' + p.signature[:12]
        self.persist(selected)
        self.refresh_groups()

    def _apply_live_photo_result(self, new: Photo) -> None:
        """Stream an individual photo's completed analysis into UI with ZERO GUI-thread disk I/O."""
        target = self._photo_by_signature(new.signature)
        if target is None:
            return
        # Update ONLY recognition/focus fields; preserve user's live mark, group, and exposure_ev!
        target.birds = new.birds
        target.ai_status = new.ai_status
        target.location = new.location
        target.decode_source = new.decode_source
        target.width, target.height = new.width, new.height
        target.sharpness = new.sharpness
        target.exposure = new.exposure
        target.score = new.score
        target.focus_status = new.focus_status
        target.score_source = new.score_source

        self._update_film_item_text(target)
        self._schedule_group_label_update(target.group)
        if self.current and self.current.signature == target.signature:
            self.viewer.redraw_overlays()
            self.update_info()

    def quick_focus_selected(self, use_camera_af: bool | None = None) -> None:
        """Pure-CV / camera-AF focus evaluation with streaming live results and 0.1% progress."""
        if self.busy or self.analyzing:
            return
        targets = self.selected_photos() or self.visible_photos()
        if not targets:
            self.statusBar().showMessage('请先导入或选择照片')
            return
        use_af = (self.focus_mode == 'camera_af') if use_camera_af is None else bool(use_camera_af)

        def work(progress, item_done):
            results: list[Photo] = []
            errors: list[str] = []
            total = max(1, len(targets))
            for n, p in enumerate(targets):
                if self.cancelled:
                    break
                name = Path(p.path).name
                progress.emit(int(round(((n + 0.25) / total) * 1000)), 1000, f'主体测焦 {n + 1}/{total} · {name}')
                copy = replace(p)
                try:
                    analyze_non_bird_focus(copy, use_camera_af=use_af)
                    self.library.save_analysis_fields(copy)
                    results.append(copy)
                    item_done.emit(copy)
                except InterruptedError:
                    break
                except Exception as exc:
                    errors.append(f'{name}: {exc}')
                progress.emit(int(round(((n + 1) / total) * 1000)), 1000, f'已完成 {n + 1}/{total} · {name}')
            return results, errors

        def done(result):
            results, errors = result
            self._flush_pending_group_labels()
            self._flush_dirty()
            if not self._close_after_cancel:
                self.refresh_groups()
                if self.cancelled:
                    self.statusBar().showMessage(f'主体测焦已停止（已完成 {len(results)} 张）')
                else:
                    self.statusBar().showMessage(f'主体测焦完成 {len(results)} 张，失败 {len(errors)} 张')
                if errors:
                    self.error('\n'.join(errors[:20]))

        self.run_job(work, done, item_done=self._apply_live_photo_result, analyzing=True)

    def _extract_analyze_plan(self, dialog: AnalyzeConfirmDialog) -> dict[str, Any]:
        chosen_loc = dialog.selected_location()
        chosen_focus_mode = dialog.selected_focus_mode()
        focus_only = dialog.is_focus_only() if hasattr(dialog, 'is_focus_only') else False
        override_loc = dialog.should_override_photo_location()
        save_def_loc = dialog.should_save_default_location()
        save_def_focus = dialog.should_save_default_focus()

        if save_def_loc:
            self.location = dict(chosen_loc)
        if save_def_focus:
            self.set_focus_mode(chosen_focus_mode, persist=False)
        if save_def_loc or save_def_focus:
            self.save_preferences()

        return {
            'location': dict(chosen_loc),
            'focus_mode': chosen_focus_mode,
            'override_loc': bool(override_loc),
            'focus_only': bool(focus_only),
        }

    def analyze(
        self,
        scope: str = 'selected',
        *,
        focus_only: bool = False,
        date_str: str | None = None,
    ) -> None:
        if not self.photos or self.busy or self.analyzing:
            return
        day_label = ''
        if scope == 'visible':
            targets = self.visible_photos()
        elif scope == 'group':
            if self.current and self.current.group:
                targets = [p for p in self.photos if p.group == self.current.group]
            else:
                targets = self.visible_photos()
        elif scope == 'same_day':
            day_label = date_str or self.current_date_key()
            targets = self.photos_on_date(day_label) if day_label else []
        elif scope == 'unanalyzed':
            if focus_only:
                targets = [p for p in self.visible_photos() if p.ai_status == '未分析']
            else:
                targets = [
                    p for p in self.visible_photos()
                    if p.ai_status == '未分析' or '仅测焦' in p.ai_status
                ]
        else:
            targets = self.selected_photos()

        if not targets:
            self.statusBar().showMessage('当前范围内没有需要识别的照片')
            return

        scope_desc = {
            'selected': '明确选中的',
            'group': '当前连拍组内的',
            'same_day': f' {day_label} 当天全部' if day_label else '同一天全部',
            'unanalyzed': '尚未分析/未辨种的',
            'visible': '当前视图全部',
        }.get(scope, '选中的')

        dialog = AnalyzeConfirmDialog(self, scope_desc, len(targets), default_focus_only=focus_only)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        plan = self._extract_analyze_plan(dialog)
        self._start_analyze_targets(targets, plan)

    def _start_analyze_targets(self, targets: list[Photo], plan: dict[str, Any]) -> None:
        if not targets:
            return
        chosen_loc = dict(plan.get('location') or self.location)
        chosen_focus_mode = normalize_focus_mode(plan.get('focus_mode') or self.focus_mode)
        override_loc = bool(plan.get('override_loc', False))
        focus_only = bool(plan.get('focus_only', False))

        expected_full_sig = self._engine_signature()
        expected_det_sig = self._engine_detector_signature()
        cur_det_sig = getattr(self, '_engine_det_sig', None)

        if self.engine is not None:
            if focus_only:
                if cur_det_sig is not None and cur_det_sig != expected_det_sig:
                    self._release_engine()
            else:
                if self._engine_sig is not None and self._engine_sig != expected_full_sig:
                    self._release_engine()
        if self.engine is not None:
            self._sync_engine_options(focus_mode=chosen_focus_mode)

        def work(progress, item_done):
            self.configure_model_cache()
            from ..birdid import BirdAnalysisEngine

            need_init = self.engine is None
            need_upgrade_cls = (
                (not need_init)
                and (not focus_only)
                and (not getattr(self.engine, 'classifier_loaded', True))
                and hasattr(self.engine, 'ensure_classifier_loaded')
            )
            init_weight = 150 if (need_init or need_upgrade_cls) else 0
            photo_span = 1000 - init_weight
            cancel_check = lambda: self.cancelled

            def _init_progress(cur: int, tot: int, msg: str) -> None:
                frac = float(cur) / float(max(1, tot))
                val = int(round(10 + frac * max(1, init_weight - 10)))
                progress.emit(min(init_weight, max(5, val)), 1000, msg)

            try:
                if need_init:
                    init_msg = (
                        '首次加载目标检测模型（极速测焦模式，跳过 BioCLIP 大模型）…'
                        if focus_only
                        else '首次加载检测与鸟种识别模型（加载后将常驻显存/内存）…'
                    )
                    progress.emit(5, 1000, init_msg)
                    detector = self.detector
                    if detector in ('yolo11n.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt', 'yolo11l-seg.pt'):
                        detector = str(self.library.cache / detector)

                    engine_kwargs = dict(
                        detector=detector,
                        classifier=self.classifier,
                        min_area=self.min_bird_area,
                        cache=self.library.cache / 'bioclip',
                        detect_non_bird=self.detect_non_bird,
                        use_regional_prior=self.use_regional_prior,
                        multi_bird_policy=self.multi_bird_policy,
                        focus_mode=chosen_focus_mode,
                        api_config=self.api_config,
                        progress=_init_progress,
                    )
                    if focus_only:
                        engine_kwargs['load_classifier'] = False
                    self.engine = BirdAnalysisEngine(
                        **_supported_kwargs(BirdAnalysisEngine, **engine_kwargs, is_cancelled=cancel_check)
                    )
                    self._engine_sig = expected_full_sig
                    self._engine_det_sig = expected_det_sig
                    ready_verb = '开始极速测焦…' if focus_only else '开始逐张识别…'
                    mode_tag = {
                        'vision_fast': ' · 视觉极速直载',
                        'full_fast': ' · 直载模式',
                        'onnx_opt_cache': ' · ONNX图缓存',
                    }.get(str(getattr(self.engine, 'classifier_load_mode', '') or ''), '')
                    sec_val = getattr(self.engine, 'load_seconds', None)
                    sec_tag = f' · {sec_val:.1f}s' if isinstance(sec_val, (int, float)) and sec_val > 0 else ''
                    progress.emit(
                        init_weight,
                        1000,
                        f'模型已加载并常驻 ({self.engine.device}{sec_tag}{mode_tag})，{ready_verb}',
                    )
                elif need_upgrade_cls:
                    progress.emit(5, 1000, '复用已常驻检测模型，按需补加载鸟种分类模型…')
                    load = self.engine.ensure_classifier_loaded
                    load(**_supported_kwargs(load, progress=_init_progress, is_cancelled=cancel_check))
                    self._sync_engine_options(focus_mode=chosen_focus_mode)
                    progress.emit(init_weight, 1000, f'分类模型加载完成 ({self.engine.device})，开始逐张识别…')
                else:
                    self._sync_engine_options(focus_mode=chosen_focus_mode)
                    ready_verb = '极速测焦（跳过鸟种模型）…' if focus_only else '开始逐张识别…'
                    progress.emit(1, 1000, f'复用已常驻模型 ({self.engine.device})，{ready_verb}')
            except InterruptedError:
                return [], []

            results: list[Photo] = []
            errors: list[str] = []
            total = max(1, len(targets))
            stage_prefix = '极速测焦' if focus_only else '识别与测焦'
            for n, p in enumerate(targets):
                if self.cancelled:
                    break
                name = Path(p.path).name
                copy = replace(p)
                slice_start = init_weight + (photo_span * n) / total
                slice_width = photo_span / total

                def _sub_progress(
                    frac: float,
                    stage: str,
                    _s=slice_start,
                    _w=slice_width,
                    _idx=n,
                    _nm=name,
                    _pfx=stage_prefix,
                ) -> None:
                    val = int(round(_s + frac * _w))
                    progress.emit(
                        min(1000, max(0, val)),
                        1000,
                        f'{_pfx} {_idx + 1}/{total} · {_nm} · {stage}',
                    )

                try:
                    if (not focus_only) and (
                        override_loc
                        or not copy.location
                        or (
                            copy.location.get('region', '未指定') == '未指定'
                            and not copy.location.get('place')
                        )
                    ):
                        copy.location = dict(chosen_loc)
                    analyze = self.engine.analyze
                    options = _supported_kwargs(
                        analyze,
                        sub_progress=_sub_progress,
                        focus_mode=chosen_focus_mode,
                        classify_species=not focus_only,
                        is_cancelled=cancel_check,
                    )
                    analyze(copy, **options)
                    self.library.save_analysis_fields(copy)
                    results.append(copy)
                    item_done.emit(copy)
                    # Periodically release cached CUDA blocks on laptop GPUs during long sessions
                    if (
                        (n + 1) % 25 == 0
                        and hasattr(self.engine, 'torch')
                        and str(getattr(self.engine, 'device', '')).startswith('cuda')
                    ):
                        try:
                            self.engine.torch.cuda.empty_cache()
                        except Exception:
                            pass
                except InterruptedError:
                    break
                except Exception as exc:
                    errors.append(f'{name}: {exc}')
                done_val = int(round(init_weight + (photo_span * (n + 1)) / total))
                progress.emit(
                    min(1000, done_val),
                    1000,
                    f'已完成 {n + 1}/{total} · {name} · {self.engine.device}',
                )
            if (
                results
                and hasattr(self.engine, 'torch')
                and str(getattr(self.engine, 'device', '')).startswith('cuda')
            ):
                try:
                    self.engine.torch.cuda.empty_cache()
                except Exception:
                    pass
            return results, errors

        def done(res):
            results, errors = res
            self._flush_pending_group_labels()
            self._flush_dirty()
            if not self._close_after_cancel:
                self.refresh_groups()
                done_verb = '极速测焦' if focus_only else '分析'
                if self.cancelled:
                    self.statusBar().showMessage(f'{done_verb}已停止（已完成 {len(results)} 张）')
                else:
                    self.statusBar().showMessage(f'{done_verb}完成 {len(results)} 张，失败 {len(errors)} 张')
                if errors:
                    self.error('\n'.join(errors[:20]))

        self.run_job(work, done, item_done=self._apply_live_photo_result, analyzing=True)

    # ---- Global Screenshot Bird Recognition & System Hotkey ----
    def _build_tray_icon(self) -> QIcon:
        icon = self.windowIcon()
        if not icon.isNull():
            return icon
        pix = QPixmap(32, 32)
        pix.fill(QColor('#121619'))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#c9f28e'))
        painter.drawRoundedRect(3, 3, 26, 26, 7, 7)
        painter.setPen(QColor('#16210e'))
        f = painter.font()
        f.setBold(True)
        f.setPixelSize(16)
        painter.setFont(f)
        painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, 'B')
        painter.end()
        return QIcon(pix)

    def _setup_tray_icon(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        try:
            tray = QSystemTrayIcon(self._build_tray_icon(), self)
            tray.setToolTip(f'BirdCull · 截图识鸟 ({self.screenshot_hotkey})')
            menu = QMenu(self)
            self._tray_snip_action = QAction(f'📷 截图识鸟 ({self.screenshot_hotkey})', self)
            self._tray_snip_action.triggered.connect(lambda: self.start_screenshot_identify(hide_window=True))
            act_show = QAction('显示 BirdCull 主窗口', self)
            act_show.triggered.connect(self._bring_to_front)
            act_quit = QAction('退出 BirdCull', self)
            act_quit.triggered.connect(self.close)
            menu.addAction(self._tray_snip_action)
            menu.addSeparator()
            menu.addAction(act_show)
            menu.addAction(act_quit)
            tray.setContextMenu(menu)
            tray.activated.connect(
                lambda reason: self._bring_to_front()
                if reason == QSystemTrayIcon.ActivationReason.DoubleClick
                else None
            )
            tray.show()
            self._tray_icon = tray
        except Exception:
            self._tray_icon = None

    def _bring_to_front(self) -> None:
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def _apply_screenshot_hotkey(self) -> None:
        if self._screenshot_fallback_shortcut is not None:
            try:
                self._screenshot_fallback_shortcut.setEnabled(False)
                self._screenshot_fallback_shortcut.deleteLater()
            except Exception:
                pass
            self._screenshot_fallback_shortcut = None

        try:
            self._hotkey_manager.register(self.screenshot_hotkey, enabled=self.screenshot_hotkey_enabled)
            self.screenshot_hotkey = self._hotkey_manager.hotkey
        except ValueError:
            self.screenshot_hotkey = DEFAULT_SCREENSHOT_HOTKEY
            self._hotkey_manager.register(self.screenshot_hotkey, enabled=self.screenshot_hotkey_enabled)

        # Avoid double-triggering when Win32 global hotkey is active; bind in-app fallback otherwise.
        if self.screenshot_hotkey_enabled and not self._hotkey_manager.is_global:
            sc = QShortcut(QKeySequence(self.screenshot_hotkey), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(lambda: self.start_screenshot_identify(hide_window=True))
            self._screenshot_fallback_shortcut = sc

        hk_label = self.screenshot_hotkey if self.screenshot_hotkey_enabled else '已停用'
        if hasattr(self, 'screenshot_button'):
            self.screenshot_button.setToolTip(
                f'框选屏幕任意区域即时识别鸟种（默认地址为本地，可改地点与拍摄时间 · 快捷键：{hk_label}）'
            )
        if hasattr(self, 'act_screenshot_id'):
            self.act_screenshot_id.setText(f'📷 全局截图识鸟（{hk_label}）…')
        if self._tray_snip_action is not None:
            self._tray_snip_action.setText(f'📷 截图识鸟 ({hk_label})')
        if self._tray_icon is not None:
            self._tray_icon.setToolTip(f'BirdCull · 截图识鸟 ({hk_label})')

    def _on_global_screenshot_hotkey(self) -> None:
        if self._close_after_cancel:
            return
        self.start_screenshot_identify(hide_window=False)

    def _resolve_screenshot_default_location(self) -> tuple[dict[str, Any], bool]:
        """Return ``(default_local_location, should_auto_ip_refine)`` for screenshot bird ID."""
        configured = normalize_location(self.location)
        if configured.get('region', '未指定') != '未指定' or configured.get('place'):
            return dict(configured), False
        if isinstance(self._cached_local_location, dict):
            cached = normalize_location(self._cached_local_location)
            if cached.get('region', '未指定') != '未指定' or cached.get('place'):
                return dict(cached), False
        return detect_local_location_offline(), True

    def start_screenshot_identify(
        self,
        *,
        hide_window: bool = False,
        injected_pixmap: QPixmap | None = None,
        test_image: Image.Image | None = None,
        auto_ip_refine: bool | None = None,
    ) -> None:
        """Start global/in-app region snipping and identify birds in the captured area."""
        if self.busy or self.analyzing:
            self.statusBar().showMessage('当前正在执行批量任务，请等待完成或停止后再使用截图识鸟。')
            return
        if self._capture_session is not None:
            return

        if test_image is not None:
            self._open_screenshot_dialog(test_image, auto_ip_refine=auto_ip_refine)
            return

        if hide_window and self.isVisible() and not self.isMinimized():
            self._screenshot_hidden_main = True
            self.hide()
            QTimer.singleShot(180, lambda: self._begin_screen_capture(injected_pixmap=injected_pixmap))
        else:
            self._screenshot_hidden_main = False
            self._begin_screen_capture(injected_pixmap=injected_pixmap)

    def _begin_screen_capture(self, *, injected_pixmap: QPixmap | None = None) -> None:
        if self._capture_session is not None:
            return
        session = ScreenCaptureSession(self)
        session.captured.connect(self._on_screenshot_captured)
        session.cancelled.connect(self._on_screenshot_cancelled)
        self._capture_session = session
        ok = session.start(injected_pixmap=injected_pixmap)
        if not ok:
            self._capture_session = None
            self._restore_after_screenshot_hide()
            self.statusBar().showMessage('未能捕获屏幕画面，请检查桌面权限后重试。')

    def _restore_after_screenshot_hide(self) -> None:
        if self._screenshot_hidden_main:
            self._screenshot_hidden_main = False
            self.show()
            self.raise_()
            self.activateWindow()

    def _on_screenshot_cancelled(self) -> None:
        self._capture_session = None
        self._restore_after_screenshot_hide()
        self.statusBar().showMessage('已取消截图识鸟')

    def _on_screenshot_captured(self, crop_image: Image.Image) -> None:
        self._capture_session = None
        self._restore_after_screenshot_hide()
        self._open_screenshot_dialog(crop_image)

    def _open_screenshot_dialog(
        self,
        crop_image: Image.Image,
        *,
        auto_ip_refine: bool | None = None,
    ) -> ScreenshotIdentifyDialog:
        if self._screenshot_dialog is not None:
            try:
                self._screenshot_dialog.close()
            except Exception:
                pass
            self._screenshot_dialog = None

        default_loc, default_auto_ip = self._resolve_screenshot_default_location()
        use_auto_ip = default_auto_ip if auto_ip_refine is None else bool(auto_ip_refine)
        # Keep dialog un-owned (top-level) when BirdCull is minimized/background so Windows displays it cleanly.
        dlg_parent = None if (self.isMinimized() or not self.isVisible()) else self
        dlg = ScreenshotIdentifyDialog(
            dlg_parent,
            crop_image,
            owner=self,
            initial_location=default_loc,
            initial_datetime=datetime.now().replace(microsecond=0),
            auto_ip_refine=use_auto_ip,
        )
        dlg.resnip_requested.connect(lambda: self._resnip_from_dialog(dlg))
        dlg.reidentify_requested.connect(lambda: self._run_screenshot_identify(dlg))
        dlg.finished.connect(lambda _code, d=dlg: self._on_screenshot_dialog_closed(d))
        self._screenshot_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        self._run_screenshot_identify(dlg)
        return dlg

    def _resnip_from_dialog(self, dlg: ScreenshotIdentifyDialog) -> None:
        try:
            dlg.close()
        except Exception:
            pass
        self.start_screenshot_identify(hide_window=True)

    def _on_screenshot_dialog_closed(self, dlg: ScreenshotIdentifyDialog) -> None:
        if self._screenshot_dialog is dlg:
            self._screenshot_dialog = None

    def _run_screenshot_identify(self, dialog: ScreenshotIdentifyDialog) -> None:
        if self.busy or self.analyzing:
            dialog.set_error('主窗口正在执行其他任务，请等待完成后点击「重新识别」。')
            return

        self._screenshot_job_token += 1
        token = self._screenshot_job_token
        crop_copy = dialog.current_image().copy()
        loc = dialog.current_location()
        obs_date = dialog.current_datetime().date()

        expected_full_sig = self._engine_signature()
        expected_det_sig = self._engine_detector_signature()
        if self.engine is not None and self._engine_sig is not None and self._engine_sig != expected_full_sig:
            self._release_engine()
        if self.engine is not None:
            self._sync_engine_options()

        dialog.set_identifying(True, '正在准备 AI 模型识别截图…')

        def work(progress):
            self.configure_model_cache()
            from ..birdid import BirdAnalysisEngine

            cancel_check = lambda: self.cancelled
            need_init = self.engine is None
            need_upgrade_cls = (
                (not need_init)
                and (not getattr(self.engine, 'classifier_loaded', True))
                and hasattr(self.engine, 'ensure_classifier_loaded')
            )
            init_weight = 250 if (need_init or need_upgrade_cls) else 0
            span = 1000 - init_weight

            def _init_progress(cur: int, tot: int, msg: str) -> None:
                frac = float(cur) / float(max(1, tot))
                val = int(round(10 + frac * max(1, init_weight - 10)))
                progress.emit(min(init_weight, max(5, val)), 1000, msg)

            try:
                if need_init:
                    progress.emit(5, 1000, '首次加载检测与鸟种识别模型（加载后将常驻复用）…')
                    detector = self.detector
                    if detector in ('yolo11n.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt', 'yolo11l-seg.pt'):
                        detector = str(self.library.cache / detector)
                    engine_kwargs = dict(
                        detector=detector,
                        classifier=self.classifier,
                        min_area=self.min_bird_area,
                        cache=self.library.cache / 'bioclip',
                        detect_non_bird=False,
                        use_regional_prior=self.use_regional_prior,
                        multi_bird_policy=self.multi_bird_policy,
                        focus_mode=self.focus_mode,
                        api_config=self.api_config,
                        progress=_init_progress,
                    )
                    self.engine = BirdAnalysisEngine(
                        **_supported_kwargs(BirdAnalysisEngine, **engine_kwargs, is_cancelled=cancel_check)
                    )
                    self._engine_sig = expected_full_sig
                    self._engine_det_sig = expected_det_sig
                elif need_upgrade_cls:
                    progress.emit(5, 1000, '复用检测模型，按需补加载鸟种分类模型…')
                    load = self.engine.ensure_classifier_loaded
                    load(**_supported_kwargs(load, progress=_init_progress, is_cancelled=cancel_check))
                    self._sync_engine_options()
                else:
                    self._sync_engine_options()

                def _sub_progress(frac: float, stage: str) -> None:
                    val = int(round(init_weight + frac * span))
                    progress.emit(min(1000, max(0, val)), 1000, f'截图识鸟 · {stage}')

                ident_fn = getattr(self.engine, 'identify_image', None)
                if callable(ident_fn):
                    birds = ident_fn(
                        crop_copy,
                        **_supported_kwargs(
                            ident_fn,
                            location=loc,
                            obs_date=obs_date,
                            sub_progress=_sub_progress,
                            is_cancelled=cancel_check,
                        ),
                    )
                else:
                    # Fallback for custom/mock engines implementing only classify()
                    cands = self.engine.classify(crop_copy, location=loc)
                    has_loc = bool(self.use_regional_prior and location_to_species_realm(loc))
                    birds = [
                        {
                            'box': [0.0, 0.0, float(crop_copy.width), float(crop_copy.height)],
                            'confidence': 1.0,
                            'category': 'bird',
                            'category_label': '框选区域',
                            'whole_crop_fallback': True,
                            'candidates': cands,
                            'species': _decide_species_label(cands, has_location=has_loc),
                        }
                    ]
                dev_label = str(getattr(self.engine, 'device', '') or '')
                return birds, dev_label, ''
            except InterruptedError:
                raise
            except Exception as exc:
                return [], '', f'{type(exc).__name__}: {exc}'
            finally:
                crop_copy.close()

        def done(res) -> None:
            birds, dev_label, err_msg = res
            if token != self._screenshot_job_token or not dialog._is_alive():
                return
            if err_msg:
                dialog.set_error(err_msg)
                self.statusBar().showMessage(f'截图识鸟失败：{err_msg}')
            else:
                dialog.set_results(birds, device_label=dev_label)
                top_sp = birds[0].get('species', '') if birds else '未检出'
                self.statusBar().showMessage(f'截图识鸟完成：{top_sp}')

        job = self.run_job(work, done, analyzing=True)
        job.signals.progress.connect(
            lambda _n, _t, msg, d=dialog, tok=token: d.set_progress(msg)
            if (tok == self._screenshot_job_token and d._is_alive())
            else None
        )
        job.signals.cancelled.connect(
            lambda d=dialog, tok=token: d.set_error('识别已取消')
            if (tok == self._screenshot_job_token and d._is_alive())
            else None
        )

    def save_screenshot_to_library(
        self,
        image: Image.Image,
        location: dict[str, Any],
        timestamp: float,
        birds: list[dict[str, Any]],
        *,
        existing_photo: Photo | None = None,
    ) -> Photo:
        """Save a screenshot crop with its chosen shooting location, date/time, and species to BirdCull's library."""
        norm_loc = dict(normalize_location(location))
        ts = float(timestamp)
        dt = datetime.fromtimestamp(ts)
        bird_n = sum(1 for b in (birds or []) if isinstance(b, dict) and b.get('category', 'bird') == 'bird')
        status_text = f'截图识鸟 · 检出 {bird_n} 只鸟' if bird_n > 0 else '截图识鸟 · 待确认'
        grp_id = f'screenshot-{dt:%Y%m%d}'

        if existing_photo is not None and existing_photo.signature in self._photo_by_sig:
            target = self._photo_by_sig[existing_photo.signature]
            sx = target.preview_width / float(max(1, target.width)) if target.preview_width else 1.0
            sy = target.preview_height / float(max(1, target.height)) if target.preview_height else 1.0
            scaled_birds: list[dict[str, Any]] = []
            for b in birds or []:
                if not isinstance(b, dict):
                    continue
                entry = dict(b)
                box = entry.get('box')
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    entry['box'] = [
                        round(float(box[0]) * sx, 1),
                        round(float(box[1]) * sy, 1),
                        round(float(box[2]) * sx, 1),
                        round(float(box[3]) * sy, 1),
                    ]
                scaled_birds.append(entry)
            target.timestamp = ts
            target.location = norm_loc
            target.birds = scaled_birds
            target.ai_status = status_text
            target.group = grp_id
            self.library.save([target])
            self.refresh_groups()
            self.statusBar().showMessage(
                f'已更新照片库截图记录：{Path(target.path).name}（{format_location(norm_loc)} · {dt:%Y-%m-%d %H:%M}）'
            )
            return target

        shots_dir = self.library.cache / 'screenshots'
        shots_dir.mkdir(parents=True, exist_ok=True)
        stem = f'screenshot_{dt:%Y%m%d_%H%M%S}'
        dest_path = shots_dir / f'{stem}.png'
        if dest_path.exists():
            dest_path = shots_dir / f'{stem}_{uuid.uuid4().hex[:6]}.png'

        rgb = image.convert('RGB')
        try:
            orig_w, orig_h = rgb.size
            rgb.save(dest_path, format='PNG')
            try:
                os.utime(dest_path, (ts, ts))
            except OSError:
                pass
            # Compute signature AFTER os.utime so Library.load_existing() always matches on restart!
            sig = signature(dest_path)

            preview_img = rgb.copy()
            try:
                preview_img.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
                pw, ph = preview_img.size
                preview_path = self.library.cache / f'{sig}.jpg'
                preview_img.save(preview_path, quality=92)
                thumb_path = self.library._ensure_thumb(preview_img, sig)
                feat = scene_feature(preview_img)
            finally:
                preview_img.close()
        finally:
            rgb.close()

        sx = pw / float(max(1, orig_w))
        sy = ph / float(max(1, orig_h))
        scaled_birds = []
        for b in birds or []:
            if not isinstance(b, dict):
                continue
            entry = dict(b)
            box = entry.get('box')
            if isinstance(box, (list, tuple)) and len(box) == 4:
                entry['box'] = [
                    round(float(box[0]) * sx, 1),
                    round(float(box[1]) * sy, 1),
                    round(float(box[2]) * sx, 1),
                    round(float(box[3]) * sy, 1),
                ]
            scaled_birds.append(entry)

        photo = Photo(
            path=str(dest_path.resolve()),
            signature=sig,
            preview=str(preview_path),
            thumb=thumb_path,
            timestamp=ts,
            time_source='截图识鸟',
            camera='屏幕截图',
            width=int(orig_w),
            height=int(orig_h),
            preview_width=int(pw),
            preview_height=int(ph),
            feature=feat,
            sharpness=0.0,
            exposure=0.0,
            score=0.0,
            group=grp_id,
            mark='',
            birds=scaled_birds,
            ai_status=status_text,
            score_source='全局截图识别（未测原图焦点）',
            location=norm_loc,
            decode_source='屏幕截图 PNG',
            focus_status='截图识鸟',
        )
        self.photos.append(photo)
        self._rebuild_photo_index()
        self.library.save([photo])
        self.refresh_groups()
        self.statusBar().showMessage(
            f'已保存截图到照片库：{dest_path.name}（{format_location(norm_loc)} · {dt:%Y-%m-%d %H:%M}）'
        )
        return photo

    def preload_model(self, _checked: bool = False) -> None:
        """Warm up and keep the configured AI detection + species models resident in VRAM/RAM."""
        if self.busy or self.analyzing:
            return
        expected_full_sig = self._engine_signature()
        expected_det_sig = self._engine_detector_signature()
        if (
            self.engine is not None
            and self._engine_sig == expected_full_sig
            and getattr(self.engine, 'classifier_loaded', True)
        ):
            self.statusBar().showMessage(f'AI 模型已常驻就绪 ({getattr(self.engine, "device", "已加载")})，无需重复加载')
            return

        if self.engine is not None and self._engine_sig != expected_full_sig:
            self._release_engine()

        def work(progress):
            self.configure_model_cache()
            from ..birdid import BirdAnalysisEngine

            cancel_check = lambda: self.cancelled

            def _init_progress(cur: int, tot: int, msg: str) -> None:
                frac = float(cur) / float(max(1, tot))
                progress.emit(min(990, max(5, int(round(frac * 990)))), 1000, msg)

            if self.engine is None:
                progress.emit(5, 1000, '正在预加载检测与鸟种识别模型（离线优先直载）…')
                detector = self.detector
                if detector in ('yolo11n.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt', 'yolo11l-seg.pt'):
                    detector = str(self.library.cache / detector)
                engine_kwargs = dict(
                    detector=detector,
                    classifier=self.classifier,
                    min_area=self.min_bird_area,
                    cache=self.library.cache / 'bioclip',
                    detect_non_bird=self.detect_non_bird,
                    use_regional_prior=self.use_regional_prior,
                    multi_bird_policy=self.multi_bird_policy,
                    focus_mode=self.focus_mode,
                    api_config=self.api_config,
                    progress=_init_progress,
                )
                self.engine = BirdAnalysisEngine(
                    **_supported_kwargs(BirdAnalysisEngine, **engine_kwargs, is_cancelled=cancel_check)
                )
                self._engine_sig = expected_full_sig
                self._engine_det_sig = expected_det_sig
            elif not getattr(self.engine, 'classifier_loaded', True) and hasattr(self.engine, 'ensure_classifier_loaded'):
                progress.emit(5, 1000, '正在补加载鸟种识别模型…')
                load = self.engine.ensure_classifier_loaded
                load(**_supported_kwargs(load, progress=_init_progress, is_cancelled=cancel_check))
                self._sync_engine_options()
            progress.emit(1000, 1000, '模型预加载完成')
            return (
                str(getattr(self.engine, 'device', '') or ''),
                getattr(self.engine, 'load_seconds', None),
                str(getattr(self.engine, 'classifier_load_mode', '') or ''),
            )

        def done(res) -> None:
            dev, secs, mode = res
            mode_tag = {
                'vision_fast': ' · 视觉极速直载',
                'full_fast': ' · 直载模式',
                'onnx_opt_cache': ' · ONNX图缓存',
            }.get(mode, '')
            sec_tag = f' · {secs:.1f}s' if isinstance(secs, (int, float)) and secs > 0 else ''
            self.statusBar().showMessage(f'✓ AI 模型已预加载并常驻 ({dev}{sec_tag}{mode_tag})，后续识别与截图识鸟秒开')

        self.run_job(work, done, analyzing=True)

    def export_picked(self, _checked: bool = False, *, destination: str | Path | None = None) -> None:
        """Safely copy all ``mark == 'pick'`` original files to a local directory without modifying SD cards."""
        if self.busy or self.analyzing:
            return
        picked = [p for p in self.photos if p.mark == 'pick']
        if not picked:
            self.statusBar().showMessage('暂无已标记「✓ 保留 (P)」的照片可导出。')
            return

        if destination is None:
            self._pause_watchdog()
            try:
                folder = QFileDialog.getExistingDirectory(
                    self,
                    f'选择本地目标目录 · 导出 {len(picked)} 张已保留原片（不改动原文件）',
                    self._last_export_dir,
                )
            finally:
                self._resume_watchdog()
            if not folder:
                return
            dest_path = Path(folder)
        else:
            dest_path = Path(destination)

        self._last_export_dir = str(dest_path)
        try:
            self.save_preferences()
        except OSError:
            pass

        def work(progress):
            return export_picked_photos(
                picked,
                dest_path,
                progress=progress.emit,
                is_cancelled=lambda: self.cancelled,
            )

        def done(result: dict[str, Any]) -> None:
            exp_n = len(result.get('exported') or [])
            skip_n = len(result.get('skipped') or [])
            errs = result.get('errors') or []
            dest = result.get('destination') or str(dest_path)
            if result.get('cancelled'):
                self.statusBar().showMessage(
                    f'已停止导出：已完成 {exp_n} 张，已存在跳过 {skip_n} 张（未写入半截损坏文件）'
                )
            else:
                self.statusBar().showMessage(
                    f'✓ 已安全导出 {exp_n} 张保留原片到 {dest}'
                    + (f'（已存在跳过 {skip_n} 张）' if skip_n else '')
                    + (f'，失败 {len(errs)} 张' if errs else '')
                )
            if errs:
                self.error('部分照片导出失败：\n' + '\n'.join(errs[:20]))

        self.run_job(work, done, blocking=True)

    def recycle(self, all_rejected: bool = False) -> None:
        if self.busy or self.analyzing:
            return
        if all_rejected:
            targets = [p for p in self.photos if p.mark == 'reject']
        else:
            targets = [p for p in self.selected_photos() if p.mark == 'reject']
        if not targets:
            return

        local_targets = [p for p in targets if not is_removable_path(p.path)]
        removable_targets = [p for p in targets if is_removable_path(p.path)]

        if removable_targets and not local_targets:
            warn = QMessageBox(self)
            warn.setIcon(QMessageBox.Icon.Warning)
            warn.setWindowTitle('SD 卡 / 可移动磁盘删除保护')
            warn.setText(
                f'已拦截对 {len(removable_targets)} 个可移动磁盘 / SD 卡原文件的删除操作：\n\n'
                '• Windows 对可移动磁盘默认没有回收站，直接删除会静默永久丢失且无法找回；\n'
                '• 直接在电脑上删卡内文件还可能导致索尼等相机提示「修复影像数据库」。\n\n'
                '推荐做法：点击「导出已保留原片到本地…」仅把好片安全复制到本地硬盘，之后再在相机内格式化存储卡。'
            )
            warn.setDetailedText('\n'.join(p.path for p in removable_targets))
            pick_n = sum(1 for p in self.photos if p.mark == 'pick')
            btn_export = None
            if pick_n > 0:
                btn_export = warn.addButton(
                    f'导出已保留原片到本地…（{pick_n} 张）',
                    QMessageBox.ButtonRole.AcceptRole,
                )
            warn.addButton('知道了', QMessageBox.ButtonRole.RejectRole)
            warn.exec()
            if btn_export is not None and warn.clickedButton() is btn_export:
                self.export_picked()
            self.statusBar().showMessage(
                f'已拦截 {len(removable_targets)} 张 SD 卡/可移动磁盘原片删除（防无回收站永久丢失）'
            )
            return

        dialog = QMessageBox(self)
        dialog.setWindowTitle('移入系统回收站')
        scope_text = '全部待删除的' if all_rejected else '选中的'
        skip_note = (
            f'\n注意：已自动跳过 {len(removable_targets)} 个位于 SD 卡 / 可移动磁盘的文件（受防永久删保护，不会改动卡内原件）。'
            if removable_targets
            else ''
        )
        dialog.setText(
            f'将{scope_text} {len(local_targets)} 个本地硬盘原文件移入系统回收站？\n'
            'RAW 与 JPEG 各自独立，仅移动下列文件；移动失败不会永久删除，移入后可在系统回收站恢复。'
            f'{skip_note}'
        )
        dialog.setDetailedText('\n'.join(p.path for p in local_targets))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if dialog.exec() != QMessageBox.StandardButton.Yes:
            return
        if not self._flush_dirty():
            self.statusBar().showMessage('照片库尚未保存，请保存完成后再移入回收站。')
            return

        def done(result):
            removed, errors = result
            ids = {p.signature for p in removed}
            self.photos = [p for p in self.photos if p.signature not in ids]
            self._rebuild_photo_index()
            self._dirty_sigs.difference_update(ids)
            self._full_save_sigs.difference_update(ids)
            self.library.forget(ids, remove_cache_files=True)
            self._flush_dirty()
            self.refresh_groups()
            extra = f'（已保护跳过 {len(removable_targets)} 张可移动磁盘照片）' if removable_targets else ''
            self.statusBar().showMessage(f'已移入系统回收站 {len(removed)} 个原文件并清理对应预览缓存{extra}')
            if errors:
                self.error('\n'.join(errors))

        self.run_job(lambda progress: trash_photos(local_targets), done, blocking=True)

    def _stop_timers(self) -> None:
        for attr in (
            '_layout_timer',
            '_grp_flush_timer',
            '_ev_render_timer',
            '_full_decode_timer',
            '_dirty_persist_timer',
            '_watchdog_timer',
        ):
            t = getattr(self, attr, None)
            if t is not None and t.isActive():
                t.stop()
        hk = getattr(self, '_hotkey_manager', None)
        if hk is not None:
            hk.stop()
        cap = getattr(self, '_capture_session', None)
        if cap is not None:
            cap.close_overlays()
            self._capture_session = None
        dlg = getattr(self, '_screenshot_dialog', None)
        if dlg is not None:
            try:
                dlg.close()
            except Exception:
                pass
            self._screenshot_dialog = None
        tray = getattr(self, '_tray_icon', None)
        if tray is not None:
            try:
                tray.hide()
            except Exception:
                pass
        watchdog = getattr(self, '_hang_watchdog', None)
        if watchdog is not None:
            watchdog.stop()
        try:
            self.save_preferences()
        except OSError:
            pass

    def closeEvent(self, event) -> None:
        # Invalidate any non-blocking background preview decodes so they never delay closing
        self.load_token += 1
        self._pending_full_args = None
        self.cancelled = True
        if self._task_jobs and self._close_after_cancel:
            self._force_close_requested = True
        self._close_after_cancel = True
        if self._task_jobs and not self._force_close_requested:
            self._flush_dirty_async()
            self.setWindowTitle(f'{self._base_window_title}（正在安全停止…）')
            self.statusBar().showMessage('正在停止后台任务，保存完成后将自动关闭窗口…')
            event.ignore()
            return

        # A second close may abandon a blocked decoder, never an uncommitted edit.
        # Keep processing Qt events until the writer confirms the latest batch.
        if not self._flush_dirty():
            if self._close_after_cancel:
                self.statusBar().showMessage('正在保存选片操作，完成后将自动关闭窗口…')
            event.ignore()
            return
        self.pool.clear()
        self._save_pool.clear()
        self._stop_timers()
        # Keep GUI-thread drain brief so clicking × never triggers Windows Not Responding (0xCFFFFFFF)
        drain_ms = 150 if self._force_close_requested else 250
        drained = self._save_pool.waitForDone(drain_ms) and self.pool.waitForDone(drain_ms)
        self._force_exit_needed = not drained
        event.accept()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._stabilize_layout)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, '_layout_timer'):
            self._layout_timer.start()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if hasattr(self, '_layout_timer') and event.type() in (
            QEvent.Type.WindowStateChange,
            QEvent.Type.FontChange,
            QEvent.Type.ScreenChangeInternal,
            QEvent.Type.LayoutDirectionChange,
        ):
            self._layout_timer.start()


def _default_log_dir() -> Path:
    if sys.platform == 'win32':
        base = os.environ.get('LOCALAPPDATA') or str(Path.home() / 'AppData' / 'Local')
        return Path(base) / 'BirdCull' / 'logs'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'BirdCull' / 'logs'
    xdg = os.environ.get('XDG_DATA_HOME')
    if xdg:
        return Path(xdg) / 'BirdCull' / 'logs'
    return Path.home() / '.local' / 'share' / 'BirdCull' / 'logs'


def _install_crash_handlers(log_dir: Path | None = None) -> Path | None:
    """Enable faulthandler (native segfault/access-violation stack traces) and Python/Qt exception logging."""
    global _CRASH_LOG_FH
    try:
        target_dir = log_dir or _default_log_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        crash_path = target_dir / 'crash.log'
        fh = crash_path.open('a', encoding='utf-8', buffering=1)
        _CRASH_LOG_FH = fh
        fh.write(f'\n=== BirdCull session start {datetime.now().isoformat(timespec="seconds")} (pid={os.getpid()}) ===\n')
        fh.flush()
        faulthandler.enable(file=fh, all_threads=True)

        def _log_block(header: str, body: str) -> None:
            stamp = datetime.now().isoformat(timespec='seconds')
            msg = f'[{stamp}] {header}\n{body}\n'
            try:
                fh.write(msg)
                fh.flush()
            except Exception:
                pass
            try:
                sys.stderr.write(msg)
                sys.stderr.flush()
            except Exception:
                pass

        orig_excepthook = sys.excepthook

        def _sys_hook(exc_type, exc_value, exc_tb) -> None:
            _log_block('UNHANDLED PYTHON EXCEPTION', ''.join(traceback.format_exception(exc_type, exc_value, exc_tb)))
            orig_excepthook(exc_type, exc_value, exc_tb)

        sys.excepthook = _sys_hook

        def _thread_hook(args) -> None:
            _log_block(
                f'UNHANDLED THREAD EXCEPTION ({getattr(args.thread, "name", "worker")})',
                ''.join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)),
            )

        threading.excepthook = _thread_hook

        def _qt_msg_handler(mode, context, message) -> None:
            if mode in (QtMsgType.QtFatalMsg, QtMsgType.QtCriticalMsg):
                _log_block(f'QT {mode.name}', str(message))

        qInstallMessageHandler(_qt_msg_handler)
        return crash_path
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--cache-dir', default=None)
    known, remaining = parser.parse_known_args(sys.argv[1:])

    _install_crash_handlers()
    app = QApplication([sys.argv[0], *remaining])
    app.setApplicationName('BirdCull')
    app.setOrganizationName('BirdCull')
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    inputs = [Path(arg) for arg in remaining if not arg.startswith('-') and Path(arg).exists()]
    window = Window(cache=known.cache_dir, initial_paths=inputs)
    window.show()
    rc = app.exec()
    if getattr(window, '_force_exit_needed', False):
        os._exit(rc)
    try:
        drained = window._save_pool.waitForDone(2000) and window.pool.waitForDone(2000)
        if not drained:
            os._exit(rc)
        window._release_engine()
    except Exception:
        pass
    sys.exit(rc)
