"""Main desktop culling workspace for BirdCull v2."""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, QSize, QStandardPaths, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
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
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..birdid import analyze_non_bird_focus
from ..cache import configured_cache, relocate_cache, save_cache_location
from ..catalog import Library, trash_photos
from ..focus import aggregate_subject_scores, assess_subject_focus
from ..grouping import group_photos
from ..location import empty_location, format_location, normalize_location
from ..models import DEFAULT_CLASSIFIER, DEFAULT_DETECTOR, Photo
from ..raw_io import SUPPORTED, discover, read_image, signature
from .dialogs import Settings
from .theme import STYLE
from .viewer import Viewer


class Signals(QObject):
    done = Signal(object)
    error = Signal(str)
    progress = Signal(int, int, str)
    finished = Signal()


class Job(QRunnable):
    def __init__(self, work):
        super().__init__()
        self.work = work
        self.signals = Signals()

    def run(self) -> None:
        try:
            self.signals.done.emit(self.work(self.signals.progress))
        except Exception as exc:
            self.signals.error.emit(f'{type(exc).__name__}: {exc}')
        finally:
            self.signals.finished.emit()


class Window(QMainWindow):
    def __init__(self, cache=None):
        super().__init__()
        self.setWindowTitle('BirdCull · 鸟类与通用摄影快速选片')
        self.resize(1480, 950)
        self.setAcceptDrops(True)

        data_root = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        self.cache_config = (Path(cache).parent if cache is not None else data_root) / 'cache-location.json'
        resolved_cache = Path(cache).resolve() if cache is not None else configured_cache(self.cache_config, data_root / 'cache')
        self.library = Library(resolved_cache)
        self.configure_model_cache()

        self.photos: list[Photo] = []
        self.current: Photo | None = None
        self.mode = '@all'
        self.sort_mode = 'score_desc'
        self.jobs: set[Job] = set()
        self.busy = False
        self.cancelled = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.load_token = 0
        self.full_pending: tuple | None = None
        self._sticky_zoom: tuple[float, tuple[float, float]] | None = None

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
        self.multi_bird_policy = 'primary'
        self.api_config: dict[str, Any] = {}
        self._pref_auto_advance = True
        self._pref_keep_zoom = True
        self.load_preferences()
        self.engine = None

        self._build_ui()
        self._bind_shortcuts()

        # Automatically restore previously imported photos whose files still exist
        restored = self.library.load_existing()
        if restored:
            self.photos = restored
            if any(not p.group for p in self.photos):
                group_photos(self.photos, self.gap * 60, self.distance, self.burst_gap)
        self.refresh_groups()
        self.statusBar().showMessage(
            f'已恢复 {len(self.photos)} 张本地照片库记录 · 拖放或点击导入（绝不复制原件）'
            if self.photos
            else '准备就绪 · 支持导入文件夹 / 选择部分照片 / 拖放导入 · 绝不复制原件'
        )

    def _build_ui(self) -> None:
        base = QWidget()
        self.setCentralWidget(base)
        outer = QVBoxLayout(base)
        outer.setContentsMargins(16, 12, 16, 8)
        outer.setSpacing(10)

        # ---- Header ----
        header = QHBoxLayout()
        brand = QLabel('BirdCull')
        brand.setObjectName('brand')
        header.addWidget(brand)
        subtitle = QLabel('鸟类 & 通用摄影 · 焦点评估与极速选片')
        subtitle.setObjectName('muted')
        header.addWidget(subtitle)
        header.addStretch()

        self.import_button = self.button('＋ 导入文件夹', self.import_folder, header, 'primary')
        self.import_files_button = self.button('＋ 选择部分照片', self.import_files, header)
        self.ai_button = self.button('识别所选', lambda: self.analyze('selected'), header, 'accent')

        self.ai_more_button = QPushButton('更多识别 ▾')
        ai_menu = QMenu(self)
        act_group = QAction('识别当前组', self)
        act_group.triggered.connect(lambda: self.analyze('group'))
        act_unanalyzed = QAction('仅识别未分析照片', self)
        act_unanalyzed.triggered.connect(lambda: self.analyze('unanalyzed'))
        act_visible = QAction('识别当前视图全部', self)
        act_visible.triggered.connect(lambda: self.analyze('visible'))
        act_quick_focus = QAction('普通照片主体测焦（无需 AI 模型）', self)
        act_quick_focus.triggered.connect(lambda: self.quick_focus_selected())
        ai_menu.addAction(act_group)
        ai_menu.addAction(act_unanalyzed)
        ai_menu.addAction(act_visible)
        ai_menu.addSeparator()
        ai_menu.addAction(act_quick_focus)
        self.ai_more_button.setMenu(ai_menu)
        header.addWidget(self.ai_more_button)

        self.ai_all_button = self.button('识别当前视图', lambda: self.analyze('visible'), header)
        self.settings_button = self.button('设置', self.settings, header)
        self.cancel_button = self.button('停止', self.cancel, header, 'danger')
        self.cancel_button.hide()
        outer.addLayout(header)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        outer.addWidget(self.progress)

        # ---- Main 3-Pane Splitter ----
        split = QSplitter()
        outer.addWidget(split, 1)

        # Left sidebar: Library & Burst Groups
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(6)
        lbl = QLabel('照片库与连拍分组')
        lbl.setObjectName('heading')
        left_layout.addWidget(lbl)
        self.search = QLineEdit()
        self.search.setPlaceholderText('搜索文件名 / 中英文鸟名 / 学名')
        self.search.textChanged.connect(self.refresh_film)
        left_layout.addWidget(self.search)
        self.groups = QListWidget()
        self.groups.currentItemChanged.connect(self.select_group)
        left_layout.addWidget(self.groups, 1)
        self.regroup_button = self.button('重新自动分组', self.regroup, left_layout)
        grp_row = QHBoxLayout()
        self.merge_button = self.button('合并所选', self.merge, grp_row)
        self.split_button = self.button('独立分组', self.split_selected, grp_row)
        left_layout.addLayout(grp_row)
        split.addWidget(left)

        # Center workspace: Toolbar + Viewer + Controls + Filmstrip
        middle = QWidget()
        ml = QVBoxLayout(middle)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)

        toolbar = QHBoxLayout()
        self.title = QLabel('导入照片，开始挑选')
        self.title.setObjectName('heading')
        toolbar.addWidget(self.title)
        toolbar.addStretch()

        self.sort_combo = QComboBox()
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

        self.roi_button = QPushButton('框选测焦 R')
        self.roi_button.setCheckable(True)
        self.roi_button.setToolTip('在画面任意位置拖动矩形，立即评估该局部 1:1 焦点清晰度（适用于鸟眼或非鸟类主体）')
        self.roi_button.toggled.connect(self._toggle_roi_mode)
        toolbar.addWidget(self.roi_button)

        self.button('适应 F', lambda: self.viewer.fit(), toolbar)
        self.button('100%  1', lambda: self.viewer.zoom(1.0), toolbar)
        self.button('200%  2', lambda: self.viewer.zoom(2.0), toolbar)
        ml.addLayout(toolbar)

        self.viewer = Viewer()
        self.viewer.needs_full.connect(self.load_full)
        self.viewer.roi_selected.connect(self._evaluate_manual_roi)
        ml.addWidget(self.viewer, 1)

        controls = QHBoxLayout()
        self.zoom_label = QLabel('适应窗口')
        self.zoom_label.setObjectName('badgeNeutral')
        self.viewer.zoom_changed.connect(self.zoom_label.setText)
        controls.addWidget(self.zoom_label)

        self.focus_badge = QLabel('焦点：待评估')
        self.focus_badge.setObjectName('badgeNeutral')
        controls.addWidget(self.focus_badge)
        controls.addStretch()

        self.button('✓ 保留 P', lambda: self.mark('pick'), controls)
        self.button('× 待删除 X', lambda: self.mark('reject'), controls)
        self.button('取消标记 U', lambda: self.mark(''), controls)
        ml.addLayout(controls)

        self.film = QListWidget()
        self.film.setViewMode(QListWidget.ViewMode.IconMode)
        self.film.setFlow(QListWidget.Flow.LeftToRight)
        self.film.setWrapping(False)
        self.film.setMovement(QListWidget.Movement.Static)
        self.film.setIconSize(QSize(150, 100))
        self.film.setGridSize(QSize(184, 158))
        self.film.setFixedHeight(180)
        self.film.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.film.horizontalScrollBar().valueChanged.connect(self.load_visible_icons)
        self.loaded_icons: set[int] = set()
        self.film.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.film.currentItemChanged.connect(self.select_photo)
        self.film.itemSelectionChanged.connect(self._update_trash_buttons)
        ml.addWidget(self.film)
        split.addWidget(middle)

        # Right inspector
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        rl.setSpacing(6)
        rlbl = QLabel('照片详情与焦点')
        rlbl.setObjectName('heading')
        rl.addWidget(rlbl)
        self.info = QLabel(
            '支持 RAW (含 Sony A7R6) / JPEG / TIFF\n\n'
            '← → 切换照片 · P 保留 · X 待删除 · U 取消\n'
            'F 适应 · 1 (100%) · 2 (200%)\n'
            '滚轮围绕鼠标缩放（最大 200%）\n'
            '双击该处 100% 放大 · 左键拖动\n'
            'R 框选任意区域 1:1 测焦'
        )
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        rl.addWidget(self.info)

        slbl = QLabel('检测主体 / 鸟种候选（点击自动放大对准）')
        slbl.setObjectName('muted')
        rl.addWidget(slbl)
        self.bird_list = QListWidget()
        self.bird_list.setWordWrap(True)
        self.bird_list.setUniformItemSizes(False)
        self.bird_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bird_list.currentRowChanged.connect(self.focus_bird)
        rl.addWidget(self.bird_list, 1)

        self.remove_bird_button = self.button('删除所选误检框', self.remove_bird, rl)
        self.location_button = self.button('将设置地点应用到所选', self.apply_location, rl)

        self.auto_advance = QCheckBox('标记后自动下一张')
        self.auto_advance.setChecked(self._pref_auto_advance)
        self.auto_advance.toggled.connect(lambda _: self.save_preferences())
        rl.addWidget(self.auto_advance)

        self.keep_zoom = QCheckBox('切图保持倍率与位置')
        self.keep_zoom.setChecked(self._pref_keep_zoom)
        self.keep_zoom.toggled.connect(lambda _: self.save_preferences())
        rl.addWidget(self.keep_zoom)

        self.recycle_button = self.button('移入系统回收站（所选）', self.recycle, rl, 'danger')
        self.recycle_button.hide()
        self.recycle_all_button = self.button('一键全部移入回收站', lambda: self.recycle(all_rejected=True), rl, 'danger')
        self.recycle_all_button.hide()

        note = QLabel('原文件绝不复制或改写；仅在确认移入回收站时移动至系统回收站。')
        note.setWordWrap(True)
        note.setObjectName('muted')
        rl.addWidget(note)
        split.addWidget(right)

        split.setSizes([235, 935, 310])
        left.setMinimumWidth(195)
        right.setMinimumWidth(260)
        right.setMaximumWidth(390)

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
            ('R', lambda: self.roi_button.toggle()),
            ('Right', lambda: self.move(1)),
            ('Left', lambda: self.move(-1)),
        ]
        for key, fn in bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda f=fn: f() if not self.search.hasFocus() else None)
            self.shortcuts.append(shortcut)

    # ---- Drag-and-drop import ----
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self.busy:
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

    def run_job(self, work, done, blocking: bool = False) -> Job:
        job = Job(work)
        self.jobs.add(job)
        job.signals.done.connect(done)
        job.signals.error.connect(self.error)
        job.signals.progress.connect(self.report)
        job.signals.finished.connect(lambda j=job: self.jobs.discard(j))
        if blocking:
            self.set_busy(True)
            job.signals.finished.connect(lambda: self.set_busy(False))
        self.pool.start(job)
        return job

    def report(self, n: int, total: int, message: str) -> None:
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(min(n, max(1, total)))
        self.statusBar().showMessage(message)

    def set_busy(self, value: bool) -> None:
        self.busy = value
        widgets = (
            self.remove_bird_button,
            self.location_button,
            self.import_files_button,
            self.ai_all_button,
            self.ai_more_button,
            self.import_button,
            self.ai_button,
            self.settings_button,
            self.regroup_button,
            self.merge_button,
            self.split_button,
            self.recycle_button,
            self.recycle_all_button,
            self.roi_button,
        )
        for w in widgets:
            w.setEnabled(not value)
        self.progress.setVisible(value)
        self.cancel_button.setVisible(value)
        if value:
            self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True
        self.statusBar().showMessage('将在当前照片处理完成后停止…')

    def error(self, message: str) -> None:
        self.full_pending = None
        QMessageBox.warning(self, '处理未完成', message)

    def configure_model_cache(self) -> None:
        os.environ['HF_HOME'] = str(self.library.cache / 'huggingface')
        os.environ['YOLO_CONFIG_DIR'] = str(self.library.cache / 'ultralytics')
        os.environ['TORCH_HOME'] = str(self.library.cache / 'torch')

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
            self.multi_bird_policy = str(config.get('multi_bird_policy', self.multi_bird_policy))
            self.api_config = dict(config.get('api_config', {})) if isinstance(config.get('api_config'), dict) else {}
            self._pref_auto_advance = bool(config.get('auto_advance', True))
            self._pref_keep_zoom = bool(config.get('keep_zoom', True))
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
            'multi_bird_policy': self.multi_bird_policy,
            'api_config': self.api_config,
            'auto_advance': self.auto_advance.isChecked() if hasattr(self, 'auto_advance') else self._pref_auto_advance,
            'keep_zoom': self.keep_zoom.isChecked() if hasattr(self, 'keep_zoom') else self._pref_keep_zoom,
            'model_selection_version': 2,
            'imported_models': self.imported_models,
        }
        (self.library.cache / 'preferences.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), 'utf-8'
        )

    def change_cache(self, target, migrate: bool = True) -> None:
        target = Path(target).expanduser().resolve()
        if target == self.library.cache.resolve():
            return
        if self.jobs:
            self.error('请等待当前导入、预览或识别任务结束后再迁移缓存。')
            return
        self.library.save(self.photos)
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
            self.current = None
            self.load_token += 1
            self.full_pending = None
            self.engine = None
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
        # Connect directly to the returned job (fixes StopIteration race condition!)
        job.signals.finished.connect(lambda: self.setEnabled(True))

    def settings(self) -> None:
        dialog = Settings(self)
        if dialog.exec():
            self.imported_models = dialog.imported_models
            self.gap = dialog.gap.value()
            self.burst_gap = dialog.burst_gap.value()
            self.distance = dialog.distance.value()
            self.detector = dialog.detector.text().strip()
            self.classifier = dialog.classifier.text().strip()
            self.location = dialog.location_payload()
            self.use_regional_prior = dialog.use_regional_prior.isChecked()
            self.detect_non_bird = dialog.detect_non_bird.isChecked()
            self.multi_bird_policy = str(dialog.multi_bird_policy.currentData() or 'primary')
            self.min_bird_area = dialog.min_area.value() / 100.0
            self.api_config = {
                'dongniao_api_key': dialog.dongniao_api_key.text().strip(),
                'custom_endpoint': dialog.custom_endpoint.text().strip(),
                'custom_api_key': dialog.custom_api_key.text().strip(),
            }
            try:
                self.save_preferences()
                self.engine = None
                if not dialog.cache_path.text().strip():
                    raise ValueError('缓存路径不能为空')
                self.change_cache(dialog.cache_path.text().strip(), dialog.migrate_cache.isChecked())
            except (OSError, ValueError) as exc:
                self.error(str(exc))

    def import_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(
            self,
            '选择需要导入的部分照片（可多选，不复制原件）',
            '',
            '照片 (' + ' '.join('*' + ext for ext in sorted(SUPPORTED)) + ')',
        )
        if names:
            self.import_paths([Path(name) for name in names])

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, '选择照片文件夹（绝不复制原件）')
        if folder:
            self.import_path(Path(folder))

    def import_path(self, root: Path) -> None:
        self.import_paths(root)

    def import_paths(self, sources) -> None:
        existing = {p.path: p.signature for p in self.photos}
        default_loc = dict(self.location)

        def work(progress):
            raw_list = [sources] if isinstance(sources, (str, Path)) else list(sources)
            expanded: list[Path] = []
            for item in raw_list:
                p = Path(item)
                if p.is_dir():
                    expanded.extend(discover(p))
                elif p.is_file() and not p.is_symlink() and p.suffix.lower() in SUPPORTED:
                    expanded.append(p)
            paths = list(dict.fromkeys(p.resolve() for p in expanded))
            added: list[Photo] = []
            errors: list[str] = []
            for n, path in enumerate(paths):
                if self.cancelled:
                    break
                try:
                    if existing.get(str(path.resolve())) != signature(path):
                        photo = self.library.import_one(path)
                        # Preserve EXIF GPS location if present; otherwise apply default settings location
                        if not photo.location or photo.location.get('region', '未指定') == '未指定' and not photo.location.get('place'):
                            photo.location = dict(default_loc)
                        added.append(photo)
                except Exception as exc:
                    errors.append(f'{path.name}: {exc}')
                progress.emit(n + 1, max(1, len(paths)), f'导入 {n + 1}/{len(paths)} · {path.name}')
            return added, errors

        def done(result):
            added, errors = result
            replaced_paths = {p.path for p in added}
            self.photos = [p for p in self.photos if p.path not in replaced_paths] + added

            # Respect persisted manual grouping; assign new photos cleanly
            old_groups = {p.signature: p.group for p in self.photos if p.group}
            group_photos(self.photos, self.gap * 60, self.distance, self.burst_gap)
            retained: dict[str, set[str]] = {}
            for p in self.photos:
                if p.signature in old_groups:
                    retained.setdefault(p.group, set()).add(old_groups[p.signature])
            for p in self.photos:
                if p.signature in old_groups:
                    p.group = old_groups[p.signature]
                elif len(retained.get(p.group, set())) == 1:
                    p.group = next(iter(retained[p.group]))

            self.persist()
            self.refresh_groups()
            self.statusBar().showMessage(f'已导入 {len(added)} 张（原件未复制），失败 {len(errors)} 张')
            if errors:
                self.error('\n'.join(errors[:20]))

        self.run_job(work, done, blocking=True)

    def persist(self, photos: list[Photo] | None = None) -> None:
        try:
            self.library.save(self.photos if photos is None else photos)
        except Exception as exc:
            self.error(f'保存照片库失败：{exc}')

    def _on_sort_changed(self) -> None:
        self.sort_mode = str(self.sort_combo.currentData() or 'score_desc')
        self.refresh_film()

    def refresh_groups(self) -> None:
        mode = self.mode
        self.groups.blockSignals(True)
        self.groups.clear()

        entries = [
            ('@all', f'全部照片    {len(self.photos)}'),
            ('@pick', f'✓ 已保留    {sum(p.mark == "pick" for p in self.photos)}'),
            ('@reject', f'× 待删除    {sum(p.mark == "reject" for p in self.photos)}'),
            ('@unmarked', f'○ 未标记    {sum(not p.mark for p in self.photos)}'),
        ]
        counts: dict[str, list[Photo]] = {}
        for p in sorted(self.photos, key=lambda item: item.timestamp):
            counts.setdefault(p.group, []).append(p)
        for n, (gid, grp_photos) in enumerate(counts.items(), 1):
            best = max((p.score for p in grp_photos), default=0.0)
            top_sp = ''
            for p in grp_photos:
                for b in p.birds:
                    sp = str(b.get('species', ''))
                    if sp and '待确认' not in sp:
                        top_sp = sp.split(' / ')[0].removeprefix('疑似：')
                        break
                if top_sp:
                    break
            extra = f' · {top_sp}' if top_sp else (f' · 最高 {best:.0f}分' if best > 0 else '')
            label = f'组 {n:02d}  ({len(grp_photos)} 张){extra}\n{datetime.fromtimestamp(grp_photos[0].timestamp):%m-%d %H:%M}'
            entries.append((gid, label))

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

    def select_group(self, item, previous) -> None:
        if item:
            self.mode = item.data(Qt.ItemDataRole.UserRole)
            self.refresh_film()

    def visible_photos(self) -> list[Photo]:
        query = self.search.text().strip().casefold()
        filtered = []
        for p in self.photos:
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

            if query:
                haystack = [Path(p.path).name, p.location.get('place', ''), p.location.get('region', '')]
                for b in p.birds:
                    haystack.append(str(b.get('species', '')))
                    for c in b.get('candidates', []):
                        haystack.append(str(c.get('name', '')))
                        haystack.append(str(c.get('scientific', '')))
                if query not in ' '.join(haystack).casefold():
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
                sub = f'{p.score:.1f}分 · {p.bird_count}只鸟'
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

        visible = self.visible_photos()
        selected = 0
        for i, p in enumerate(visible):
            item = QListWidgetItem(self._film_item_text(p))
            item.setData(Qt.ItemDataRole.UserRole, p.signature)
            # Prefer fast 320px thumbnail over 2560px preview for smooth scrolling
            thumb_src = p.thumb if (p.thumb and Path(p.thumb).is_file()) else p.preview
            item.setData(Qt.ItemDataRole.UserRole + 1, thumb_src)
            item.setToolTip(p.path)
            self.film.addItem(item)
            if p.signature == current_sig:
                selected = i
        self.film.blockSignals(False)

        self._update_trash_buttons()
        sort_label = self.sort_combo.currentText()
        self.title.setText(f'{len(visible)} 张照片 · {sort_label}')

        if visible:
            self.film.setCurrentRow(selected)
            self.film.scrollToItem(self.film.currentItem())
            QTimer.singleShot(0, self.load_visible_icons)
        else:
            self.current = None
            self.load_token += 1
            self.viewer.scene().clear()
            self.viewer.pixmap = None
            self.viewer.photo = None
            self.info.setText('当前视图没有照片')
            self.focus_badge.setText('焦点：—')
            self.focus_badge.setObjectName('badgeNeutral')
            self.focus_badge.style().polish(self.focus_badge)
            self.bird_list.clear()

    def _update_trash_buttons(self) -> None:
        in_reject = self.mode == '@reject'
        self.recycle_button.setVisible(in_reject)
        self.recycle_all_button.setVisible(in_reject)
        if in_reject:
            sel_count = sum(1 for p in self.selected_photos() if p.mark == 'reject')
            total_rej = sum(1 for p in self.photos if p.mark == 'reject')
            self.recycle_button.setText(f'移入回收站（所选 {sel_count} 张）')
            self.recycle_button.setEnabled(sel_count > 0 and not self.busy)
            self.recycle_all_button.setText(f'一键全部移入回收站（共 {total_rej} 张）')
            self.recycle_all_button.setEnabled(total_rej > 0 and not self.busy)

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
        # Preserve zoom & pan across burst switching even if previous full decode was still pending!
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
        match = next((p for p in self.photos if p.signature == sig), None)
        if match is None:
            return
        self.current = match
        self.load_token += 1
        self.full_pending = None
        self.viewer.zoom_anchor = None
        if self.roi_button.isChecked():
            self.roi_button.setChecked(False)

        with Image.open(self.current.preview) as im:
            self.viewer.show_image(im.convert('RGB'), self.current, full=False)
        self.update_info()
        if zoom and zoom > 0.05:
            u, v = center if center else (0.5, 0.5)
            sz = self.viewer.pixmap.pixmap().size()
            vp_center = self.viewer.viewport().rect().center()
            from PySide6.QtCore import QPointF

            self.viewer.apply_zoom(zoom, vp_center, QPointF(u * sz.width(), v * sz.height()))
            self.load_full(zoom, center)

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
        specs = '  '.join(
            x for x in (
                exif.get('aperture', ''),
                f'{exif["shutter"]}s' if exif.get('shutter') else '',
                f'ISO {exif["iso"]}' if exif.get('iso') else '',
                f'{exif["focal_mm"]:.0f}mm' if exif.get('focal_mm') else '',
            )
            if x
        )
        cam_line = ' '.join(x for x in (exif.get('body', ''), exif.get('lens', '')) if x) or p.camera.replace('|', ' ').strip()

        self.info.setText(
            f'{Path(p.path).name}  ({p.width} × {p.height})\n'
            f'{datetime.fromtimestamp(p.timestamp):%Y-%m-%d %H:%M:%S} · {p.time_source}\n'
            f'{cam_line}\n'
            f'{specs + chr(10) if specs else ""}\n'
            f'焦点综合  {p.score:.1f} / 100 · {p.focus_status}\n'
            f'主体细节  {p.sharpness:.1f} · 曝光保留 {p.exposure:.1f}%\n'
            f'{p.score_source}\n\n'
            f'状态：{p.ai_status}\n'
            f'解码：{p.decode_source or "预览"}\n'
            f'地点：{format_location(p.location)}'
        )
        self._style_focus_badge(p.focus_status, p.score)

        self.bird_list.clear()
        for n, subj in enumerate(p.birds, 1):
            bg_c = subj.get('bg_contrast')
            bg_str = f' · 焦外对比 {bg_c:.1f}x' if isinstance(bg_c, (int, float)) and bg_c != 1.0 else ''
            lines = [
                f'{n}. {subj.get("species", "主体")} · {subj.get("score", 0.0):.1f}分',
                f'{subj.get("focus_status", "待评估")}{bg_str}',
            ]
            for c in subj.get('candidates', []):
                sci = f' ({c["scientific"]})' if c.get('scientific') else ''
                reg_tag = ' ★本地' if c.get('regional_boost') else ''
                lines.append(f'  • {c["name"]}{sci}  {c["confidence"]:.0%}{reg_tag}')
            self.bird_list.addItem('\n'.join(lines))

    def load_full(self, factor: float, center: tuple[float, float] | None = None) -> None:
        if not self.current:
            return
        token = self.load_token
        photo = self.current
        if self.full_pending and self.full_pending[0] == token:
            self.full_pending = (token, factor, center)
            return
        self.full_pending = (token, factor, center)
        self.statusBar().showMessage('正在后台解码完整分辨率…')

        def done(image: Image.Image):
            try:
                if token == self.load_token and self.current and self.current.signature == photo.signature:
                    photo.decode_source = image.info.get('decode_source', photo.decode_source)
                    photo.width, photo.height = image.width, image.height
                    self.viewer.swap_full_image(image, photo)
                    self.update_info()
                    self.full_pending = None
                    self.statusBar().showMessage(
                        f'{photo.decode_source} {image.width} × {image.height} · 滚轮围绕鼠标缩放（最大 200%）/ 左键拖动'
                    )
            finally:
                image.close()

        self.run_job(lambda progress: read_image(Path(photo.path), full=True), done)

    def focus_bird(self, row: int) -> None:
        if self.current and 0 <= row < len(self.current.birds):
            self.viewer.focus_bird(self.current.birds[row], index=row)

    def _toggle_roi_mode(self, checked: bool) -> None:
        if checked and not self.current:
            self.roi_button.setChecked(False)
            return
        self.viewer.set_roi_mode(checked)
        if checked:
            self.statusBar().showMessage('框选测焦模式：在照片上拖动一个矩形框，立即在原图 1:1 评估该区域焦点锐度')

    def _evaluate_manual_roi(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.roi_button.setChecked(False)
        if not self.current or self.busy:
            return
        photo = self.current

        def work(progress):
            progress.emit(1, 2, '正在原图 1:1 评估手动框选区域焦点…')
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
                try:
                    metrics = assess_subject_focus(crop, polygon=None, context_image=full, context_box=bounds)
                finally:
                    crop.close()
                decode_src = full.info.get('decode_source', photo.decode_source)
                fw, fh = full.width, full.height
            finally:
                full.close()

            fp = metrics.get('focus_point')
            preview_fp = [round((bounds[0] + fp[0]) / sx, 1), round((bounds[1] + fp[1]) / sy, 1)] if fp else None
            subj = {
                'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                'confidence': 1.0,
                'category': 'manual',
                'category_label': '手动对焦测焦区',
                'species': '手动框选主体',
                'candidates': [],
                **metrics,
                'focus_point': preview_fp,
                'focus_method': '原图 1:1 手动框选测焦',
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
            self.viewer.redraw_overlays()
            self.update_info()
            self.statusBar().showMessage(
                f'手动测焦完成：{subj["focus_status"]} ({subj["score"]:.1f} 分，峰值锐度 {subj["peak_sharpness"]:.1f})'
            )

        self.run_job(work, done, blocking=True)

    def apply_location(self) -> None:
        if self.busy:
            return
        targets = self.selected_photos()
        if not targets:
            return
        for photo in targets:
            photo.location = dict(self.location)
        self.persist(targets)
        self.update_info()
        self.statusBar().showMessage(f'已更新 {len(targets)} 张照片的拍摄地点（未改写原件）')

    def remove_bird(self) -> None:
        if self.busy or not self.current:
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
        # Update only the film item text instead of reloading the entire viewer
        for i in range(self.film.count()):
            it = self.film.item(i)
            if it and it.data(Qt.ItemDataRole.UserRole) == p.signature:
                it.setText(self._film_item_text(p))
                break

    def selected_photos(self) -> list[Photo]:
        ids = {i.data(Qt.ItemDataRole.UserRole) for i in self.film.selectedItems()}
        return [p for p in self.photos if p.signature in ids]

    def mark(self, mark: str) -> None:
        if self.busy:
            return
        selected = self.selected_photos()
        if not selected:
            return
        row = self.film.currentRow()
        for p in selected:
            p.mark = mark
        self.persist(selected)

        if self.mode in ('@pick', '@reject', '@unmarked'):
            # Update sidebar counts + refresh filtered film cleanly
            self.refresh_groups()
            if self.auto_advance.isChecked() and len(selected) == 1 and self.film.count() > 0:
                self.film.setCurrentRow(min(row, self.film.count() - 1))
        else:
            self.groups.item(1).setText(f'✓ 已保留    {sum(p.mark == "pick" for p in self.photos)}')
            self.groups.item(2).setText(f'× 待删除    {sum(p.mark == "reject" for p in self.photos)}')
            self.groups.item(3).setText(f'○ 未标记    {sum(not p.mark for p in self.photos)}')
            by_id = {p.signature: p for p in selected}
            for item in self.film.selectedItems():
                p = by_id[item.data(Qt.ItemDataRole.UserRole)]
                item.setText(self._film_item_text(p))
            if self.auto_advance.isChecked() and len(selected) == 1 and self.film.count() > 0:
                self.film.setCurrentRow(min(row + 1, self.film.count() - 1))

    def move(self, step: int) -> None:
        if self.film.count():
            self.film.setCurrentRow(max(0, min(self.film.count() - 1, self.film.currentRow() + step)))

    def regroup(self) -> None:
        if self.busy:
            return
        group_photos(self.photos, self.gap * 60, self.distance, self.burst_gap)
        self.persist()
        self.refresh_groups()

    def merge(self) -> None:
        if self.busy:
            return
        selected = self.selected_photos()
        if len(selected) < 2:
            return
        gid = 'manual-' + selected[0].signature[:12]
        for p in selected:
            p.group = gid
        self.persist()
        self.refresh_groups()

    def split_selected(self) -> None:
        if self.busy:
            return
        selected = self.selected_photos()
        if not selected:
            return
        for p in selected:
            p.group = 'single-' + p.signature[:12]
        self.persist()
        self.refresh_groups()

    def quick_focus_selected(self) -> None:
        """Pure-CV non-bird subject focus evaluation (works even without PyTorch / AI deps!)."""
        if self.busy:
            return
        targets = self.selected_photos() or self.visible_photos()
        if not targets:
            self.statusBar().showMessage('请先导入或选择照片')
            return

        def work(progress):
            results: list[Photo] = []
            errors: list[str] = []
            for n, p in enumerate(targets):
                if self.cancelled:
                    break
                copy = replace(p)
                try:
                    analyze_non_bird_focus(copy)
                    results.append(copy)
                except Exception as exc:
                    errors.append(f'{Path(p.path).name}: {exc}')
                progress.emit(n + 1, len(targets), f'主体测焦 {n + 1}/{len(targets)} · {Path(p.path).name}')
            return results, errors

        def done(result):
            results, errors = result
            index = {p.signature: p for p in results}
            for p in self.photos:
                if p.signature in index:
                    new = index[p.signature]
                    p.birds, p.ai_status, p.decode_source = new.birds, new.ai_status, new.decode_source
                    p.sharpness, p.exposure, p.score = new.sharpness, new.exposure, new.score
                    p.focus_status, p.score_source = new.focus_status, new.score_source
            self.persist()
            self.refresh_groups()
            self.statusBar().showMessage(f'通用主体测焦完成 {len(results)} 张，失败 {len(errors)} 张')
            if errors:
                self.error('\n'.join(errors[:20]))

        self.run_job(work, done, blocking=True)

    def analyze(self, scope: str = 'selected') -> None:
        if not self.photos or self.busy:
            return
        if scope == 'visible':
            targets = self.visible_photos()
        elif scope == 'group':
            if self.current and self.current.group:
                targets = [p for p in self.photos if p.group == self.current.group]
            else:
                targets = self.visible_photos()
        elif scope == 'unanalyzed':
            targets = [p for p in self.visible_photos() if p.ai_status == '未分析']
        else:
            targets = self.selected_photos()

        if not targets:
            self.statusBar().showMessage('当前范围内没有需要识别的照片')
            return

        scope_desc = {
            'selected': '明确选中的',
            'group': '当前连拍组内的',
            'unanalyzed': '尚未分析的',
            'visible': '当前视图全部',
        }.get(scope, '选中的')

        result = QMessageBox.question(
            self,
            '开始识别与主体焦点分析',
            f'将分析{scope_desc} {len(targets)} 张照片。\n'
            f'模型/接口：{self.classifier}\n'
            f'非鸟类普通照片焦点识别：{"已开启" if self.detect_non_bird else "已关闭"}\n'
            '首次使用本地大模型会下载权重并构建物种特征缓存；照片仅在本地处理（云端 BirdID 接口除外）。继续？',
        )
        if result != QMessageBox.StandardButton.Yes:
            return

        default_loc = dict(self.location)

        def work(progress):
            self.configure_model_cache()
            from ..birdid import BirdAnalysisEngine

            detector = self.detector
            if detector in ('yolo11n.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt', 'yolo11l-seg.pt'):
                detector = str(self.library.cache / detector)
            if self.engine is None:
                self.engine = BirdAnalysisEngine(
                    detector=detector,
                    classifier=self.classifier,
                    min_area=self.min_bird_area,
                    cache=self.library.cache / 'bioclip',
                    detect_non_bird=self.detect_non_bird,
                    use_regional_prior=self.use_regional_prior,
                    multi_bird_policy=self.multi_bird_policy,
                    api_config=self.api_config,
                    progress=progress.emit,
                )

            results: list[Photo] = []
            errors: list[str] = []
            for n, p in enumerate(targets):
                if self.cancelled:
                    break
                copy = replace(p)
                try:
                    # Only fill location if photo has none (NEVER overwrite EXIF GPS or custom location!)
                    if not copy.location or (copy.location.get('region', '未指定') == '未指定' and not copy.location.get('place')):
                        copy.location = dict(default_loc)
                    self.engine.analyze(copy)
                    results.append(copy)
                except Exception as exc:
                    errors.append(f'{Path(p.path).name}: {exc}')
                progress.emit(n + 1, len(targets), f'识别与测焦 {n + 1}/{len(targets)} · {self.engine.device}')
            return results, errors

        def done(res):
            results, errors = res
            index = {p.signature: p for p in results}
            for p in self.photos:
                if p.signature in index:
                    new = index[p.signature]
                    p.birds = new.birds
                    p.ai_status = new.ai_status
                    p.location = new.location
                    p.decode_source = new.decode_source
                    p.width, p.height = new.width, new.height
                    p.sharpness = new.sharpness
                    p.exposure = new.exposure
                    p.score = new.score
                    p.focus_status = new.focus_status
                    p.score_source = new.score_source
            self.persist()
            self.refresh_groups()
            self.statusBar().showMessage(f'分析完成 {len(results)} 张，失败 {len(errors)} 张')
            if errors:
                self.error('\n'.join(errors[:20]))

        self.run_job(work, done, blocking=True)

    def recycle(self, all_rejected: bool = False) -> None:
        if self.busy:
            return
        if all_rejected:
            targets = [p for p in self.photos if p.mark == 'reject']
        else:
            targets = [p for p in self.selected_photos() if p.mark == 'reject']
        if not targets:
            return

        dialog = QMessageBox(self)
        dialog.setWindowTitle('移入系统回收站')
        scope_text = '全部待删除的' if all_rejected else '选中的'
        dialog.setText(
            f'将{scope_text} {len(targets)} 个原文件移入系统回收站？\n'
            'RAW 与 JPEG 各自独立，仅移动下列文件；移动失败不会永久删除，移入后可在系统回收站恢复。'
        )
        dialog.setDetailedText('\n'.join(p.path for p in targets))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if dialog.exec() != QMessageBox.StandardButton.Yes:
            return

        def done(result):
            removed, errors = result
            ids = {p.signature for p in removed}
            self.photos = [p for p in self.photos if p.signature not in ids]
            self.library.forget(ids, remove_cache_files=True)
            self.persist()
            self.refresh_groups()
            self.statusBar().showMessage(f'已移入系统回收站 {len(removed)} 个原文件并清理对应预览缓存')
            if errors:
                self.error('\n'.join(errors))

        self.run_job(lambda progress: trash_photos(targets), done, blocking=True)

    def closeEvent(self, event) -> None:
        if self.jobs:
            self.cancelled = True
            self.statusBar().showMessage('后台任务正在安全停止，请处理结束后关闭窗口')
            event.ignore()
        else:
            self.persist()
            self.save_preferences()
            event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, 'film'):
            QTimer.singleShot(0, self.load_visible_icons)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName('BirdCull')
    app.setOrganizationName('BirdCull')
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        inputs = [Path(arg) for arg in sys.argv[1:] if Path(arg).exists()]
        if inputs:
            window.import_paths(inputs)
    sys.exit(app.exec())
