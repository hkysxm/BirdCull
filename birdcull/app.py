from __future__ import annotations

import os
import json
import sys
from dataclasses import replace
from pathlib import Path
from datetime import datetime

from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QObject, Signal, QRunnable, QThreadPool, QSize, QRectF, QStandardPaths, QTimer, QPointF, QPoint
from PySide6.QtGui import QAction, QKeySequence, QPixmap, QColor, QPen, QShortcut, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QListWidget, QListWidgetItem, QSplitter, QGraphicsView,
    QGraphicsScene, QAbstractItemView, QLineEdit, QProgressBar, QDialog, QFormLayout,
    QSpinBox, QDoubleSpinBox, QDialogButtonBox, QCheckBox, QComboBox)

from .models import DEFAULT_CLASSIFIER, PRESETS, model_spec
from .cache import configured_cache, save_cache_location, relocate_cache
from .core import Library, Photo, discover, group_photos, read_image, trash_photos, signature, SUPPORTED

STYLE = '''
QWidget { background: #14191c; color: #dce3e6; font-size: 13px; }
QMainWindow, QDialog { background: #14191c; }
QLabel#brand { font-size: 23px; font-weight: 700; color: #d2f49b; }
QLabel#muted { color: #8d9aa1; }
QLabel#heading { font-size: 18px; font-weight: 600; }
QPushButton { background: #252e32; border: 1px solid #364147; padding: 8px 12px; border-radius: 6px; }
QPushButton:hover { background: #354146; }
QPushButton:disabled { color: #627078; }
QPushButton#primary { background: #c6ec91; color: #192211; font-weight: 600; border: none; }
QPushButton#danger { color: #ffaba1; }
QListWidget { background: #192024; border: 0; outline: 0; padding: 5px; }
QListWidget::item { padding: 8px; border-radius: 5px; }
QListWidget::item:selected { background: #354535; color: #e0f7c0; }
QListWidget::item:hover { background: #283338; }
QLineEdit, QSpinBox, QDoubleSpinBox { background: #20292d; border: 1px solid #364147; border-radius: 5px; padding: 7px; }
QGraphicsView { border: 0; background: #0c1012; }
QProgressBar { border: none; background: #252e32; max-height: 5px; }
QProgressBar::chunk { background: #bce98b; }
QSplitter::handle { background: #293136; width: 1px; }
QStatusBar { color: #93a0a6; }
'''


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

    def run(self):
        try:
            self.signals.done.emit(self.work(self.signals.progress))
        except Exception as exc:
            self.signals.error.emit(f'{type(exc).__name__}: {exc}')
        finally:
            self.signals.finished.emit()


class Viewer(QGraphicsView):
    zoom_changed = Signal(str)
    needs_full = Signal(float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.pixmap = None
        self.photo = None
        self.full = False
        self.fitted = True
        self.zoom_anchor = None

    def show_image(self, image, photo, full=False):
        self.scene().clear()
        self.pixmap = self.scene().addPixmap(QPixmap.fromImage(ImageQt(image)))
        self.photo, self.full = photo, full
        self.scene().setSceneRect(self.pixmap.boundingRect())
        self.draw_boxes()
        self.fit()

    def draw_boxes(self):
        if not self.pixmap or not self.photo:
            return
        with Image.open(self.photo.preview) as preview:
            pw, ph = preview.size
        sx, sy = self.pixmap.pixmap().width()/pw, self.pixmap.pixmap().height()/ph
        pen = QPen(QColor('#c6ec91'), 1.5)
        pen.setCosmetic(True)
        for n, bird in enumerate(self.photo.birds):
            a, b, c, d = bird['box']
            self.scene().addRect(a*sx, b*sy, (c-a)*sx, (d-b)*sy, pen)

    def fit(self):
        self.fitted = True
        if self.pixmap:
            self.scene().setSceneRect(self.pixmap.boundingRect())
            self.fitInView(self.pixmap.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_changed.emit('适应窗口')

    def apply_zoom(self, factor, pos=None, point=None):
        pos = pos if pos is not None else self.viewport().rect().center()
        point = point if point is not None else self.mapToScene(pos)
        self.fitted = False
        rect = self.pixmap.boundingRect()
        margin = max(rect.width(), rect.height(), self.viewport().width() / max(.03, factor))
        self.scene().setSceneRect(rect.adjusted(-margin, -margin, margin, margin))
        self.resetTransform()
        scale = factor / self.devicePixelRatioF()
        self.scale(scale, scale)
        offset = self.viewport().rect().center() - pos
        self.centerOn(point.x() + offset.x()/scale, point.y() + offset.y()/scale)
        source = ('预览 · 解码中' if not self.full else
                  self.photo.decode_source if self.photo and '内嵌' in self.photo.decode_source else '原图')
        self.zoom_changed.emit(f'{factor * 100:.0f}% · {source}')

    def zoom(self, factor):
        if not self.pixmap:
            return
        if not self.full:
            pos = self.viewport().rect().center()
            point = self.mapToScene(pos)
            size = self.pixmap.pixmap().size()
            self.zoom_anchor = (point.x()/size.width(), point.y()/size.height(), pos.x(), pos.y(), None)
            self.needs_full.emit(factor)
            return
        self.apply_zoom(factor)

    def focus_bird(self, bird):
        if not self.pixmap:
            return
        with Image.open(self.photo.preview) as preview:
            pw, ph = preview.size
        a, b, c, d = bird['box']
        sx, sy = self.pixmap.pixmap().width()/pw, self.pixmap.pixmap().height()/ph
        self.centerOn((a+c)*sx/2, (b+d)*sy/2)

    def wheelEvent(self, event):
        if not self.pixmap:
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta:
            event.ignore()
            return
        pos = event.position().toPoint()
        scale = self.transform().m11() * self.devicePixelRatioF()
        target = min(8., max(.03, scale * (1.2 if delta > 0 else 1/1.2)))
        if not self.full:
            point = self.mapToScene(pos)
            size = self.pixmap.pixmap().size()
            self.zoom_anchor = (point.x()/size.width(), point.y()/size.height(), pos.x(), pos.y(), size.width())
            self.apply_zoom(target, pos)
            self.needs_full.emit(target)
        else:
            self.apply_zoom(target, pos)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.zoom(1.) if self.fitted else self.fit()
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()


class Settings(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('分组与本地识别设置')
        self.resize(590, 330)
        form = QFormLayout(self)
        self.gap = QSpinBox(); self.gap.setRange(1, 240); self.gap.setValue(parent.gap)
        self.distance = QDoubleSpinBox(); self.distance.setRange(.01, .4)
        self.distance.setSingleStep(.01); self.distance.setValue(parent.distance)
        self.detector = QLineEdit(parent.detector)
        self.classifier = QLineEdit(parent.classifier)
        self.imported_models = list(parent.imported_models)
        self.model_selector = QComboBox()
        for label, value in PRESETS: self.model_selector.addItem(label, value)
        for value in self.imported_models: self.model_selector.addItem('本地：' + Path(value).name, value)
        self.model_selector.addItem('自定义模型（填写下方路径 / ID）', '')
        def update_selector():
            index = self.model_selector.findData(self.classifier.text().strip())
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentIndex(index if index >= 0 else self.model_selector.count()-1)
            self.model_selector.blockSignals(False)
        self.model_selector.currentIndexChanged.connect(lambda i: self.classifier.setText(self.model_selector.itemData(i)) if self.model_selector.itemData(i) else None)
        self.classifier.textChanged.connect(update_selector); update_selector()
        self.classifier.setPlaceholderText('本地目录 / Hugging Face ID；OpenCLIP ID 加 hf-hub:')
        classifier_row = QHBoxLayout(); classifier_row.addWidget(self.classifier)
        import_model = QPushButton('导入本地模型…'); classifier_row.addWidget(import_model)
        import_model.clicked.connect(self.import_model)
        detector_row = QHBoxLayout(); detector_row.addWidget(self.detector)
        import_detector = QPushButton('选择权重…'); detector_row.addWidget(import_detector)
        def choose_detector():
            file, _ = QFileDialog.getOpenFileName(self, '选择含 bird 类别的 YOLO 模型', '', 'YOLO 模型 (*.pt)')
            if file: self.detector.setText(file)
        import_detector.clicked.connect(choose_detector)
        self.cache_path = QLineEdit(str(parent.library.cache))
        cache_row = QHBoxLayout(); cache_row.addWidget(self.cache_path)
        browse = QPushButton('选择…'); cache_row.addWidget(browse)
        def choose_cache():
            folder = QFileDialog.getExistingDirectory(self, '选择空的缓存目录', self.cache_path.text())
            if folder: self.cache_path.setText(folder)
        browse.clicked.connect(choose_cache)
        self.migrate_cache = QCheckBox('迁移旧缓存（含预览、目录库、标记及应用内模型）；保留旧目录备份')
        self.migrate_cache.setChecked(True)
        form.addRow('缓存目录', cache_row)
        form.addRow(self.migrate_cache)
        form.addRow(QLabel('不迁移将使用空照片库。原始照片和 Python 依赖环境不会移动。'))
        form.addRow('鸟种模型', self.model_selector)
        form.addRow('同机位最大间隔（分钟）', self.gap)
        form.addRow('场景差异阈值（越小越严格）', self.distance)
        form.addRow('检测模型路径 / 名称', detector_row)
        form.addRow('模型目录 / Hugging Face ID', classifier_row)
        self.region = QComboBox()
        self.region.addItems(['未指定', '中国大陆', '中国香港', '中国澳门', '中国台湾', '东亚', '东南亚', '南亚', '欧洲', '非洲', '北美洲', '南美洲', '大洋洲', '南极洲', '其他'])
        self.region.setCurrentText(parent.location.get('region', '未指定'))
        self.place = QLineEdit(parent.location.get('place', '')); self.place.setPlaceholderText('城市 / 保护区 / 经纬度')
        self.min_area = QDoubleSpinBox(); self.min_area.setDecimals(3); self.min_area.setRange(.001, 5.)
        self.min_area.setValue(parent.min_bird_area * 100); self.min_area.setSuffix('%')
        form.addRow('拍摄地区（手动选择）', self.region)
        form.addRow('拍摄地点', self.place)
        form.addRow('最小鸟框占画面比例', self.min_area)
        form.addRow(QLabel('地点仅记录于本地；目前不按地区排除鸟种，避免误排迁徙/迷鸟。'))
        note = QLabel('启动脚本默认安装 AI 依赖；首次分析会下载模型。\nBioCLIP 2.5 首次下载约 3.94GB，首次生成词表较慢。\n照片仅在本机处理。GPU 自动选择 CUDA → MPS → CPU。\nMerlin 尚未接入；默认模型不覆盖所有鸟种。')
        note.setWordWrap(True); form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        form.addRow(buttons)


    def select_model_directory(self, directory):
        path = str(Path(directory).expanduser().resolve())
        model_spec(path)
        if path not in self.imported_models:
            self.imported_models = [path] + self.imported_models[:9]
            self.model_selector.insertItem(0, '本地：' + Path(path).name, path)
        self.classifier.setText(path)

    def import_model(self):
        directory = QFileDialog.getExistingDirectory(self, '选择完整 OpenCLIP 或 Transformers 图像分类模型目录')
        if directory:
            try: self.select_model_directory(directory)
            except (OSError, ValueError) as exc: QMessageBox.warning(self, '模型目录不完整', str(exc))

    def accept(self):
        try: model_spec(self.classifier.text())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '模型设置无效', str(exc)); return
        super().accept()


class Window(QMainWindow):
    def __init__(self, cache=None):
        super().__init__()
        self.setWindowTitle('BirdCull · 鸟类摄影选片')
        self.resize(1450, 940)
        data_root = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        self.cache_config = (Path(cache).parent if cache is not None else data_root) / 'cache-location.json'
        cache = Path(cache).resolve() if cache is not None else configured_cache(self.cache_config, data_root / 'cache')
        self.library = Library(cache)
        self.configure_model_cache()
        self.photos = []; self.current = None; self.mode = '@all'
        self.jobs = set(); self.busy = False; self.cancelled = False
        self.pool = QThreadPool(self); self.pool.setMaxThreadCount(2)
        self.load_token = 0; self.full_pending = None
        self.gap, self.distance = 20, .09
        self.detector, self.classifier = 'yolo11s-seg.pt', DEFAULT_CLASSIFIER
        self.imported_models = []
        self.location = {'region': '未指定', 'place': ''}
        self.min_bird_area = .0003
        try:
            config = json.loads((self.library.cache / 'preferences.json').read_text('utf-8'))
            self.location = config.get('location', self.location)
            self.detector = config.get('detector', self.detector)
            self.classifier = config.get('classifier', self.classifier)
            if not config.get('model_selection_version') and self.classifier == 'dima806/bird_species_image_detection':
                self.classifier = DEFAULT_CLASSIFIER
            self.imported_models = [p for p in config.get('imported_models', []) if isinstance(p,str)][:10]
            self.min_bird_area = float(config.get('min_bird_area', self.min_bird_area))
        except (OSError, ValueError, TypeError):
            pass
        self.engine = None
        base = QWidget(); self.setCentralWidget(base)
        outer = QVBoxLayout(base); outer.setContentsMargins(18, 14, 18, 8); outer.setSpacing(12)
        header = QHBoxLayout()
        brand = QLabel('BirdCull'); brand.setObjectName('brand'); header.addWidget(brand)
        subtitle = QLabel('鸟类摄影 · 本地选片'); subtitle.setObjectName('muted'); header.addWidget(subtitle)
        header.addStretch()
        self.settings_button = self.button('设置', self.settings, header)
        self.import_button = self.button('＋ 导入文件夹', self.import_folder, header, 'primary')
        self.import_files_button = self.button('＋ 选择照片', self.import_files, header)
        self.ai_button = self.button('识别所选', self.analyze, header)
        self.ai_all_button = self.button('识别当前视图', lambda: self.analyze('visible'), header)
        self.cancel_button = self.button('停止', self.cancel, header); self.cancel_button.hide()
        outer.addLayout(header)
        self.progress = QProgressBar(); self.progress.setTextVisible(False); self.progress.hide(); outer.addWidget(self.progress)
        split = QSplitter(); outer.addWidget(split, 1)
        left = QWidget(); left_layout = QVBoxLayout(left); left_layout.setContentsMargins(0, 0, 10, 0)
        label = QLabel('照片库'); label.setObjectName('heading'); left_layout.addWidget(label)
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索文件名 / 鸟种'); self.search.textChanged.connect(self.refresh_film)
        left_layout.addWidget(self.search)
        self.groups = QListWidget(); self.groups.currentItemChanged.connect(self.select_group); left_layout.addWidget(self.groups, 1)
        self.regroup_button = self.button('重新自动分组', self.regroup, left_layout)
        self.merge_button = self.button('将所选照片合为一组', self.merge, left_layout)
        self.split_button = self.button('将所选照片独立分组', self.split_selected, left_layout)
        split.addWidget(left)
        middle = QWidget(); ml = QVBoxLayout(middle); ml.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.title = QLabel('导入照片，开始挑选'); self.title.setObjectName('heading'); toolbar.addWidget(self.title); toolbar.addStretch()
        self.button('适应 F', lambda: self.viewer.fit(), toolbar)
        self.button('100%  1', lambda: self.viewer.zoom(1.), toolbar)
        self.button('200%  2', lambda: self.viewer.zoom(2.), toolbar)
        ml.addLayout(toolbar)
        self.viewer = Viewer(); self.viewer.needs_full.connect(self.load_full); ml.addWidget(self.viewer, 1)
        controls = QHBoxLayout()
        self.zoom_label = QLabel('适应窗口'); self.viewer.zoom_changed.connect(self.zoom_label.setText); controls.addWidget(self.zoom_label)
        controls.addStretch()
        self.button('✓ 保留 P', lambda: self.mark('pick'), controls)
        self.button('× 待删除 X', lambda: self.mark('reject'), controls)
        self.button('取消标记 U', lambda: self.mark(''), controls)
        ml.addLayout(controls)
        self.film = QListWidget(); self.film.setViewMode(QListWidget.ViewMode.IconMode)
        self.film.setFlow(QListWidget.Flow.LeftToRight); self.film.setWrapping(False)
        self.film.setMovement(QListWidget.Movement.Static)
        self.film.setIconSize(QSize(150, 100)); self.film.setGridSize(QSize(180, 156)); self.film.setFixedHeight(178)
        self.film.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.film.horizontalScrollBar().valueChanged.connect(self.load_visible_icons)
        self.loaded_icons = set()
        self.film.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.film.currentItemChanged.connect(self.select_photo); ml.addWidget(self.film)
        split.addWidget(middle)
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(10, 0, 0, 0)
        label = QLabel('照片详情'); label.setObjectName('heading'); rl.addWidget(label)
        self.info = QLabel('支持 RAW / JPEG / TIFF\n\n← → 切换照片\nP 保留 · X 待删除 · U 取消\nF 适应 · 1 / 2 原图倍率\n双击切换放大，左键拖动画面\nCtrl / ⌘ 多选后可合组')
        self.info.setWordWrap(True); self.info.setTextFormat(Qt.TextFormat.PlainText); rl.addWidget(self.info)
        label = QLabel('鸟主体 / 识别候选'); label.setObjectName('muted'); rl.addWidget(label)
        self.bird_list = QListWidget()
        self.bird_list.setWordWrap(True); self.bird_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.bird_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bird_list.currentRowChanged.connect(self.focus_bird); rl.addWidget(self.bird_list, 1)
        self.remove_bird_button = self.button('删除所选误检鸟框', self.remove_bird, rl)
        self.location_button = self.button('将设置中的地点应用到所选', self.apply_location, rl)
        self.auto_advance = QCheckBox('标记后自动下一张'); self.auto_advance.setChecked(True); rl.addWidget(self.auto_advance)
        self.keep_zoom = QCheckBox('切图保持倍率与位置'); self.keep_zoom.setChecked(True); rl.addWidget(self.keep_zoom)
        self.recycle_button = self.button('移入系统回收站', self.recycle, rl, 'danger'); self.recycle_button.hide()
        note = QLabel('评分仅用于辅助排序，不能保证眼部合焦。\n原文件只在确认移入回收站时移动。'); note.setWordWrap(True); note.setObjectName('muted'); rl.addWidget(note)
        split.addWidget(right); split.setSizes([210, 960, 250])
        left.setMinimumWidth(180); right.setMinimumWidth(220); right.setMaximumWidth(320)
        self.shortcuts = []
        for key, fn in [('P', lambda: self.mark('pick')), ('X', lambda: self.mark('reject')),
                        ('U', lambda: self.mark('')), ('F', self.viewer.fit), ('1', lambda: self.viewer.zoom(1.)),
                        ('2', lambda: self.viewer.zoom(2.)), ('Right', lambda: self.move(1)), ('Left', lambda: self.move(-1))]:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda f=fn: f() if not self.search.hasFocus() else None)
            self.shortcuts.append(shortcut)
        self.refresh_groups()
        self.statusBar().showMessage('准备就绪 · 本机处理照片 · 可递归导入文件夹')

    def button(self, text, callback, layout, name=None):
        button = QPushButton(text); button.clicked.connect(callback)
        if name: button.setObjectName(name)
        layout.addWidget(button)
        return button

    def run_job(self, work, done, blocking=False):
        job = Job(work); self.jobs.add(job)
        job.signals.done.connect(done)
        job.signals.error.connect(self.error)
        job.signals.progress.connect(self.report)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        if blocking:
            self.set_busy(True)
            job.signals.finished.connect(lambda: self.set_busy(False))
        self.pool.start(job)

    def report(self, n, total, message):
        self.progress.setRange(0, total); self.progress.setValue(n)
        self.statusBar().showMessage(message)

    def set_busy(self, value):
        self.busy = value
        for b in (self.remove_bird_button, self.location_button, self.import_files_button, self.ai_all_button, self.import_button, self.ai_button, self.settings_button, self.regroup_button,
                  self.merge_button, self.split_button, self.recycle_button):
            b.setEnabled(not value)
        self.progress.setVisible(value); self.cancel_button.setVisible(value)
        if value: self.cancelled = False

    def cancel(self):
        self.cancelled = True
        self.statusBar().showMessage('将在当前照片处理完成后停止')

    def error(self, message):
        self.full_pending = None
        QMessageBox.warning(self, '处理未完成', message)

    def configure_model_cache(self):
        os.environ['HF_HOME'] = str(self.library.cache / 'huggingface')
        os.environ['YOLO_CONFIG_DIR'] = str(self.library.cache / 'ultralytics')

    def change_cache(self, target, migrate=True):
        target = Path(target).expanduser().resolve()
        if target == self.library.cache.resolve(): return
        if self.jobs:
            self.error('请等待当前导入、预览或识别任务结束后再迁移缓存。'); return
        self.library.save(self.photos)
        active_ids = [p.signature for p in self.photos]
        old_root = self.library.cache.resolve()
        def work(progress):
            destination = relocate_cache(old_root, target, migrate, progress.emit)
            library = Library(destination)
            save_cache_location(self.cache_config, destination)
            return library
        def done(library):
            self.library = library
            self.photos = [Photo(**library.records[sig]) for sig in active_ids if sig in library.records] if migrate else []
            self.current = None; self.load_token += 1; self.full_pending = None
            self.engine = None
            for attr in ('detector', 'classifier'):
                path = Path(getattr(self, attr))
                if migrate and path.is_absolute() and path.resolve().is_relative_to(old_root):
                    setattr(self, attr, str(target/path.resolve().relative_to(old_root)))
            self.configure_model_cache()
            self.save_preferences()
            self.refresh_groups()
            self.statusBar().showMessage(f'缓存已切换到 {target}；旧目录保留为备份')
        self.setEnabled(False)
        self.run_job(work, done, True)
        # Migration holds an immutable snapshot; shortcuts cannot edit marks while copying.
        job = next(job for job in self.jobs)
        job.signals.finished.connect(lambda: self.setEnabled(True))

    def save_preferences(self):
        (self.library.cache / 'preferences.json').write_text(json.dumps({
            'location': self.location, 'detector': self.detector,
            'classifier': self.classifier, 'min_bird_area': self.min_bird_area,
            'model_selection_version': 1, 'imported_models': self.imported_models}, ensure_ascii=False), 'utf-8')

    def settings(self):
        dialog = Settings(self)
        if dialog.exec():
            self.imported_models = dialog.imported_models
            self.gap, self.distance = dialog.gap.value(), dialog.distance.value()
            self.detector, self.classifier = dialog.detector.text().strip(), dialog.classifier.text().strip()
            self.location = {'region': dialog.region.currentText(), 'place': dialog.place.text().strip()}
            self.min_bird_area = dialog.min_area.value() / 100
            try:
                self.save_preferences()
                self.engine = None
                if not dialog.cache_path.text().strip(): raise ValueError('缓存路径不能为空')
                self.change_cache(dialog.cache_path.text().strip(), dialog.migrate_cache.isChecked())
            except (OSError, ValueError) as exc:
                self.error(str(exc))

    def import_files(self):
        names, _ = QFileDialog.getOpenFileNames(self, '选择需要导入的照片（可多选）', '',
            '照片 (' + ' '.join('*' + ext for ext in sorted(SUPPORTED)) + ')')
        if names:
            self.import_paths([Path(name) for name in names])

    def import_folder(self):
        folder = QFileDialog.getExistingDirectory(self, '选择照片文件夹')
        if folder: self.import_path(Path(folder))

    def import_path(self, root):
        self.import_paths(root)

    def import_paths(self, sources):
        existing = {p.path: p.signature for p in self.photos}
        def work(progress):
            paths = list(discover(sources)) if isinstance(sources, Path) and sources.is_dir() else (
                [sources] if isinstance(sources, Path) else list(sources))
            paths = list(dict.fromkeys(Path(p).resolve() for p in paths if Path(p).suffix.lower() in SUPPORTED))
            added, errors = [], []
            for n, path in enumerate(paths):
                if self.cancelled: break
                try:
                    if existing.get(str(path.resolve())) != signature(path):
                        photo = self.library.import_one(path)
                        if not photo.location: photo.location = dict(self.location)
                        added.append(photo)
                except Exception as exc: errors.append(f'{path.name}: {exc}')
                progress.emit(n+1, len(paths), f'导入 {n+1}/{len(paths)} · {path.name}')
            return added, errors
        def done(result):
            added, errors = result
            replaced_paths = {p.path for p in added}
            self.photos = [p for p in self.photos if p.path not in replaced_paths] + added
            # Respect persisted manual grouping; assign new photos using automatic scene groups.
            old_groups = {p.signature: p.group for p in self.photos if p.group}
            group_photos(self.photos, self.gap*60, self.distance)
            retained = {}
            for p in self.photos:
                if p.signature in old_groups:
                    retained.setdefault(p.group, set()).add(old_groups[p.signature])
            for p in self.photos:
                if p.signature in old_groups:
                    p.group = old_groups[p.signature]
                elif len(retained.get(p.group, set())) == 1:
                    p.group = next(iter(retained[p.group]))
            self.persist(); self.refresh_groups()
            self.statusBar().showMessage(f'已导入 {len(added)} 张，失败 {len(errors)} 张')
            if errors: self.error('\n'.join(errors[:20]))
        self.run_job(work, done, True)

    def persist(self, photos=None):
        try: self.library.save(self.photos if photos is None else photos)
        except Exception as exc: self.error(f'保存照片库失败：{exc}')

    def refresh_groups(self):
        mode = self.mode
        self.groups.blockSignals(True); self.groups.clear()
        entries = [('@all', f'全部照片    {len(self.photos)}'),
                   ('@pick', f'✓ 已保留    {sum(p.mark == "pick" for p in self.photos)}'),
                   ('@reject', f'× 待删除    {sum(p.mark == "reject" for p in self.photos)}')]
        counts = {}
        for p in sorted(self.photos, key=lambda p: p.timestamp):
            counts.setdefault(p.group, []).append(p)
        for n, (gid, photos) in enumerate(counts.items(), 1):
            entries.append((gid, f'组 {n:02d}    {len(photos)} 张\n{datetime.fromtimestamp(photos[0].timestamp):%m-%d %H:%M}'))
        selected = 0
        for idx, (gid, label) in enumerate(entries):
            item = QListWidgetItem(label); item.setData(Qt.ItemDataRole.UserRole, gid); self.groups.addItem(item)
            if gid == mode: selected = idx
        self.groups.setCurrentRow(selected); self.groups.blockSignals(False)
        self.mode = entries[selected][0]; self.refresh_film()

    def select_group(self, item, previous):
        if item:
            self.mode = item.data(Qt.ItemDataRole.UserRole); self.refresh_film()

    def visible_photos(self):
        query = self.search.text().strip().casefold()
        return sorted([p for p in self.photos if
            (self.mode == '@all' or self.mode == '@pick' and p.mark == 'pick' or
             self.mode == '@reject' and p.mark == 'reject' or p.group == self.mode)
            and (not query or query in (Path(p.path).name + ' ' + ' '.join(
                c['name'] for b in p.birds for c in b.get('candidates', []))).casefold())],
            key=lambda p: (-p.score, p.timestamp, p.path))

    def refresh_film(self):
        current = self.current.signature if self.current else None
        self.film.blockSignals(True); self.film.clear(); self.loaded_icons.clear()
        visible = self.visible_photos(); selected = 0
        for i, p in enumerate(visible):
            mark = {'pick': '✓ ', 'reject': '× '}.get(p.mark, '')
            item = QListWidgetItem(mark + Path(p.path).name + f'\n{p.score:.1f} 分 · {len(p.birds)} 只鸟' if p.ai_status != '未分析'
                                   else mark + Path(p.path).name + f'\n{p.score:.1f} 分 · 未识别')
            item.setData(Qt.ItemDataRole.UserRole, p.signature)
            item.setData(Qt.ItemDataRole.UserRole + 1, p.preview)
            item.setToolTip(p.path); self.film.addItem(item)
            if p.signature == current: selected = i
        self.film.blockSignals(False)
        self.recycle_button.setVisible(self.mode == '@reject')
        self.title.setText(f'{len(visible)} 张照片 · 按质量降序')
        if visible:
            self.film.setCurrentRow(selected)
            self.film.scrollToItem(self.film.currentItem())
            QTimer.singleShot(0, self.load_visible_icons)
        else:
            self.current = None; self.load_token += 1; self.viewer.scene().clear(); self.viewer.pixmap = None
            self.viewer.photo = None; self.info.setText('当前视图没有照片'); self.bird_list.clear()

    def load_visible_icons(self):
        # Decode only the filmstrip's visible window; marking thousands of RAWs stays responsive.
        first = max(0, self.film.horizontalScrollBar().value() // 180 - 2)
        last = min(self.film.count(), first + self.film.viewport().width() // 180 + 6)
        wanted = set(range(first, last))
        for row in self.loaded_icons - wanted:
            item = self.film.item(row)
            if item: item.setIcon(QIcon())
        for row in wanted - self.loaded_icons:
            item = self.film.item(row)
            preview = item.data(Qt.ItemDataRole.UserRole + 1)
            if preview:
                icon = QPixmap(preview).scaled(150, 100, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                item.setIcon(QIcon(icon))
        self.loaded_icons = wanted

    def select_photo(self, item, previous):
        if not item: return
        zoom = None
        center = None
        if self.keep_zoom.isChecked() and self.viewer.pixmap and self.viewer.full and not self.viewer.fitted:
            zoom = self.viewer.transform().m11() * self.viewer.devicePixelRatioF()
            point = self.viewer.mapToScene(self.viewer.viewport().rect().center())
            size = self.viewer.pixmap.pixmap().size()
            center = (point.x()/size.width(), point.y()/size.height())
        sig = item.data(Qt.ItemDataRole.UserRole)
        self.current = next(p for p in self.photos if p.signature == sig)
        self.load_token += 1; self.full_pending = None; self.viewer.zoom_anchor = None
        with Image.open(self.current.preview) as im:
            self.viewer.show_image(im.convert('RGB'), self.current)
        self.update_info()
        if zoom: self.load_full(zoom, center)

    def update_info(self):
        p = self.current
        if not p: return
        self.info.setText(f'{Path(p.path).name}\n\n{datetime.fromtimestamp(p.timestamp):%Y-%m-%d %H:%M:%S}\n{p.time_source}\n\n'
                          f'质量参考  {p.score:.1f} / 100\n锐度指标  {p.sharpness:.1f}\n曝光保留  {p.exposure:.1f}%\n{p.score_source}\n\n'
                          f'{p.ai_status}\n{p.decode_source}\n拍摄地点：{p.location.get("region", "未指定")} {p.location.get("place", "")}\n\n{p.camera.replace("|", " ")}')
        self.bird_list.clear()
        for n, bird in enumerate(p.birds, 1):
            text = f'{n}. {bird["species"]} · 主体分 {bird["score"]:.1f}\n{bird.get("focus_status", "待评估")}\n'
            text += '\n'.join(f'{c["name"]}  {c["confidence"]:.0%} 候选分' for c in bird['candidates'])
            self.bird_list.addItem(text)

    def load_full(self, factor, center=None):
        if not self.current: return
        token = self.load_token; photo = self.current
        anchor = self.viewer.zoom_anchor; self.viewer.zoom_anchor = None
        if self.full_pending and self.full_pending[0] == token:
            self.full_pending = (token, factor, center, anchor); return
        self.full_pending = (token, factor, center, anchor)
        self.statusBar().showMessage('正在解码原始分辨率…')
        def done(image):
            if token == self.load_token:
                target = self.full_pending[1] if self.full_pending else factor
                focus = self.full_pending[2] if self.full_pending else center
                pending_anchor = self.full_pending[3] if self.full_pending else anchor
                self.viewer.show_image(image, photo, True)
                if pending_anchor:
                    u, v, px, py, preview_width = pending_anchor
                    if preview_width:
                        target *= preview_width / image.width
                    self.viewer.apply_zoom(target, QPoint(px, py), QPointF(u*image.width, v*image.height))
                else:
                    self.viewer.zoom(target)
                    if focus: self.viewer.centerOn(focus[0]*image.width, focus[1]*image.height)
                self.full_pending = None
                self.statusBar().showMessage(f'{image.info.get("decode_source", "原图")} {image.width} × {image.height} · 左键拖动 / 滚轮缩放')
            image.close()
        self.run_job(lambda progress: read_image(Path(photo.path), full=True), done)

    def focus_bird(self, row):
        if self.current and 0 <= row < len(self.current.birds):
            self.viewer.focus_bird(self.current.birds[row])

    def apply_location(self):
        targets = self.selected_photos()
        for photo in targets: photo.location = dict(self.location)
        self.persist(targets); self.update_info()
        self.statusBar().showMessage(f'已更新 {len(targets)} 张照片的拍摄地点')

    def remove_bird(self):
        if self.busy or not self.current: return
        row = self.bird_list.currentRow()
        if not 0 <= row < len(self.current.birds): return
        p = self.current
        del p.birds[row]
        if p.birds:
            weakest = min(p.birds, key=lambda b:b['score'])
            p.sharpness, p.exposure, p.score = weakest['sharpness'], weakest['exposure'], weakest['score']
        else:
            p.sharpness = p.exposure = p.score = 0.
            p.score_source = '无鸟主体（已人工移除误检）'
        p.ai_status = f'人工复核 · {len(p.birds)} 只鸟'
        self.persist([p]); self.refresh_groups()

    def selected_photos(self):
        ids = {i.data(Qt.ItemDataRole.UserRole) for i in self.film.selectedItems()}
        return [p for p in self.photos if p.signature in ids]

    def mark(self, mark):
        selected = self.selected_photos()
        if not selected: return
        row = self.film.currentRow()
        for p in selected: p.mark = mark
        self.persist(selected)
        if self.mode in ('@pick', '@reject'):
            self.refresh_groups()
        else:
            self.groups.item(1).setText(f'✓ 已保留    {sum(p.mark == "pick" for p in self.photos)}')
            self.groups.item(2).setText(f'× 待删除    {sum(p.mark == "reject" for p in self.photos)}')
            by_id = {p.signature: p for p in selected}
            for item in self.film.selectedItems():
                p = by_id[item.data(Qt.ItemDataRole.UserRole)]
                prefix = {'pick': '✓ ', 'reject': '× '}.get(p.mark, '')
                item.setText(prefix + Path(p.path).name + '\n' + item.text().split('\n')[-1])
        if self.auto_advance.isChecked() and len(selected) == 1:
            # In a filtered view a removed item shifts the next item into its row.
            visible_ids = {p.signature for p in self.visible_photos()}
            step = 1 if selected[0].signature in visible_ids else 0
            self.film.setCurrentRow(min(row + step, self.film.count()-1))

    def move(self, step):
        if self.film.count(): self.film.setCurrentRow(max(0, min(self.film.count()-1, self.film.currentRow()+step)))

    def regroup(self):
        group_photos(self.photos, self.gap*60, self.distance); self.persist(); self.refresh_groups()

    def merge(self):
        selected = self.selected_photos()
        if len(selected) < 2: return
        gid = 'manual-' + selected[0].signature[:12]
        for p in selected: p.group = gid
        self.persist(); self.refresh_groups()

    def split_selected(self):
        for p in self.selected_photos(): p.group = 'single-' + p.signature[:12]
        self.persist(); self.refresh_groups()

    def analyze(self, scope="selected"):
        if not self.photos: return
        targets = self.visible_photos() if scope == 'visible' else self.selected_photos()
        if not targets:
            self.statusBar().showMessage('请先选择要识别的照片')
            return
        result = QMessageBox.question(self, '本地识别', f'分析明确选择的 {len(targets)} 张照片。\n首次使用将下载检测和鸟种模型；BioCLIP 首次还需生成词表缓存，可能较慢。照片不会上传。\n基础模式用户需重新运行默认启动脚本安装 AI 依赖。继续？')
        if result != QMessageBox.StandardButton.Yes: return
        def work(progress):
            self.configure_model_cache()
            from .inference import LocalBirdID
            detector = self.detector
            if detector in ('yolo11n.pt', 'yolo11s-seg.pt', 'yolo11m-seg.pt'):
                detector = str(self.library.cache / detector)
            if self.engine is None: self.engine = LocalBirdID(detector, self.classifier, min_area=self.min_bird_area, cache=self.library.cache / 'bioclip')
            results, errors = [], []
            for n, p in enumerate(targets):
                if self.cancelled: break
                copy = replace(p)
                try:
                    copy.location = dict(self.location)
                    self.engine.analyze(copy); results.append(copy)
                except Exception as exc: errors.append(f'{Path(p.path).name}: {exc}')
                progress.emit(n+1, len(targets), f'本地识别 {n+1}/{len(targets)} · {self.engine.device}')
            return results, errors
        def done(result):
            results, errors = result; index = {p.signature: p for p in results}
            # Keep marks made while inference was running.
            for p in self.photos:
                if p.signature in index:
                    new = index[p.signature]
                    p.birds, p.ai_status, p.location, p.decode_source = new.birds, new.ai_status, new.location, new.decode_source
                    p.sharpness, p.exposure, p.score, p.score_source = new.sharpness, new.exposure, new.score, new.score_source
            self.persist(); self.refresh_groups()
            self.statusBar().showMessage(f'识别完成 {len(results)} 张，失败 {len(errors)} 张')
            if errors: self.error('\n'.join(errors[:20]))
        self.run_job(work, done, True)

    def recycle(self):
        selected = [p for p in self.selected_photos() if p.mark == 'reject']
        if not selected: return
        dialog = QMessageBox(self)
        dialog.setWindowTitle('移入系统回收站')
        dialog.setText(f'将选中的 {len(selected)} 个原文件移入系统回收站？\nRAW 与 JPEG 各自独立，仅移动下列所选文件。')
        dialog.setDetailedText('\n'.join(p.path for p in selected))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if dialog.exec() != QMessageBox.StandardButton.Yes: return
        def done(result):
            removed, errors = result; ids = {p.signature for p in removed}
            self.photos = [p for p in self.photos if p.signature not in ids]
            self.library.forget(ids)
            self.persist(); self.refresh_groups()
            self.statusBar().showMessage(f'已移入回收站 {len(removed)} 个文件')
            if errors: self.error('\n'.join(errors))
        self.run_job(lambda progress: trash_photos(selected), done, True)

    def closeEvent(self, event):
        if self.jobs:
            self.cancelled = True
            self.statusBar().showMessage('任务正在停止，请处理结束后关闭窗口')
            event.ignore()
        else:
            self.persist(); event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'film'):
            QTimer.singleShot(0, self.load_visible_icons)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('BirdCull'); app.setOrganizationName('BirdCull')
    app.setStyle('Fusion'); app.setStyleSheet(STYLE)
    window = Window(); window.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir(): window.import_path(Path(sys.argv[1]))
    sys.exit(app.exec())
