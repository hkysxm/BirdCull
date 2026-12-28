"""Global screenshot region snipping overlay and interactive bird-recognition dialog."""
from __future__ import annotations

import copy
from datetime import date, datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QDateTime, QObject, QPoint, QRect, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..birdid import rerank_photo_for_location
from ..ebird import fetch_ebird_local_species
from ..location import (
    detect_location_by_ip,
    format_location,
    location_to_species_realm,
    normalize_location,
    realm_display_name,
    season_label_for_month,
)
from ..models import Photo
from ..taxonomy import is_species_in_realm
from .dialogs import LocationSearchWidget, SpeciesPickerDialog
from .viewer import pil_to_qimage

# Module-level holder keeps in-flight QRunnable objects alive even if dialog closes early.
_ACTIVE_SCREENSHOT_JOBS: set[QRunnable] = set()

MIN_SNIP_PIXELS = 12


def qpixmap_to_pil(pixmap: QPixmap) -> Image.Image:
    """Convert a Qt ``QPixmap`` to an independent RGB ``PIL.Image.Image`` respecting row stride."""
    if pixmap.isNull():
        raise ValueError('截图内容为空，无法转换。')
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    if w <= 0 or h <= 0:
        raise ValueError('截图尺寸无效。')
    bpl = qimg.bytesPerLine()
    raw = bytes(qimg.constBits())[: bpl * h]
    return Image.frombuffer('RGB', (w, h), raw, 'raw', 'RGB', bpl, 1).copy()


def _overlay_species_short(subj: dict[str, Any]) -> str:
    """Return concise species label to paint on the image box, honoring local-first rules."""
    raw_species = str(subj.get('species', '')).strip()
    cands = subj.get('candidates') if isinstance(subj.get('candidates'), list) else []
    top_cand = cands[0] if (cands and isinstance(cands[0], dict)) else None
    top_is_local = bool(
        top_cand is not None
        and top_cand.get('regional_boost')
        and not top_cand.get('non_local_suspect')
        and float(top_cand.get('confidence', 0.0) or 0.0) >= 0.01
    )
    if subj.get('manual_species'):
        short = raw_species.split(' / ')[0]
    elif top_is_local and top_cand is not None:
        short = str(top_cand.get('name') or '').strip().split(' / ')[0]
    elif top_cand is not None and top_cand.get('non_local_suspect'):
        short = ''
    else:
        is_suspect = (
            raw_species.startswith('疑似：')
            or '非本地' in raw_species
            or '待确认' in raw_species
        )
        short = '' if is_suspect else raw_species.split(' / ')[0]
    if len(short) > 16:
        short = short[:15] + '…'
    return short


class ScreenSnipOverlay(QWidget):
    """Frameless top-most frozen-screen overlay for dragging a rectangular bird snip."""

    region_captured = Signal(object)  # PIL.Image.Image
    cancelled = Signal()

    def __init__(self, pixmap: QPixmap, screen_geometry: QRect | None = None, parent=None):
        super().__init__(parent)
        self._pixmap = pixmap
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self._dragging = False
        self._too_small_hint = False
        self._finished = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        if screen_geometry is not None and screen_geometry.isValid():
            self.setGeometry(screen_geometry)
        else:
            dpr = max(0.25, float(pixmap.devicePixelRatio() or 1.0))
            self.resize(max(1, int(round(pixmap.width() / dpr))), max(1, int(round(pixmap.height() / dpr))))

    def selection_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized().intersected(self.rect())

    def logical_to_physical_rect(self, rect: QRect) -> QRect:
        """Map logical widget coordinates into exact physical pixel coordinates on ``self._pixmap``."""
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0 or rect.isEmpty():
            return QRect()
        # Use actual widget-to-pixmap scale so mixed-DPI and injected test pixmaps map identically.
        sx = pw / float(max(1, self.width()))
        sy = ph / float(max(1, self.height()))
        x1 = max(0, min(pw, int(round(rect.x() * sx))))
        y1 = max(0, min(ph, int(round(rect.y() * sy))))
        x2 = max(x1, min(pw, int(round((rect.x() + rect.width()) * sx))))
        y2 = max(y1, min(ph, int(round((rect.y() + rect.height()) * sy))))
        return QRect(x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def crop_logical_rect(self, rect: QRect) -> Image.Image | None:
        phys = self.logical_to_physical_rect(rect)
        if phys.width() < MIN_SNIP_PIXELS or phys.height() < MIN_SNIP_PIXELS:
            return None
        sub = self._pixmap.copy(phys)
        if sub.isNull():
            return None
        return qpixmap_to_pil(sub)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # 1. Draw frozen screen background
        painter.drawPixmap(self.rect(), self._pixmap)
        # 2. Dim whole screen
        painter.fillRect(self.rect(), QColor(0, 0, 0, 128))

        sel = self.selection_rect()
        if self._dragging and sel.width() >= 2 and sel.height() >= 2:
            phys = self.logical_to_physical_rect(sel)
            if phys.width() > 0 and phys.height() > 0:
                # Clear bright cutout inside selection
                painter.drawPixmap(sel, self._pixmap, phys)
            pen = QPen(QColor('#c9f28e'), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(sel.adjusted(0, 0, -1, -1))

            # Pixel dimension badge
            badge_text = f'{phys.width()} × {phys.height()} px'
            font = QFont(self.font())
            font.setPointSize(10)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_text) + 14
            bh = fm.height() + 8
            bx = max(8, min(self.width() - bw - 8, sel.left()))
            by = sel.top() - bh - 6 if sel.top() - bh - 6 >= 8 else sel.top() + 8
            painter.fillRect(QRect(bx, by, bw, bh), QColor(15, 20, 24, 215))
            painter.setPen(QColor('#c9f28e'))
            painter.drawText(QRect(bx, by, bw, bh), Qt.AlignmentFlag.AlignCenter, badge_text)

        # Floating top help banner
        banner_text = (
            '框选区域过小，请按住左键重新拖动框选鸟类 · 右键或 Esc 取消'
            if self._too_small_hint
            else '拖动框选要识别的鸟类区域 · 松开鼠标立即识别 · 右键或 Esc 取消'
        )
        font = QFont(self.font())
        font.setPointSize(11)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(banner_text) + 28
        th = fm.height() + 14
        tx = max(12, (self.width() - tw) // 2)
        ty = 24
        banner_rect = QRect(tx, ty, tw, th)
        painter.setPen(QPen(QColor('#c9f28e' if not self._too_small_hint else '#f3c86b'), 1))
        painter.setBrush(QColor(18, 22, 25, 225))
        painter.drawRoundedRect(banner_rect, 8, 8)
        painter.setPen(QColor('#eef3f5'))
        painter.drawText(banner_rect, Qt.AlignmentFlag.AlignCenter, banner_text)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if self._finished:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._finished = True
            self.cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._too_small_hint = False
            pt = event.position().toPoint()
            self._origin = pt
            self._current = pt
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and not self._finished:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._finished:
            return
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._current = event.position().toPoint()
            sel = self.selection_rect()
            self._dragging = False
            cropped = self.crop_logical_rect(sel)
            if cropped is None:
                self._origin = None
                self._current = None
                self._too_small_hint = True
                self.update()
                return
            self._finished = True
            self.region_captured.emit(cropped)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and not self._finished:
            self._finished = True
            self.cancelled.emit()
            return
        super().keyPressEvent(event)


class ScreenCaptureSession(QObject):
    """Multi-monitor HiDPI-safe screen snipping coordinator."""

    captured = Signal(object)  # PIL.Image.Image
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._overlays: list[ScreenSnipOverlay] = []
        self._closed = False

    def start(self, *, injected_pixmap: QPixmap | None = None) -> bool:
        self.close_overlays()
        self._closed = False

        if injected_pixmap is not None and not injected_pixmap.isNull():
            overlay = ScreenSnipOverlay(injected_pixmap)
            self._attach_overlay(overlay)
            overlay.show()
            overlay.raise_()
            overlay.activateWindow()
            return True

        screens = QApplication.screens()
        if not screens:
            self.cancelled.emit()
            return False

        cursor_pos = QCursor.pos()
        focus_overlay: ScreenSnipOverlay | None = None

        for screen in screens:
            try:
                pix = screen.grabWindow(0)
            except Exception:
                pix = QPixmap()
            if pix.isNull():
                continue
            geom = screen.geometry()
            overlay = ScreenSnipOverlay(pix, geom)
            self._attach_overlay(overlay)
            overlay.show()
            overlay.setGeometry(geom)
            if geom.contains(cursor_pos):
                focus_overlay = overlay

        if not self._overlays:
            self.cancelled.emit()
            return False

        target = focus_overlay or self._overlays[0]
        target.raise_()
        target.activateWindow()
        target.setFocus()
        return True

    def _attach_overlay(self, overlay: ScreenSnipOverlay) -> None:
        overlay.region_captured.connect(self._on_captured)
        overlay.cancelled.connect(self._on_cancelled)
        self._overlays.append(overlay)

    def _on_captured(self, image: Image.Image) -> None:
        if self._closed:
            return
        self.close_overlays()
        self.captured.emit(image)

    def _on_cancelled(self) -> None:
        if self._closed:
            return
        self.close_overlays()
        self.cancelled.emit()

    def close_overlays(self) -> None:
        self._closed = True
        overlays = list(self._overlays)
        self._overlays.clear()
        for ov in overlays:
            try:
                ov.hide()
                ov.close()
            except Exception:
                pass


class _SilentIPSignals(QObject):
    done = Signal(dict)
    finished = Signal()


class _SilentIPJob(QRunnable):
    def __init__(self):
        super().__init__()
        self.setAutoDelete(False)
        self.signals = _SilentIPSignals()

    def run(self) -> None:
        try:
            loc = detect_location_by_ip(timeout=4.0)
            if isinstance(loc, dict):
                self.signals.done.emit(loc)
        except Exception:
            pass
        finally:
            self.signals.finished.emit()


class _EBirdLookupSignals(QObject):
    done = Signal(int, object)
    finished = Signal()


class _EBirdLookupJob(QRunnable):
    def __init__(
        self,
        req_id: int,
        api_key: str,
        location: dict[str, Any],
        cache_dir: Path | None,
        obs_date: date | None,
    ):
        super().__init__()
        self.setAutoDelete(False)
        self.req_id = req_id
        self.api_key = api_key
        self.location = dict(location)
        self.cache_dir = cache_dir
        self.obs_date = obs_date
        self.signals = _EBirdLookupSignals()

    def run(self) -> None:
        species = None
        try:
            species = fetch_ebird_local_species(
                self.api_key,
                self.location,
                cache_dir=self.cache_dir,
                obs_date=self.obs_date,
            )
        except Exception:
            species = None
        finally:
            self.signals.done.emit(self.req_id, species)
            self.signals.finished.emit()


class ScreenshotIdentifyDialog(QDialog):
    """Interactive dialog displaying screenshot bird ID results with live location & date/time editing."""

    resnip_requested = Signal()
    reidentify_requested = Signal()

    def __init__(
        self,
        parent,
        image: Image.Image,
        *,
        owner=None,
        initial_location: dict[str, Any] | None = None,
        initial_datetime: datetime | None = None,
        auto_ip_refine: bool = False,
    ):
        super().__init__(parent)
        self._owner = owner if owner is not None else parent
        self.setWindowTitle('BirdCull · 截图识鸟')
        self.resize(960, 620)
        self.setMinimumSize(780, 520)

        self._image: Image.Image = image.convert('RGB')
        self._location: dict[str, Any] = normalize_location(initial_location)
        self._obs_datetime: datetime = initial_datetime or datetime.now().replace(microsecond=0)
        self._birds: list[dict[str, Any]] = []
        self._selected_bird_index: int = 0
        self._user_edited_location: bool = False
        self._programmatic_loc_update: bool = False
        self._alive: bool = True
        self._identifying: bool = False
        self._ebird_request_id: int = 0
        self._last_ebird_species: set[str] | None = None
        self._pool = QThreadPool.globalInstance()
        self._local_jobs: set[QRunnable] = set()
        self._saved_photo: Photo | None = None
        self.destroyed.connect(self._mark_destroyed)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # ---- Left pane: Snipped image preview with drawn boxes ----
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        self.preview_header = QLabel(f'📷 截图区域（{self._image.width} × {self._image.height} px）')
        self.preview_header.setObjectName('heading')
        left_layout.addWidget(self.preview_header)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(320, 320)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.preview_label.setStyleSheet(
            'background: #0a0d10; border: 1px solid #242d33; border-radius: 6px;'
        )
        left_layout.addWidget(self.preview_label, 1)

        left_btns = QHBoxLayout()
        left_btns.setSpacing(6)
        self.resnip_button = QPushButton('📷 重新框选')
        self.resnip_button.setToolTip('重新框选屏幕上的鸟类区域')
        self.resnip_button.clicked.connect(self._on_resnip_clicked)
        self.copy_button = QPushButton('📋 复制结果')
        self.copy_button.setToolTip('复制鸟种识别结果、拍摄地点与日期时间到剪贴板')
        self.copy_button.clicked.connect(self.copy_result)
        self.save_button = QPushButton('💾 保存到照片库')
        self.save_button.setObjectName('primary')
        self.save_button.setToolTip('将截图连同当前设置的拍摄地点、拍摄日期时间及鸟种结果保存到 BirdCull 照片库')
        self.save_button.clicked.connect(self.save_to_library)
        left_btns.addWidget(self.resnip_button)
        left_btns.addWidget(self.copy_button)
        left_btns.addWidget(self.save_button)
        left_layout.addLayout(left_btns)
        splitter.addWidget(left)

        # ---- Right pane: Location & DateTime + Recognition Results ----
        right = QWidget()
        right.setMinimumWidth(410)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)

        meta_group = QGroupBox('拍摄地点与日期时间（默认本地 · 修改即刻重排鸟种）')
        meta_layout = QVBoxLayout(meta_group)
        meta_layout.setSpacing(8)

        self.location_search = LocationSearchWidget(self._location, meta_group)
        self.location_search.location_changed.connect(self._on_location_changed)
        meta_layout.addWidget(self.location_search)

        dt_row = QHBoxLayout()
        dt_row.setSpacing(6)
        dt_label = QLabel('拍摄时间')
        self.datetime_edit = QDateTimeEdit()
        self.datetime_edit.setCalendarPopup(True)
        self.datetime_edit.setDisplayFormat('yyyy-MM-dd HH:mm:ss')
        self.datetime_edit.setDateTime(self._datetime_to_qdatetime(self._obs_datetime))
        self.datetime_edit.dateTimeChanged.connect(self._on_datetime_changed)

        self.now_button = QPushButton('设为现在')
        self.now_button.setObjectName('compactBtn')
        self.now_button.clicked.connect(self.reset_datetime_to_now)

        self.season_badge = QLabel('')
        self.season_badge.setObjectName('badgeNeutral')

        dt_row.addWidget(dt_label)
        dt_row.addWidget(self.datetime_edit, 1)
        dt_row.addWidget(self.now_button)
        dt_row.addWidget(self.season_badge)
        meta_layout.addLayout(dt_row)
        right_layout.addWidget(meta_group)

        # Recognition result section
        res_group = QGroupBox('鸟种识别结果（优先本地 · 双击或点下方按钮可切换备选鸟种）')
        res_layout = QVBoxLayout(res_group)
        res_layout.setSpacing(6)

        self.status_label = QLabel('正在识别截图中的鸟类…')
        self.status_label.setObjectName('muted')
        self.status_label.setWordWrap(True)
        res_layout.addWidget(self.status_label)

        self.primary_species_label = QLabel('识别中…')
        self.primary_species_label.setObjectName('heading')
        self.primary_species_label.setWordWrap(True)
        self.primary_species_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        res_layout.addWidget(self.primary_species_label)

        self.subject_selector = QComboBox()
        self.subject_selector.currentIndexChanged.connect(self._on_subject_selected)
        self.subject_selector.hide()
        res_layout.addWidget(self.subject_selector)

        self.candidate_list = QListWidget()
        self.candidate_list.setMinimumHeight(150)
        self.candidate_list.itemDoubleClicked.connect(lambda _item: self.open_species_picker())
        res_layout.addWidget(self.candidate_list, 1)

        self.rerank_hint_label = QLabel('')
        self.rerank_hint_label.setObjectName('muted')
        self.rerank_hint_label.setWordWrap(True)
        res_layout.addWidget(self.rerank_hint_label)
        right_layout.addWidget(res_group, 1)

        # Bottom right action buttons
        right_btns = QHBoxLayout()
        right_btns.setSpacing(6)
        self.pick_species_button = QPushButton('选择备选鸟种…')
        self.pick_species_button.setEnabled(False)
        self.pick_species_button.clicked.connect(self.open_species_picker)
        self.reidentify_button = QPushButton('🔄 重新识别')
        self.reidentify_button.setToolTip('使用当前拍摄地点与日期时间重新运行 AI 检测与辨种')
        self.reidentify_button.clicked.connect(self._on_reidentify_clicked)
        self.close_button = QPushButton('关闭')
        self.close_button.clicked.connect(self.close)
        right_btns.addWidget(self.pick_species_button)
        right_btns.addWidget(self.reidentify_button)
        right_btns.addStretch(1)
        right_btns.addWidget(self.close_button)
        right_layout.addLayout(right_btns)
        splitter.addWidget(right)
        splitter.setSizes([450, 490])

        self._update_season_badge()
        self._render_preview()

        if auto_ip_refine:
            self._start_silent_ip_refine()

    def _mark_destroyed(self, *_args) -> None:
        self._alive = False

    def _is_alive(self) -> bool:
        if not self._alive:
            return False
        try:
            import shiboken6

            return bool(shiboken6.isValid(self))
        except Exception:
            return self._alive

    @staticmethod
    def _datetime_to_qdatetime(dt: datetime) -> QDateTime:
        return QDateTime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)

    @staticmethod
    def _qdatetime_to_datetime(qdt: QDateTime) -> datetime:
        d = qdt.date()
        t = qdt.time()
        return datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second())

    def current_location(self) -> dict[str, Any]:
        return dict(normalize_location(self._location))

    def current_datetime(self) -> datetime:
        return self._obs_datetime

    def current_timestamp(self) -> float:
        return float(self._obs_datetime.timestamp())

    def current_birds(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._birds)

    def current_image(self) -> Image.Image:
        return self._image

    def _use_regional_prior(self) -> bool:
        owner = self._owner
        return bool(getattr(owner, 'use_regional_prior', True))

    def _ebird_api_key(self) -> str:
        owner = self._owner
        cfg = getattr(owner, 'api_config', None) or {}
        return str(cfg.get('ebird_api_key', '') or '').strip()

    def _cache_dir(self) -> Path | None:
        owner = self._owner
        lib = getattr(owner, 'library', None)
        return getattr(lib, 'cache', None) if lib is not None else None

    def _update_season_badge(self) -> None:
        dt = self._obs_datetime
        lat = self._location.get('lat')
        season = season_label_for_month(dt.month, lat=lat)
        self.season_badge.setText(f'{season} · {dt.month}月')

    def _start_silent_ip_refine(self) -> None:
        job = _SilentIPJob()
        self._local_jobs.add(job)
        _ACTIVE_SCREENSHOT_JOBS.add(job)

        def on_done(loc: dict) -> None:
            if not self._is_alive() or self._user_edited_location:
                return
            norm = normalize_location(loc)
            if norm.get('region', '未指定') == '未指定' and not norm.get('place'):
                return
            owner = self._owner
            if owner is not None:
                try:
                    owner._cached_local_location = dict(norm)
                except Exception:
                    pass
            self._programmatic_loc_update = True
            try:
                self._location = dict(norm)
                self.location_search.set_location(norm)
            finally:
                self._programmatic_loc_update = False
            self._update_season_badge()
            if self._birds:
                self.rerank_results(fetch_ebird=True)

        def on_fin() -> None:
            _ACTIVE_SCREENSHOT_JOBS.discard(job)
            if self._is_alive():
                self._local_jobs.discard(job)

        job.signals.done.connect(on_done)
        job.signals.finished.connect(on_fin)
        self._pool.start(job)

    def set_identifying(self, active: bool, message: str = '') -> None:
        self._identifying = bool(active)
        self.reidentify_button.setEnabled(not active)
        self.resnip_button.setEnabled(not active)
        self.save_button.setEnabled(not active)
        if active:
            self.status_label.setText(message or '正在识别截图中的鸟类…')
            self.primary_species_label.setText('识别中…')
            self.pick_species_button.setEnabled(False)
        elif message:
            self.status_label.setText(message)

    def set_progress(self, message: str) -> None:
        if self._is_alive():
            self.status_label.setText(message)

    def set_error(self, message: str) -> None:
        self.set_identifying(False)
        self.status_label.setText(f'识别失败：{message}')
        self.primary_species_label.setText('未能完成识别')
        self.rerank_hint_label.setText('可检查模型设置或点击「重新识别」重试。')

    def set_results(self, birds: list[dict[str, Any]], *, device_label: str = '') -> None:
        self._birds = copy.deepcopy(birds) if isinstance(birds, list) else []
        self._selected_bird_index = 0
        self._last_ebird_species = None
        self.set_identifying(False)

        n = len(self._birds)
        dev_str = f' ({device_label})' if device_label else ''
        if n == 0:
            self.status_label.setText(f'未识别出鸟种{dev_str}')
        elif n == 1 and self._birds[0].get('whole_crop_fallback'):
            self.status_label.setText(f'已对框选区域直接辨识鸟种{dev_str} · 地点：{format_location(self._location)}')
        else:
            self.status_label.setText(f'共检出 {n} 只鸟{dev_str} · 地点：{format_location(self._location)}')

        # Re-apply current location/date ranking immediately in case user edited location while AI ran
        if self._birds:
            self._apply_local_rerank(ebird_species=None, silent=True)
            if self._ebird_api_key() and self._use_regional_prior():
                self._trigger_ebird_rerank()
        else:
            self._refresh_result_widgets()

    def _on_location_changed(self, loc: dict) -> None:
        if not self._programmatic_loc_update:
            self._user_edited_location = True
        self._location = normalize_location(loc)
        self._last_ebird_species = None
        self._update_season_badge()
        if self._saved_photo is not None:
            self.save_button.setText('💾 更新保存到照片库')
        if self._birds:
            self.rerank_results(fetch_ebird=True)

    def _on_datetime_changed(self, qdt: QDateTime) -> None:
        self._obs_datetime = self._qdatetime_to_datetime(qdt)
        self._update_season_badge()
        if self._saved_photo is not None:
            self.save_button.setText('💾 更新保存到照片库')
        if self._birds and self._ebird_api_key() and self._use_regional_prior():
            self._trigger_ebird_rerank()
        else:
            self._refresh_hint_for_datetime()

    def reset_datetime_to_now(self) -> None:
        now = datetime.now().replace(microsecond=0)
        self._obs_datetime = now
        self.datetime_edit.setDateTime(self._datetime_to_qdatetime(now))

    def _refresh_hint_for_datetime(self) -> None:
        if not self._birds:
            return
        dt_str = self._obs_datetime.strftime('%Y-%m-%d %H:%M')
        season = season_label_for_month(self._obs_datetime.month, lat=self._location.get('lat'))
        self.rerank_hint_label.setText(
            f'当前拍摄时间：{dt_str}（{season}）· 保存到照片库或复制结果时将写入此时间与地点。'
        )

    def rerank_results(self, *, fetch_ebird: bool = True) -> None:
        if not self._birds:
            return
        self._apply_local_rerank(ebird_species=self._last_ebird_species, silent=False)
        if fetch_ebird and self._ebird_api_key() and self._use_regional_prior():
            self._trigger_ebird_rerank()

    def _apply_local_rerank(self, *, ebird_species: set[str] | None, silent: bool) -> None:
        temp = Photo(
            path='',
            signature='screenshot',
            preview='',
            timestamp=self.current_timestamp(),
            time_source='截图识鸟',
            camera='屏幕截图',
            width=self._image.width,
            height=self._image.height,
            feature=[],
            birds=self._birds,
            location=dict(self._location),
        )
        stats = rerank_photo_for_location(
            temp,
            self._location,
            use_regional_prior=self._use_regional_prior(),
            local_species=ebird_species,
            top_k=5,
        )
        self._birds = temp.birds
        self._refresh_result_widgets()

        if not silent:
            realm = location_to_species_realm(self._location)
            loc_disp = format_location(self._location)
            dt_str = self._obs_datetime.strftime('%Y-%m-%d %H:%M')
            if stats.get('reranked', 0) > 0:
                src_note = '（含 eBird 实测名录）' if ebird_species else f'（{realm_display_name(realm)}）'
                self.rerank_hint_label.setText(
                    f'⚡ 已按「{loc_disp}」· {dt_str} 毫秒级重排候选项{src_note}，无需重跑模型。'
                )
            else:
                self.rerank_hint_label.setText(
                    f'已刷新「{loc_disp}」本地标记（当前云端接口无本地特征缓存，如需重新推理请点击「重新识别」）。'
                )

    def _trigger_ebird_rerank(self) -> None:
        token = self._ebird_api_key()
        if not token or not self._birds:
            return
        self._ebird_request_id += 1
        req_id = self._ebird_request_id
        job = _EBirdLookupJob(
            req_id,
            token,
            self._location,
            self._cache_dir(),
            self._obs_datetime.date(),
        )
        self._local_jobs.add(job)
        _ACTIVE_SCREENSHOT_JOBS.add(job)

        def on_done(done_id: int, species: object) -> None:
            if not self._is_alive() or done_id != self._ebird_request_id:
                return
            if isinstance(species, set) and species:
                self._last_ebird_species = species
                self._apply_local_rerank(ebird_species=species, silent=False)

        def on_fin() -> None:
            _ACTIVE_SCREENSHOT_JOBS.discard(job)
            if self._is_alive():
                self._local_jobs.discard(job)

        job.signals.done.connect(on_done)
        job.signals.finished.connect(on_fin)
        self._pool.start(job)

    def _refresh_result_widgets(self) -> None:
        # Subject selector (only shown if > 1 bird detected)
        self.subject_selector.blockSignals(True)
        self.subject_selector.clear()
        for idx, subj in enumerate(self._birds):
            sp = str(subj.get('species') or '待确认')
            self.subject_selector.addItem(f'主体 #{idx + 1} · {sp}', idx)
        if 0 <= self._selected_bird_index < len(self._birds):
            self.subject_selector.setCurrentIndex(self._selected_bird_index)
        else:
            self._selected_bird_index = 0
        self.subject_selector.setVisible(len(self._birds) > 1)
        self.subject_selector.blockSignals(False)

        self.candidate_list.clear()
        if not self._birds:
            self.primary_species_label.setText('未检出可识别的鸟类')
            self.pick_species_button.setEnabled(False)
            self._render_preview()
            return

        subj = self._birds[self._selected_bird_index]
        self.pick_species_button.setEnabled(True)
        species_text = str(subj.get('species') or '待确认 / Uncertain')
        manual_tag = '  [手动指定]' if subj.get('manual_species') else ''
        self.primary_species_label.setText(f'#{self._selected_bird_index + 1}  {species_text}{manual_tag}')

        realm = location_to_species_realm(self._location)
        has_loc = bool(self._use_regional_prior() and (realm or self._last_ebird_species))
        cands = subj.get('candidates') if isinstance(subj.get('candidates'), list) else []

        if not cands:
            item = QListWidgetItem('（暂无候选鸟种，可点击「选择备选鸟种…」从 11,150 种鸟类名录中搜索指定）')
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.candidate_list.addItem(item)
        else:
            for rank, c in enumerate(cands, 1):
                if not isinstance(c, dict):
                    continue
                name = str(c.get('name') or '未知鸟种')
                sci = f' ({c["scientific"]})' if c.get('scientific') else ''
                conf = float(c.get('confidence', 0.0) or 0.0)
                conf_str = f'{conf:.1%}' if 0.0 < conf < 0.01 else (f'{conf:.0%}' if conf > 0 else '—')
                if c.get('manual_selected'):
                    tag = '  ✓手动'
                elif c.get('regional_source') == 'eBird':
                    tag = '  ★eBird本地'
                elif c.get('regional_boost'):
                    tag = '  ★本地'
                elif has_loc or c.get('non_local_suspect'):
                    tag = '  [疑似·非本地]'
                else:
                    tag = ''
                item = QListWidgetItem(f'{rank}. {name}{sci}   {conf_str}{tag}')
                item.setData(Qt.ItemDataRole.UserRole, c)
                self.candidate_list.addItem(item)

        self._render_preview()

    def _on_subject_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._birds):
            self._selected_bird_index = idx
            self._refresh_result_widgets()

    def _render_preview(self) -> None:
        qimg = pil_to_qimage(self._image)
        base = QPixmap.fromImage(qimg)
        if base.isNull():
            return

        # Paint boxes & local-first labels directly onto a working copy
        annotated = base.copy()
        if self._birds:
            painter = QPainter(annotated)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            img_w, img_h = annotated.width(), annotated.height()
            stroke = max(2, int(round(min(img_w, img_h) * 0.006)))
            font = QFont(self.font())
            font.setPointSize(max(10, min(18, int(round(min(img_w, img_h) * 0.032)))))
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()

            for idx, subj in enumerate(self._birds):
                box = subj.get('box')
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                # Skip drawing full-frame border for fallback whole-crop unless multiple boxes
                is_whole = bool(subj.get('whole_crop_fallback')) and len(self._birds) == 1
                selected = idx == self._selected_bird_index
                color = QColor('#c9f28e' if selected else '#7ecbff')
                if not is_whole:
                    painter.setPen(QPen(color, stroke))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(QRect(int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1))))

                short = _overlay_species_short(subj)
                label = f'#{idx + 1} {short}' if short else f'#{idx + 1}'
                tw = fm.horizontalAdvance(label) + 12
                th = fm.height() + 6
                lx = max(4, min(img_w - tw - 4, int(x1) + 4))
                ly = max(4, int(y1) - th - 4) if int(y1) - th - 4 >= 4 else min(img_h - th - 4, int(y1) + 4)
                painter.fillRect(QRect(lx, ly, tw, th), QColor(14, 19, 22, 215))
                painter.setPen(color)
                painter.drawText(QRect(lx, ly, tw, th), Qt.AlignmentFlag.AlignCenter, label)
            painter.end()

        avail = self.preview_label.contentsRect().size()
        target_w = max(280, avail.width() - 8)
        target_h = max(280, avail.height() - 8)
        scaled = annotated.scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_preview()

    def open_species_picker(self) -> None:
        if not (0 <= self._selected_bird_index < len(self._birds)):
            return
        subj = self._birds[self._selected_bird_index]
        dlg = SpeciesPickerDialog(
            self,
            subj,
            subject_index=self._selected_bird_index,
            location=self._location,
            use_regional_prior=self._use_regional_prior(),
        )
        if not dlg.exec():
            return
        if dlg.should_restore_auto():
            subj.pop('manual_species', None)
            if isinstance(subj.get('candidates'), list):
                subj['candidates'] = [
                    {**c, 'manual_selected': False}
                    for c in subj['candidates']
                    if isinstance(c, dict)
                ]
            self.rerank_results(fetch_ebird=False)
            return

        chosen = dlg.selected_species()
        if chosen:
            self.apply_manual_species(self._selected_bird_index, chosen)

    def apply_manual_species(self, index: int, chosen: dict[str, Any]) -> bool:
        if not (0 <= index < len(self._birds)):
            return False
        subj = self._birds[index]
        sci = str(chosen.get('scientific') or '').strip()
        name = str(chosen.get('name') or '').strip() or sci or '待确认'
        realm = location_to_species_realm(self._location)
        is_local = (
            bool(is_species_in_realm(sci, realm))
            if (realm and sci)
            else bool(chosen.get('regional_boost', False))
        )
        manual_entry = {
            'name': name,
            'name_zh': str(chosen.get('name_zh') or ''),
            'name_en': str(chosen.get('name_en') or ''),
            'scientific': sci,
            'confidence': float(chosen.get('confidence', 1.0) or 1.0),
            'score_type': 'manual',
            'uncalibrated': False,
            'regional_boost': is_local,
            'regional_source': 'IOC' if is_local else '',
            'manual_selected': True,
            'non_local_suspect': False,
        }
        old_cands = [c for c in (subj.get('candidates') or []) if isinstance(c, dict)]
        key_new = (sci or name).casefold()
        kept = [
            {**c, 'manual_selected': False}
            for c in old_cands
            if (str(c.get('scientific') or c.get('name') or '').casefold() != key_new)
        ]
        subj['candidates'] = [manual_entry, *kept[:4]]
        subj['species'] = name
        subj['manual_species'] = True
        if self._saved_photo is not None:
            self.save_button.setText('💾 更新保存到照片库')
        self._refresh_result_widgets()
        self.rerank_hint_label.setText(f'✓ 已手动指定主体 #{index + 1} 鸟种：{name}')
        return True

    def format_result_text(self) -> str:
        loc_disp = format_location(self._location)
        dt_str = self._obs_datetime.strftime('%Y-%m-%d %H:%M:%S')
        lines = [
            f'拍摄地点：{loc_disp}',
            f'拍摄时间：{dt_str}',
        ]
        if not self._birds:
            lines.append('识别结果：未检出鸟种')
        else:
            for idx, subj in enumerate(self._birds, 1):
                sp = str(subj.get('species') or '待确认')
                cands = subj.get('candidates') if isinstance(subj.get('candidates'), list) else []
                top = cands[0] if (cands and isinstance(cands[0], dict)) else None
                sci = f' ({top["scientific"]})' if (top and top.get('scientific')) else ''
                lines.append(f'鸟类 #{idx}：{sp}{sci}')
        return '\n'.join(lines)

    def copy_result(self) -> None:
        text = self.format_result_text()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.rerank_hint_label.setText('✓ 已复制识别结果、拍摄地点与日期时间到剪贴板。')

    def save_to_library(self) -> Photo | None:
        owner = self._owner
        saver = getattr(owner, 'save_screenshot_to_library', None)
        if not callable(saver):
            QMessageBox.warning(self, '无法保存', '主窗口未就绪，无法保存到照片库。')
            return None
        try:
            photo = saver(
                self._image,
                self.current_location(),
                self.current_timestamp(),
                self.current_birds(),
                existing_photo=self._saved_photo,
            )
            self._saved_photo = photo
            self.save_button.setText('✓ 已保存到照片库')
            self.rerank_hint_label.setText(
                f'✓ 已保存到照片库：{Path(photo.path).name}（地点：{format_location(photo.location)} · '
                f'时间：{self._obs_datetime.strftime("%Y-%m-%d %H:%M:%S")}）'
            )
            return photo
        except Exception as exc:
            QMessageBox.warning(self, '保存失败', str(exc))
            return None

    def _on_resnip_clicked(self) -> None:
        self.resnip_requested.emit()

    def _on_reidentify_clicked(self) -> None:
        self.reidentify_requested.emit()
