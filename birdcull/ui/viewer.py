"""High-precision photography viewer with pointer-anchored zoom (up to 200%), clamped pan, and focus overlays."""
from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from ..exposure import apply_exposure_ev, clamp_ev

MAX_ZOOM = 2.0  # Strict 200% original-pixel zoom ceiling per photographer culling spec


def pil_to_qimage(image: Image.Image) -> QImage:
    """Convert a PIL RGB image to a detached QImage (thread-safe on worker threads)."""
    converted = image.mode != 'RGB'
    rgb = image.convert('RGB') if converted else image
    try:
        w, h = rgb.size
        raw = rgb.tobytes('raw', 'RGB')
        qimg = QImage(raw, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        del raw
        return qimg
    finally:
        if converted:
            rgb.close()


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    """Convert a PIL RGB image to QPixmap safely without ImageQt memory/stride quirks."""
    qimg = pil_to_qimage(image)
    pix = QPixmap.fromImage(qimg)
    del qimg
    return pix


class Viewer(QGraphicsView):
    zoom_changed = Signal(str)
    needs_full = Signal(float)
    roi_selected = Signal(float, float, float, float)  # x1, y1, x2, y2 in preview coordinates
    subject_clicked = Signal(int)  # 0-based index into photo.birds when user clicks a box/pill

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self.pixmap = None
        self.photo = None
        self.full = False
        self.fitted = True
        self.show_overlays = True
        self.show_camera_af = True
        self._force_show_camera_af = False
        self.highlighted_subject = -1
        self.zoom_anchor = None

        # Cached unadjusted RGB image for instant non-destructive exposure EV previews
        self._base_image: Image.Image | None = None
        self._exposure_ev: float = 0.0

        # True original image dimensions (known even while displaying preview)
        self._orig_w = 1
        self._orig_h = 1
        self._true_zoom = 0.0
        self._full_requested = False

        # Interactive custom focus ROI drawing & subject box click-to-jump state
        self._roi_mode = False
        self._roi_origin: QPointF | None = None
        self._roi_item: QGraphicsRectItem | None = None
        self._overlay_items: list = []
        self._press_viewport_pos: QPoint | None = None

    def _set_base_image(self, image: Image.Image, *, take_ownership: bool = False) -> Image.Image:
        old = self._base_image
        if take_ownership and image.mode == 'RGB':
            self._base_image = image
        else:
            self._base_image = image.convert('RGB').copy()
            if take_ownership:
                try:
                    image.close()
                except Exception:
                    pass
        if old is not None and old is not self._base_image:
            try:
                old.close()
            except Exception:
                pass
        return self._base_image

    def _render_display_pixmap(self, base: Image.Image, ev: float) -> QPixmap:
        ev = clamp_ev(ev)
        if abs(ev) < 1e-3:
            return pil_to_pixmap(base)
        adjusted = apply_exposure_ev(base, ev)
        try:
            return pil_to_pixmap(adjusted)
        finally:
            adjusted.close()

    def _clear_scene_safely(self) -> None:
        self._overlay_items.clear()
        self._roi_item = None
        self.pixmap = None
        self.scene().clear()

    def clear_view(self) -> None:
        self._clear_scene_safely()
        self.photo = None
        self.full = False
        if self._base_image is not None:
            try:
                self._base_image.close()
            except Exception:
                pass
            self._base_image = None
        self._exposure_ev = 0.0

    def set_exposure_ev(self, ev: float) -> None:
        """Apply non-destructive preview EV immediately without resetting zoom, pan, or overlays."""
        ev = clamp_ev(ev)
        if self.pixmap is None or self._base_image is None:
            self._exposure_ev = ev
            return
        if abs(ev - self._exposure_ev) < 1e-3:
            return
        self._exposure_ev = ev
        self.pixmap.setPixmap(self._render_display_pixmap(self._base_image, ev))

    def set_roi_mode(self, enabled: bool) -> None:
        self._roi_mode = bool(enabled)
        self._roi_origin = None
        if self._roi_item is not None:
            if self._roi_item.scene() is self.scene():
                self.scene().removeItem(self._roi_item)
            self._roi_item = None
        if self._roi_mode:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.viewport().unsetCursor()

    def set_overlays_visible(self, visible: bool) -> None:
        self.show_overlays = bool(visible)
        self.redraw_overlays()

    def set_camera_af_visible(self, visible: bool) -> None:
        self.show_camera_af = bool(visible)
        self._force_show_camera_af = False
        self.redraw_overlays()

    def _preview_dims(self) -> tuple[float, float]:
        if self.photo and self.photo.preview_width and self.photo.preview_height:
            return float(self.photo.preview_width), float(self.photo.preview_height)
        if self.pixmap and not self.full:
            sz = self.pixmap.pixmap().size()
            if sz.width() > 0 and sz.height() > 0:
                return float(sz.width()), float(sz.height())
        if self.photo and self.photo.preview:
            try:
                with Image.open(self.photo.preview) as im:
                    self.photo.preview_width, self.photo.preview_height = im.size
                    return float(im.width), float(im.height)
            except OSError:
                pass
        return float(self._orig_w), float(self._orig_h)

    def _pixmap_to_orig_ratio(self) -> float:
        """Ratio ``orig_width / current_pixmap_width`` (>= 1.0 on preview, 1.0 on full)."""
        if not self.pixmap:
            return 1.0
        pw = self.pixmap.pixmap().width()
        if self.full or pw <= 0 or self._orig_w <= 0:
            return 1.0
        return max(1.0, float(self._orig_w) / float(pw))

    def current_true_zoom(self) -> float:
        """Return magnification relative to ORIGINAL full-resolution image pixels."""
        if not self.pixmap:
            return 0.0
        scene_scale = self.transform().m11() * self.devicePixelRatioF()
        return scene_scale / self._pixmap_to_orig_ratio()

    def current_normalized_center(self) -> tuple[float, float]:
        if not self.pixmap:
            return (0.5, 0.5)
        pt = self.mapToScene(self.viewport().rect().center())
        sz = self.pixmap.pixmap().size()
        return (
            min(1.0, max(0.0, pt.x() / max(1, sz.width()))),
            min(1.0, max(0.0, pt.y() / max(1, sz.height()))),
        )

    def _fit_true_zoom(self) -> float:
        if not self.pixmap or self._orig_w <= 0 or self._orig_h <= 0:
            return 0.1
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        dpr = self.devicePixelRatioF()
        return min((vw * dpr) / self._orig_w, (vh * dpr) / self._orig_h)

    def show_image(self, image: Image.Image, photo, full: bool = False) -> None:
        self._clear_scene_safely()
        base = self._set_base_image(image)
        self._exposure_ev = clamp_ev(getattr(photo, 'exposure_ev', 0.0))
        self.pixmap = self.scene().addPixmap(self._render_display_pixmap(base, self._exposure_ev))
        self.pixmap.setZValue(0)
        self.photo = photo
        self.full = full
        if full:
            self._orig_w, self._orig_h = image.width, image.height
            self._full_requested = False
        else:
            self._orig_w = max(image.width, int(getattr(photo, 'width', 0) or image.width))
            self._orig_h = max(image.height, int(getattr(photo, 'height', 0) or image.height))
            self._full_requested = False
        self.highlighted_subject = -1
        self._force_show_camera_af = False
        self.scene().setSceneRect(self.pixmap.boundingRect())
        self.draw_boxes()
        self.fit()

    def swap_full_image(
        self,
        image: Image.Image,
        photo,
        *,
        prebuilt_qimage: QImage | None = None,
        prebuilt_ev: float | None = None,
        take_ownership: bool = False,
    ) -> None:
        """Seamlessly swap preview pixmap for full-res image preserving live zoom, pan, and preview EV."""
        was_fitted = self.fitted
        live_zoom = self.current_true_zoom()
        u, v = self.current_normalized_center()
        pending_anchor = self.zoom_anchor
        self.zoom_anchor = None

        self._clear_scene_safely()
        base = self._set_base_image(image, take_ownership=take_ownership)
        target_ev = clamp_ev(getattr(photo, 'exposure_ev', self._exposure_ev))
        self._exposure_ev = target_ev
        if (
            prebuilt_qimage is not None
            and not prebuilt_qimage.isNull()
            and prebuilt_ev is not None
            and abs(clamp_ev(prebuilt_ev) - target_ev) < 1e-3
        ):
            pix = QPixmap.fromImage(prebuilt_qimage)
        else:
            pix = self._render_display_pixmap(base, target_ev)
        self.pixmap = self.scene().addPixmap(pix)
        self.pixmap.setZValue(0)
        self.photo = photo
        self.full = True
        self._orig_w, self._orig_h = base.width, base.height
        self._full_requested = False
        self.scene().setSceneRect(self.pixmap.boundingRect())
        self.draw_boxes()

        if was_fitted:
            self.fit()
            return

        if pending_anchor is not None:
            au, av, px, py, target_zoom = pending_anchor
            self.apply_zoom(
                target_zoom,
                QPoint(int(px), int(py)),
                QPointF(au * base.width, av * base.height),
            )
        else:
            self.apply_zoom(
                live_zoom,
                self.viewport().rect().center(),
                QPointF(u * base.width, v * base.height),
            )

    def redraw_overlays(self) -> None:
        if not self.pixmap:
            return
        scene = self.scene()
        # Remove only explicitly tracked TOP-LEVEL overlay items (never call item.parentItem()
        # which triggers a PySide6/Shiboken6 ownership-flip bug, and never remove child text separately).
        for item in self._overlay_items:
            if item.scene() is scene:
                scene.removeItem(item)
        self._overlay_items.clear()
        self.draw_boxes()

    def draw_boxes(self) -> None:
        if not self.pixmap or not self.photo or not self.show_overlays:
            return
        pw, ph = self._preview_dims()
        if pw <= 0 or ph <= 0:
            return
        pix_w = float(self.pixmap.pixmap().width())
        pix_h = float(self.pixmap.pixmap().height())
        sx = pix_w / pw
        sy = pix_h / ph

        label_font = QFont()
        label_font.setPointSize(9)
        label_font.setBold(True)

        for n, subj in enumerate(self.photo.birds):
            a, b, c, d = subj['box']
            score = float(subj.get('score', 0.0))
            cat = subj.get('category', 'bird')
            selected = n == self.highlighted_subject

            if cat == 'camera_af':
                color = QColor('#ffb84d')
            elif cat in ('salient', 'manual', 'person', 'object'):
                color = QColor('#64d2ff')
            elif '跑焦' in subj.get('focus_status', '') or score < 35.0:
                color = QColor('#ff7b72')
            elif score < 65.0:
                color = QColor('#f4b95a')
            else:
                color = QColor('#7ee787')

            pen = QPen(color, 2.6 if selected else 1.6)
            pen.setCosmetic(True)

            # Draw optional segmentation contour lightly
            poly = subj.get('polygon')
            if poly and len(poly) >= 3:
                qpoly = QPolygonF([QPointF(px * sx, py * sy) for px, py in poly])
                poly_pen = QPen(QColor(color.red(), color.green(), color.blue(), 170), 1.1)
                poly_pen.setCosmetic(True)
                poly_item = self.scene().addPolygon(
                    qpoly,
                    poly_pen,
                    QBrush(QColor(color.red(), color.green(), color.blue(), 26 if selected else 12)),
                )
                poly_item.setZValue(1)
                self._overlay_items.append(poly_item)

            rect_item = self.scene().addRect(a * sx, b * sy, (c - a) * sx, (d - b) * sy, pen)
            rect_item.setZValue(2)
            self._overlay_items.append(rect_item)

            # Draw peak-focus hotspot crosshair (bird eye/head or camera AF point)
            fp = subj.get('focus_point')
            if fp and len(fp) == 2:
                fx, fy = float(fp[0]) * sx, float(fp[1]) * sy
                arm = max(6.0, min(18.0, (c - a) * sx * 0.06))
                cross_pen = QPen(QColor('#ffffff'), 1.5)
                cross_pen.setCosmetic(True)
                l1 = self.scene().addLine(fx - arm, fy, fx + arm, fy, cross_pen)
                l2 = self.scene().addLine(fx, fy - arm, fx, fy + arm, cross_pen)
                l1.setZValue(3)
                l2.setZValue(3)
                self._overlay_items.append(l1)
                self._overlay_items.append(l2)

            # Compact high-contrast non-scaling pill badge at top-left of box.
            # Never stamp non-local suspect (非本地 / 疑似·非本地) names onto the photo itself;
            # however, whenever candidate #1 is a local bird (regional_boost & >= 1%), ALWAYS
            # keep displaying that #1 local bird on the photo pill even if a demoted non-local
            # candidate has higher raw probability or cached species was prefixed with 疑似/待确认.
            raw_species = str(subj.get('species', '')).strip()
            cands = subj.get('candidates')
            top_cand = cands[0] if (isinstance(cands, list) and cands and isinstance(cands[0], dict)) else None
            is_local_first = bool(
                top_cand is not None
                and top_cand.get('regional_boost')
                and not top_cand.get('non_local_suspect')
                and (
                    bool(top_cand.get('manual_selected'))
                    or float(top_cand.get('confidence', 0.0) or 0.0) >= 0.01
                )
            )
            if subj.get('manual_species'):
                species_short = raw_species.split(' / ')[0]
            elif is_local_first and str(top_cand.get('name') or '').strip():
                species_short = str(top_cand.get('name') or '').strip().split(' / ')[0]
            elif top_cand is not None and top_cand.get('non_local_suspect'):
                species_short = ''
            else:
                is_suspect_label = (
                    raw_species.startswith('疑似：')
                    or '非本地' in raw_species
                    or '待确认' in raw_species
                )
                species_short = '' if is_suspect_label else raw_species.split(' / ')[0]
            if len(species_short) > 16:
                species_short = species_short[:15] + '…'
            af_prefix = '◎ ' if subj.get('is_camera_af_target') else ''
            tag_text = (
                f'{af_prefix}#{n + 1} {species_short} · {score:.0f}分'
                if species_short
                else f'{af_prefix}#{n + 1} · {score:.0f}分'
            )
            text_item = QGraphicsSimpleTextItem(tag_text)
            text_item.setFont(label_font)
            text_item.setBrush(QBrush(QColor('#0d1210')))
            tb = text_item.boundingRect()
            pill = QGraphicsRectItem(0, 0, tb.width() + 10, tb.height() + 4)
            pill.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 225)))
            pill.setPen(QPen(Qt.PenStyle.NoPen))
            pill.setFlag(pill.GraphicsItemFlag.ItemIgnoresTransformations, True)
            pill.setPos(a * sx, max(0.0, b * sy))
            pill.setZValue(4)
            pill.setData(Qt.ItemDataRole.UserRole, n)
            text_item.setParentItem(pill)
            text_item.setPos(5, 2)
            text_item.setData(Qt.ItemDataRole.UserRole, n)
            self.scene().addItem(pill)
            self._overlay_items.append(pill)

        # Draw camera's real shooting AF point reticle when enabled (linked/camera_af mode)
        # or when a subject used camera AF or user explicitly jumped to AF via shortcut A.
        exif = self.photo.exif if isinstance(self.photo.exif, dict) else {}
        af = exif.get('af_point')
        should_draw_af = (
            self.show_camera_af
            or self._force_show_camera_af
            or any(
                s.get('used_camera_af') or s.get('is_camera_af_target') or s.get('category') == 'camera_af'
                for s in self.photo.birds
            )
        )
        if should_draw_af and isinstance(af, dict) and 'u' in af and 'v' in af:
            try:
                u, v = float(af['u']), float(af['v'])
                fw = float(af.get('w', 0.06) or 0.06)
                fh = float(af.get('h', 0.06) or 0.06)
            except (TypeError, ValueError):
                u = v = -1.0
            if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                ax, ay = u * pix_w, v * pix_h
                rw = max(24.0, fw * pix_w)
                rh = max(24.0, fh * pix_h)
                af_color = QColor('#ffb84d')
                af_pen = QPen(af_color, 1.8, Qt.PenStyle.DashLine)
                af_pen.setCosmetic(True)
                af_rect = self.scene().addRect(ax - rw * 0.5, ay - rh * 0.5, rw, rh, af_pen)
                af_rect.setZValue(5)
                self._overlay_items.append(af_rect)
                dot_pen = QPen(af_color, 1.8)
                dot_pen.setCosmetic(True)
                arm = max(5.0, min(14.0, rw * 0.2))
                c1 = self.scene().addLine(ax - arm, ay, ax + arm, ay, dot_pen)
                c2 = self.scene().addLine(ax, ay - arm, ax, ay + arm, dot_pen)
                c1.setZValue(5)
                c2.setZValue(5)
                self._overlay_items.append(c1)
                self._overlay_items.append(c2)

                af_text = QGraphicsSimpleTextItem('◎ 拍摄对焦点')
                af_font = QFont()
                af_font.setPointSize(8)
                af_font.setBold(True)
                af_text.setFont(af_font)
                af_text.setBrush(QBrush(QColor('#1a1204')))
                tb = af_text.boundingRect()
                af_pill = QGraphicsRectItem(0, 0, tb.width() + 8, tb.height() + 3)
                af_pill.setBrush(QBrush(QColor(255, 184, 77, 230)))
                af_pill.setPen(QPen(Qt.PenStyle.NoPen))
                af_pill.setFlag(af_pill.GraphicsItemFlag.ItemIgnoresTransformations, True)
                af_pill.setPos(max(0.0, ax - rw * 0.5), min(pix_h - 4.0, ay + rh * 0.5))
                af_pill.setZValue(6)
                af_text.setParentItem(af_pill)
                af_text.setPos(4, 1)
                self.scene().addItem(af_pill)
                self._overlay_items.append(af_pill)

    def fit(self) -> None:
        self.fitted = True
        self.zoom_anchor = None
        if self.pixmap:
            self.scene().setSceneRect(self.pixmap.boundingRect())
            self.fitInView(self.pixmap.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._true_zoom = self.current_true_zoom()
            pct = self._true_zoom * 100.0
            self.zoom_changed.emit(f'适应窗口 ({pct:.0f}%)')

    def _clamped_scene_center(self, cx: float, cy: float, scene_scale: float) -> tuple[float, float]:
        """Keep the photo smoothly bounded so left-drag never loses the image into void."""
        if not self.pixmap:
            return cx, cy
        rect = self.pixmap.boundingRect()
        half_vw = (self.viewport().width() * 0.5) / max(1e-6, scene_scale)
        half_vh = (self.viewport().height() * 0.5) / max(1e-6, scene_scale)

        if rect.width() <= half_vw * 2.0:
            clamped_x = rect.center().x()
        else:
            clamped_x = min(rect.right() - half_vw, max(rect.left() + half_vw, cx))

        if rect.height() <= half_vh * 2.0:
            clamped_y = rect.center().y()
        else:
            clamped_y = min(rect.bottom() - half_vh, max(rect.top() + half_vh, cy))
        return clamped_x, clamped_y

    def apply_zoom(
        self,
        true_factor: float,
        pos: QPoint | None = None,
        point: QPointF | None = None,
    ) -> None:
        """Apply true-original-pixel magnification anchored strictly at viewport ``pos``."""
        if not self.pixmap:
            return
        fit_min = min(0.05, self._fit_true_zoom() * 0.5)
        true_factor = min(MAX_ZOOM, max(fit_min, float(true_factor)))
        pos = pos if pos is not None else self.viewport().rect().center()
        point = point if point is not None else self.mapToScene(pos)

        self.fitted = False
        self._true_zoom = true_factor
        ratio = self._pixmap_to_orig_ratio()
        scene_scale = (true_factor * ratio) / self.devicePixelRatioF()

        rect = self.pixmap.boundingRect()
        # Provide enough margin so pointer-anchored zoom near viewport edges never
        # gets clamped off-cursor by QGraphicsView scrollbar limits.
        vw_scene = self.viewport().width() / max(1e-6, scene_scale)
        vh_scene = self.viewport().height() / max(1e-6, scene_scale)
        pad_x = max(rect.width() * 0.5, vw_scene)
        pad_y = max(rect.height() * 0.5, vh_scene)
        self.scene().setSceneRect(rect.adjusted(-pad_x, -pad_y, pad_x, pad_y))

        self.resetTransform()
        self.scale(scene_scale, scene_scale)
        offset = self.viewport().rect().center() - pos
        desired_x = point.x() + offset.x() / scene_scale
        desired_y = point.y() + offset.y() / scene_scale
        self.centerOn(desired_x, desired_y)

        if not self.full:
            source = '预览 · 解码原图中…' if self._full_requested else '预览'
        elif self.photo and '内嵌' in self.photo.decode_source:
            source = self.photo.decode_source
        else:
            source = '原图'
        self.zoom_changed.emit(f'{true_factor * 100.0:.0f}% · {source}')

    def _maybe_request_full(self, target_true_zoom: float, anchor_pos: QPoint, anchor_point: QPointF) -> None:
        if self.full or not self.pixmap:
            return
        # Trigger async full-resolution decode as soon as user zooms IN past fit-to-window
        # (never when zooming out), keeping pointer anchor exact across the swap.
        if target_true_zoom > self._fit_true_zoom() * 1.02:
            sz = self.pixmap.pixmap().size()
            u = anchor_point.x() / max(1, sz.width())
            v = anchor_point.y() / max(1, sz.height())
            self.zoom_anchor = (u, v, anchor_pos.x(), anchor_pos.y(), min(MAX_ZOOM, target_true_zoom))
            self._full_requested = True
            self.needs_full.emit(min(MAX_ZOOM, target_true_zoom))

    def zoom(self, factor: float, pos: QPoint | None = None) -> None:
        """Zoom immediately to ``factor`` (capped at 200%) and request full-res RAW if needed."""
        if not self.pixmap:
            return
        factor = min(MAX_ZOOM, max(0.05, float(factor)))
        anchor_pos = pos if pos is not None else self.viewport().rect().center()
        anchor_point = self.mapToScene(anchor_pos)
        if not self.full:
            self._maybe_request_full(factor, anchor_pos, anchor_point)
        self.apply_zoom(factor, anchor_pos, anchor_point)

    def focus_bird(self, bird: dict, index: int = -1) -> None:
        """Center and zoom smoothly onto a detected bird/subject (or its peak focus point)."""
        if not self.pixmap or not self.photo:
            return
        self.highlighted_subject = index
        self.redraw_overlays()

        pw, ph = self._preview_dims()
        sx = self.pixmap.pixmap().width() / max(1.0, pw)
        sy = self.pixmap.pixmap().height() / max(1.0, ph)
        a, b, c, d = bird['box']
        fp = bird.get('focus_point')
        if fp and len(fp) == 2:
            cx, cy = float(fp[0]) * sx, float(fp[1]) * sy
        else:
            cx, cy = (a + c) * sx * 0.5, (b + d) * sy * 0.5

        # Choose a comfortable zoom so the bird fills ~45% of viewport (between 80% and 150%)
        orig_box_w = max(1.0, (c - a) * (self._orig_w / max(1.0, pw)))
        orig_box_h = max(1.0, (d - b) * (self._orig_h / max(1.0, ph)))
        dpr = self.devicePixelRatioF()
        ideal = min(
            (self.viewport().width() * dpr * 0.45) / orig_box_w,
            (self.viewport().height() * dpr * 0.45) / orig_box_h,
        )
        target_zoom = min(1.5, max(0.8, ideal))
        if self.fitted or self.current_true_zoom() < 0.75:
            center_pt = QPointF(cx, cy)
            vp_center = self.viewport().rect().center()
            if not self.full:
                self._maybe_request_full(target_zoom, vp_center, center_pt)
            self.apply_zoom(target_zoom, vp_center, center_pt)
        else:
            self.centerOn(cx, cy)

    def focus_camera_af(self) -> bool:
        """Center and zoom 100% directly onto the camera's shooting AF point if available."""
        if not self.pixmap or not self.photo:
            return False
        exif = self.photo.exif if isinstance(self.photo.exif, dict) else {}
        af = exif.get('af_point')
        if not isinstance(af, dict) or 'u' not in af or 'v' not in af:
            return False
        try:
            u, v = float(af['u']), float(af['v'])
        except (TypeError, ValueError):
            return False
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return False
        if not self.show_camera_af and not self._force_show_camera_af:
            self._force_show_camera_af = True
            self.redraw_overlays()
        pix_w = float(self.pixmap.pixmap().width())
        pix_h = float(self.pixmap.pixmap().height())
        target_pt = QPointF(u * pix_w, v * pix_h)
        vp_center = self.viewport().rect().center()
        target_zoom = max(1.0, self.current_true_zoom()) if not self.fitted else 1.0
        target_zoom = min(MAX_ZOOM, target_zoom)
        if not self.full:
            self._maybe_request_full(target_zoom, vp_center, target_pt)
        self.apply_zoom(target_zoom, vp_center, target_pt)
        return True

    def wheelEvent(self, event) -> None:
        if not self.pixmap:
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta:
            event.ignore()
            return
        pos = event.position().toPoint()
        point = self.mapToScene(pos)
        cur = self.current_true_zoom()
        step = 1.22 if delta > 0 else (1.0 / 1.22)
        fit_z = self._fit_true_zoom()
        target = min(MAX_ZOOM, max(fit_z * 0.8, cur * step))

        # Snap cleanly back to fit-to-window when scrolling out past fit scale
        if delta < 0 and target <= fit_z * 1.03:
            self.fit()
            event.accept()
            return

        if delta > 0 and not self.full:
            self._maybe_request_full(target, pos, point)
        elif self._full_requested and not self.full:
            # Keep pending anchor updated if user continues scrolling during full decode
            sz = self.pixmap.pixmap().size()
            self.zoom_anchor = (point.x() / max(1, sz.width()), point.y() / max(1, sz.height()), pos.x(), pos.y(), target)
        self.apply_zoom(target, pos, point)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if not self.pixmap or self._roi_mode:
            return
        if self.fitted:
            self.zoom(1.0, pos=event.position().toPoint())
        else:
            self.fit()
        event.accept()

    def hit_test_subject(self, viewport_pos: QPoint) -> int:
        """Return 0-based index of the bird/subject box or label pill clicked at ``viewport_pos``, or ``-1``.

        Checks non-scaling label pills first (exact device-pixel hit), then bounding boxes in preview
        coordinates (picking the smallest-area box when multiple boxes overlap).
        """
        if not self.pixmap or not self.photo or not self.show_overlays or not self.photo.birds:
            return -1

        # 1. Exact check on label pills (ItemIgnoresTransformations -> QGraphicsView.items handles screen coords)
        for item in self.items(viewport_pos):
            idx = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(idx, int) and 0 <= idx < len(self.photo.birds):
                return idx

        # 2. Bounding-box hit-test in preview coordinates (with small 4px viewport border tolerance)
        pw, ph = self._preview_dims()
        pix_w = float(self.pixmap.pixmap().width())
        pix_h = float(self.pixmap.pixmap().height())
        if pw <= 0 or ph <= 0 or pix_w <= 0 or pix_h <= 0:
            return -1

        scene_pt = self.mapToScene(viewport_pos)
        inv_sx = pw / pix_w
        inv_sy = ph / pix_h
        px = scene_pt.x() * inv_sx
        py = scene_pt.y() * inv_sy

        scene_scale = max(1e-6, float(self.transform().m11()))
        tol_x = (4.0 / scene_scale) * inv_sx
        tol_y = (4.0 / scene_scale) * inv_sy

        best_idx = -1
        best_area = float('inf')
        for idx, subj in enumerate(self.photo.birds):
            box = subj.get('box')
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            a, b, c, d = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            if (a - tol_x) <= px <= (c + tol_x) and (b - tol_y) <= py <= (d + tol_y):
                box_area = max(1.0, (c - a) * (d - b))
                if box_area < best_area:
                    best_area = box_area
                    best_idx = idx
        return best_idx

    def mousePressEvent(self, event) -> None:
        if self._roi_mode and self.pixmap and event.button() == Qt.MouseButton.LeftButton:
            self._press_viewport_pos = None
            self._roi_origin = self.mapToScene(event.position().toPoint())
            if self._roi_item is not None:
                self.scene().removeItem(self._roi_item)
            pen = QPen(QColor('#64d2ff'), 2.0, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._roi_item = self.scene().addRect(QRectF(self._roi_origin, self._roi_origin), pen)
            self._roi_item.setZValue(10)
            event.accept()
            return
        if not self._roi_mode and self.pixmap and event.button() == Qt.MouseButton.LeftButton:
            self._press_viewport_pos = event.position().toPoint()
        else:
            self._press_viewport_pos = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._roi_mode and self._roi_origin is not None and self._roi_item is not None:
            cur = self.mapToScene(event.position().toPoint())
            rect = QRectF(self._roi_origin, cur).normalized().intersected(self.pixmap.boundingRect())
            self._roi_item.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._roi_mode and self._roi_origin is not None and self._roi_item is not None:
            rect = self._roi_item.rect().intersected(self.pixmap.boundingRect())
            self.set_roi_mode(False)
            if rect.width() >= 12 and rect.height() >= 12:
                pw, ph = self._preview_dims()
                inv_sx = pw / max(1.0, self.pixmap.pixmap().width())
                inv_sy = ph / max(1.0, self.pixmap.pixmap().height())
                self.roi_selected.emit(
                    rect.left() * inv_sx,
                    rect.top() * inv_sy,
                    rect.right() * inv_sx,
                    rect.bottom() * inv_sy,
                )
            event.accept()
            return

        press_pos = self._press_viewport_pos
        self._press_viewport_pos = None
        super().mouseReleaseEvent(event)

        if (
            press_pos is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.pixmap
        ):
            release_pos = event.position().toPoint()
            if (release_pos - press_pos).manhattanLength() <= 5:
                hit_idx = self.hit_test_subject(release_pos)
                if hit_idx >= 0:
                    self.subject_clicked.emit(hit_idx)

        # Keep manual pan drag gently clamped so the photo can never be lost off-screen
        if self.pixmap and not self.fitted:
            scene_scale = self.transform().m11()
            pt = self.mapToScene(self.viewport().rect().center())
            cx, cy = self._clamped_scene_center(pt.x(), pt.y(), scene_scale)
            if abs(cx - pt.x()) > 1.0 or abs(cy - pt.y()) > 1.0:
                self.centerOn(cx, cy)
        # If user dragged while full-res RAW is still decoding, drop stale pre-drag anchor
        # so swap_full_image preserves the user's new dragged view position!
        if self._full_requested and not self.full and not self.fitted:
            self.zoom_anchor = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fitted and self.pixmap:
            self.fit()
