"""Horizontal-only thumbnail filmstrip that converts mouse wheel scrolling into smooth left/right scrolling."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QAbstractItemView, QListWidget


class FilmStrip(QListWidget):
    """Single-row horizontal filmstrip with no vertical jitter and intuitive wheel-to-horizontal scroll."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setFlow(QListWidget.Flow.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListWidget.Movement.Static)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setIconSize(QSize(150, 100))
        self.setGridSize(QSize(184, 152))
        self.setFixedHeight(178)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Lock vertical scrollbar at 0 so slight item/padding variations never cause up/down jitter
        self.verticalScrollBar().rangeChanged.connect(self._lock_vertical)
        self.verticalScrollBar().valueChanged.connect(self._lock_vertical)

    def _lock_vertical(self, *_args) -> None:
        vbar = self.verticalScrollBar()
        if vbar.value() != 0:
            vbar.setValue(0)

    def relayout_strip(self) -> None:
        """Re-synchronize horizontal icon layout cleanly after window resize or view switches."""
        self.scheduleDelayedItemsLayout()
        self.updateGeometries()
        self._lock_vertical()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._lock_vertical()

    def wheelEvent(self, event) -> None:
        hbar = self.horizontalScrollBar()
        pixel = event.pixelDelta()
        angle = event.angleDelta()

        # Trackpad horizontal swipe takes priority if predominantly horizontal
        if pixel.x() != 0 and abs(pixel.x()) >= abs(pixel.y()):
            step = -pixel.x()
        elif angle.x() != 0 and abs(angle.x()) >= abs(angle.y()):
            step = -round((angle.x() / 120.0) * 140.0)
        elif pixel.y() != 0:
            step = -pixel.y()
        elif angle.y() != 0:
            # Standard mouse wheel down (angle.y() < 0) scrolls right to next thumbnails
            step = -round((angle.y() / 120.0) * 140.0)
        else:
            event.ignore()
            return

        if step == 0:
            step = 1 if (angle.y() < 0 or pixel.y() < 0 or angle.x() < 0 or pixel.x() < 0) else -1

        new_val = max(hbar.minimum(), min(hbar.maximum(), hbar.value() + int(step)))
        hbar.setValue(new_val)
        self._lock_vertical()
        event.accept()
