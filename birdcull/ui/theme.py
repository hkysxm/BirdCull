"""Darkroom-calibrated Qt stylesheet for BirdCull v2."""

STYLE = '''
QWidget {
    background: #121619;
    color: #dfe6ea;
    font-size: 13px;
}
QMainWindow, QDialog {
    background: #121619;
}
QLabel#brand {
    font-size: 22px;
    font-weight: 700;
    color: #c9f28e;
    letter-spacing: 0.4px;
}
QLabel#muted {
    color: #88969e;
}
QLabel#heading {
    font-size: 16px;
    font-weight: 600;
    color: #eef3f5;
}
QLabel#badgeSharp {
    background: #1f3b28;
    color: #7ee787;
    border: 1px solid #2f5e3e;
    border-radius: 5px;
    padding: 3px 8px;
    font-weight: 600;
}
QLabel#badgeSoft {
    background: #3d2424;
    color: #ff9c94;
    border: 1px solid #6b3636;
    border-radius: 5px;
    padding: 3px 8px;
    font-weight: 600;
}
QLabel#badgeMid {
    background: #3a311d;
    color: #f3c86b;
    border: 1px solid #635129;
    border-radius: 5px;
    padding: 3px 8px;
    font-weight: 600;
}
QLabel#badgeNeutral {
    background: #1d252a;
    color: #9fb0b8;
    border: 1px solid #2e3a40;
    border-radius: 5px;
    padding: 3px 8px;
}
QPushButton {
    background: #212a2f;
    border: 1px solid #334047;
    padding: 7px 12px;
    border-radius: 6px;
    color: #dfe6ea;
}
QPushButton:hover {
    background: #2d3940;
    border-color: #465760;
}
QPushButton:pressed {
    background: #192125;
}
QPushButton:checked {
    background: #2b4130;
    border-color: #78b96a;
    color: #d9f9ad;
}
QPushButton:disabled {
    color: #5b6870;
    background: #1a2024;
    border-color: #252e33;
}
QPushButton#primary {
    background: #c2eb88;
    color: #16210e;
    font-weight: 600;
    border: none;
}
QPushButton#primary:hover {
    background: #d2f59f;
}
QPushButton#accent {
    background: #223845;
    border: 1px solid #356078;
    color: #a6e1ff;
    font-weight: 600;
}
QPushButton#accent:hover {
    background: #2b4758;
}
QPushButton#danger {
    background: #351f20;
    border: 1px solid #683638;
    color: #ffaba1;
    font-weight: 600;
}
QPushButton#danger:hover {
    background: #49282a;
}
QListWidget, QListView {
    background: #171d21;
    border: 1px solid #242d33;
    border-radius: 6px;
    outline: 0;
    padding: 4px;
}
QListWidget::item, QListView::item {
    padding: 7px 8px;
    border-radius: 5px;
}
QListWidget::item:selected, QListView::item:selected {
    background: #2c3f2e;
    color: #e4f8c6;
}
QListWidget::item:hover, QListView::item:hover {
    background: #222b30;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateTimeEdit {
    background: #1c2428;
    border: 1px solid #334047;
    border-radius: 5px;
    padding: 6px 8px;
    color: #e3eaee;
}
QComboBox::drop-down, QDateTimeEdit::drop-down {
    border: none;
    width: 22px;
}
QTabWidget::pane {
    border: 1px solid #2a343a;
    border-radius: 6px;
    padding: 8px;
}
QTabBar::tab {
    background: #1a2126;
    border: 1px solid #2a343a;
    border-bottom: none;
    padding: 7px 14px;
    margin-right: 3px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    color: #9ba8b0;
}
QTabBar::tab:selected {
    background: #253036;
    color: #d6f5a3;
    font-weight: 600;
}
QGraphicsView {
    border: 1px solid #1f272c;
    border-radius: 6px;
    background: #0a0d10;
}
QProgressBar {
    border: 1px solid #2b363d;
    background: #1a2126;
    min-height: 10px;
    max-height: 10px;
    border-radius: 5px;
}
QProgressBar::chunk {
    background: #bce98b;
    border-radius: 4px;
}
QLabel#progressPct {
    color: #c9f28e;
    font-weight: 700;
    font-size: 13px;
    min-width: 52px;
}
QWidget#progressWrap {
    background: #161d21;
    border: 1px solid #273238;
    border-radius: 6px;
}
QWidget#fullscreenHud {
    background: #0e1316;
    border-bottom: 1px solid #253036;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #2b373e;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #88c96b;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #d3f5a4;
    border: 1px solid #1d262b;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSplitter::handle {
    background: #232b30;
    width: 3px;
    height: 4px;
}
QSplitter::handle:hover {
    background: #476152;
}
QScrollArea#infoScroll {
    background: #14191d;
    border: 1px solid #222b31;
    border-radius: 6px;
}
QScrollArea#infoScroll > QWidget > QWidget {
    background: #14191d;
}
QLabel#metaInfo {
    background: transparent;
    color: #ccd6dc;
    font-size: 12px;
}
QPushButton#compactBtn {
    padding: 3px 8px;
    font-size: 12px;
    border-radius: 5px;
}
QStatusBar {
    color: #94a3aa;
    background: #0f1316;
    border-top: 1px solid #1f272c;
}
QMenu {
    background: #1b2227;
    border: 1px solid #344149;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 4px;
}
QMenu::item:selected {
    background: #2e4332;
    color: #e2f8c4;
}
QGroupBox {
    border: 1px solid #2b363d;
    border-radius: 6px;
    margin-top: 10px;
    padding: 12px 10px 8px 10px;
    font-weight: 600;
    color: #d6e4eb;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #c9f28e;
}
QRadioButton, QCheckBox {
    spacing: 7px;
    color: #dfe6ea;
}
QRadioButton:disabled, QCheckBox:disabled {
    color: #6b7880;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #52646e;
    background: #171e22;
}
QCheckBox::indicator:checked {
    background: #c2eb88;
    border-color: #c2eb88;
}
QCheckBox::indicator:disabled {
    border-color: #303b42;
    background: #14191c;
}
QRadioButton::indicator {
    width: 15px;
    height: 15px;
    border-radius: 8px;
    border: 1px solid #52646e;
    background: #171e22;
}
QRadioButton::indicator:checked {
    background: #c2eb88;
    border: 3px solid #21301b;
}
QLineEdit:disabled, QComboBox:disabled {
    background: #151b1f;
    border-color: #252f35;
    color: #67767e;
}
'''
