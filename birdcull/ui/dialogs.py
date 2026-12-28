"""Settings dialog, searchable location widget, and pre-recognition confirmation dialog for BirdCull."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QStringListModel, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..bioclip import apply_local_first_ordering, rerank_zeroshot_from_cache
from ..birdid import DEFAULT_FOCUS_MODE, FOCUS_MODES, normalize_focus_mode
from ..hotkey import DEFAULT_SCREENSHOT_HOTKEY, HOTKEY_PRESETS, parse_hotkey
from ..location import (
    LOCATION_DISPLAY_LIST,
    detect_location_by_ip,
    empty_location,
    format_location,
    format_location_search_text,
    location_to_species_realm,
    normalize_location,
    realm_display_name,
    resolve_location_query,
    search_locations,
    search_locations_online,
)
from ..models import PRESETS, model_spec
from ..runtime import (
    RUNTIME_MODES,
    detect_runtime_mode,
    inspect_runtime_status,
    load_runtime_config,
    normalize_runtime_mode,
)
from ..taxonomy import bilingual, is_species_in_realm, search_bird_taxonomy


class _IPSignals(QObject):
    done = Signal(dict)
    error = Signal(str)
    finished = Signal()


class _IPLocateJob(QRunnable):
    def __init__(self):
        super().__init__()
        self.setAutoDelete(False)
        self.signals = _IPSignals()

    def run(self) -> None:
        try:
            self.signals.done.emit(detect_location_by_ip())
        except Exception as exc:
            self.signals.error.emit(str(exc))
        finally:
            self.signals.finished.emit()


class _OnlineSearchSignals(QObject):
    done = Signal(str, list)
    error = Signal(str)
    finished = Signal()


class _OnlineSearchJob(QRunnable):
    def __init__(self, query: str, limit: int = 10):
        super().__init__()
        self.setAutoDelete(False)
        self.query = query
        self.limit = limit
        self.signals = _OnlineSearchSignals()

    def run(self) -> None:
        try:
            results = search_locations_online(self.query, limit=self.limit)
            self.signals.done.emit(self.query, results)
        except Exception as exc:
            self.signals.error.emit(str(exc))
        finally:
            self.signals.finished.emit()


# Module-level holder keeps in-flight QRunnable objects alive even if the parent modal dialog closes early.
_ACTIVE_DIALOG_JOBS: set[QRunnable] = set()


class LocationSearchWidget(QWidget):
    """Unified global country/province offline search + free online county/wetland search + IP lookup."""

    location_changed = Signal(dict)

    def __init__(self, initial_location: dict | None = None, parent=None):
        super().__init__(parent)
        self._ip_jobs: set[QRunnable] = set()
        self._ip_pool = QThreadPool.globalInstance()
        self._alive = True
        self.destroyed.connect(self._mark_destroyed)
        self._online_entries: dict[str, dict] = {}
        self._loc: dict = normalize_location(initial_location)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('离线搜国家/省/州，或点「在线搜索」查全球县市区/湿地')
        self._completer_model = QStringListModel(LOCATION_DISPLAY_LIST, self)
        self._completer = QCompleter(self._completer_model, self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setMaxVisibleItems(12)
        self.search_input.setCompleter(self._completer)

        self.online_button = QPushButton('在线搜索')
        self.online_button.setToolTip('免费联网搜索全球任意县、市、区、湿地或保护区并自动获取坐标（无需 Key）')
        self.online_button.clicked.connect(self.search_online)

        self.browse_button = QPushButton('省级列表 ▾')
        self.browse_button.setToolTip('展开离线内置的全球国家与完整省级/州级列表')
        self.browse_button.clicked.connect(self._show_all_suggestions)

        self.clear_button = QPushButton('清空')
        self.clear_button.setToolTip('清空地区设置（使用全球鸟种库，不做地区加权）')
        self.clear_button.clicked.connect(self.clear_location)

        self.ip_button = QPushButton('IP 定位')
        self.ip_button.clicked.connect(self.locate_by_ip)

        row.addWidget(self.search_input, 1)
        row.addWidget(self.online_button)
        row.addWidget(self.browse_button)
        row.addWidget(self.clear_button)
        row.addWidget(self.ip_button)
        layout.addLayout(row)

        self.resolved_label = QLabel('')
        self.resolved_label.setWordWrap(True)
        self.resolved_label.setObjectName('muted')
        layout.addWidget(self.resolved_label)

        self.search_input.textEdited.connect(self._on_text_edited)
        self.search_input.textChanged.connect(self._on_text_changed)
        self._completer.activated.connect(self._on_suggestion_picked)

        self.set_location(self._loc)

    def _update_resolved_label(self) -> None:
        loc = normalize_location(self._loc)
        reg = loc.get('region', '未指定')
        place = loc.get('place', '')
        realm = location_to_species_realm(loc)
        realm_zh = realm_display_name(realm)
        if reg == '未指定' and not place:
            self.resolved_label.setText(f'当前地区：未指定（将使用{realm_zh}）')
        else:
            disp = f'{reg} · {place}' if (place and place != reg) else (place or reg)
            src = loc.get('source', '手动')
            self.resolved_label.setText(f'✓ 已匹配地区：{disp} [{src}]  ·  启用：{realm_zh}')

    def _on_text_edited(self, text: str) -> None:
        matches = search_locations(text, limit=14)
        self._completer_model.setStringList([m['display'] for m in matches])
        if text.strip() and matches:
            self._completer.complete()

    def _on_text_changed(self, text: str) -> None:
        online_hit = self._online_entries.get(text)
        if online_hit is not None:
            self._loc = normalize_location(
                {
                    'region': online_hit.get('region', '未指定'),
                    'place': online_hit.get('place', ''),
                    'lat': online_hit.get('lat'),
                    'lon': online_hit.get('lon'),
                    'country_code': online_hit.get('country_code', ''),
                    'source': online_hit.get('source', '在线搜索'),
                }
            )
        else:
            self._loc = resolve_location_query(text, source='手动')
        self._update_resolved_label()
        self.location_changed.emit(dict(self._loc))

    def _on_suggestion_picked(self, display_text: str) -> None:
        self.search_input.setText(display_text)

    def _show_all_suggestions(self) -> None:
        self._completer_model.setStringList(LOCATION_DISPLAY_LIST)
        self.search_input.setFocus()
        self._completer.complete()

    def clear_location(self) -> None:
        self._loc = empty_location()
        self.search_input.blockSignals(True)
        self.search_input.clear()
        self.search_input.blockSignals(False)
        self._update_resolved_label()
        self.location_changed.emit(dict(self._loc))

    def set_query(self, text: str) -> None:
        """Programmatically set search text and resolve it cleanly."""
        self.search_input.setText(str(text or ''))

    def set_location(self, loc: dict | None) -> None:
        self._loc = normalize_location(loc)
        text = format_location_search_text(self._loc)
        self.search_input.blockSignals(True)
        self.search_input.setText(text)
        self.search_input.blockSignals(False)
        self._update_resolved_label()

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

    def location_payload(self) -> dict:
        return dict(normalize_location(self._loc))

    def search_online(self) -> None:
        query = self.search_input.text().strip()
        if len(query) < 2:
            self.resolved_label.setText('请输入至少 2 个字的县/市/区/湿地或国外地名后再点击「在线搜索」。')
            self.search_input.setFocus()
            return
        self.online_button.setEnabled(False)
        self.online_button.setText('搜索中…')
        self.resolved_label.setText(f'正在联网搜索全球地点「{query}」…')
        job = _OnlineSearchJob(query, limit=10)
        self._ip_jobs.add(job)
        _ACTIVE_DIALOG_JOBS.add(job)

        def on_done(q: str, results: list):
            if not self._is_alive():
                return
            if not results:
                self.resolved_label.setText(f'未在线找到「{q}」，可缩短关键词重试或直接点击「省级列表 ▾」选择。')
                return
            displays: list[str] = []
            for entry in results:
                disp = str(entry.get('display') or '').strip()
                if disp:
                    self._online_entries[disp] = dict(entry)
                    displays.append(disp)
            for m in search_locations(q, limit=4):
                if m['display'] not in displays:
                    displays.append(m['display'])
            self._completer_model.setStringList(displays)
            if len(results) == 1:
                self.search_input.setText(results[0]['display'])
            else:
                self.resolved_label.setText(f'在线找到 {len(results)} 个地点，请在下拉列表中选择（已含精确坐标）')
                self.search_input.setFocus()
                self._completer.complete()

        def on_err(msg: str):
            if not self._is_alive():
                return
            self._update_resolved_label()
            QMessageBox.warning(self, '在线搜索未完成', msg)

        def on_fin():
            _ACTIVE_DIALOG_JOBS.discard(job)
            if not self._is_alive():
                return
            self._ip_jobs.discard(job)
            self.online_button.setEnabled(True)
            self.online_button.setText('在线搜索')

        job.signals.done.connect(on_done)
        job.signals.error.connect(on_err)
        job.signals.finished.connect(on_fin)
        self._ip_pool.start(job)

    def locate_by_ip(self) -> None:
        self.ip_button.setEnabled(False)
        self.ip_button.setText('定位中…')
        self.resolved_label.setText('正在通过 IP 查询所在地区…')
        job = _IPLocateJob()
        self._ip_jobs.add(job)
        _ACTIVE_DIALOG_JOBS.add(job)

        def on_done(loc: dict):
            if not self._is_alive():
                return
            self.set_location(loc)
            self.location_changed.emit(dict(self._loc))

        def on_err(msg: str):
            if not self._is_alive():
                return
            self._update_resolved_label()
            QMessageBox.warning(self, 'IP 定位未完成', msg)

        def on_fin():
            _ACTIVE_DIALOG_JOBS.discard(job)
            if not self._is_alive():
                return
            self._ip_jobs.discard(job)
            self.ip_button.setEnabled(True)
            self.ip_button.setText('IP 定位')

        job.signals.done.connect(on_done)
        job.signals.error.connect(on_err)
        job.signals.finished.connect(on_fin)
        self._ip_pool.start(job)


class AnalyzeConfirmDialog(QDialog):
    """Pre-recognition dialog to select task mode (full vs fast focus-only), shooting location, and focus mode."""

    def __init__(
        self,
        parent,
        scope_desc: str,
        count: int,
        *,
        default_focus_only: bool = False,
        is_import_and_analyze: bool = False,
    ):
        super().__init__(parent)
        self._is_import_and_analyze = bool(is_import_and_analyze)
        self.setWindowTitle(
            '导入并识别 · 确认任务模式、拍摄地区与焦点'
            if is_import_and_analyze
            else '开始识别 · 确认任务模式、拍摄地区与焦点'
        )
        self.resize(660, 590)
        self.setMinimumSize(600, 540)
        self._settings_location = normalize_location(getattr(parent, 'location', None))

        root = QVBoxLayout(self)
        root.setSpacing(10)

        engine = getattr(parent, 'engine', None)
        if engine is not None:
            dev = getattr(engine, 'device', '已就绪')
            cls_ok = getattr(engine, 'classifier_loaded', True)
            if cls_ok:
                model_state = f'✓ AI 模型已常驻内存/显存（{dev}），本次直接复用，无需重新加载'
            else:
                model_state = f'✓ 检测模型已常驻（{dev}）；仅测焦可直接复用，辨鸟种将按需补加载一次分类模型'
        else:
            model_state = '首次加载模型后将常驻内存/显存，后续识别直接复用；极速仅测焦不加载 BioCLIP 大模型'

        action_head = (
            f'将导入{scope_desc} {count} 张照片，导入完成后自动衔接开始分析（无需中途等待手动点击）。'
            if is_import_and_analyze
            else f'将分析{scope_desc} {count} 张照片（已完成的照片将实时展示，无需等待整批结束）。'
        )
        summary = QLabel(
            f'{action_head}\n'
            f'当前识别模型/接口：{getattr(parent, "classifier", "")}\n'
            f'{model_state}'
        )
        summary.setWordWrap(True)
        root.addWidget(summary)

        # ---- Section 0: Task Mode (Full BirdID+Focus vs Fast Focus-Only) ----
        task_group = QGroupBox('识别任务模式')
        task_layout = QVBoxLayout(task_group)
        task_layout.setSpacing(5)
        self.mode_full = QRadioButton('识别鸟种 + 测算合焦精度（完整识别 · 缓存原始特征，后续改地点免重跑模型）')
        self.mode_focus_only = QRadioButton('仅测算合焦精度（极速模式 · 不辨鸟种，跳过 BioCLIP 大模型，速度明显更快）')
        self.task_radio_group = QButtonGroup(self)
        self.task_radio_group.addButton(self.mode_full)
        self.task_radio_group.addButton(self.mode_focus_only)
        if default_focus_only:
            self.mode_focus_only.setChecked(True)
        else:
            self.mode_full.setChecked(True)
        task_layout.addWidget(self.mode_full)
        task_layout.addWidget(self.mode_focus_only)
        root.addWidget(task_group)

        # ---- Section 1: Shooting Region (Use settings OR search new region/province/online) ----
        self.loc_group = QGroupBox('拍摄地区（仅用于微调鸟种候选排序；离线含全球国家/省级，支持联网搜索任意县市区/湿地）')
        loc_layout = QVBoxLayout(self.loc_group)
        loc_layout.setSpacing(6)

        saved_loc_text = format_location(self._settings_location)
        self.use_settings_loc = QRadioButton(f'直接使用设置中的地区：{saved_loc_text}')
        self.use_manual_loc = QRadioButton('本次搜索 / 指定新地区（国家 / 省·州 / 在线搜县市区·湿地）')
        self.loc_radio_group = QButtonGroup(self)
        self.loc_radio_group.addButton(self.use_settings_loc)
        self.loc_radio_group.addButton(self.use_manual_loc)
        self.use_settings_loc.setChecked(True)

        loc_layout.addWidget(self.use_settings_loc)
        loc_layout.addWidget(self.use_manual_loc)

        self.manual_box = QWidget()
        mlayout = QVBoxLayout(self.manual_box)
        mlayout.setContentsMargins(20, 4, 4, 4)
        mlayout.setSpacing(6)

        self.location_search = LocationSearchWidget(self._settings_location, self.manual_box)
        self.save_as_default_loc = QCheckBox('同时将此新地区保存为默认设置地区')
        self.save_as_default_loc.setChecked(False)

        mlayout.addWidget(self.location_search)
        mlayout.addWidget(self.save_as_default_loc)
        loc_layout.addWidget(self.manual_box)

        self.override_existing_loc = QCheckBox('覆盖本次待识别照片已登记的地点（含旧默认地点；不改写原件）')
        self.override_existing_loc.setChecked(False)
        loc_layout.addWidget(self.override_existing_loc)
        root.addWidget(self.loc_group)

        # ---- Section 2: Focus Mode (3-way switch, default visual detection) ----
        focus_group = QGroupBox('焦点识别方式（支持三种模式切换，默认为视觉识别焦点）')
        fform = QFormLayout(focus_group)
        fform.setSpacing(6)

        self.focus_mode = QComboBox()
        for label, value in FOCUS_MODES:
            self.focus_mode.addItem(label, value)
        cur_mode = normalize_focus_mode(getattr(parent, 'focus_mode', DEFAULT_FOCUS_MODE))
        idx = self.focus_mode.findData(cur_mode)
        if idx >= 0:
            self.focus_mode.setCurrentIndex(idx)

        self.save_default_focus = QCheckBox('将此焦点方式设为默认')
        self.save_default_focus.setChecked(False)

        fform.addRow('本次焦点模式', self.focus_mode)
        fform.addRow(self.save_default_focus)
        root.addWidget(focus_group)

        note = QLabel('提示：选择「仅测算合焦精度」可先极速挑出清晰好片，随后再对保留照片单独识别鸟种；识别后修改地点无需重跑模型。')
        note.setWordWrap(True)
        note.setObjectName('muted')
        root.addWidget(note)

        buttons = QDialogButtonBox()
        self.ok_button = buttons.addButton('开始识别', QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok_button.setObjectName('primary')
        self.ok_button.setDefault(True)
        buttons.addButton('取消', QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.mode_full.toggled.connect(self._sync_task_mode)
        self.mode_focus_only.toggled.connect(self._sync_task_mode)
        self.use_settings_loc.toggled.connect(self._sync_loc_mode)
        self.use_manual_loc.toggled.connect(self._sync_loc_mode)
        self._sync_loc_mode()
        self._sync_task_mode()

    def _sync_task_mode(self) -> None:
        focus_only = self.mode_focus_only.isChecked()
        self.loc_group.setEnabled(not focus_only)
        if self._is_import_and_analyze:
            self.ok_button.setText('开始导入并极速测焦' if focus_only else '开始导入并识别')
        else:
            self.ok_button.setText('开始极速测焦' if focus_only else '开始识别')

    def _sync_loc_mode(self) -> None:
        manual = self.use_manual_loc.isChecked()
        self.manual_box.setEnabled(manual)
        # When user explicitly chooses to search a new region right before recognition,
        # default to applying it to this batch; when using settings, preserve existing EXIF/custom locations.
        self.override_existing_loc.setChecked(manual)

    def is_focus_only(self) -> bool:
        return self.mode_focus_only.isChecked()

    def selected_location(self) -> dict:
        if self.use_settings_loc.isChecked():
            return dict(self._settings_location)
        return self.location_search.location_payload()

    def selected_focus_mode(self) -> str:
        return normalize_focus_mode(str(self.focus_mode.currentData() or DEFAULT_FOCUS_MODE))

    def should_override_photo_location(self) -> bool:
        return self.override_existing_loc.isChecked()

    def should_save_default_location(self) -> bool:
        return (not self.is_focus_only()) and self.use_manual_loc.isChecked() and self.save_as_default_loc.isChecked()

    def should_save_default_focus(self) -> bool:
        return self.save_default_focus.isChecked()


class SetLocationDialog(QDialog):
    """Dialog to assign a shooting location to selected / group / same-day / visible photos with instant reranking."""

    def __init__(
        self,
        parent,
        initial_location: dict | None,
        *,
        selected_count: int = 0,
        group_count: int = 0,
        same_day_date: str = '',
        same_day_count: int = 0,
        visible_count: int = 0,
        default_scope: str = 'selected',
    ):
        super().__init__(parent)
        self.setWindowTitle('设置拍摄地点 · 即时重排已识别鸟种')
        self.resize(640, 390)
        self.setMinimumSize(580, 360)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        loc_group = QGroupBox('选择新拍摄地点（离线全球国家/省级，支持联网搜索任意县市区/湿地或 IP 定位）')
        lg = QVBoxLayout(loc_group)
        lg.setSpacing(6)
        self.location_search = LocationSearchWidget(initial_location, loc_group)
        lg.addWidget(self.location_search)
        root.addWidget(loc_group)

        scope_group = QGroupBox('应用范围')
        sg = QVBoxLayout(scope_group)
        sg.setSpacing(5)
        self._scope_buttons: dict[str, QRadioButton] = {}
        self.scope_radio_group = QButtonGroup(self)

        options = [
            ('selected', f'当前选中的照片（{selected_count} 张）', selected_count > 0),
            ('group', f'当前连拍组全部照片（{group_count} 张）', group_count > 0),
            (
                'same_day',
                f'同一天全部照片：{same_day_date}（共 {same_day_count} 张）'
                if same_day_date
                else f'同一天全部照片（{same_day_count} 张）',
                same_day_count > 0,
            ),
            ('visible', f'当前视图全部照片（{visible_count} 张）', visible_count > 0),
        ]
        chosen_key = None
        for key, label, enabled in options:
            rb = QRadioButton(label)
            rb.setEnabled(enabled)
            self.scope_radio_group.addButton(rb)
            sg.addWidget(rb)
            self._scope_buttons[key] = rb
            if key == default_scope and enabled:
                chosen_key = key
        if chosen_key is None:
            for key, _, enabled in options:
                if enabled:
                    chosen_key = key
                    break
        if chosen_key is not None:
            self._scope_buttons[chosen_key].setChecked(True)
        root.addWidget(scope_group)

        self.save_as_default = QCheckBox('同时将此地点保存为默认拍摄地点')
        self.save_as_default.setChecked(False)
        root.addWidget(self.save_as_default)

        note = QLabel(
            '⚡ 无需重跑模型：已识别过鸟种的照片将直接使用缓存的原始视觉特征，在毫秒内按新地点重新排序候选鸟种并更新「★本地」标记（绝不改写原文件）。'
        )
        note.setWordWrap(True)
        note.setObjectName('muted')
        root.addWidget(note)

        buttons = QDialogButtonBox()
        ok_btn = buttons.addButton('应用地点并即时更新', QDialogButtonBox.ButtonRole.AcceptRole)
        ok_btn.setObjectName('primary')
        ok_btn.setDefault(True)
        buttons.addButton('取消', QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def selected_scope(self) -> str:
        for key, rb in self._scope_buttons.items():
            if rb.isChecked():
                return key
        return 'selected'

    def location_payload(self) -> dict:
        return self.location_search.location_payload()

    def should_save_default(self) -> bool:
        return self.save_as_default.isChecked()


class Settings(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('BirdCull 设置 · 识别模型 / 焦点方式 / 拍摄地点 / 依赖与缓存')
        self.resize(760, 710)
        self.setMinimumSize(700, 660)

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # ---- Tab 1: BirdID Model & Focus ----
        ai_tab = QWidget()
        ai_form = QFormLayout(ai_tab)
        ai_form.setVerticalSpacing(7)

        self.detector = QLineEdit(parent.detector)
        self.classifier = QLineEdit(parent.classifier)
        self.imported_models = list(parent.imported_models)

        self.model_selector = QComboBox()
        for label, value in PRESETS:
            self.model_selector.addItem(label, value)
        for value in self.imported_models:
            self.model_selector.addItem('本地：' + Path(value).name, value)
        self.model_selector.addItem('自定义模型（填写下方路径 / ID）', '')

        def update_selector():
            index = self.model_selector.findData(self.classifier.text().strip())
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentIndex(index if index >= 0 else self.model_selector.count() - 1)
            self.model_selector.blockSignals(False)
            self._toggle_api_fields()

        self.model_selector.currentIndexChanged.connect(
            lambda i: self.classifier.setText(self.model_selector.itemData(i))
            if self.model_selector.itemData(i)
            else None
        )
        self.classifier.textChanged.connect(update_selector)
        self.classifier.setPlaceholderText('本地目录 / HF ID / birdtrace:仓库或目录 / timm:模型名 / api:dongniao')

        classifier_row = QHBoxLayout()
        classifier_row.addWidget(self.classifier, 1)
        import_model = QPushButton('导入本地模型…')
        import_model.clicked.connect(self.import_model)
        classifier_row.addWidget(import_model)

        detector_row = QHBoxLayout()
        detector_row.addWidget(self.detector, 1)
        import_detector = QPushButton('选择权重…')

        def choose_detector():
            file, _ = self._run_file_dialog(
                QFileDialog.getOpenFileName, self, '选择含 bird 类别的 YOLO 模型', '', 'YOLO 模型 (*.pt)'
            )
            if file:
                self.detector.setText(file)

        import_detector.clicked.connect(choose_detector)
        detector_row.addWidget(import_detector)

        api_cfg = getattr(parent, 'api_config', {}) or {}
        self.dongniao_api_key = QLineEdit(str(api_cfg.get('dongniao_api_key', '')))
        self.dongniao_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.dongniao_api_key.setPlaceholderText('懂鸟开放平台 api_key（仅选 api:dongniao 时需要）')

        self.ebird_api_key = QLineEdit(str(api_cfg.get('ebird_api_key', '')))
        self.ebird_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ebird_api_key.setPlaceholderText('可选：Cornell eBird API 2.0 Token（Merlin 同源地区实测鸟种名录）')

        self.custom_endpoint = QLineEdit(str(api_cfg.get('custom_endpoint', '')))
        self.custom_endpoint.setPlaceholderText('https://your-birdid-api.example/predict')
        self.custom_api_key = QLineEdit(str(api_cfg.get('custom_api_key', '')))
        self.custom_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.custom_api_key.setPlaceholderText('可选 Bearer / X-API-Key 密钥')

        self.min_area = QDoubleSpinBox()
        self.min_area.setDecimals(3)
        self.min_area.setRange(0.001, 5.0)
        self.min_area.setValue(parent.min_bird_area * 100.0)
        self.min_area.setSuffix('%')

        self.multi_bird_policy = QComboBox()
        self.multi_bird_policy.addItem('主鸟优先（推荐 · 避免远处虚焦配角拉低主鸟得分）', 'primary')
        self.multi_bird_policy.addItem('多鸟取最低分（严格 · 要求同框全部鸟清晰）', 'min')
        self.multi_bird_policy.addItem('多鸟取最高分（只要有一只合焦即靠前）', 'max')
        policy_idx = self.multi_bird_policy.findData(getattr(parent, 'multi_bird_policy', 'primary'))
        if policy_idx >= 0:
            self.multi_bird_policy.setCurrentIndex(policy_idx)

        self.focus_mode = QComboBox()
        for label, value in FOCUS_MODES:
            self.focus_mode.addItem(label, value)
        fm_idx = self.focus_mode.findData(
            normalize_focus_mode(getattr(parent, 'focus_mode', DEFAULT_FOCUS_MODE))
        )
        if fm_idx >= 0:
            self.focus_mode.setCurrentIndex(fm_idx)

        self.detect_non_bird = QCheckBox('支持非鸟类普通照片焦点识别（无鸟时自动检测人物/动物/物体/前景焦点区）')
        self.detect_non_bird.setChecked(bool(getattr(parent, 'detect_non_bird', True)))

        ai_form.addRow('鸟种识别模型 / 接口', self.model_selector)
        ai_form.addRow('模型目录 / ID / 接口', classifier_row)
        ai_form.addRow('目标检测分割模型', detector_row)
        ai_form.addRow('默认焦点评估方式', self.focus_mode)
        ai_form.addRow('eBird 实测名录 Key', self.ebird_api_key)
        ai_form.addRow('懂鸟 BirdID API Key', self.dongniao_api_key)
        ai_form.addRow('自定义 BirdID 接口 URL', self.custom_endpoint)
        ai_form.addRow('自定义接口密钥', self.custom_api_key)
        ai_form.addRow('最小鸟框占画面比例', self.min_area)
        ai_form.addRow('多鸟评分汇总策略', self.multi_bird_policy)
        ai_form.addRow(self.detect_non_bird)
        ai_note = QLabel(
            '• 本地模型首次识别加载一次后即常驻显存/内存，仅在切换识别模型、检测模型或缓存目录时才重新加载。\n'
            '• 新增 BirdTrace FastViT-MA36 轻量高精监督模型（ONNX 384px，10,480 鸟种，仅约 220MB，支持更改地点后免重跑模型即时重排；CC BY-NC 4.0 非商用）。\n'
            '• Merlin Bird ID 官方暂无公开照片识别 API；可填写免费的 Cornell Lab eBird API 2.0 Token（ebird.org/api/keygen），'
            '启用与 Merlin 同源的当地近期实测鸟种名录加权（不填则自动使用内置 IOC v15.2 物种级分布库）。\n'
            '• 仅选择懂鸟/自定义云端 BirdID 接口时才会上传裁切后的鸟类缩略图。'
        )
        ai_note.setWordWrap(True)
        ai_note.setObjectName('muted')
        ai_form.addRow(ai_note)
        tabs.addTab(ai_tab, '识别模型与焦点')

        # ---- Tab 2: Shooting Location Search (no manual lat/lon inputs!) ----
        loc_tab = QWidget()
        loc_layout = QVBoxLayout(loc_tab)
        loc_layout.setSpacing(10)

        loc_group = QGroupBox('默认拍摄地点（离线全球国家/省级列表 · 支持联网搜索任意县市区/湿地或 IP 定位）')
        lg_layout = QVBoxLayout(loc_group)
        lg_layout.setSpacing(8)

        self.location_search = LocationSearchWidget(parent.location, loc_group)
        lg_layout.addWidget(self.location_search)

        self.use_regional_prior = QCheckBox(
            '优先认为本地鸟种，非本地结果一律标记「疑似（非本地）」（支持手动切换备选鸟种）'
        )
        self.use_regional_prior.setChecked(bool(getattr(parent, 'use_regional_prior', True)))
        lg_layout.addWidget(self.use_regional_prior)
        loc_layout.addWidget(loc_group)

        hotkey_group = QGroupBox('全局截图识鸟快捷键（默认照片地址为本地，可在弹窗内修改地点与拍摄日期时间）')
        hk_layout = QVBoxLayout(hotkey_group)
        hk_layout.setSpacing(6)

        self.screenshot_hotkey_enabled = QCheckBox(
            '启用系统全局截图识鸟快捷键（Windows 下任意窗口按下即可框选识鸟）'
        )
        self.screenshot_hotkey_enabled.setChecked(bool(getattr(parent, 'screenshot_hotkey_enabled', True)))
        hk_layout.addWidget(self.screenshot_hotkey_enabled)

        hk_row = QHBoxLayout()
        hk_row.setSpacing(8)
        hk_row.addWidget(QLabel('触发快捷键'))
        self.screenshot_hotkey = QComboBox()
        self.screenshot_hotkey.setEditable(True)
        cur_hk = str(getattr(parent, 'screenshot_hotkey', DEFAULT_SCREENSHOT_HOTKEY) or DEFAULT_SCREENSHOT_HOTKEY).strip()
        preset_values: list[str] = []
        for _label, val in HOTKEY_PRESETS:
            if val not in preset_values:
                preset_values.append(val)
                self.screenshot_hotkey.addItem(val, val)
        if cur_hk and cur_hk not in preset_values:
            self.screenshot_hotkey.insertItem(0, cur_hk, cur_hk)
        self.screenshot_hotkey.setCurrentText(cur_hk or DEFAULT_SCREENSHOT_HOTKEY)
        hk_row.addWidget(self.screenshot_hotkey, 1)
        hk_layout.addLayout(hk_row)

        hk_mgr = getattr(parent, '_hotkey_manager', None)
        status_text = (
            hk_mgr.status_summary()
            if hk_mgr is not None and hasattr(hk_mgr, 'status_summary')
            else f'默认组合键：{DEFAULT_SCREENSHOT_HOTKEY}（极低冲突；也可直接输入如 Ctrl+Alt+F9）'
        )
        self.hotkey_status_label = QLabel(
            f'{status_text}\n'
            '提示：默认 Ctrl+Alt+Shift+B 避开了系统/微信/浏览器/修图软件常用快捷键，可随时在此下拉或手动输入替换。'
        )
        self.hotkey_status_label.setWordWrap(True)
        self.hotkey_status_label.setObjectName('muted')
        hk_layout.addWidget(self.hotkey_status_label)
        loc_layout.addWidget(hotkey_group)

        loc_note = QLabel(
            '• 离线地址库已统一规范至全球国家 + 完整省级/州级（含中国全部 34 个省级行政区及海外主要省/州），支持中英文与拼音联想。\n'
            '• 如需精确定位到县、市、区、湿地或保护区，点击「在线搜索」即可免费联网查询全世界任意地名并自动写入坐标。\n'
            '• 离线内置 IOC World Bird List v15.2 完整繁殖区 + 越冬迁徙区分布库（11,304 种），已指定地点时强烈优先本地物种，非本地自动标疑似。\n'
            '• 已识别过鸟种的照片在主界面修改地点（支持按所选 / 同组 / 同一天批量修改）时，将直接使用缓存特征即时重排，无需重跑 AI 模型。'
        )
        loc_note.setWordWrap(True)
        loc_note.setObjectName('muted')
        loc_layout.addWidget(loc_note)
        loc_layout.addStretch(1)
        tabs.addTab(loc_tab, '拍摄地点与定位')

        # ---- Tab 3: Burst & Perch Grouping ----
        grp_tab = QWidget()
        grp_form = QFormLayout(grp_tab)

        self.burst_gap = QDoubleSpinBox()
        self.burst_gap.setDecimals(2)
        self.burst_gap.setRange(0.2, 5.0)
        self.burst_gap.setSingleStep(0.15)
        self.burst_gap.setValue(float(getattr(parent, 'burst_gap', 0.65)))
        self.burst_gap.setSuffix(' 秒')

        self.gap = QSpinBox()
        self.gap.setRange(1, 240)
        self.gap.setValue(int(parent.gap))
        self.gap.setSuffix(' 分钟')

        self.distance = QDoubleSpinBox()
        self.distance.setRange(0.01, 0.40)
        self.distance.setSingleStep(0.01)
        self.distance.setValue(float(parent.distance))

        grp_form.addRow('高速连拍连续间隔（飞版摇拍合组）', self.burst_gap)
        grp_form.addRow('同机位多次连拍最大间隔', self.gap)
        grp_form.addRow('同机位背景差异阈值（越小越严格）', self.distance)
        grp_note = QLabel(
            '采用两阶段智能分组：\n'
            '1. 高速连拍阶段：相邻快门间隔 ≤ 设定秒数且同机身的照片自动归为同组（飞版摇拍换背景也不会被打散）。\n'
            '2. 同机位阶段：多次连拍间隔在设定分钟内、焦距相近（允许 ±25% 微调）且背景一致的照片合并为同一机位组。'
        )
        grp_note.setWordWrap(True)
        grp_note.setObjectName('muted')
        grp_form.addRow(grp_note)
        tabs.addTab(grp_tab, '连拍分组')

        # ---- Tab 4: Dependency Runtime, System Reuse Diagnostics & Software Cache ----
        cache_tab = QWidget()
        cache_layout = QVBoxLayout(cache_tab)
        cache_layout.setSpacing(10)

        current_runtime = str(getattr(parent, 'runtime_dir', ''))
        rt_status = inspect_runtime_status(current_runtime or None)
        rt_cfg = load_runtime_config(getattr(parent, 'runtime_config', None))
        active_mode = rt_status.get('mode', 'system')
        configured_mode = normalize_runtime_mode(
            getattr(parent, 'runtime_mode', rt_cfg.get('runtime_mode', active_mode)),
            default=active_mode,
        )

        # Live reuse diagnostic panel (instant in-process find_spec check — zero UI blocking)
        diag_group = QGroupBox('当前环境与本地复用状态（实时检测）')
        diag_layout = QVBoxLayout(diag_group)
        diag_layout.setSpacing(4)
        mode_zh = '复用本地 / 系统环境 (system)' if active_mode == 'system' else '独立隔离环境 (isolated)'
        if configured_mode != active_mode:
            next_zh = '复用本地 / 系统环境' if configured_mode == 'system' else '独立隔离环境'
            mode_zh += f'  →  已预约下次启动切换为：{next_zh}'
        sys_reused = rt_status.get('system_reused') or []
        venv_local = rt_status.get('venv_installed') or []
        missing_mods = rt_status.get('missing') or []
        reused_str = '、'.join(sys_reused) if sys_reused else (
            '无（当前为完全独立隔离环境）' if active_mode == 'isolated' else '无（全部组件当前位于 BirdCull 虚拟环境内）'
        )
        venv_str = '、'.join(venv_local) if venv_local else '无'
        diag_lines = [
            f'当前隔离模式：{mode_zh}',
            f'基础 Python：{rt_status.get("base_python") or "未知"}',
            f'✓ 已从本地/系统复用（{len(sys_reused)} 项）：{reused_str}',
            f'• 虚拟环境内安装（{len(venv_local)} 项）：{venv_str}',
        ]
        if missing_mods:
            diag_lines.append(f'⚠ 未检测到的组件（{len(missing_mods)} 项）：{"、".join(missing_mods)}')
        self.runtime_status_label = QLabel('\n'.join(diag_lines))
        self.runtime_status_label.setWordWrap(True)
        self.runtime_status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        diag_layout.addWidget(self.runtime_status_label)
        cache_layout.addWidget(diag_group)

        cache_form = QFormLayout()
        cache_form.setSpacing(8)

        self.runtime_mode = QComboBox()
        for label, value in RUNTIME_MODES:
            self.runtime_mode.addItem(label, value)
        mode_idx = self.runtime_mode.findData(configured_mode)
        if mode_idx >= 0:
            self.runtime_mode.setCurrentIndex(mode_idx)

        self.runtime_path = QLineEdit(current_runtime)
        runtime_row = QHBoxLayout()
        runtime_row.addWidget(self.runtime_path, 1)
        browse_runtime = QPushButton('选择目录…')

        def choose_runtime():
            folder = self._run_file_dialog(
                QFileDialog.getExistingDirectory, self, '选择空的依赖安装目录', self.runtime_path.text()
            )
            if folder:
                self.runtime_path.setText(folder)

        browse_runtime.clicked.connect(choose_runtime)
        runtime_row.addWidget(browse_runtime)

        self.migrate_runtime = QCheckBox('迁移/保留已有依赖包到目标环境（原目录保留备份，下次启动生效）')
        self.migrate_runtime.setChecked(True)

        self.base_python = QLineEdit(str(rt_cfg.get('base_python') or ''))
        self.base_python.setPlaceholderText('可选：留空自动探测本机 Python/Conda（切换复用特定 Conda 环境时可指定 python.exe）')
        base_py_row = QHBoxLayout()
        base_py_row.addWidget(self.base_python, 1)
        browse_base_py = QPushButton('选择解释器…')

        def choose_base_python():
            picked, _ = self._run_file_dialog(
                QFileDialog.getOpenFileName,
                self,
                '选择基础 Python / Conda 解释器（64 位 3.10–3.13）',
                self.base_python.text() or str(Path(rt_status.get('base_python') or '').parent),
            )
            if picked:
                self.base_python.setText(picked)

        browse_base_py.clicked.connect(choose_base_python)
        base_py_row.addWidget(browse_base_py)

        self.cache_path = QLineEdit(str(parent.library.cache))
        cache_row = QHBoxLayout()
        cache_row.addWidget(self.cache_path, 1)
        browse = QPushButton('选择目录…')

        def choose_cache():
            folder = self._run_file_dialog(
                QFileDialog.getExistingDirectory, self, '选择空的缓存目录', self.cache_path.text()
            )
            if folder:
                self.cache_path.setText(folder)

        browse.clicked.connect(choose_cache)
        cache_row.addWidget(browse)

        self.migrate_cache = QCheckBox('迁移旧缓存（含预览、缩略图、目录库、标记及模型缓存）；保留旧目录备份')
        self.migrate_cache.setChecked(True)

        cache_form.addRow('环境隔离模式', self.runtime_mode)
        cache_form.addRow('依赖安装位置', runtime_row)
        cache_form.addRow(self.migrate_runtime)
        cache_form.addRow('指定基础 Python', base_py_row)
        cache_form.addRow('软件缓存目录', cache_row)
        cache_form.addRow(self.migrate_cache)
        cache_layout.addLayout(cache_form)

        cache_note = QLabel(
            '• 安装前切换：首次双击启动器可交互选择，或在启动脚本设置 BIRDCULL_RUNTIME_MODE=system / isolated，'
            '或运行「启动-Windows.cmd -RuntimeMode isolated / -ChooseDir」。\n'
            '• 安装后切换/迁移：直接修改上方「环境隔离模式」即可原地切换（自动更新 pyvenv.cfg，下次启动自动补齐缺失组件）；'
            '同时修改「依赖安装位置」则一步完成迁移与模式切换，旧目录保留备份。\n'
            '• 命令行快速切换与诊断：启动-Windows.cmd -SwitchMode isolated / -SwitchMode system / -CheckReuse。'
        )
        cache_note.setWordWrap(True)
        cache_note.setObjectName('muted')
        cache_layout.addWidget(cache_note)
        cache_layout.addStretch(1)
        tabs.addTab(cache_tab, '依赖与缓存路径')

        update_selector()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _run_file_dialog(self, fn, *args, **kwargs):
        owner = self.parent()
        pause = getattr(owner, '_pause_watchdog', None)
        resume = getattr(owner, '_resume_watchdog', None)
        if callable(pause):
            pause()
        try:
            return fn(*args, **kwargs)
        finally:
            if callable(resume):
                resume()

    def _toggle_api_fields(self) -> None:
        val = self.classifier.text().strip().lower()
        is_dongniao = val == 'api:dongniao'
        is_custom = val == 'api:custom'
        self.dongniao_api_key.setEnabled(is_dongniao)
        self.custom_endpoint.setEnabled(is_custom)
        self.custom_api_key.setEnabled(is_custom)

    def select_model_directory(self, directory: str | Path) -> None:
        path = str(Path(directory).expanduser().resolve())
        model_spec(path)
        if path not in self.imported_models:
            self.imported_models = [path] + self.imported_models[:9]
            self.model_selector.insertItem(0, '本地：' + Path(path).name, path)
        self.classifier.setText(path)

    def import_model(self) -> None:
        directory = self._run_file_dialog(
            QFileDialog.getExistingDirectory,
            self,
            '选择完整 OpenCLIP、BirdTrace (ONNX) 或 Transformers 图像分类模型目录',
        )
        if directory:
            try:
                self.select_model_directory(directory)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, '模型目录不完整', str(exc))

    def location_payload(self) -> dict:
        return self.location_search.location_payload()

    def screenshot_hotkey_text(self) -> str:
        raw = self.screenshot_hotkey.currentText().strip()
        if not raw:
            return DEFAULT_SCREENSHOT_HOTKEY
        canonical, _, _ = parse_hotkey(raw)
        return canonical

    def accept(self) -> None:
        try:
            model_spec(self.classifier.text())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '设置无效', str(exc))
            return
        raw_hk = self.screenshot_hotkey.currentText().strip()
        if self.screenshot_hotkey_enabled.isChecked() or raw_hk:
            try:
                canonical, _, _ = parse_hotkey(raw_hk)
                self.screenshot_hotkey.setCurrentText(canonical)
            except ValueError as exc:
                QMessageBox.warning(self, '全局快捷键无效', str(exc))
                return
        super().accept()


class SpeciesPickerDialog(QDialog):
    """Interactive picker for choosing an AI alternative candidate or searching all 11,150 bird species."""

    def __init__(
        self,
        parent,
        subject: dict,
        *,
        subject_index: int = 0,
        location: dict | None = None,
        use_regional_prior: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle(f'手动选择 / 修正鸟种 · 主体 #{subject_index + 1}')
        self.setMinimumWidth(560)
        self.setMinimumHeight(540)

        self._subject = subject
        self._location = normalize_location(location)
        self._realm = location_to_species_realm(self._location)
        self._use_regional_prior = bool(use_regional_prior)
        self._chosen: dict | None = None
        self._restore_auto = False

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        cur_sp = str(subject.get('species', '待确认 / Uncertain'))
        loc_text = format_location(self._location)
        realm_text = realm_display_name(self._realm)
        header = QLabel(
            f'当前判定：{cur_sp}\n'
            f'拍摄地点：{loc_text}（{realm_text}）'
        )
        header.setWordWrap(True)
        header.setObjectName('muted')
        layout.addWidget(header)

        # ---- Section 1: AI candidate alternatives (current + expanded cached logits) ----
        cand_group = QGroupBox('AI 备选鸟种（点击选中，双击直接应用）')
        cg_layout = QVBoxLayout(cand_group)
        self.cand_list = QListWidget()
        self.cand_list.setMinimumHeight(175)
        self._populate_ai_candidates()
        self.cand_list.itemClicked.connect(self._on_cand_clicked)
        self.cand_list.itemDoubleClicked.connect(self._on_cand_double_clicked)
        cg_layout.addWidget(self.cand_list)
        layout.addWidget(cand_group)

        # ---- Section 2: Full bilingual bird taxonomy search ----
        search_group = QGroupBox('或搜索全部鸟种名录（中 / 英文 / 拉丁学名 · 优先显示本地鸟种）')
        sg_layout = QVBoxLayout(search_group)
        self.search_input = QLineEdit()
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setPlaceholderText('输入中文名、英文名或拉丁学名，如：普通翠鸟 / Kingfisher / Alcedo')
        self.search_input.textChanged.connect(self._refresh_taxonomy_search)
        sg_layout.addWidget(self.search_input)

        self.search_list = QListWidget()
        self.search_list.setMinimumHeight(180)
        self.search_list.itemClicked.connect(self._on_search_clicked)
        self.search_list.itemDoubleClicked.connect(self._on_search_double_clicked)
        sg_layout.addWidget(self.search_list)
        layout.addWidget(search_group)

        # ---- Bottom buttons ----
        btn_row = QHBoxLayout()
        self.restore_btn = QPushButton('恢复 AI 自动判定')
        self.restore_btn.setEnabled(bool(subject.get('manual_species')))
        self.restore_btn.setToolTip('取消手动指定，恢复 AI 与拍摄地点自动排序结果')
        self.restore_btn.clicked.connect(self._trigger_restore_auto)
        btn_row.addWidget(self.restore_btn)
        btn_row.addStretch()

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('设为当前鸟种')
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        self.buttons.accepted.connect(self._accept_selection)
        self.buttons.rejected.connect(self.reject)
        btn_row.addWidget(self.buttons)
        layout.addLayout(btn_row)

        self._refresh_taxonomy_search('')

    def _collect_ai_candidates(self) -> list[dict]:
        merged: list[dict] = []
        seen: set[str] = set()

        def _add_list(items: list[dict]) -> None:
            for c in items:
                if not isinstance(c, dict):
                    continue
                sci = str(c.get('scientific') or '').strip()
                name = str(c.get('name') or '').strip()
                key = (sci or name).casefold()
                if not key or key in seen:
                    continue
                seen.add(key)
                info = bilingual(sci or name) if not c.get('name_en') else c
                is_local = bool(c.get('regional_boost'))
                if self._realm and sci and 'regional_boost' not in c:
                    is_local = is_species_in_realm(sci, self._realm)
                merged.append({
                    'name': str(c.get('name') or info.get('name') or name),
                    'name_zh': str(c.get('name_zh') or info.get('name_zh') or ''),
                    'name_en': str(c.get('name_en') or info.get('name_en') or ''),
                    'scientific': sci or str(info.get('scientific') or ''),
                    'confidence': float(c.get('confidence', 0.0) or 0.0),
                    'score_type': str(c.get('score_type') or 'supervised'),
                    'uncalibrated': bool(c.get('uncalibrated', False)),
                    'regional_boost': is_local,
                    'regional_source': str(c.get('regional_source') or ('IOC' if is_local else '')),
                    'manual_selected': bool(c.get('manual_selected', False)),
                    'non_local_suspect': bool(c.get('non_local_suspect', False)),
                })

        _add_list(self._subject.get('candidates') or [])
        raw_logits = self._subject.get('raw_logits_cache')
        if isinstance(raw_logits, dict) and raw_logits.get('entries'):
            expanded = rerank_zeroshot_from_cache(
                raw_logits,
                realm=self._realm,
                use_regional_prior=self._use_regional_prior,
                top_k=15,
            )
            _add_list(expanded)
        raw_sup = self._subject.get('raw_candidates')
        if isinstance(raw_sup, list) and raw_sup:
            _add_list(raw_sup[:15])
        if self._realm and merged:
            manual = [c for c in merged if c.get('manual_selected')]
            rest = [c for c in merged if not c.get('manual_selected')]
            ordered_rest = apply_local_first_ordering(rest, has_location=True, top_k=max(15, len(rest)))
            return manual + ordered_rest
        return merged

    def _populate_ai_candidates(self) -> None:
        self.cand_list.clear()
        cands = self._collect_ai_candidates()
        if not cands:
            placeholder = QListWidgetItem('（当前主体暂无 AI 备选列表，可在下方搜索全部 11,150 种鸟类手动指定）')
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.cand_list.addItem(placeholder)
            return

        for idx, c in enumerate(cands, 1):
            sci = f' ({c["scientific"]})' if c.get('scientific') else ''
            conf = float(c.get('confidence', 0.0))
            conf_str = f'{conf:.1%}' if 0.0 < conf < 0.01 else (f'{conf:.0%}' if conf > 0 else '—')
            if c.get('regional_source') == 'eBird':
                loc_tag = '  ★eBird本地'
            elif c.get('regional_boost'):
                loc_tag = '  ★本地'
            elif self._realm or c.get('non_local_suspect'):
                loc_tag = '  [疑似·非本地]'
            else:
                loc_tag = ''
            item = QListWidgetItem(f'{idx}. {c["name"]}{sci}   {conf_str}{loc_tag}')
            item.setData(Qt.ItemDataRole.UserRole, c)
            self.cand_list.addItem(item)

    def _refresh_taxonomy_search(self, text: str) -> None:
        self.search_list.clear()
        matches = search_bird_taxonomy(text, realm=self._realm, limit=60)
        for m in matches:
            sci = f' ({m["scientific"]})' if m.get('scientific') else ''
            loc_tag = '  ★本地' if m.get('regional_boost') else ('  [疑似·非本地]' if self._realm else '')
            item = QListWidgetItem(f'{m["name"]}{sci}{loc_tag}')
            item.setData(Qt.ItemDataRole.UserRole, m)
            self.search_list.addItem(item)

    def _on_cand_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            self._chosen = dict(data)
            self.search_list.clearSelection()

    def _on_cand_double_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            self._chosen = dict(data)
            self._restore_auto = False
            self.accept()

    def _on_search_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            self._chosen = dict(data)
            self.cand_list.clearSelection()

    def _on_search_double_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            self._chosen = dict(data)
            self._restore_auto = False
            self.accept()

    def _trigger_restore_auto(self) -> None:
        self._restore_auto = True
        self._chosen = None
        self.accept()

    def _accept_selection(self) -> None:
        if self._chosen is None:
            for lw in (self.cand_list, self.search_list):
                cur = lw.currentItem()
                if cur is not None and isinstance(cur.data(Qt.ItemDataRole.UserRole), dict):
                    self._chosen = dict(cur.data(Qt.ItemDataRole.UserRole))
                    break
        if self._chosen is None:
            QMessageBox.information(self, '请选择鸟种', '请在备选列表或搜索结果中点选一个鸟种。')
            return
        self._restore_auto = False
        self.accept()

    def selected_species(self) -> dict | None:
        return dict(self._chosen) if isinstance(self._chosen, dict) else None

    def should_restore_auto(self) -> bool:
        return bool(self._restore_auto)
