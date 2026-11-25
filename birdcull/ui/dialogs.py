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
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..birdid import DEFAULT_FOCUS_MODE, FOCUS_MODES, normalize_focus_mode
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
)
from ..models import PRESETS, model_spec


class _IPSignals(QObject):
    done = Signal(dict)
    error = Signal(str)
    finished = Signal()


class _IPLocateJob(QRunnable):
    def __init__(self):
        super().__init__()
        self.signals = _IPSignals()

    def run(self) -> None:
        try:
            self.signals.done.emit(detect_location_by_ip())
        except Exception as exc:
            self.signals.error.emit(str(exc))
        finally:
            self.signals.finished.emit()


class LocationSearchWidget(QWidget):
    """Unified Region / Country / City / Birding-Hotspot search box (no manual lat/lon inputs)."""

    location_changed = Signal(dict)

    def __init__(self, initial_location: dict | None = None, parent=None):
        super().__init__(parent)
        self._ip_jobs: set[_IPLocateJob] = set()
        self._ip_pool = QThreadPool(self)
        self._loc: dict = normalize_location(initial_location)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('搜索地区 / 国家 / 城市 / 观鸟点（如：盐城、崇明东滩、日本、英国）')
        self._completer_model = QStringListModel(LOCATION_DISPLAY_LIST, self)
        self._completer = QCompleter(self._completer_model, self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setMaxVisibleItems(10)
        self.search_input.setCompleter(self._completer)

        self.browse_button = QPushButton('列表 ▾')
        self.browse_button.setToolTip('展开常见国家、省份与观鸟湿地列表')
        self.browse_button.clicked.connect(self._show_all_suggestions)

        self.clear_button = QPushButton('清空')
        self.clear_button.setToolTip('清空地区设置（使用全球鸟种库，不做地区加权）')
        self.clear_button.clicked.connect(self.clear_location)

        self.ip_button = QPushButton('IP 自动定位')
        self.ip_button.clicked.connect(self.locate_by_ip)

        row.addWidget(self.search_input, 1)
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

    def location_payload(self) -> dict:
        return dict(normalize_location(self._loc))

    def locate_by_ip(self) -> None:
        self.ip_button.setEnabled(False)
        self.ip_button.setText('定位中…')
        self.resolved_label.setText('正在通过 IP 查询所在地区…')
        job = _IPLocateJob()
        self._ip_jobs.add(job)

        def on_done(loc: dict):
            self.set_location(loc)
            self.location_changed.emit(dict(self._loc))

        def on_err(msg: str):
            self._update_resolved_label()
            QMessageBox.warning(self, 'IP 定位未完成', msg)

        def on_fin():
            self._ip_jobs.discard(job)
            self.ip_button.setEnabled(True)
            self.ip_button.setText('IP 自动定位')

        job.signals.done.connect(on_done)
        job.signals.error.connect(on_err)
        job.signals.finished.connect(on_fin)
        self._ip_pool.start(job)


class AnalyzeConfirmDialog(QDialog):
    """Pre-recognition interactive dialog to confirm/search shooting region and select focus mode."""

    def __init__(self, parent, scope_desc: str, count: int):
        super().__init__(parent)
        self.setWindowTitle('开始识别 · 确认拍摄地区与焦点方式')
        self.resize(630, 520)
        self.setMinimumSize(580, 480)
        self._settings_location = normalize_location(getattr(parent, 'location', None))

        root = QVBoxLayout(self)
        root.setSpacing(10)

        engine = getattr(parent, 'engine', None)
        if engine is not None:
            dev = getattr(engine, 'device', '已就绪')
            model_state = f'✓ AI 模型已常驻内存/显存（{dev}），本次直接复用，无需重新加载'
        else:
            model_state = '首次识别将加载一次模型并常驻内存/显存，后续识别无需重复加载'

        summary = QLabel(
            f'将分析{scope_desc} {count} 张照片（已完成的照片将实时展示，无需等待整批结束）。\n'
            f'当前识别模型/接口：{getattr(parent, "classifier", "")}\n'
            f'{model_state}'
        )
        summary.setWordWrap(True)
        root.addWidget(summary)

        # ---- Section 1: Shooting Region (Use settings OR search new region/country/place) ----
        loc_group = QGroupBox('拍摄地区（用于微调当地鸟种候选排序；不填或清空则使用全球鸟种库）')
        loc_layout = QVBoxLayout(loc_group)
        loc_layout.setSpacing(6)

        saved_loc_text = format_location(self._settings_location)
        self.use_settings_loc = QRadioButton(f'直接使用设置中的地区：{saved_loc_text}')
        self.use_manual_loc = QRadioButton('本次搜索 / 指定新地区（国家 / 省份 / 城市 / 观鸟点）')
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
        root.addWidget(loc_group)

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

        note = QLabel('提示：本地模型全程离线运行；首次构建或升级特征缓存仅执行一次，后续启动与识别均极速复用。')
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

        self.use_settings_loc.toggled.connect(self._sync_loc_mode)
        self.use_manual_loc.toggled.connect(self._sync_loc_mode)
        self._sync_loc_mode()

    def _sync_loc_mode(self) -> None:
        manual = self.use_manual_loc.isChecked()
        self.manual_box.setEnabled(manual)
        # When user explicitly chooses to search a new region right before recognition,
        # default to applying it to this batch; when using settings, preserve existing EXIF/custom locations.
        self.override_existing_loc.setChecked(manual)

    def selected_location(self) -> dict:
        if self.use_settings_loc.isChecked():
            return dict(self._settings_location)
        return self.location_search.location_payload()

    def selected_focus_mode(self) -> str:
        return normalize_focus_mode(str(self.focus_mode.currentData() or DEFAULT_FOCUS_MODE))

    def should_override_photo_location(self) -> bool:
        return self.override_existing_loc.isChecked()

    def should_save_default_location(self) -> bool:
        return self.use_manual_loc.isChecked() and self.save_as_default_loc.isChecked()

    def should_save_default_focus(self) -> bool:
        return self.save_default_focus.isChecked()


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
        self.classifier.setPlaceholderText('本地目录 / HF ID / timm:模型名 / api:dongniao / api:custom')

        classifier_row = QHBoxLayout()
        classifier_row.addWidget(self.classifier, 1)
        import_model = QPushButton('导入本地模型…')
        import_model.clicked.connect(self.import_model)
        classifier_row.addWidget(import_model)

        detector_row = QHBoxLayout()
        detector_row.addWidget(self.detector, 1)
        import_detector = QPushButton('选择权重…')

        def choose_detector():
            file, _ = QFileDialog.getOpenFileName(self, '选择含 bird 类别的 YOLO 模型', '', 'YOLO 模型 (*.pt)')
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

        loc_group = QGroupBox('默认拍摄地点（支持搜索国家 / 省份 / 城市 / 观鸟湿地，或一键 IP 定位）')
        lg_layout = QVBoxLayout(loc_group)
        lg_layout.setSpacing(8)

        self.location_search = LocationSearchWidget(parent.location, loc_group)
        lg_layout.addWidget(self.location_search)

        self.use_regional_prior = QCheckBox(
            '结合拍摄地区温和微调鸟种候选排序（仅作近缘种消歧，不覆盖明显视觉特征）'
        )
        self.use_regional_prior.setChecked(bool(getattr(parent, 'use_regional_prior', True)))
        lg_layout.addWidget(self.use_regional_prior)
        loc_layout.addWidget(loc_group)

        loc_note = QLabel(
            '• 直接在上方搜索框输入关键词（如“盐城”“崇明东滩”“青海湖”“深圳湾”“日本”“英国”等），支持中英文与拼音联想。\n'
            '• 离线内置 IOC World Bird List v15.2 完整繁殖区 + 越冬迁徙区分布库（11,304 种），精确区分中国大陆、台湾岛及海外物种。\n'
            '• 若在「识别模型与焦点」中填写了 Cornell eBird API Key，将自动根据所选地点拉取近 30 天当地实测名录并缓存 7 天，无需手动填经纬度。\n'
            '• 每次点击识别前也可在弹窗中临时搜索或更换当次拍摄地点。'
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

        # ---- Tab 4: Dependency Runtime & Software Cache Location ----
        cache_tab = QWidget()
        cache_form = QFormLayout(cache_tab)

        current_runtime = str(getattr(parent, 'runtime_dir', ''))
        self.runtime_path = QLineEdit(current_runtime)
        runtime_row = QHBoxLayout()
        runtime_row.addWidget(self.runtime_path, 1)
        browse_runtime = QPushButton('选择目录…')

        def choose_runtime():
            folder = QFileDialog.getExistingDirectory(self, '选择空的依赖安装目录', self.runtime_path.text())
            if folder:
                self.runtime_path.setText(folder)

        browse_runtime.clicked.connect(choose_runtime)
        runtime_row.addWidget(browse_runtime)

        self.migrate_runtime = QCheckBox('迁移现有 Python 依赖环境到新位置（保留旧环境备份，下次启动生效）')
        self.migrate_runtime.setChecked(True)

        self.cache_path = QLineEdit(str(parent.library.cache))
        cache_row = QHBoxLayout()
        cache_row.addWidget(self.cache_path, 1)
        browse = QPushButton('选择目录…')

        def choose_cache():
            folder = QFileDialog.getExistingDirectory(self, '选择空的缓存目录', self.cache_path.text())
            if folder:
                self.cache_path.setText(folder)

        browse.clicked.connect(choose_cache)
        cache_row.addWidget(browse)

        self.migrate_cache = QCheckBox('迁移旧缓存（含预览、缩略图、目录库、标记及模型缓存）；保留旧目录备份')
        self.migrate_cache.setChecked(True)

        cache_form.addRow('依赖安装位置', runtime_row)
        cache_form.addRow(self.migrate_runtime)
        cache_form.addRow('软件缓存目录', cache_row)
        cache_form.addRow(self.migrate_cache)
        cache_note = QLabel(
            '• 安装前即可通过启动脚本或环境变量 BIRDCULL_INSTALL_ROOT / BIRDCULL_ENV_DIR / BIRDCULL_CACHE_DIR 指定任意磁盘（如 D:\\BirdCullData）。\n'
            '• 若系统或 Conda 环境已安装 PyTorch / PySide6 / rawpy 等组件，启动器会自动直接复用，避免重复下载。\n'
            '• 安装后可在此安全迁移依赖目录或缓存目录：目标须为空或尚不存在，旧目录保留为备份，原始 RAW 照片绝不移动。'
        )
        cache_note.setWordWrap(True)
        cache_note.setObjectName('muted')
        cache_form.addRow(cache_note)
        tabs.addTab(cache_tab, '依赖与缓存路径')

        update_selector()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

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
        directory = QFileDialog.getExistingDirectory(
            self, '选择完整 OpenCLIP 或 Transformers 图像分类模型目录'
        )
        if directory:
            try:
                self.select_model_directory(directory)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, '模型目录不完整', str(exc))

    def location_payload(self) -> dict:
        return self.location_search.location_payload()

    def accept(self) -> None:
        try:
            model_spec(self.classifier.text())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '设置无效', str(exc))
            return
        super().accept()
