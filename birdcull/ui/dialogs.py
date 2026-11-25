"""Tabbed settings dialog with model management, BirdID API config, IP/manual location, grouping, and cache relocation."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..location import REGIONS, detect_location_by_ip, parse_coordinates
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


class Settings(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('BirdCull 设置 · 识别模型 / 地理位置 / 分组 / 缓存')
        self.resize(690, 590)
        self.setMinimumSize(640, 560)
        self._ip_jobs = set()
        self._ip_pool = QThreadPool(self)
        self.location_source = str(parent.location.get('source', '手动'))
        self.country_code = str(parent.location.get('country_code', ''))

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # ---- Tab 1: BirdID Model & Focus ----
        ai_tab = QWidget()
        ai_form = QFormLayout(ai_tab)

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

        self.detect_non_bird = QCheckBox('支持非鸟类普通照片焦点识别（无鸟时自动检测人物/动物/物体/前景焦点区）')
        self.detect_non_bird.setChecked(bool(getattr(parent, 'detect_non_bird', True)))

        self.use_camera_af = QCheckBox('优先使用照片拍摄时的相机对焦点（支持 Sony / 富士 / EXIF 及系统 ExifTool）')
        self.use_camera_af.setChecked(bool(getattr(parent, 'use_camera_af', True)))

        ai_form.addRow('鸟种识别模型 / 接口', self.model_selector)
        ai_form.addRow('模型目录 / ID / 接口', classifier_row)
        ai_form.addRow('目标检测分割模型', detector_row)
        ai_form.addRow('懂鸟 BirdID API Key', self.dongniao_api_key)
        ai_form.addRow('自定义 BirdID 接口 URL', self.custom_endpoint)
        ai_form.addRow('自定义接口密钥', self.custom_api_key)
        ai_form.addRow('最小鸟框占画面比例', self.min_area)
        ai_form.addRow('多鸟评分汇总策略', self.multi_bird_policy)
        ai_form.addRow(self.detect_non_bird)
        ai_form.addRow(self.use_camera_af)
        ai_note = QLabel(
            '本地模型（BioCLIP 2.5 / BioCLIP 2 / EVA-02 iNat21 / 526 类）全程离线运行，照片不上传；\n'
            'GPU 自动优先 CUDA (RTX) → MPS (Apple Silicon) → CPU。\n'
            '仅选择懂鸟/自定义云端 BirdID 接口时才会上传裁切后的鸟类缩略图。'
        )
        ai_note.setWordWrap(True)
        ai_note.setObjectName('muted')
        ai_form.addRow(ai_note)
        tabs.addTab(ai_tab, '识别模型与焦点')

        # ---- Tab 2: Location & Bilingual Names ----
        loc_tab = QWidget()
        loc_form = QFormLayout(loc_tab)

        self.region = QComboBox()
        self.region.addItems(REGIONS)
        cur_region = parent.location.get('region', '未指定')
        if self.region.findText(cur_region) < 0:
            self.region.addItem(cur_region)
        self.region.setCurrentText(cur_region)

        self.place = QLineEdit(str(parent.location.get('place', '')))
        self.place.setPlaceholderText('省份 / 城市 / 湿地保护区 / 观鸟点（如：深圳湾公园）')

        lat = parent.location.get('lat')
        lon = parent.location.get('lon')
        coords_text = f'{lat}, {lon}' if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) else ''
        self.coords = QLineEdit(coords_text)
        self.coords.setPlaceholderText('可选：纬度, 经度（如 22.5228, 113.9445）')

        ip_row = QHBoxLayout()
        self.ip_button = QPushButton('通过 IP 自动获取位置')
        self.ip_button.clicked.connect(self._locate_by_ip)
        self.ip_status = QLabel(f'当前来源：{self.location_source}')
        self.ip_status.setObjectName('muted')
        ip_row.addWidget(self.ip_button)
        ip_row.addWidget(self.ip_status, 1)

        self.use_regional_prior = QCheckBox('结合拍摄地区微调鸟种候选排序（软加权，不硬排除候鸟与迷鸟）')
        self.use_regional_prior.setChecked(bool(getattr(parent, 'use_regional_prior', True)))

        loc_form.addRow('拍摄地区', self.region)
        loc_form.addRow('具体地点', self.place)
        loc_form.addRow('经纬度坐标', self.coords)
        loc_form.addRow('自动定位', ip_row)
        loc_form.addRow(self.use_regional_prior)
        loc_note = QLabel(
            '• 照片自带 EXIF GPS 时导入会自动保留该照片真实坐标与地区，不改写原始文件。\n'
            '• IP 定位仅在手动点击上方按钮时发起 HTTPS 请求，启动时不会静默联网。\n'
            '• 所有识别结果均提供完整中英文名称及学名（覆盖全球 ~11,170 种鸟类）。'
        )
        loc_note.setWordWrap(True)
        loc_note.setObjectName('muted')
        loc_form.addRow(loc_note)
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
            '• 安装前即可通过命令行参数 --env-dir / --cache-dir（或环境变量 BIRDCULL_ENV_DIR / BIRDCULL_CACHE_DIR）指定任意磁盘位置。\n'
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

    def _locate_by_ip(self) -> None:
        self.ip_button.setEnabled(False)
        self.ip_status.setText('正在通过 IP 查询地理位置…')
        job = _IPLocateJob()
        self._ip_jobs.add(job)

        def on_done(loc: dict):
            reg = loc.get('region', '其他')
            if self.region.findText(reg) < 0:
                self.region.addItem(reg)
            self.region.setCurrentText(reg)
            self.place.setText(str(loc.get('place', '')))
            lat, lon = loc.get('lat'), loc.get('lon')
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                self.coords.setText(f'{lat}, {lon}')
            self.location_source = str(loc.get('source', 'IP 定位'))
            self.country_code = str(loc.get('country_code', ''))
            self.ip_status.setText(f'定位成功：{reg} {loc.get("place", "")}')

        def on_err(msg: str):
            self.ip_status.setText('定位失败，可改为手动填写')
            QMessageBox.warning(self, 'IP 定位未完成', msg)

        def on_fin():
            self._ip_jobs.discard(job)
            self.ip_button.setEnabled(True)

        job.signals.done.connect(on_done)
        job.signals.error.connect(on_err)
        job.signals.finished.connect(on_fin)
        self._ip_pool.start(job)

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
        lat, lon = parse_coordinates(self.coords.text())
        return {
            'region': self.region.currentText(),
            'place': self.place.text().strip(),
            'lat': lat,
            'lon': lon,
            'country_code': self.country_code,
            'source': self.location_source or '手动',
        }

    def accept(self) -> None:
        try:
            model_spec(self.classifier.text())
            parse_coordinates(self.coords.text())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '设置无效', str(exc))
            return
        super().accept()
