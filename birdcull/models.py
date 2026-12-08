"""Data models and model specification registry (no ML imports)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CLASSIFIER = 'imageomics/bioclip-2.5-vith14'
DEFAULT_DETECTOR = 'yolo11s-seg.pt'

PRESETS: list[tuple[str, str]] = [
    ('BioCLIP 2.5 Huge（默认 · 高精度零样本，约 3.94GB）', DEFAULT_CLASSIFIER),
    ('BioCLIP 2（均衡推荐 · ViT-L/14，约 1.7GB）', 'imageomics/bioclip-2'),
    ('BirdTrace FastViT-MA36（轻量高精监督 · 10,480 鸟种 · ONNX 384px，约 220MB，非商用）', 'warden123/BirdTrace-FastViT-MA36-10K'),
    ('EVA-02 Large iNat21（高精监督模型 · 10K 物种，约 1.2GB）', 'timm:eva02_large_patch14_clip_336.merged2b_ft_inat21'),
    ('BioCLIP 1（轻量零样本 · ViT-B/16，约 600MB）', 'imageomics/bioclip'),
    ('快速：526 类鸟种模型（约 350MB）', 'dima806/bird_species_image_detection'),
    ('懂鸟 BirdID API v2（云端 11,151 鸟种 · 需 API Key）', 'api:dongniao'),
    ('自定义 BirdID HTTP 接口（支持第三方 / 自建服务）', 'api:custom'),
]

OPENCLIP_PRESETS = {
    'imageomics/bioclip-2.5-vith14',
    'imageomics/bioclip-2',
    'imageomics/bioclip',
}

BIRDTRACE_PRESETS = {
    'warden123/BirdTrace-FastViT-MA36-10K',
}


@dataclass
class Photo:
    path: str
    signature: str
    preview: str
    timestamp: float
    time_source: str
    camera: str
    width: int
    height: int
    feature: list[float]
    sharpness: float = 0.0
    exposure: float = 0.0
    score: float = 0.0
    group: str = ''
    mark: str = ''
    birds: list[dict[str, Any]] = field(default_factory=list)
    ai_status: str = '未分析'
    score_source: str = '待识别主体焦点'
    location: dict[str, Any] = field(default_factory=dict)
    decode_source: str = ''
    # v2 extended metadata (defaulted for seamless upgrade from v0.x SQLite catalogs)
    thumb: str = ''
    preview_width: int = 0
    preview_height: int = 0
    focus_status: str = '待评估'
    exif: dict[str, Any] = field(default_factory=dict)
    exposure_ev: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'Photo':
        import copy

        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        for mut_key in ('birds', 'location', 'exif', 'feature'):
            if mut_key in filtered and filtered[mut_key] is not None:
                filtered[mut_key] = copy.deepcopy(filtered[mut_key])
        photo = cls(**filtered)
        if not isinstance(photo.birds, list):
            photo.birds = []
        if not isinstance(photo.location, dict):
            photo.location = {}
        if not isinstance(photo.exif, dict):
            photo.exif = {}
        return photo

    @property
    def subjects(self) -> list[dict[str, Any]]:
        """Alias for detected subjects (birds, non-bird subjects, or manual ROIs)."""
        return self.birds

    @subjects.setter
    def subjects(self, value: list[dict[str, Any]]) -> None:
        self.birds = value

    @property
    def bird_count(self) -> int:
        return sum(1 for item in self.birds if item.get('category', 'bird') == 'bird')

    @property
    def subject_count(self) -> int:
        return len(self.birds)


def model_spec(value: str) -> tuple[str, str]:
    """Validate and classify a bird classification model or BirdID API specification.

    Returns ``(kind, reference)`` where ``kind`` is one of:
    ``'openclip'``, ``'birdtrace'``, ``'timm'``, ``'transformers'``, ``'api'``.
    """
    value = str(value).strip()
    if not value:
        raise ValueError('请选择模型或填写模型目录 / Hugging Face ID / BirdID 接口标识。')

    if value.startswith('api:'):
        provider = value.removeprefix('api:').strip().lower()
        if provider not in ('dongniao', 'custom'):
            raise ValueError('支持的 BirdID 接口标识为 api:dongniao 或 api:custom。')
        return 'api', provider

    if value.startswith('birdtrace:'):
        ref = value.removeprefix('birdtrace:').strip()
        if not ref:
            raise ValueError('birdtrace: 后需指定 Hugging Face 仓库 ID 或本地 ONNX 模型目录。')
        p = Path(ref).expanduser()
        if p.exists() or p.is_absolute() or ref.startswith(('.', '~')) or '\\' in ref:
            if not p.is_dir():
                raise ValueError('本地 BirdTrace 模型必须是包含 model.onnx 与 classes.json 的目录。')
            p = p.resolve()
            if not (p / 'model.onnx').is_file():
                raise ValueError('本地 BirdTrace 目录缺少 model.onnx 文件。')
            if not (p / 'classes.json').is_file() and not (p / 'config.json').is_file():
                raise ValueError('本地 BirdTrace 目录缺少 classes.json 或 config.json 标签文件。')
            return 'birdtrace', str(p)
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', ref):
            raise ValueError('BirdTrace 仓库 ID 应为 组织/模型名（如 warden123/BirdTrace-FastViT-MA36-10K）。')
        return 'birdtrace', ref

    if value.startswith('timm:'):
        repo = value.removeprefix('timm:').strip()
        if not re.fullmatch(r'[\w.-]+(/[\w.-]+)?', repo):
            raise ValueError('timm 模型名称格式无效。')
        return 'timm', repo

    local = value.removeprefix('local-dir:')
    path = Path(local).expanduser()
    looks_like_path = (
        path.exists()
        or value.startswith('local-dir:')
        or path.is_absolute()
        or value.startswith(('.', '~'))
        or '\\' in value
    )
    if looks_like_path:
        if not path.is_dir():
            raise ValueError('本地模型必须是完整目录，不能只选择单个权重文件。')
        path = path.resolve()
        if (path / 'open_clip_config.json').is_file():
            config = json.loads((path / 'open_clip_config.json').read_text('utf-8'))
            cfg = config.get('model_cfg', {})
            if not all(k in cfg for k in ('embed_dim', 'vision_cfg', 'text_cfg')):
                raise ValueError('OpenCLIP 配置缺少模型结构。')
            if (
                not any(path.glob('*.safetensors'))
                and not any(path.glob('*.bin'))
                and not any(path.glob('*.pth'))
            ):
                raise ValueError('OpenCLIP 目录缺少权重文件。')
            return 'openclip', 'local-dir:' + str(path)
        if (path / 'model.onnx').is_file() and (
            (path / 'classes.json').is_file() or (path / 'config.json').is_file()
        ):
            return 'birdtrace', str(path)
        if (path / 'config.json').is_file() and (path / 'preprocessor_config.json').is_file():
            cfg = json.loads((path / 'config.json').read_text('utf-8'))
            if not cfg.get('id2label'):
                raise ValueError('分类模型 config.json 必须提供 id2label 鸟种标签。')
            if not any(path.glob('*.safetensors')) and not (path / 'pytorch_model.bin').is_file():
                raise ValueError('Transformers 目录缺少权重文件。')
            return 'transformers', str(path)
        raise ValueError(
            '请选择含 open_clip_config.json 和权重，或 BirdTrace model.onnx + classes.json，或 config.json、preprocessor_config.json 和权重的模型目录。'
        )

    repo = value.removeprefix('hf-hub:')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
        raise ValueError('模型 ID 应为 组织/模型名；OpenCLIP 可加 hf-hub:，BirdTrace 可加 birdtrace:，timm 可加 timm: 前缀。')

    if value.startswith('hf-hub:') or repo in OPENCLIP_PRESETS:
        return 'openclip', 'hf-hub:' + repo
    if repo in BIRDTRACE_PRESETS:
        return 'birdtrace', repo
    if repo.startswith('timm/'):
        return 'timm', 'hf-hub:' + repo
    return 'transformers', repo


def local_identity(directory: str | Path) -> str:
    """Compute a fast content+metadata fingerprint for a local model directory."""
    path = Path(directory)
    digest = hashlib.sha256(str(path.resolve()).encode('utf-8'))
    for file in sorted(path.iterdir()):
        if file.suffix in ('.json', '.safetensors', '.bin', '.pth', '.onnx') and file.is_file():
            stat = file.stat()
            digest.update(f'{file.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode('utf-8'))
            if file.suffix == '.json':
                digest.update(file.read_bytes())
    return digest.hexdigest()
