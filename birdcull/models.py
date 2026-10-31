"""Model selection shared by the UI and inference (no ML imports)."""
import hashlib
import json
from pathlib import Path
import re

DEFAULT_CLASSIFIER = 'imageomics/bioclip-2.5-vith14'
PRESETS = [
    ('BioCLIP 2.5 Huge（默认，约 3.94GB）', DEFAULT_CLASSIFIER),
    ('BioCLIP 2（约 1.7GB）', 'imageomics/bioclip-2'),
    ('BioCLIP 1', 'imageomics/bioclip'),
    ('快速：526 类', 'dima806/bird_species_image_detection'),
]


def model_spec(value):
    value = str(value).strip()
    if not value: raise ValueError('请选择模型或填写模型目录 / Hugging Face ID。')
    local = value.removeprefix('local-dir:')
    path = Path(local).expanduser()
    if path.exists() or value.startswith('local-dir:') or path.is_absolute() or value.startswith(('.', '~')) or '\\' in value:
        if not path.is_dir(): raise ValueError('本地模型必须是完整目录，不能只选择单个权重文件。')
        path = path.resolve()
        if (path/'open_clip_config.json').is_file():
            config = json.loads((path/'open_clip_config.json').read_text('utf-8'))
            cfg = config.get('model_cfg', {})
            if not all(k in cfg for k in ('embed_dim', 'vision_cfg', 'text_cfg')):
                raise ValueError('OpenCLIP 配置缺少模型结构。')
            if not any(path.glob('*.safetensors')) and not any(path.glob('*.bin')) and not any(path.glob('*.pth')):
                raise ValueError('OpenCLIP 目录缺少权重文件。')
            return 'openclip', 'local-dir:' + str(path)
        if (path/'config.json').is_file() and (path/'preprocessor_config.json').is_file():
            cfg = json.loads((path/'config.json').read_text('utf-8'))
            if not cfg.get('id2label'): raise ValueError('分类模型 config.json 必须提供 id2label 鸟种标签。')
            if not any(path.glob('*.safetensors')) and not (path/'pytorch_model.bin').is_file():
                raise ValueError('Transformers 目录缺少权重文件。')
            return 'transformers', str(path)
        raise ValueError('请选择含 open_clip_config.json 和权重，或 config.json、preprocessor_config.json 和权重的模型目录。')
    repo = value.removeprefix('hf-hub:')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo): raise ValueError('模型 ID 应为组织/模型名；OpenCLIP 自定义仓库可加 hf-hub: 前缀。')
    kind = 'openclip' if value.startswith('hf-hub:') or repo in {v for _,v in PRESETS[:3]} else 'transformers'
    return kind, 'hf-hub:' + repo if kind == 'openclip' else repo


def local_identity(directory):
    path = Path(directory)
    digest = hashlib.sha256(str(path.resolve()).encode())
    for file in sorted(path.iterdir()):
        if file.suffix in ('.json', '.safetensors', '.bin', '.pth') and file.is_file():
            stat = file.stat()
            digest.update(f'{file.name}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
            if file.suffix == '.json': digest.update(file.read_bytes())
    return digest.hexdigest()
