# BirdCull 当前项目上下文

更新时间：2026-10-29；版本：0.2.1。本文是用户需求和项目状态摘要，可用于接续开发。

## 目标与交付

开发本地鸟类摄影选片桌面工具，优先 Windows，同时支持 Apple Silicon macOS；GPU 目标为 NVIDIA RTX / Apple MPS。私有 GitHub 仓库：https://github.com/hkysxm/BirdCull 。用户已授权创建和同步此项目。

本地源码：`/Users/hkyp/Documents/Codex/2026-10-28/1-gpu-birdid-2-3-4/outputs/BirdCull`。
本次源码包：同一 outputs 目录下的 `BirdCull-0.2.1-source.zip`。源码包不含 Python 环境、模型权重或测试照片。

## 已实现

- 直接引用原始照片，生成预览缓存，不复制或改写原件；支持文件夹和多选照片导入。
- 同机位照片分组、手动合并拆分、组内效果排序，保留与待删除标记；待删除照片通过系统回收站接口处理。
- RAW 预览与完整读取，100% / 200% 放大、拖动、以鼠标指针为中心滚轮缩放。
- YOLO11s-seg 检测与分割，重叠分块检测；异常小框、细长框、内部碎片和重复框过滤；可手动移除误检。
- 只在鸟主体区域评估细节/曝光，未检出鸟不以整图评分替代。多鸟按最弱主体分数汇总。
- 可识别所选照片，另有识别当前视图按钮。
- 手动拍摄地区和地点，保存至本地照片库；中英文鸟名与候选。旧 526 类模型有 428 个中文映射，其余明确标注待补充。
- 默认分类器 dima806/bird_species_image_detection；可选实验性 imageomics/bioclip-2，约 1.7GB 权重，9629 个鸟类标签，支持离线复用文本嵌入缓存。不能保证它对所有用户照片都更准确；低可信结果保持待确认。
- Windows 启动脚本可自动安装私有 Python 和完整依赖，选择 CUDA / CPU；Mac 启动脚本自动安装依赖，但需要预先安装兼容的原生 arm64 Python，建议 3.11/3.12。避免旧 pip editable 安装问题。
- 0.2.1 新增设置中的缓存位置选择，以及默认启用的旧缓存迁移：后台复制、SHA-256 校验、SQLite 备份/完整性检查和预览路径重写，成功后切换目录并持久化配置。旧目录保留备份。不迁移会切换到空照片库。目标必须为空且与原目录互不包含。原件、Python 环境和外部共享缓存不迁移。

## 已知边界

- Merlin Bird ID 接口尚未接入；目前使用本地模型。
- 主体评分是细节启发式，不是读取相机 AF 点，也不是训练好的鸟眼合焦检测器。阈值过高可能漏掉远处真鸟。
- 地点仅支持手动选择/输入，未接 GPS/IP 定位，未依据地区分布调整鸟种排序。
- Sony A7R6 三份真实 FF 横幅样本：无损压缩由 rawpy 0.27.1 / LibRaw 0.22.1 原生解码成功；普通压缩和 HQ 压缩原生解码不支持，回退到内嵌 9984×6656 JPEG。界面明确标注来源。原文件哈希不变；未覆盖竖拍、APS-C 和全部固件。
- MPS 构建支持存在，但当前执行环境不可用；RTX/MPS 实际推理未验收。已完成的真实模型推理使用 CPU。
- 系统回收站测试主要使用模拟函数，Windows 10/11 用户电脑、外接盘、大量 RAW 和不同 GPU 仍需实机验收。
- 缓存迁移保留旧目录，可确认新目录正常后手动清理。目标空间需容纳完整副本；外部/目录符号链接拒绝迁移，内部文件链接复制为文件。多个应用实例不应同时写同一缓存。外置缓存盘需保持连接。

## 验证状态

- 0.2.0：Mac 和 Windows 各 34 项测试通过；Windows 私有 Python、基础/完整依赖安装及二次启动复用通过：https://github.com/hkysxm/BirdCull/actions/runs/40801671128 。
- 0.2.1：Mac arm64 Qt 离屏回归 41 项通过，包含缓存迁移成功、失败保护、目录冲突、不迁移切换和配置持久化。本轮 Windows CI 以仓库最新运行结果为准，不能用上一版本的成功替代。
- 已跑通 BioCLIP 2 真实 CPU 及离线缓存推理；只有少量样片，不构成准确率基准。
- 缓存迁移测试使用小型模型文件夹具，未实测跨磁盘 GB 级迁移。

## 代码与开发入口

- `birdcull/app.py`：PySide6 界面、异步任务、浏览、设置及操作流程。
- `birdcull/core.py`：照片记录、SQLite、RAW 读取、分组、主体评分和回收保护。
- `birdcull/cache.py`：独立缓存位置配置与安全迁移。
- `birdcull/inference.py`：检测、分割、去重、分类与评分管线。
- `birdcull/bioclip.py`：可选 BioCLIP 2；`names.py` 与 `data/`：双语分类词典和许可。
- 启动脚本、`bootstrap.py`、`pyproject.toml`：依赖安装；`.github/workflows/windows-check.yml`：Windows 验证。
- 测试：`QT_QPA_PLATFORM=offscreen PYTHONPATH=outputs/BirdCull outputs/BirdCull/venv-macos/bin/python -m pytest outputs/BirdCull/tests -q`（在工作区根目录运行）。
- `README.md` 提供使用说明；`TEST_REPORT.md` 记录分版本验证结果与限制。

当前用户要求：添加可修改和迁移的缓存目录设置，并输出项目上下文。本版本已实现该功能，以上内容为交接摘要。
