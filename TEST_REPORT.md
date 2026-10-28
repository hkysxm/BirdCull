# 验证记录

日期：2026-10-28。交付版本：0.1.0 原型源码。

## 已执行

- Python 3.12.14，macOS arm64，PySide6 Essentials 6.12.0 / rawpy 0.27.1。
- 最终自动测试：**12 passed in 1.36s**。包括分组、手工分组增量导入、变化文件刷新、缓存/标记持久化、失焦模拟排序、回收失败及变化文件保护、鸟框去重、设备选择、Qt 标记/筛选、原图像素倍率和过期异步解码保护。
- 实际 RAW：使用 rawpy 上游测试资源 `RAW_CANON_40D_SRAW_V103.CR2`。内嵌预览 1936×1288，完整解码 1944×1296，EXIF 拍摄时间和 Canon EOS 40D 机型读取成功。该文件是 sRAW，其尺寸不代表相机全尺寸 RAW；样本仅保留在开发工作目录，未随源码分发。
- 实际 AI：YOLO11n + dima806/bird_species_image_detection（526 类），本地 CPU 完整推理。双鸟灰度样本检测出 2 只鸟，检测置信度约 0.94 / 0.91；每鸟独立分类与质量打分完成。鸟种分类最高置信度约 0.02 / 0.07，因此都显示“待确认”。这验证了处理链路，不代表鸟种识别准确率达标。
- 实际 UI：Qt 离屏渲染并人工查看截图；已检查原图、缩略图、检测框、候选、评分和标记区域。离屏测试不等于所有真实显示器、触控板与系统主题均经过验证。
- 性能冒烟：10,000 条合成照片记录（复用同一预览，仅验证列表与标记，不代表一万张 RAW 导入性能），刷新视图约 0.175 秒，单张标记约 0.002 秒，同时仅加载 11 张可见/邻近缩略图。实际速度依赖硬盘、图像尺寸和硬件。

## 尚未执行 / 功能边界

- 当前执行环境 `torch.cuda.is_available()` 与 `torch.backends.mps.is_available()` 均为 False；因此没有实际 GPU 吞吐量或兼容性验收。CUDA / MPS 的选择分支已单测，实际推理仅测 CPU。
- 未在 Windows/RTX 硬件、Apple Silicon MPS 设备或大规模用户 RAW 集上验收。
- 未生成或验证 Windows 安装包；提供源代码、启动脚本和可手动触发的基础版双平台构建工作流。
- 回收站测试使用模拟回收函数验证调用及失败保护，没有移动任何用户文件。不同系统/外接盘的实际回收行为尚需目标机器验收。
- 质量评分为预览上的锐度/曝光启发式，不是经训练的鸟眼合焦检测。Merlin API 未接入。

## 资源与依赖

- RAW 测试资源及许可证：[rawpy test](https://github.com/letmaik/rawpy/tree/main/test)；来源 rawsamples.ch，CC BY-NC-SA 4.0。
- 双鸟测试图：[Hugging Face documentation-images / parrots.png](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/hub/parrots.png)。界面预览截图使用此测试图；不包含在源码压缩包内。
- AI 验证版本：torch 2.14.1、torchvision 0.29.1、ultralytics 8.4.191、transformers 4.57.6、safetensors 0.8.0。
- 模型权重和安装后的运行环境不在源码包中。默认首次识别会下载权重；模型可在设置中改为本地路径。

## 2026-10-28 启动安装兼容性修复

- 确认 macOS 系统 Python 3.9.6 / pip 21.2.4 会触发旧版 editable 安装报错，且 Python 版本本身不满足项目要求。
- 新增共享启动引导：检查解释器版本，保留不兼容旧环境，升级虚拟环境内安装工具，使用普通 PEP 517 安装。
- 在本机实际用 Python 3.12 重建 `.venv` 并成功构建、安装项目及全部基础依赖；旧环境已改名备份。
- 回归测试：14 passed（包含无合适解释器时保留旧环境，以及显式指定不兼容解释器的错误提示）。Windows 启动脚本尚未实机验证。
