# 验证记录

## 2026-12-22 · v2.9.2 选片与导入回归

基于 `44bded5`，在 Linux x86_64、Python 3.12.14、PySide6 6.12.1 离屏环境执行。安装 CPU PyTorch 和 OpenCLIP 后，`QT_QPA_PLATFORM=offscreen python -m pytest -q` 共 129 项通过，无跳过。已构建 wheel 并从解包后的 wheel 打开和关闭主窗口。

- **分组**。1,000 张模拟照片的时间间隔为 1 秒，使用 288 维随机场景特征。相同数据下，分组从主线程 17.12 秒降至后台约 0.44 秒，10 毫秒 Qt 定时器的最大回调间隔从 17.67 秒降至约 0.10 秒。另对比 200 批各 100 张随机照片的新旧分组结果，全部一致。
- **导入和选片**。1,000 个不同场景的合成 JPEG 文件（192×128）从导入到列表刷新约 2.49 秒，形成 1,000 组，最大回调间隔约 0.15 秒。延迟首批数据库写入，在模拟识别期间连续对 100 张照片执行待删除、改保留、设为 +1.2 EV，然后关闭窗口。重开照片库后 100 张均保留标记、评分和曝光值，待删除为 0 张。
- **故障注入**。`tests/test_catalog_workflows.py` 覆盖解码线程池占满、保存顺序、重复关闭、写盘失败及自动重试、同路径替换、迟到的写入、首次 RAW 解码中切换亮度匹配、空置信度和识别引擎内部类型错误。单鸟模拟接口返回空置信度时，检测和请求各执行 1 次。
- **边界**。上述计时仅代表本次环境和数据。未在 Windows RTX、Apple MPS 或真实 Sony RAW 上验收，也未执行 YOLO 或 BioCLIP 长时间推理。

## 历史记录

日期：2026-10-28。交付版本：0.1.0 原型源码。

## 已执行

- Python 3.12.14，macOS arm64，PySide6 Essentials 6.12.0 / rawpy 0.27.1。
- 初版自动测试：**12 passed in 1.36s**。包括分组、手工分组增量导入、变化文件刷新、缓存/标记持久化、失焦模拟排序、回收失败及变化文件保护、鸟框去重、设备选择、Qt 标记/筛选、原图像素倍率和过期异步解码保护。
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

## 2026-10-28 Windows 自动安装验收

- [GitHub Actions 实际运行记录](https://github.com/hkysxm/BirdCull/actions/runs/40714633090)，验证代码提交：45873869f1a9666b5e113b7078fd5ba5f3d08b11。
- 在 Windows Server 2025 x64 runner（10.0.26100）上强制走私有 Python 下载路线：官方 Python 3.12.10 下载、Authenticode 签名校验、当前用户目录安装、虚拟环境创建均成功。
- 基础依赖和完整 AI 依赖安装成功；pip check 无依赖冲突，PySide6、rawpy、torch、torchvision、ultralytics、transformers 导入成功。
- 无 NVIDIA GPU 的 runner 自动安装官方 CPU wheel，实际设备检测结果 cpu；再次启动显示 Dependencies ready (cpu)，复用环境，无再次安装。
- Windows：**21 passed in 3.20s**；本机 macOS 回归：**21 passed in 1.55s**。涵盖照片导入/标记/持久化、分组与评分、100%/200%相关原图倍率和异步切图、删除保护、驱动选择、环境备份和依赖自检修复。
- CUDA 12.8 安装选择门槛已单测（驱动 570.65、580.88、566.36 和未安装驱动）；runner 没有 RTX，未实际安装 CUDA wheel 或执行 GPU 推理。Windows 10/11 个人电脑、ARM64、真实系统回收站、大量 RAW 和不同显卡型号仍需要实机测试。
- 本轮 Windows 验证为依赖导入和 Qt 离屏功能测试，没有在 Windows 上下载鸟类模型做完整识别，也没有重复真实 RAW 样本解码；此前 RAW / 完整 AI 验证在 macOS CPU 上完成。
- 默认启动脚本自动安装 AI 依赖；首次识别另行下载模型。源码包不包含 Python、环境或模型权重。

## 2026-10-28 Apple Silicon 自动安装检查

- 本机 macOS 26.3 / arm64、Python 3.12.14；通过 macOS 启动脚本实际创建独立环境并安装完整依赖，未使用 system-site-packages。
- 修正 Finder 启动时 Homebrew PATH 缺失、忽略显式解释器路径、Rosetta/Intel Python 误选，以及非交互失败后等待输入的问题。Git 仓库中 macOS 启动脚本设置为可执行。
- 发现本机 Qt 6.12 会将隐藏 .venv 路径下的插件标记为隐藏，从而无法创建 QApplication。Mac 默认环境改为非隐藏 venv-macos；旧 .venv 保留，不删除。安装自检新增离屏 QApplication 初始化，防止仅导入模块就误判安装成功。
- 新环境实际 Qt 窗口初始化成功，真实 Canon 40D sRAW 预览 1936×1288、完整解码 1944×1296 成功。25 项核心/Qt/安装逻辑测试全部通过（2.08s）。
- 安装版本：PySide6 Essentials 6.12.0、rawpy 0.27.1、torch 2.15.0、torchvision 0.29.2、transformers 4.57.6、ultralytics 8.4.191。pip check 无冲突。
- torch.backends.mps.is_built() 为 True，is_available() 为 False：确认安装了支持 MPS 的 arm64 包，但当前执行环境未提供可用 MPS，不能宣称 Apple GPU 实际推理已通过。
- macOS 依赖自动安装仍以已有兼容 Python 为前提，不自动下载 Python 安装器。建议使用原生 arm64 Python 3.11/3.12；当前下载的 torch wheel 要求 macOS 14 及以上。
- 最终启动脚本再次安装校验成功；随后重复运行显示 Dependencies ready (native)，未重新安装依赖。
- 共享启动代码更新后的 Windows 自动安装与 Qt 回归也已通过：[运行记录](https://github.com/hkysxm/BirdCull/actions/runs/40718100624)。

## 2026-10-29 · 0.2.0 选片功能修复

- 本机 34 项测试通过。新增部分文件导入、单张/视图识别范围、原件不复制与不改写、主体掩膜背景隔离、异常小框与包含碎片过滤、预览到完整分辨率的鼠标锚定缩放、拍摄地点持久化、中英文名称、RAW 内嵌 JPEG 边界检查。
- 真实 Sony A7R6 三份 FF 横幅样片来自 RawDB，CC0；下载 SHA-256 与发布清单一致。导入及完整读取后原始 SHA-256 不变。无损压缩经 rawpy 0.27.1 / LibRaw 0.22.1 解码并使用相机裁剪区得到 9984×6656；普通压缩与 HQ 压缩的原生 RAW 解码均不支持，回退到文件内 9984×6656 JPEG，界面和评分来源明确标注。没有验证竖拍、APS-C 或其他固件。
- 默认 YOLO11s-seg 在双鸟灰度样片检出 2 个主体，置信度约 0.956 / 0.941；掩膜内细节评分约 68.8 / 79.0。不再使用整图分数，未检出鸟为待评估 0 分。
- BioCLIP 2 实际下载、初始化与 9629 个鸟类标签文本缓存生成成功，首次 CPU 合计约 216 秒（含下载/初始化/编码，非通用性能承诺）。随后以 HF_HUB_OFFLINE=1 完整跑通检测、分割、分类和评分，复用缓存。双鸟首选为红绿金刚鹦鹉和黄蓝金刚鹦鹉；仍标记待确认。该样片没有用于统计准确率，不能据此保证对用户鸟照优于旧模型。
- 默认 526 类模型目前 428 个标签有校对后的中文映射；其余标签明确保留英文并标注中文名待补充。扩展模型使用学名映射。词典来源和 CC BY-SA 4.0 许可随包分发。
- 已检查实际界面截图，并构建 wheel 确认词典和新模块被打包。拍摄地点为手动录入并保存于本地目录库，不进行 IP/GPS 定位，也未使用地区分布先验重排物种。
- 主体分数仍是细节启发式，不是读取相机 AF 点或鸟眼合焦模型；小框阈值可能漏掉远处真鸟，可在设置调低并人工复核。

- 0.2.0 最终 Windows 验收：[GitHub Actions 运行记录](https://github.com/hkysxm/BirdCull/actions/runs/40801671128)，代码提交 fc6e7d59a6101137933076ff19839837e4e9b9bb。私有 Python 安装、基础及完整 AI 依赖安装、pip check、第二次启动复用环境均通过；CPU / Qt 离屏测试 **34 passed in 5.10s**。未验证 RTX 实机推理。
- Mac arm64 启动脚本实际将已有环境从 0.1.0 升级为 0.2.0，完整依赖和 Qt 初始化检查通过；本机最终回归 **34 passed in 1.67s**。当前执行环境 MPS 不可用，实际模型推理使用 CPU。

## 2026-10-29 · 0.2.1 缓存迁移

- Mac arm64 / Qt 离屏回归：41 项通过。新增迁移后的目录库、标记、鸟种结果、预览路径、模型文件和原件不变校验，模拟写盘失败与暂存清理、非空/包含目录拒绝、不迁移切换、窗口切换和独立配置持久化。
- 迁移使用目标盘暂存目录、逐文件 SHA-256 校验、SQLite backup 与 integrity_check，再提交目标目录与原子配置；旧目录保留备份。测试模型文件是小型夹具，未跨盘移动实际 GB 级权重；RTX/MPS 实际推理仍未验收。
- 本轮 Windows 运行结果以 GitHub Actions 为准；此前 0.2.0 的 Windows 自动安装与 34 项测试通过，不等同于本轮迁移已在 Windows 实机验证。
