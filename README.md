# BirdCull · 鸟类摄影选片

Windows 优先、macOS 共用的原生桌面工具。当前交付是可运行的早期版本源码，不是已经签名的 Windows 安装包。

## 启动

### Windows 10/11 x64：双击启动

下载并解压源码后，双击 `启动-Windows.cmd`。首次启动自动：
1. 寻找 64 位 Python 3.10–3.12；没有时从 python.org 下载带签名的 Python 3.12.10，校验签名后安装到当前用户目录，无需管理员权限。
2. 创建隔离环境，升级 pip，安装界面、RAW 解码和完整 AI 依赖。
3. 检测 NVIDIA 驱动；满足 CUDA 12.8 的 Windows 驱动要求（570.65 及以上）时安装官方 CUDA wheel，否则安装 CPU 版本。
4. 校验依赖后打开界面；后续启动复用环境。源码或依赖配置变化、导入检查失败时重新安装。

首次安装需要联网，AI/CUDA 依赖可能下载数 GB，请等待控制台完成。不会自动安装显卡驱动；CUDA 安装后仍不可用时会明确报错，可更新驱动或选择 CPU。Windows ARM64 暂不支持。

在项目目录打开 PowerShell，也可选择：
```powershell
.\启动-Windows.cmd -InstallOnly
.\启动-Windows.cmd -Accelerator cpu
.\启动-Windows.cmd -BaseOnly
```

默认环境为 `%LOCALAPPDATA%\BirdCull\venv`，私有 Python 为同目录的 `Python312`，安装日志在 `logs`。可用环境变量 `BIRDCULL_ENV_DIR` 指定环境路径、`BIRDCULL_PYTHON` 指定兼容解释器。失败后再次运行会重试；不兼容环境改名备份。安装不会修改系统 PATH。模型在首次点击“识别鸟类”时下载，之后缓存复用。

### macOS

先安装原生 arm64 Python 3.11/3.12，再双击 `启动-macOS.command`。脚本会查找 Homebrew / python.org 的解释器，拒绝 Apple Silicon 上的 Intel/Rosetta Python，自动安装界面、RAW 和 AI 依赖；不修改系统 Python。macOS 当前不会自动安装 Python 本身；缺少兼容解释器时会给出提示。

在项目目录运行以下命令，可只安装依赖或使用基础模式：
```bash
zsh 启动-macOS.command --install-only
zsh 启动-macOS.command --base-only
```

依赖保存在项目 `venv-macos`（避免 Qt 将隐藏目录下的插件过滤），日志在 `.setup-logs`。指定解释器可用 `BIRDCULL_PYTHON=/path/to/python3.12 zsh 启动-macOS.command`。Finder 无法直接执行时可使用上述终端命令。Mac 使用 PyPI 原生 PyTorch，自动选择 MPS / CPU；`--accelerator cpu/cuda` 为 Windows 安装选项，Mac 使用默认 auto。

也可手动安装：

macOS（Apple Silicon 使用 arm64 Python）：

```bash
python3 -m venv venv-macos
venv-macos/bin/python -m pip install --upgrade pip setuptools wheel
venv-macos/bin/python -m pip install .
venv-macos/bin/python -m birdcull
```

也可直接把目录作为启动参数：`python -m birdcull /path/to/photos`。不安装 AI 依赖也可浏览、分组、评分和标记照片。

## 使用流程

1. “选择照片”可多选部分文件；“导入文件夹”递归扫描。只记录原文件路径并生成最大 2560 像素的 JPEG 浏览缓存，不复制 RAW 原件。未识别时不计算整图质量分。
2. 左栏进入某组，照片默认按分数降序。分组依据拍摄时间、机身/镜头/焦距和背景颜色布局。默认同机位最大间隔 20 分钟，跨多轮连拍仍可合组；设置中可调整。
3. “识别所选”严格只处理选中的一张或多张；“识别当前视图”才处理当前筛选结果。自动分割多个鸟主体，合并分块结果并过滤微小、异常细长、分块边缘及包含关系重复框；可手动删除误检框。设置中可降低最小面积以保留更远的小鸟。
4. `P` 保留、`X` 待删除、`U` 取消标记；支持自动下一张。`← / →` 切换。Ctrl / ⌘ 可多选；可手动合组、独立分组。
5. `F` 适应窗口，`1` 原图 100%，`2` 原图 200%；双击切换适应/100%。放大时左键拖动，滚轮围绕鼠标缩放；默认切图保持倍率与位置，可取消。首次放大在后台解码原始分辨率，倍率按屏幕物理像素计算。点击鸟候选可把画面移到该鸟附近。
6. 进入“待删除”，选中要清理的照片（Ctrl+A / ⌘A 全选），点击“移入系统回收站”。确认框可展开文件清单。只移动选中的原文件，失败不会永久删除。

标记与分组保存在系统用户应用数据目录下的 `BirdCull/cache/catalog.sqlite3`。下次导入相同目录会恢复；原文件修改后视为新版本。RAW+JPEG 按独立文件管理，不自动连带删除或移动 XMP。回收后可在操作系统回收站恢复，再重新导入。

## 本地鸟类识别 / GPU

默认启动脚本已经安装 AI 依赖。基础模式用户重新运行默认脚本即可补齐；手动安装时在虚拟环境中运行 `python -m pip install ".[ai]"`。

- RTX：Windows 脚本自动选择 CPU / CUDA 12.8 wheel。驱动门槛依据 [NVIDIA CUDA 12.8 文档](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)，wheel 来源为 [PyTorch 官方索引](https://download.pytorch.org/whl/cu128/torch/)。实际 GPU 运算仍需目标显卡验收。
- Apple Silicon：自动使用 [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html)。不支持时自动选择 CPU；如果已选择的 GPU 在具体运算上报错，界面报告错误，不会假装完成。
- 优先顺序 CUDA → MPS → CPU。设备名称显示在识别结果中。
- 默认 [Ultralytics YOLO11s-seg](https://docs.ultralytics.com/modes/predict/) 检测并分割鸟类（含全图与重叠分块）；默认 [dima806 鸟种分类模型](https://huggingface.co/dima806/bird_species_image_detection) 对每个鸟框分类。首次分析需联网下载模型，之后缓存复用。照片不上传。
- 设置可换成自有 YOLO 检测权重及 Hugging Face 图像分类模型目录。模型文件及其依赖不是源码包的一部分。
- 默认分类模型的鸟种覆盖有限，不等于 Merlin 的覆盖率。首选得分不足 65%、领先第二名不足 20 个百分点、无法对应到物种，均显示“待确认”；高得分也不保证正确。
- 多只鸟的质量参考分取最低主体分；在完整解码图像的分割掩膜内部计算，排除背景和掩膜边缘。自定义纯检测模型无掩膜时使用鸟框中央区域并标注。未检测到鸟时保持 0 分，待人工复核，不回退到整图锐度。

### Merlin Bird ID 状态

已核对 [Merlin 官方说明](https://support.ebird.org/en/support/solutions/articles/48000961587-merlin-bird-id-faqs) 与 [Photo ID 在 eBird 中的说明](https://support.ebird.org/en/support/solutions/articles/48001271537-merlin-photo-id-in-manage-media)。本次未找到可直接用于第三方桌面软件的公开、稳定照片识别 API 文档，因此当前版本**没有调用 Merlin**，也不将 eBird 观测记录 API 当作照片识别 API。拿到实际接口地址、授权方式和请求/响应契约后才能可靠接入。当前通过本地模型完成识别路线。

## RAW、质量评分与分组的边界

- RAW 使用 [rawpy / LibRaw](https://letmaik.github.io/rawpy/api/rawpy.RawPy.html)，覆盖 ARW、CR2、CR3、NEF、NRW、RAF、RW2、ORF、DNG、PEF、SRW 等常见后缀；具体新机型以安装的 LibRaw 支持为准。解码失败会逐文件报告，不中断其他照片。
- 导入优先使用 RAW 内嵌预览，缺失则半尺寸解码。100% / 200% 和鸟主体评分使用完整解码；解码库不支持的 RAW 尝试读取文件内已有的 JPEG，并明确标为“相机内嵌 JPEG”。不会转换或改写原始 RAW。
- 质量分使用鸟主体内部的降噪后拉普拉斯细节强度，曝光另行显示。**没有读取相机 AF 点，也没有训练好的鸟眼合焦模型**；“疑似虚焦”是主体细节启发式，不是确切光学合焦结论。高 ISO、相机锐化、压缩、景深和鸟体纹理仍会影响结果，应在同组内比较。
- 分组是启发式场景匹配，可能误合并相似背景、漏掉大幅摇镜；可调阈值或手动修正。EXIF 缺失时回退文件修改时间，详情明确标注。自动重新分组会覆盖手工分组。
- 预览缓存会占用磁盘，当前没有自动容量清理；文件数非常多时图库首次构建仍有开销。
- Windows 自动安装和 21 项核心/Qt 测试已在 GitHub Actions 通过；仍需真实相机 RAW 集、RTX 与不同 Apple Silicon 机器的实测，不能将 CI 通过当作双端硬件验收。

## 测试与打包

本次实际执行结果与未验证项见 [TEST_REPORT.md](TEST_REPORT.md)。

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

测试覆盖多轮连拍分组、避免场景漂移、锐度排序、缓存恢复、删除前文件核验、回收失败保留原文件、鸟框去重、GPU 选择及 Qt 导入/标记/原图缩放/异步切图。测试不使用用户照片，也不真正删除文件。

在目标系统上打包基础桌面程序（不能在 macOS 上生成可用的 Windows exe）：

```bash
python -m PyInstaller --noconfirm --windowed --name BirdCull --collect-all rawpy --collect-all exifread launcher.py
```

输出在 `dist/BirdCull/`。AI 模式打包还需收集 torch、ultralytics、transformers 等依赖并验证目标 GPU；当前推荐使用虚拟环境安装 AI，而不是声称已有经过验证的 AI 单文件安装包。

项目使用到的 Qt、RAW 解码、检测模型和分类权重有各自许可证。特别是 Ultralytics 使用 AGPL/商业许可，商用分发前需按实际使用方式处理依赖许可。

## 旧版 pip 安装报错

出现 `setup.py or setup.cfg not found` / `editable mode` 时，通常使用了不支持 PEP 660 的旧 pip。先检查 `python --version`：本项目至少需要 Python 3.10，推荐 3.12，macOS 自带的 Python 3.9 不适用。新版启动脚本会在安装前检查版本并使用普通安装。不要只升级系统 Python 3.9 的 pip。

若 Python 3.12 不在 PATH 中，可指定解释器再启动：

```bash
BIRDCULL_PYTHON=/path/to/python3.12 python3 bootstrap.py
```

## 0.2.0：A7R6 RAW 实测

使用 RawDB 的 Sony ILCE-7RM6 全画幅横幅公开样片（CC0），rawpy 0.27.1 / LibRaw 0.22.1：

| 格式 | 导入浏览 | 100% / 200% 与评分来源 |
| --- | --- | --- |
| 无损压缩 RAW | 通过 | RAW 完整解码，使用相机裁剪区 9984×6656 |
| 普通压缩 RAW | 通过，标注回退 | 相机内嵌 JPEG 9984×6656，当前库不支持原生 RAW 解码 |
| HQ 压缩 RAW | 通过，标注回退 | 相机内嵌 JPEG 9984×6656，当前库不支持原生 RAW 解码 |

测试前后原件 SHA-256 相同。内嵌 JPEG 不等价于 RAW 显影，带有相机处理；没有可读 JPEG 的不支持格式会报错。上述结果仅覆盖三份全画幅横幅样片，不代表所有固件、APS-C 和竖拍组合都已验收。
来源：[Sony 格式说明](https://helpguide.sony.net/ilc/2620/v1/en/contents/251h_raw_file_type.html)、[RawDB](https://rawdb.dnglab.org/)、[LibRaw 支持名单](https://www.libraw.org/supported-cameras)。

## 拍摄地点与中英文名称

设置中可手动选择地区并输入城市、保护区或经纬度文字。新导入照片使用该地点；“将设置中的地点应用到所选”可修改已导入的部分照片，地点保存在本地目录库，不改写原文件。当前不请求 GPS/IP，也不按地区硬排除物种，避免误排迁徙鸟、迷鸟和圈养鸟。

名称使用附带的 [OpenFauna](https://github.com/tphakala/openfauna) 英文/中文/学名字典，支持中英文搜索，并校正一部分旧模型标签拼写。旧 526 类模型中 428 个标签可映射到中文；未映射、泛称和不规范标签保留英文并标注“中文名待补充”，不编造物种。词典及许可证见 birdcull/data/ATTRIBUTION.md。

## 更广覆盖的识别模型

设置的“扩展：BioCLIP 2”预设使用 [imageomics/bioclip-2](https://huggingface.co/imageomics/bioclip-2)，按词典中明确属于鸟纲的物种进行零样本匹配。首次下载约 1.7GB，首次构建文本特征可能耗时数分钟，之后本地缓存复用。启动脚本会安装 OpenCLIP 依赖。

BioCLIP 2 的论文报告其在 NABirds 等任务优于普通 CLIP，但不能据此保证它在你的相机、鸟种和地区上比现有 526 类模型更准确。本版本将它作为实验预设；输出为候选匹配分，不是校准后的正确概率，统一保持“待确认”。正式选定默认鸟种模型仍应使用人工标注的本地鸟照评估 top-1/top-3、未知种误认和按地区的覆盖率。检测模型升级、原图裁切、名称校正与分类模型选择是不同环节。

## 0.2.1 缓存位置与迁移

在“设置 → 缓存目录”选择或输入新的空目录。默认勾选“迁移旧缓存”：后台复制并逐文件校验预览、SQLite 照片目录库、标记、识别结果、偏好设置，以及缓存目录内的 YOLO / Hugging Face / BioCLIP 文件。目录库内的预览路径会改写到新位置，成功后立即切换并记住位置。旧目录保留为备份，确认新目录正常后可自行清理。

取消勾选迁移会切换到空照片库，旧目录保持不变。目标必须为空或不存在，不能与旧目录互相包含；空间不足或复制失败不会切换位置。迁移时暂时禁用窗口操作，请等待完成。迁移需要额外空间，内部文件符号链接会复制为实际文件；外部链接不会跟随。

缓存目录配置存放在系统 BirdCull 应用数据目录的 `cache-location.json`，独立于缓存本身，重新启动仍使用所选位置。原始照片、Python 依赖环境、手动指定的外部模型和应用目录外的共享缓存不会移动。外置磁盘上的缓存需要保持磁盘连接。已加载 AI 库的内部配置可能需要重启后完全采用新位置；模型权重与词表下载路径已显式切换。
