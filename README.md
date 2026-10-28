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

1. 导入照片文件夹，递归读取 RAW、JPEG、PNG、TIFF；缓存预览并计算质量参考分。
2. 左栏进入某组，照片默认按分数降序。分组依据拍摄时间、机身/镜头/焦距和背景颜色布局。默认同机位最大间隔 20 分钟，跨多轮连拍仍可合组；设置中可调整。
3. 默认安装完成后点击“识别鸟类”，对当前视图运行本地识别；多选两张或更多时仅分析所选。自动检测多个鸟框，使用重叠分块补充远处小鸟，再分别分类并给出前三个候选。
4. `P` 保留、`X` 待删除、`U` 取消标记；支持自动下一张。`← / →` 切换。Ctrl / ⌘ 可多选；可手动合组、独立分组。
5. `F` 适应窗口，`1` 原图 100%，`2` 原图 200%；双击切换适应/100%。放大时左键拖动，滚轮围绕鼠标缩放；默认切图保持倍率与位置，可取消。首次放大在后台解码原始分辨率，倍率按屏幕物理像素计算。点击鸟候选可把画面移到该鸟附近。
6. 进入“待删除”，选中要清理的照片（Ctrl+A / ⌘A 全选），点击“移入系统回收站”。确认框可展开文件清单。只移动选中的原文件，失败不会永久删除。

标记与分组保存在系统用户应用数据目录下的 `BirdCull/cache/catalog.sqlite3`。下次导入相同目录会恢复；原文件修改后视为新版本。RAW+JPEG 按独立文件管理，不自动连带删除或移动 XMP。回收后可在操作系统回收站恢复，再重新导入。

## 本地鸟类识别 / GPU

默认启动脚本已经安装 AI 依赖。基础模式用户重新运行默认脚本即可补齐；手动安装时在虚拟环境中运行 `python -m pip install ".[ai]"`。

- RTX：Windows 脚本自动选择 CPU / CUDA 12.8 wheel。驱动门槛依据 [NVIDIA CUDA 12.8 文档](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)，wheel 来源为 [PyTorch 官方索引](https://download.pytorch.org/whl/cu128/torch/)。实际 GPU 运算仍需目标显卡验收。
- Apple Silicon：自动使用 [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html)。不支持时自动选择 CPU；如果已选择的 GPU 在具体运算上报错，界面报告错误，不会假装完成。
- 优先顺序 CUDA → MPS → CPU。设备名称显示在识别结果中。
- 默认 [Ultralytics YOLO11n](https://docs.ultralytics.com/modes/predict/) 检测鸟类（含全图与重叠分块）；默认 [dima806 鸟种分类模型](https://huggingface.co/dima806/bird_species_image_detection) 对每个鸟框分类。首次分析需联网下载模型，之后缓存复用。照片不上传。
- 设置可换成自有 YOLO 检测权重及 Hugging Face 图像分类模型目录。模型文件及其依赖不是源码包的一部分。
- 默认分类模型的鸟种覆盖有限，不等于 Merlin 的覆盖率。低于 55% 的首选置信度显示“待确认”；未知鸟种也可能得到高置信度错误结果，需人工复核。
- 多只鸟的组内质量参考分取最差鸟框的分数，倾向保留所有鸟均清晰的照片。

### Merlin Bird ID 状态

已核对 [Merlin 官方说明](https://support.ebird.org/en/support/solutions/articles/48000961587-merlin-bird-id-faqs) 与 [Photo ID 在 eBird 中的说明](https://support.ebird.org/en/support/solutions/articles/48001271537-merlin-photo-id-in-manage-media)。本次未找到可直接用于第三方桌面软件的公开、稳定照片识别 API 文档，因此当前版本**没有调用 Merlin**，也不将 eBird 观测记录 API 当作照片识别 API。拿到实际接口地址、授权方式和请求/响应契约后才能可靠接入。当前通过本地模型完成识别路线。

## RAW、质量评分与分组的边界

- RAW 使用 [rawpy / LibRaw](https://letmaik.github.io/rawpy/api/rawpy.RawPy.html)，覆盖 ARW、CR2、CR3、NEF、NRW、RAF、RW2、ORF、DNG、PEF、SRW 等常见后缀；具体新机型以安装的 LibRaw 支持为准。解码失败会逐文件报告，不中断其他照片。
- 导入优先使用 RAW 内嵌预览，缺失则半尺寸解码；100% / 200% 使用完整 RAW 解码。导入评分基于预览，不能保证与完整 RAW 显影一致。
- 质量分综合拉普拉斯锐度与过曝/欠曝比例。未做 AI 时使用整图；识别后使用鸟主体裁切。**没有训练好的眼部合焦检测器**，因此评分不是实际镜头焦点或鸟眼合焦判断，也不等于审美评分。高 ISO 噪点、锐化、压缩和景深会影响结果。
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
