# BirdCull v2.1 · 鸟类与通用摄影快速选片工具

Windows 优先、兼顾 Apple Silicon macOS 的本地 RAW 选片桌面工具。绝不复制或改写原始照片文件，针对多鸟分块识别、连拍/同机位分组、相机拍摄对焦点直用、主体合焦锐度评估、非鸟类普通照片焦点识别、RAW 浏览（含 Sony A7R6）、200% 鼠标锚定缩放、全屏看图、无损单张/同组预览曝光调整与快速移入系统回收站进行了全面重构。

## 启动、复用系统组件与自定义安装/缓存位置

### 1. 自动复用系统已安装组件
- 启动器会自动扫描系统 Python、活跃的 Conda / Mamba / Miniforge / venv 环境，优先选用已预装 PyTorch / PySide6 / rawpy / Ultralytics / Transformers / OpenCLIP / timm 的解释器。
- 默认通过 `--system-site-packages` 继承并直接复用系统已安装的组件；若系统已安装匹配当前显卡的 PyTorch/CUDA 或全部依赖，会直接跳过重复下载。
- 若系统 `PATH` 已安装 `exiftool`，读取相机拍摄对焦点时也会自动直接调用，扩展至佳能/尼康等全品牌。

### 2. 安装前后自由指定/移动「依赖位置」与「缓存位置」
- **安装前指定（Windows PowerShell / CMD）**：
```powershell
.\启动-Windows.cmd -EnvDir "D:\BirdCull\env" -CacheDir "D:\BirdCull\cache"
.\启动-Windows.cmd -InstallOnly
.\启动-Windows.cmd -Accelerator cpu
.\启动-Windows.cmd -BaseOnly
```
- **安装前指定（macOS / Linux / Python）**：
```bash
./启动-macOS.command --env-dir "/Volumes/SSD/BirdCull/env" --cache-dir "/Volumes/SSD/BirdCull/cache"
# 或通过环境变量：BIRDCULL_ENV_DIR / BIRDCULL_CACHE_DIR
```
- **安装后安全迁移**：
  - 图形界面：打开 **设置 → 依赖与缓存路径**，可分别选择新目录并安全迁移 **Python 依赖安装位置** 或 **软件缓存目录**（均保留旧目录作备份，原 RAW 照片绝不移动）。
  - 命令行：支持 `--move-env <新目录>` / `--move-cache <新目录>`（Windows 下 `-MoveEnv` / `-MoveCache`）。

### 3. Windows 10/11 x64（优先支持）与 macOS（Apple Silicon）
- **Windows**：双击 `启动-Windows.cmd`。若本机无 64 位 Python 3.10–3.13，自动从 python.org 下载官方签名的 Python 3.12.10 安装到用户目录（无需管理员权限）。自动搜索 `PATH`、`System32` 与 `NVSMI` 目录检测 NVIDIA RTX 驱动，分级匹配官方 CUDA wheel（驱动 ≥ 570.65 → `cu128`；≥ 550.54 → `cu126`；≥ 525.60 → `cu121`；无显卡自动 CPU）。
- **macOS (Apple Silicon)**：安装原生 arm64 Python 3.11/3.12 后双击 `启动-macOS.command`，自动启用 Apple Silicon **MPS** 加速。

## 核心功能一览（v2.1.0）

1. **零复制导入与部分导入**
   - 支持 **导入文件夹**、**选择部分照片**、以及**直接拖放文件/文件夹**到窗口。
   - 只记录原文件路径，生成最大 2560px 预览图和 320px 快速缩略图，绝不复制或改写原件。
   - 重启软件自动恢复上次本地照片库、标记、分组、预览曝光与分析结果。
2. **RAW 与 Sony A7R6（ILCE-7RM6）兼容**
   - 支持 ARW、CR2、CR3、NEF、NRW、RAF、RW2、ORF、DNG、PEF、SRW 等常见 RAW。
   - **Sony A7R6 无损压缩 RAW**：通过 rawpy / LibRaw 0.22.x 原生完整解码（自动应用传感器裁剪区与方向）。
   - **Sony A7R6 普通压缩 / HQ 压缩 RAW**：在当前 LibRaw 尚未原生支持时自动回退读取相机内嵌全尺寸 JPEG，并**自动读取外层 TIFF 方向标签修正竖拍方向**，界面明确标注解码来源。
3. **优先使用照片拍摄时的相机对焦点**
   - 导入时自动解析相机拍摄对焦点并完成 EXIF 方向（1–8）坐标换算：
     - 纯 Python 原生解析 **Sony MakerNote (`0x2027 FocusLocation` / `0x2037 FocusFrameSize`)**、**Fujifilm (`0x1023 FocusPixel`)**、以及标准 **EXIF `SubjectArea` / `SubjectLocation`**。
     - 若系统已安装 `exiftool`，自动复用支持 **Canon (`AFPointsInFocus`)**、**Nikon (`AFInfo2`)** 等品牌。
   - 画面上以琥珀色虚线框标注 `◎ 拍摄对焦点`，按 **`A` 键**一键 100% 放大对准；合焦检测与多鸟主目标判定均优先直接使用相机拍摄对焦点（可在「设置 → 识别模型与焦点」开关）。
4. **全程 0.1% 精度进度条 + 识别结果流式即时呈现**
   - 识别全程显示进度条与**精确到小数点后 1 位的百分比**（如 `37.5%`，覆盖模型加载、逐张检测、原图测焦与物种分类各阶段）。
   - **流式即时显示**：每识别完一张立即更新缩略图、鸟种候选、主体框与焦点评分并写入本地 SQLite，**无需等待整批全部跑完即可立刻浏览、缩放、调预览曝光与按 `P`/`X` 选片**。
5. **多鸟分块识别与多种高精度识别接口**
   - YOLO11s-seg 批量 GPU 推理 + 50% 重叠分块检测 + 智能去重。
   - 内置预设：**BioCLIP 2.5 Huge**（默认，覆盖全球 ~11,170 种鸟类含麻雀/喜鹊/苇莺/秃鹫等）、**BioCLIP 2 / 1**、**EVA-02 Large iNat21 (`timm`)**、**快速 526 类**、**本地目录模型**、**懂鸟 BirdID API v2**、**自定义 BirdID HTTP 接口**。
   - 支持局部范围识别：**识别所选** / **识别当前组** / **仅识别未分析** / **识别当前视图** / **无需 AI 的普通照片与相机对焦点测焦**。
6. **两阶段连拍分组 & 非鸟类普通照片焦点识别**
   - 高速连拍（≤ 0.65s 同机身飞版摇拍合组）+ 同机位多次连拍（焦距允许 ±25% 微调，防链式漂移）。
   - 无鸟时自动优先相机拍摄对焦点 → 通用主体检测 → 无类别前景焦点区测焦，并支持按 **`R` 键**手动框选任意局部 1:1 测焦。
7. **顺滑交互：底部缩略图横向滚轮、200% 鼠标锚定缩放、全屏看图、无损预览曝光**
   - **底部缩略图条**：彻底禁止无效上下滚动，鼠标滚轮直接平滑**左右滚动**缩略图列表（同时兼容触控板横向滑动）。
   - **200% 缩放与拖动**：滚轮严格围绕指针缩放（上限 200%），双击该处 100%，左键带边界钳制拖动。
   - **全屏看图（`F11` / `Esc`）**：隐藏四周面板，顶部提供精简 HUD（文件名、焦点分、倍率、曝光 EV、标记、后台识别百分比），保留全部选片与缩放快捷键。
   - **预览曝光调整（`-3.0 ~ +3.0 EV`，绝不改动原文件）**：支持单张实时拖动滑块或快捷键 **`[` (-0.5 EV) / `]` (+0.5 EV) / `\` (重置)**，缩放位置零抖动，并支持一键 **`应用到同组`**，仅保存到本地数据库。
8. **拍摄地点自定义（手动 / IP 定位 / EXIF GPS）、中英文鸟名与安全回收站**
   - `P` 保留、`X` 待删除、`U` 取消、`← / →` 切换；在「× 待删除」视图支持移入所选或一键全部移入系统回收站并清理缓存。

## 开发与测试

```bash
python -m pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen python -m pytest -vv
```
