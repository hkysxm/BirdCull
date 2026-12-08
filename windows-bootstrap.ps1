# Windows 10/11 x64 bootstrap. Reuses existing system/conda Python components when present,
# lets users interactively pick a custom non-C: install directory AND runtime isolation mode
# (system reuse vs isolated venv) on first run (or via -InstallRoot / -RuntimeMode / -SwitchMode / -ChooseDir),
# and redirects managed Python, venv, pip cache, temp unpacking, and AI model caches off C:.
param(
    [switch]$InstallOnly,
    [switch]$BaseOnly,
    [ValidateSet('auto', 'cpu', 'cuda')][string]$Accelerator = 'auto',
    [string]$InstallRoot = '',
    [string]$EnvDir = '',
    [string]$CacheDir = '',
    [string]$MoveEnv = '',
    [string]$MoveCache = '',
    [ValidateSet('auto', 'system', 'isolated')][string]$RuntimeMode = 'auto',
    [switch]$Isolated,
    [ValidateSet('', 'system', 'isolated')][string]$SwitchMode = '',
    [string]$BasePython = '',
    [switch]$CheckReuse,
    [switch]$ChooseDir,
    [switch]$ForceManagedPython,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$PhotoArguments
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try {
    [Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
} catch {}

$runtimeRoot = Join-Path $env:LOCALAPPDATA 'BirdCull'
$logRoot = Join-Path $runtimeRoot 'logs'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$logPath = Join-Path $logRoot ('setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
Start-Transcript -Path $logPath | Out-Null

$stagingTmp = $null
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        throw 'This launcher supports Windows 10/11 x64. Windows ARM64 is not validated.'
    }

    function Write-JsonNoBom([string]$filePath, [hashtable]$payload) {
        $dir = Split-Path -Parent $filePath
        if ($dir -and -not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        }
        $json = $payload | ConvertTo-Json -Compress
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        $tmpFile = $filePath + '.tmp-' + [Guid]::NewGuid().ToString('N')
        [System.IO.File]::WriteAllText($tmpFile, $json, $utf8NoBom)
        Move-Item -LiteralPath $tmpFile -Destination $filePath -Force
    }

    function Update-JsonFields([string]$filePath, [hashtable]$updates) {
        $merged = @{}
        if (Test-Path -LiteralPath $filePath) {
            try {
                $existing = Get-Content -Raw -LiteralPath $filePath -Encoding UTF8 | ConvertFrom-Json
                if ($existing) {
                    foreach ($prop in $existing.PSObject.Properties) {
                        $merged[$prop.Name] = $prop.Value
                    }
                }
            } catch {}
        }
        foreach ($key in $updates.Keys) {
            $merged[$key] = $updates[$key]
        }
        Write-JsonNoBom $filePath $merged
    }

    function Read-JsonField([string]$filePath, [string]$fieldName) {
        if (-not (Test-Path -LiteralPath $filePath)) { return $null }
        try {
            $obj = Get-Content -Raw -LiteralPath $filePath -Encoding UTF8 | ConvertFrom-Json
            $val = $obj.$fieldName
            if ($val -and ([string]$val).Trim()) { return ([string]$val).Trim() }
        } catch {}
        return $null
    }

    function Normalize-CustomPath([string]$raw, [switch]$AsRoot) {
        if (-not $raw) { return $null }
        $text = $raw.Trim().Trim('"').Trim("'")
        if (-not $text) { return $null }
        if ($AsRoot -and ($text -match '^([A-Za-z]):?\\?$')) {
            $driveLetter = $Matches[1].ToUpperInvariant()
            $text = $driveLetter + ':\BirdCullData'
        } elseif ($text -match '^([A-Za-z]):$') {
            $text = $Matches[1].ToUpperInvariant() + ':\'
        }
        return [System.IO.Path]::GetFullPath($text)
    }

    function Get-FixedDrivesInfo {
        $list = New-Object System.Collections.Generic.List[object]
        foreach ($d in [System.IO.DriveInfo]::GetDrives()) {
            try {
                if ($d.IsReady -and $d.DriveType -eq [System.IO.DriveType]::Fixed) {
                    $list.Add([PSCustomObject]@{
                        Name = $d.Name.TrimEnd('\')
                        Root = $d.Name
                        FreeGB = [Math]::Round($d.AvailableFreeSpace / 1GB, 1)
                        FreeBytes = $d.AvailableFreeSpace
                    })
                }
            } catch {}
        }
        return $list
    }

    function Select-FolderDialog([string]$initialPath) {
        try {
            Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
            $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
            $dlg.Description = '选择 BirdCull 依赖环境与模型缓存安装目录（建议选 D/E 等大空间非 C 盘）'
            $dlg.ShowNewFolderButton = $true
            if ($initialPath -and (Test-Path -LiteralPath $initialPath)) {
                $dlg.SelectedPath = $initialPath
            }
            $res = $dlg.ShowDialog()
            if ($res -eq [System.Windows.Forms.DialogResult]::OK -and $dlg.SelectedPath) {
                return $dlg.SelectedPath
            }
        } catch {
            Write-Host '  (无法打开图形化文件夹选择框，请在下方直接输入目录路径或盘符)' -ForegroundColor Yellow
        }
        return $null
    }

    function Select-InstallRootInteractive([string]$defaultRoot) {
        $drives = Get-FixedDrivesInfo
        $scriptRoot = [System.IO.Path]::GetPathRoot($PSScriptRoot)
        $recommended = $defaultRoot

        $nonCDrives = @($drives | Where-Object { $_.Name -notlike 'C:*' } | Sort-Object -Property FreeBytes -Descending)
        $scriptDriveObj = $drives | Where-Object { $_.Root -ieq $scriptRoot } | Select-Object -First 1
        if ($scriptDriveObj -and ($scriptDriveObj.Name -notlike 'C:*') -and $scriptDriveObj.FreeGB -ge 12.0) {
            $recommended = Join-Path $scriptDriveObj.Root 'BirdCullData'
        } elseif ($nonCDrives.Count -gt 0) {
            $recommended = Join-Path $nonCDrives[0].Root 'BirdCullData'
        }

        Write-Host ''
        Write-Host '====================================================================' -ForegroundColor Cyan
        Write-Host ' BirdCull 首次安装 · 自定义依赖与模型缓存位置（支持完全避开 C 盘）' -ForegroundColor Green
        Write-Host ' 完整 AI 依赖 + 鸟种识别模型约需 8~12 GB，强烈建议安装到空间充足的盘' -ForegroundColor Gray
        Write-Host '====================================================================' -ForegroundColor Cyan
        if ($drives.Count -gt 0) {
            Write-Host '本机磁盘剩余空间：'
            foreach ($d in $drives) {
                $tag = ''
                if ($recommended.StartsWith($d.Root, [System.StringComparison]::OrdinalIgnoreCase)) {
                    $tag = '  <-- 推荐'
                } elseif ($d.FreeGB -lt 12.0) {
                    $tag = '  (空间偏紧)'
                }
                Write-Host ("  [{0}] 剩余 {1,6:N1} GB{2}" -f $d.Name, $d.FreeGB, $tag)
            }
        }
        Write-Host ''
        Write-Host "推荐安装根目录：${recommended}" -ForegroundColor Yellow
        Write-Host "  ├─ Python 与依赖环境：$(Join-Path $recommended 'venv')"
        Write-Host "  ├─ 模型与软件缓存：  $(Join-Path $recommended 'cache')"
        Write-Host "  └─ 下载临时目录：    $(Join-Path $recommended '.birdcull-tmp')（不占 C 盘）"
        Write-Host ''
        Write-Host '操作方式：'
        Write-Host '  • 直接按回车        -> 使用上方推荐目录'
        Write-Host '  • 输入盘符（如 D）  -> 自动安装到 D:\BirdCullData'
        Write-Host '  • 输入完整路径      -> 例如 E:\Tools\BirdCullData'
        Write-Host '  • 输入 B 并回车     -> 弹出图形化文件夹选择窗口'
        Write-Host ''

        while ($true) {
            $answer = Read-Host "请输入安装根目录 [回车 = ${recommended}]"
            if (-not $answer -or -not $answer.Trim()) {
                return $recommended
            }
            $trimmed = $answer.Trim()
            if ($trimmed -ieq 'b') {
                $picked = Select-FolderDialog (Split-Path -Parent $recommended)
                if ($picked) {
                    $normPicked = Normalize-CustomPath $picked -AsRoot
                    Write-Host "已选择目录：${normPicked}" -ForegroundColor Green
                    return $normPicked
                }
                continue
            }
            try {
                $candidate = Normalize-CustomPath $trimmed -AsRoot
                $rootDrive = [System.IO.Path]::GetPathRoot($candidate)
                if (-not $rootDrive -or -not (Test-Path -LiteralPath $rootDrive)) {
                    Write-Host "磁盘或路径无效：${trimmed}（盘符 ${rootDrive} 不存在），请重新输入。" -ForegroundColor Red
                    continue
                }
                return $candidate
            } catch {
                Write-Host "路径格式无效：${trimmed}，请重新输入（例如 D 或 D:\BirdCullData）。" -ForegroundColor Red
            }
        }
    }

    function Select-RuntimeModeInteractive([string]$defaultMode = 'system') {
        $defNum = if ($defaultMode -eq 'isolated') { '2' } else { '1' }
        Write-Host ''
        Write-Host '--------------------------------------------------------------------' -ForegroundColor Cyan
        Write-Host ' 选择依赖环境模式（安装后随时可在「设置 -> 依赖与缓存路径」切换/迁移）' -ForegroundColor Green
        Write-Host '--------------------------------------------------------------------' -ForegroundColor Cyan
        Write-Host '  [1] 复用本地 / 系统环境（默认推荐）'
        Write-Host '      自动探测本机 Python / Conda 中已装的 PyTorch、PySide6 等组件，免重复下载'
        Write-Host '  [2] 独立隔离环境（完全独立）'
        Write-Host '      完全隔离系统/Conda 包，互不干扰，避免其他 Python 项目依赖冲突'
        Write-Host ''
        while ($true) {
            $ans = Read-Host "请选择环境模式 [1=复用本地 / 2=独立隔离，直接回车 = ${defNum}]"
            if (-not $ans -or -not $ans.Trim()) { return $defaultMode }
            $t = $ans.Trim().ToLowerInvariant()
            if ($t -in @('1', 'system', 'sys', 'reuse', 'local')) { return 'system' }
            if ($t -in @('2', 'isolated', 'iso', 'venv', 'standalone')) { return 'isolated' }
            Write-Host '无效输入，请输入 1 或 2（或直接按回车）。' -ForegroundColor Red
        }
    }

    $runtimeCfg = Join-Path $runtimeRoot 'runtime-location.json'
    $cacheCfg = Join-Path $runtimeRoot 'cache-location.json'
    $savedEnvDir = Read-JsonField $runtimeCfg 'runtime_directory'
    $savedCacheDir = Read-JsonField $cacheCfg 'cache_directory'
    $savedRuntimeMode = Read-JsonField $runtimeCfg 'runtime_mode'

    $explicitRoot = Normalize-CustomPath ($(if ($InstallRoot) { $InstallRoot } else { $env:BIRDCULL_INSTALL_ROOT })) -AsRoot
    $explicitEnv = Normalize-CustomPath ($(if ($EnvDir) { $EnvDir } else { $env:BIRDCULL_ENV_DIR }))
    $explicitCache = Normalize-CustomPath ($(if ($CacheDir) { $CacheDir } else { $env:BIRDCULL_CACHE_DIR }))

    $envRuntimeMode = if ($env:BIRDCULL_RUNTIME_MODE) { $env:BIRDCULL_RUNTIME_MODE.Trim().ToLowerInvariant() } else { '' }
    $explicitMode = ''
    if ($SwitchMode) {
        $explicitMode = $SwitchMode.ToLowerInvariant()
    } elseif ($Isolated -or $env:BIRDCULL_ISOLATED -eq '1') {
        $explicitMode = 'isolated'
    } elseif ($RuntimeMode -in @('system', 'isolated')) {
        $explicitMode = $RuntimeMode.ToLowerInvariant()
    } elseif ($envRuntimeMode -in @('system', 'isolated')) {
        $explicitMode = $envRuntimeMode
    }

    $inputRedirected = $false
    try { $inputRedirected = [Console]::IsInputRedirected } catch { $inputRedirected = $true }
    $isInteractive = (-not $InstallOnly) -and (-not $CheckReuse) -and (-not $env:CI) -and (-not $env:GITHUB_ACTIONS) -and (-not $inputRedirected) -and ([Environment]::UserInteractive)

    $defaultEnv = Join-Path $runtimeRoot 'venv'
    $defaultCache = Join-Path $runtimeRoot 'cache'
    $hasInstalledDefault = Test-Path -LiteralPath (Join-Path $defaultEnv 'birdcull-install.json')
    $hasInstalledSaved = ($savedEnvDir -and (Test-Path -LiteralPath (Join-Path $savedEnvDir 'birdcull-install.json')))

    $needPrompt = $isInteractive -and (
        $ChooseDir -or (
            (-not $explicitRoot) -and (-not $explicitEnv) -and (-not $savedEnvDir) -and (-not $MoveEnv) -and (-not $SwitchMode) -and (-not $hasInstalledDefault) -and (-not $hasInstalledSaved)
        )
    )

    $userPickedCustom = $false
    $userPickedMode = $false
    if ($needPrompt) {
        $chosenRoot = Select-InstallRootInteractive $runtimeRoot
        $explicitRoot = $chosenRoot
        $explicitEnv = Join-Path $chosenRoot 'venv'
        $explicitCache = Join-Path $chosenRoot 'cache'
        $userPickedCustom = $true
        if (-not $explicitMode) {
            $defaultModeForPrompt = if ($savedRuntimeMode -in @('system', 'isolated')) { $savedRuntimeMode } else { 'system' }
            $explicitMode = Select-RuntimeModeInteractive $defaultModeForPrompt
            $userPickedMode = $true
        }
    } elseif ($explicitRoot) {
        if (-not $explicitEnv) { $explicitEnv = Join-Path $explicitRoot 'venv' }
        if (-not $explicitCache) { $explicitCache = Join-Path $explicitRoot 'cache' }
    }

    $effectiveMode = if ($explicitMode) { $explicitMode } elseif ($savedRuntimeMode -in @('system', 'isolated')) { $savedRuntimeMode } else { 'system' }
    $effectiveEnvDir = if ($explicitEnv) { $explicitEnv } elseif ($savedEnvDir) { $savedEnvDir } else { $defaultEnv }
    $envParent = Split-Path -Parent $effectiveEnvDir
    if (-not $envParent) { $envParent = $effectiveEnvDir }

    $runtimeDrive = [System.IO.Path]::GetPathRoot($runtimeRoot)
    $envDrive = [System.IO.Path]::GetPathRoot($effectiveEnvDir)
    $autoOffCCache = $false
    if ($explicitCache) {
        $effectiveCacheDir = $explicitCache
    } elseif ($savedCacheDir) {
        $effectiveCacheDir = $savedCacheDir
    } elseif ($envDrive -and $runtimeDrive -and ($envDrive -ine $runtimeDrive)) {
        # User placed dependencies on another drive (e.g. D:) without setting cache -> keep models/cache off C: too!
        $effectiveCacheDir = Join-Path $envParent 'cache'
        $autoOffCCache = $true
    } else {
        $effectiveCacheDir = $defaultCache
    }

    New-Item -ItemType Directory -Force -Path $envParent | Out-Null
    New-Item -ItemType Directory -Force -Path $effectiveCacheDir | Out-Null

    $runtimeUpdates = @{}
    if ($userPickedCustom -or $explicitRoot -or $explicitEnv) {
        $runtimeUpdates['runtime_directory'] = $effectiveEnvDir
    }
    if ($userPickedMode -or ($explicitMode -and -not $SwitchMode)) {
        $runtimeUpdates['runtime_mode'] = $effectiveMode
    }
    if ($runtimeUpdates.Count -gt 0) {
        Update-JsonFields $runtimeCfg $runtimeUpdates
    }
    if ($userPickedCustom -or $explicitRoot -or $explicitCache -or $autoOffCCache) {
        Update-JsonFields $cacheCfg @{ cache_directory = $effectiveCacheDir }
    }

    # Check free disk space on the target drive and print active paths clearly
    try {
        $targetDriveInfo = New-Object System.IO.DriveInfo($envDrive)
        $freeGB = [Math]::Round($targetDriveInfo.AvailableFreeSpace / 1GB, 1)
        $modeLabel = if ($effectiveMode -eq 'isolated') { '独立隔离环境 (isolated)' } else { '复用本地/系统环境 (system)' }
        Write-Host "BirdCull 依赖环境位置：${effectiveEnvDir}（所在盘剩余 ${freeGB} GB）" -ForegroundColor Cyan
        Write-Host "BirdCull 环境隔离模式：${modeLabel}" -ForegroundColor Cyan
        Write-Host "BirdCull 模型缓存位置：${effectiveCacheDir}" -ForegroundColor Cyan
        if ((-not (Test-Path -LiteralPath (Join-Path $effectiveEnvDir 'birdcull-install.json'))) -and (-not $BaseOnly) -and $freeGB -lt 8.0) {
            Write-Host "提示：${envDrive} 剩余空间仅 ${freeGB} GB，安装完整 AI 依赖可能空间不足；可运行 '启动-Windows.cmd -ChooseDir' 改选其他磁盘。" -ForegroundColor Yellow
        }
    } catch {}

    # Point AI model caches into effectiveCacheDir (bootstrap.py separately redirects pip TEMP/PIP_CACHE_DIR onto envParent)
    $env:HF_HOME = Join-Path $effectiveCacheDir 'huggingface'
    $env:TORCH_HOME = Join-Path $effectiveCacheDir 'torch'
    $env:YOLO_CONFIG_DIR = Join-Path $effectiveCacheDir 'ultralytics'

    # Keep managed Python 3.12 on the custom drive when installing off C:, while staying compatible with default %LOCALAPPDATA%\BirdCull
    $normRuntime = [System.IO.Path]::GetFullPath($runtimeRoot).TrimEnd('\')
    $normEnvParent = [System.IO.Path]::GetFullPath($envParent).TrimEnd('\')
    $pythonInstallRoot = if ($normEnvParent -ieq $normRuntime) { $runtimeRoot } else { $envParent }
    $managed = Join-Path (Join-Path $pythonInstallRoot 'Python312') 'python.exe'
    $managedDefault = Join-Path (Join-Path $runtimeRoot 'Python312') 'python.exe'

    function Test-Python([string]$exe) {
        if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return $false }
        try {
            & $exe -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<(3,14) and struct.calcsize('P')==8 else 1)" 2>$null | Out-Null
            return $LASTEXITCODE -eq 0
        } catch { return $false }
    }
    function Get-ReuseScore([string]$exe) {
        try {
            $s = & $exe -c "import importlib.util as u; w={'torch':4,'PySide6':3,'rawpy':2,'ultralytics':2,'transformers':2,'open_clip':2,'timm':2,'onnxruntime':1,'torchvision':1,'PIL':1,'numpy':1}; print(sum(v for k,v in w.items() if u.find_spec(k) is not None))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $s -match '^\d+$') { return [int]$s }
        } catch {}
        return 0
    }
    function Add-EnvPythonCandidates([System.Collections.Generic.List[string]]$list, [string]$envRoot) {
        if (-not $envRoot -or -not (Test-Path -LiteralPath $envRoot)) { return }
        foreach ($rel in @('python.exe', 'Scripts\python.exe')) {
            $p = Join-Path $envRoot $rel
            if (Test-Path -LiteralPath $p) { $list.Add($p); break }
        }
    }

    $python = $null
    $userPinnedPython = $false
    if ($BasePython) {
        if (-not (Test-Python $BasePython)) { throw "BasePython must point to 64-bit Python 3.10-3.13: $BasePython" }
        $python = [System.IO.Path]::GetFullPath($BasePython)
        $userPinnedPython = $true
    } elseif ($env:BIRDCULL_PYTHON) {
        if (-not (Test-Python $env:BIRDCULL_PYTHON)) { throw 'BIRDCULL_PYTHON must point to 64-bit Python 3.10-3.13.' }
        $python = $env:BIRDCULL_PYTHON
        $userPinnedPython = $true
    }
    if (-not $python -and -not $ForceManagedPython) {
        # Discover system, Conda (base + envs/* + environments.txt), py-launcher, python.org, and managed Pythons
        $candidates = New-Object System.Collections.Generic.List[string]
        foreach ($envVar in @($env:CONDA_PREFIX, $env:VIRTUAL_ENV)) {
            if ($envVar) { Add-EnvPythonCandidates $candidates $envVar }
        }
        $condaRoots = New-Object System.Collections.Generic.List[string]
        foreach ($baseDir in @($env:USERPROFILE, $env:ProgramData, $env:LOCALAPPDATA)) {
            if ($baseDir) {
                foreach ($name in @('miniconda3', 'anaconda3', 'miniforge3', 'mambaforge', 'conda')) {
                    $r = Join-Path $baseDir $name
                    if (Test-Path -LiteralPath $r) { $condaRoots.Add($r) }
                }
            }
        }
        if ($env:LOCALAPPDATA) {
            $cont = Join-Path $env:LOCALAPPDATA 'Continuum\anaconda3'
            if (Test-Path -LiteralPath $cont) { $condaRoots.Add($cont) }
        }
        foreach ($r in ($condaRoots | Select-Object -Unique)) {
            Add-EnvPythonCandidates $candidates $r
            $envsSub = Join-Path $r 'envs'
            if (Test-Path -LiteralPath $envsSub) {
                try {
                    Get-ChildItem -LiteralPath $envsSub -Directory -ErrorAction SilentlyContinue | Select-Object -First 20 | ForEach-Object {
                        Add-EnvPythonCandidates $candidates $_.FullName
                    }
                } catch {}
            }
        }
        if ($env:USERPROFILE) {
            $dotCondaEnvs = Join-Path $env:USERPROFILE '.conda\envs'
            if (Test-Path -LiteralPath $dotCondaEnvs) {
                try {
                    Get-ChildItem -LiteralPath $dotCondaEnvs -Directory -ErrorAction SilentlyContinue | Select-Object -First 20 | ForEach-Object {
                        Add-EnvPythonCandidates $candidates $_.FullName
                    }
                } catch {}
            }
            $condaEnvTxt = Join-Path $env:USERPROFILE '.conda\environments.txt'
            if (Test-Path -LiteralPath $condaEnvTxt) {
                try {
                    Get-Content -LiteralPath $condaEnvTxt -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -First 30 | ForEach-Object {
                        $line = $_.Trim()
                        if ($line) { Add-EnvPythonCandidates $candidates $line }
                    }
                } catch {}
            }
        }
        foreach ($minor in @('12', '11', '13', '10')) {
            if ($env:LOCALAPPDATA) {
                $userPy = Join-Path $env:LOCALAPPDATA ("Programs\Python\Python3$minor\python.exe")
                if (Test-Path -LiteralPath $userPy) { $candidates.Add($userPy) }
            }
            if ($env:ProgramFiles) {
                $sysPy = Join-Path $env:ProgramFiles ("Python3$minor\python.exe")
                if (Test-Path -LiteralPath $sysPy) { $candidates.Add($sysPy) }
            }
        }
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            try {
                $pyList = & $launcher.Source --list-paths 2>$null
                if ($LASTEXITCODE -eq 0 -and $pyList) {
                    foreach ($line in $pyList) {
                        if ($line -match '^\s*-(?:V:)?3\.(1[0-3])\S*\s+\*?\s*(.+\.exe)\s*$') {
                            $exePath = $matches[2].Trim()
                            if (Test-Path -LiteralPath $exePath) { $candidates.Add($exePath) }
                        }
                    }
                }
            } catch {}
        }
        $pathPy = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($pathPy -and $pathPy.Source -notlike '*WindowsApps*') { $candidates.Add($pathPy.Source) }
        if (Test-Path -LiteralPath $managed) { $candidates.Add($managed) }
        if (($managedDefault -ine $managed) -and (Test-Path -LiteralPath $managedDefault)) { $candidates.Add($managedDefault) }

        $bestScore = -1
        foreach ($cand in ($candidates | Select-Object -Unique)) {
            if (Test-Python $cand) {
                if ($effectiveMode -eq 'isolated') {
                    $python = $cand
                    break
                }
                $score = Get-ReuseScore $cand
                if ($score -gt $bestScore) {
                    $bestScore = $score
                    $python = $cand
                }
            }
        }
    }
    if (-not $python -and (Test-Python $managed)) { $python = $managed }
    if (-not $python -and ($managedDefault -ine $managed) -and (Test-Python $managedDefault)) { $python = $managedDefault }
    if (-not $python) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        New-Item -ItemType Directory -Force -Path $pythonInstallRoot | Out-Null
        $installer = Join-Path $pythonInstallRoot 'python-3.12.10-amd64.exe'
        $uri = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
        Write-Host "Downloading official Python 3.12.10 x64 into ${pythonInstallRoot} (per-user, no administrator required)..."
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $installer
        $sig = Get-AuthenticodeSignature -LiteralPath $installer
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
            throw 'Python installer signature validation failed; the installer will not run.'
        }
        $target = Join-Path $pythonInstallRoot 'Python312'
        $arguments = '/quiet InstallAllUsers=0 TargetDir="' + $target + '" Include_launcher=0 Include_test=0 Include_doc=0 Include_pip=1 PrependPath=0 AssociateFiles=0 Shortcuts=0'
        # Redirect TEMP/TMP only while running the Python installer so extraction stays on target drive
        $stagingTmp = Join-Path $pythonInstallRoot '.birdcull-py-tmp'
        New-Item -ItemType Directory -Force -Path $stagingTmp | Out-Null
        $oldTemp = $env:TEMP
        $oldTmp = $env:TMP
        try {
            $env:TEMP = $stagingTmp
            $env:TMP = $stagingTmp
            $process = Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru
        } finally {
            $env:TEMP = $oldTemp
            $env:TMP = $oldTmp
            Remove-Item -LiteralPath $stagingTmp -Recurse -Force -ErrorAction SilentlyContinue
            $stagingTmp = $null
        }
        if ($process.ExitCode -notin @(0,3010)) { throw "Python installer failed with exit code $($process.ExitCode)." }
        if (-not (Test-Python $managed)) { throw 'Python installation did not produce a working 64-bit runtime.' }
        Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue
        $python = $managed
    }

    # Pass auto-discovered launcher Python via BIRDCULL_LAUNCHER_PYTHON so bootstrap.py can still score all Conda/system envs;
    # keep BIRDCULL_PYTHON strictly for explicit user overrides (-BasePython or pre-set BIRDCULL_PYTHON).
    $env:BIRDCULL_LAUNCHER_PYTHON = $python
    if ($userPinnedPython) {
        $env:BIRDCULL_PYTHON = $python
    }
    $env:BIRDCULL_ENV_DIR = $effectiveEnvDir
    $env:BIRDCULL_CACHE_DIR = $effectiveCacheDir

    $env:PYTHONUTF8 = '1'
    $bootstrapArguments = @((Join-Path $PSScriptRoot 'bootstrap.py'), '--accelerator', $Accelerator)
    if ($CheckReuse) { $bootstrapArguments += '--check-reuse' }
    if ($InstallOnly) { $bootstrapArguments += '--install-only' }
    if ($BaseOnly) { $bootstrapArguments += '--base-only' }
    if ($SwitchMode) {
        $bootstrapArguments += @('--switch-mode', $SwitchMode)
    } elseif ($Isolated) {
        $bootstrapArguments += '--isolated'
    } elseif ($explicitMode -or $userPickedMode) {
        $bootstrapArguments += @('--runtime-mode', $effectiveMode)
    }
    if ($BasePython) { $bootstrapArguments += @('--base-python', $python) }
    if ($userPickedCustom -or $explicitRoot -or $explicitEnv) { $bootstrapArguments += @('--env-dir', $effectiveEnvDir) }
    if ($userPickedCustom -or $explicitRoot -or $explicitCache -or $autoOffCCache) { $bootstrapArguments += @('--cache-dir', $effectiveCacheDir) }
    if ($MoveEnv) { $bootstrapArguments += @('--move-env', $MoveEnv) }
    if ($MoveCache) { $bootstrapArguments += @('--move-cache', $MoveCache) }
    if ($PhotoArguments) { $bootstrapArguments += @('--') + $PhotoArguments }
    & $python @bootstrapArguments
    if ($LASTEXITCODE -ne 0) { throw "BirdCull setup/startup failed with exit code $LASTEXITCODE." }
} catch {
    Write-Host "`nBirdCull failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Diagnostic log: ${logPath}"
    exit 1
} finally {
    if ($stagingTmp -and (Test-Path -LiteralPath $stagingTmp)) {
        Remove-Item -LiteralPath $stagingTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    Stop-Transcript | Out-Null
}
