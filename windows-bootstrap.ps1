# Windows 10/11 x64 bootstrap. Reuses existing system/conda Python components when present,
# and supports custom/relocated dependency & cache paths both before and after install.
param(
    [switch]$InstallOnly,
    [switch]$BaseOnly,
    [ValidateSet('auto', 'cpu', 'cuda')][string]$Accelerator = 'auto',
    [string]$EnvDir = '',
    [string]$CacheDir = '',
    [string]$MoveEnv = '',
    [string]$MoveCache = '',
    [switch]$ForceManagedPython,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$PhotoArguments
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtimeRoot = Join-Path $env:LOCALAPPDATA 'BirdCull'
$logRoot = Join-Path $runtimeRoot 'logs'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$logPath = Join-Path $logRoot ('setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
Start-Transcript -Path $logPath | Out-Null
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        throw 'This launcher supports Windows 10/11 x64. Windows ARM64 is not validated.'
    }
    $managed = Join-Path $runtimeRoot 'Python312\python.exe'
    function Test-Python([string]$exe) {
        if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return $false }
        try {
            & $exe -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<(3,14) and struct.calcsize('P')==8 else 1)" 2>$null | Out-Null
            return $LASTEXITCODE -eq 0
        } catch { return $false }
    }
    function Get-ReuseScore([string]$exe) {
        try {
            $s = & $exe -c "import importlib.util as u; w={'torch':4,'PySide6':3,'rawpy':2,'ultralytics':2,'transformers':2,'open_clip':2,'timm':2}; print(sum(v for k,v in w.items() if u.find_spec(k) is not None))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $s -match '^\d+$') { return [int]$s }
        } catch {}
        return 0
    }
    $python = $null
    if ($env:BIRDCULL_PYTHON) {
        if (-not (Test-Python $env:BIRDCULL_PYTHON)) { throw 'BIRDCULL_PYTHON must point to 64-bit Python 3.10-3.13.' }
        $python = $env:BIRDCULL_PYTHON
    }
    if (-not $python -and -not $ForceManagedPython) {
        # Discover system, conda, py-launcher, and managed Pythons and prefer one with pre-installed components
        $candidates = New-Object System.Collections.Generic.List[string]
        foreach ($envVar in @($env:CONDA_PREFIX, $env:VIRTUAL_ENV)) {
            if ($envVar) {
                $p1 = Join-Path $envVar 'python.exe'
                $p2 = Join-Path $envVar 'Scripts\python.exe'
                if (Test-Path -LiteralPath $p1) { $candidates.Add($p1) }
                if (Test-Path -LiteralPath $p2) { $candidates.Add($p2) }
            }
        }
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            foreach ($version in @('3.12','3.11','3.13','3.10')) {
                try { $candidate = & $launcher.Source "-$version" -c 'import sys;print(sys.executable)' 2>$null } catch { continue }
                if ($LASTEXITCODE -eq 0 -and "$candidate") { $candidates.Add("$candidate") }
            }
        }
        $pathPy = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($pathPy -and $pathPy.Source -notlike '*WindowsApps*') { $candidates.Add($pathPy.Source) }
        if (Test-Path -LiteralPath $managed) { $candidates.Add($managed) }

        $bestScore = -1
        foreach ($cand in ($candidates | Select-Object -Unique)) {
            if (Test-Python $cand) {
                $score = Get-ReuseScore $cand
                if ($score -gt $bestScore) {
                    $bestScore = $score
                    $python = $cand
                }
            }
        }
    }
    if (-not $python -and (Test-Python $managed)) { $python = $managed }
    if (-not $python) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $installer = Join-Path $runtimeRoot 'python-3.12.10-amd64.exe'
        $uri = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
        Write-Host 'Downloading official Python 3.12.10 x64 (per-user, no administrator required)...'
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $installer
        $sig = Get-AuthenticodeSignature -LiteralPath $installer
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
            throw 'Python installer signature validation failed; the installer will not run.'
        }
        $target = Join-Path $runtimeRoot 'Python312'
        $arguments = '/quiet InstallAllUsers=0 TargetDir="' + $target + '" Include_launcher=0 Include_test=0 Include_doc=0 Include_pip=1 PrependPath=0 AssociateFiles=0 Shortcuts=0'
        $process = Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru
        if ($process.ExitCode -notin @(0,3010)) { throw "Python installer failed with exit code $($process.ExitCode)." }
        if (-not (Test-Python $managed)) { throw 'Python installation did not produce a working 64-bit runtime.' }
        $python = $managed
    }
    $env:BIRDCULL_PYTHON = $python

    # Respect user-configured runtime-location.json before defaulting to %LOCALAPPDATA%\BirdCull\venv
    $runtimeCfg = Join-Path $runtimeRoot 'runtime-location.json'
    if ($EnvDir) {
        $env:BIRDCULL_ENV_DIR = $EnvDir
    } elseif (-not $env:BIRDCULL_ENV_DIR) {
        $configured = $null
        if (Test-Path -LiteralPath $runtimeCfg) {
            try { $configured = (Get-Content -Raw -LiteralPath $runtimeCfg | ConvertFrom-Json).runtime_directory } catch {}
        }
        if ($configured) {
            $env:BIRDCULL_ENV_DIR = $configured
        } else {
            $env:BIRDCULL_ENV_DIR = Join-Path $runtimeRoot 'venv'
        }
    }
    if ($CacheDir) { $env:BIRDCULL_CACHE_DIR = $CacheDir }

    $env:PYTHONUTF8 = '1'
    $bootstrapArguments = @((Join-Path $PSScriptRoot 'bootstrap.py'), '--accelerator', $Accelerator)
    if ($InstallOnly) { $bootstrapArguments += '--install-only' }
    if ($BaseOnly) { $bootstrapArguments += '--base-only' }
    if ($EnvDir) { $bootstrapArguments += @('--env-dir', $EnvDir) }
    if ($CacheDir) { $bootstrapArguments += @('--cache-dir', $CacheDir) }
    if ($MoveEnv) { $bootstrapArguments += @('--move-env', $MoveEnv) }
    if ($MoveCache) { $bootstrapArguments += @('--move-cache', $MoveCache) }
    if ($PhotoArguments) { $bootstrapArguments += @('--') + $PhotoArguments }
    & $python @bootstrapArguments
    if ($LASTEXITCODE -ne 0) { throw "BirdCull setup/startup failed with exit code $LASTEXITCODE." }
} catch {
    Write-Host "`nBirdCull failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Diagnostic log: $logPath"
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
