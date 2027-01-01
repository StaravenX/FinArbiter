param(
    [int]$Port = 8000,
    [switch]$RebuildWeb,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path $PSScriptRoot -Parent
$WebDir = Join-Path $RepoRoot "web"
$DistIndex = Join-Path $WebDir "dist\index.html"
$EnvFile = Join-Path $RepoRoot ".env"

function Ensure-PathContains {
    param([string]$Dir)
    if ((Test-Path $Dir) -and ($env:PATH -notlike "*$Dir*")) {
        $env:PATH = "$Dir;$env:PATH"
    }
}

function Test-NodeReady {
    $nodeCmd = Get-Command node -ErrorAction SilentlyContinue
    if (-not $nodeCmd) { return $false }
    try {
        $ver = (& $nodeCmd.Source -v 2>$null).Trim()
        if ($ver -match '^v(\d+)\.') {
            return ([int]$Matches[1] -ge 20)
        }
    } catch {}
    return $false
}

function Ensure-NodeJs {
    if (Test-NodeReady) {
        return
    }

    $nodeVersion = if ($env:NODE_PORTABLE_VERSION) { $env:NODE_PORTABLE_VERSION } else { "22.14.0" }
    $arch = if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq [System.Runtime.InteropServices.Architecture]::Arm64) { "arm64" } else { "x64" }
    $distName = "node-v$nodeVersion-win-$arch"
    $toolsDir = Join-Path $RepoRoot ".tools\node"
    $nodeDir = Join-Path $toolsDir $distName

    Ensure-PathContains $nodeDir
    if (Test-NodeReady) {
        Write-Host "[3/4] 复用本地便携版 Node.js: $((Get-Command node).Source)" -ForegroundColor Green
        return
    }

    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
    $zipPath = Join-Path $toolsDir "$distName.zip"
    $mirrors = if ($env:NODE_DIST_MIRROR) {
        @($env:NODE_DIST_MIRROR.TrimEnd('/'))
    } else {
        @("https://nodejs.org/dist", "https://npmmirror.com/mirrors/node")
    }

    Write-Host "[3/4] 未检测到 Node.js (>= 20)，正在自动下载便携版 Node.js v$nodeVersion ($arch)..." -ForegroundColor Yellow
    $prevProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    $downloaded = $false
    try {
        foreach ($mirror in $mirrors) {
            $url = "$mirror/v$nodeVersion/$distName.zip"
            try {
                Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing -TimeoutSec 60
                $downloaded = $true
                break
            } catch {
                if (Test-Path $zipPath) { Remove-Item -Force $zipPath -ErrorAction SilentlyContinue }
                Write-Host "  下载源不可用 ($mirror)，尝试下一个镜像..." -ForegroundColor DarkGray
            }
        }
    } finally {
        $ProgressPreference = $prevProgress
    }

    if (-not $downloaded) {
        throw "自动下载便携版 Node.js 失败，请检查网络或设置 NODE_DIST_MIRROR 后重试"
    }

    try {
        Expand-Archive -Path $zipPath -DestinationPath $toolsDir -Force
    } finally {
        if (Test-Path $zipPath) { Remove-Item -Force $zipPath -ErrorAction SilentlyContinue }
    }

    Ensure-PathContains $nodeDir
    if (-not (Test-NodeReady)) {
        throw "便携版 Node.js 解压后校验失败: $nodeDir"
    }
    Write-Host "[3/4] 便携版 Node.js 已就绪: $((Get-Command node).Source)" -ForegroundColor Green
}

Write-Host "=== FinArbiter 免 Docker 一键安装与启动 ===" -ForegroundColor Cyan

# 1. 检测或自动安装 uv（uv 会自动下载 Python >= 3.12）
Ensure-PathContains (Join-Path $HOME ".local\bin")
Ensure-PathContains (Join-Path $HOME ".cargo\bin")

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] 未检测到 uv，正在自动安装..." -ForegroundColor Yellow
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    Ensure-PathContains (Join-Path $HOME ".local\bin")
    Ensure-PathContains (Join-Path $HOME ".cargo\bin")
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[错误] uv 安装完成但未找到可执行文件，请重开终端后重试" -ForegroundColor Red
        exit 1
    }
}
Write-Host "[1/4] uv 已就绪: $((Get-Command uv).Source)" -ForegroundColor Green

# 2. 同步 Python >= 3.12 环境与后端依赖
Write-Host "[2/4] 正在同步 Python 运行环境与后端依赖..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    uv sync --no-dev
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync 执行失败"
    }
} finally {
    Pop-Location
}

# 3. 构建前端静态产物（单端口由后端直接托管）
if ($RebuildWeb -or -not (Test-Path $DistIndex)) {
    Ensure-NodeJs
    Write-Host "[3/4] 正在构建前端界面..." -ForegroundColor Yellow
    Push-Location $WebDir
    try {
        if (Get-Command pnpm -ErrorAction SilentlyContinue) {
            pnpm install --frozen-lockfile
            if ($LASTEXITCODE -ne 0) { pnpm install }
            pnpm build
        } elseif (Get-Command npm -ErrorAction SilentlyContinue) {
            npm install
            npm run build
        } elseif (Get-Command corepack -ErrorAction SilentlyContinue) {
            corepack pnpm install
            corepack pnpm build
        } else {
            throw "未检测到可用的 pnpm 或 npm"
        }
        if ($LASTEXITCODE -ne 0) {
            throw "前端构建失败"
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[3/4] 检测到已有前端构建产物，跳过编译（传 -RebuildWeb 可强制重编）" -ForegroundColor Green
}

# 4. 准备本地 SQLite 配置（零数据库安装）
if (-not (Test-Path $EnvFile)) {
    @(
        "# FinArbiter 本地运行配置（由 quick-start 自动生成）"
        "# LLM API Key 可直接在浏览器首次打开时的引导弹窗中填写并保存"
        "DATABASE_URL=sqlite:///data/finarbiter.db"
    ) | Set-Content -Path $EnvFile -Encoding UTF8
    Write-Host "[4/4] 已生成默认配置 .env（使用本地 SQLite: data/finarbiter.db）" -ForegroundColor Green
} else {
    $envText = Get-Content $EnvFile -Raw -ErrorAction SilentlyContinue
    if ($envText -notmatch "(?m)^\s*DATABASE_URL\s*=") {
        $env:DATABASE_URL = "sqlite:///data/finarbiter.db"
        Write-Host "[4/4] 当前 .env 未指定 DATABASE_URL，本次使用本地 SQLite: data/finarbiter.db" -ForegroundColor Yellow
    } else {
        Write-Host "[4/4] 已加载现有 .env 数据库配置" -ForegroundColor Green
    }
}

$AppUrl = "http://127.0.0.1:$Port"
Write-Host ""
Write-Host "正在启动 FinArbiter 服务: $AppUrl" -ForegroundColor Cyan
Write-Host "首次打开请在浏览器弹窗中填写 LLM API Key（按 Ctrl+C 停止服务）" -ForegroundColor DarkGray
Write-Host ""

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $resp = Invoke-WebRequest -Uri "$Url/health" -UseBasicParsing -TimeoutSec 2
                if ($resp.StatusCode -eq 200) {
                    Start-Process $Url | Out-Null
                    break
                }
            } catch {}
        }
    } -ArgumentList $AppUrl | Out-Null
}

Push-Location $RepoRoot
try {
    uv run --no-sync uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
