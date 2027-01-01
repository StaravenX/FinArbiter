param(
    [switch]$SkipDb,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path $PSScriptRoot -Parent
$BackendDir = $RepoRoot
$FrontendDir = Join-Path $RepoRoot "web"

if (!(Test-Path $FrontendDir)) {
    Write-Host "[错误] 未找到前端目录: $FrontendDir" -ForegroundColor Red
    exit 1
}

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $conn
}

function Wait-HttpReady {
    param(
        [string]$Url,
        [int]$TimeoutSec = 15
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
                return $true
            }
        } catch {
            # 等待服务监听就绪
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

Write-Host "=== FinArbiter 一键开发环境启动 ===" -ForegroundColor Cyan

# 1. 数据库容器（PostgreSQL + pgvector）
if (-not $SkipDb) {
    if (Test-PortListening -Port 5432) {
        Write-Host "[数据库] 5432 端口已就绪，跳过容器启动" -ForegroundColor Green
    } elseif (Get-Command docker -ErrorAction SilentlyContinue) {
        Write-Host "[数据库] 正在启动 PostgreSQL 容器..." -ForegroundColor Yellow
        Push-Location $BackendDir
        try {
            docker compose up -d postgres | Out-Null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "[数据库] PostgreSQL 容器已启动" -ForegroundColor Green
            } else {
                Write-Host "[提示] docker compose 启动未成功，将继续启动前后端" -ForegroundColor DarkYellow
            }
        } catch {
            Write-Host "[提示] Docker Desktop 未运行，跳过数据库容器启动" -ForegroundColor DarkYellow
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[提示] 未检测到 docker 命令，跳过数据库容器启动" -ForegroundColor DarkYellow
    }
} else {
    Write-Host "[数据库] 已通过 -SkipDb 跳过检查" -ForegroundColor DarkGray
}

# 2. 启动后端 FastAPI 服务（8000）
if (Test-PortListening -Port 8000) {
    Write-Host "[后端] 8000 端口已在运行，复用现有服务" -ForegroundColor Green
} else {
    $hasUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)
    $venvUvicorn = Join-Path $BackendDir ".venv\Scripts\uvicorn.exe"
    if ($hasUv) {
        $backendCmd = "Set-Location '$BackendDir'; uv run uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port 8000 --reload"
    } elseif (Test-Path $venvUvicorn) {
        $backendCmd = "Set-Location '$BackendDir'; & '$venvUvicorn' fin_arbiter.api.app:app --host 127.0.0.1 --port 8000 --reload"
    } else {
        Write-Host "[错误] 未找到 uv 或 .venv\Scripts\uvicorn.exe，无法启动后端" -ForegroundColor Red
        exit 1
    }
    Write-Host "[后端] 正在新窗口启动 FastAPI (127.0.0.1:8000)..." -ForegroundColor Yellow
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCmd) | Out-Null
}

# 3. 启动前端 Vite 开发服务（5173）
if (Test-PortListening -Port 5173) {
    Write-Host "[前端] 5173 端口已在运行，复用现有服务" -ForegroundColor Green
} else {
    $nodeModules = Join-Path $FrontendDir "node_modules"
    if (!(Test-Path $nodeModules)) {
        Write-Host "[前端] 未检测到 node_modules，正在安装依赖..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            pnpm install
        } finally {
            Pop-Location
        }
    }
    $frontendCmd = "Set-Location '$FrontendDir'; pnpm dev --host 127.0.0.1 --port 5173"
    Write-Host "[前端] 正在新窗口启动 Vite 开发服务器 (127.0.0.1:5173)..." -ForegroundColor Yellow
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCmd) | Out-Null
}

# 4. 等待就绪并输出入口地址
$backendReady = Wait-HttpReady -Url "http://127.0.0.1:8000/health" -TimeoutSec 15
$frontendReady = Wait-HttpReady -Url "http://127.0.0.1:5173" -TimeoutSec 15

Write-Host ""
Write-Host "前端界面: http://127.0.0.1:5173  $(if ($frontendReady) { '[就绪]' } else { '[启动中，请查看前端窗口]' })" -ForegroundColor Cyan
Write-Host "后端接口: http://127.0.0.1:8000/docs  $(if ($backendReady) { '[就绪]' } else { '[启动中，请查看后端窗口]' })" -ForegroundColor Cyan

if (-not $NoBrowser -and $frontendReady) {
    Start-Process "http://127.0.0.1:5173" | Out-Null
}
