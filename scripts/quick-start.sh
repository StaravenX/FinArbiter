#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
REBUILD_WEB="${REBUILD_WEB:-0}"
NO_BROWSER="${NO_BROWSER:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEB_DIR="${REPO_ROOT}/web"
DIST_INDEX="${WEB_DIR}/dist/index.html"
ENV_FILE="${REPO_ROOT}/.env"

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

node_ready() {
  if ! command -v node >/dev/null 2>&1; then
    return 1
  fi
  local ver major
  ver="$(node -v 2>/dev/null || true)"
  major="${ver#v}"
  major="${major%%.*}"
  [[ "${major}" =~ ^[0-9]+$ ]] && (( major >= 20 ))
}

ensure_nodejs() {
  if node_ready; then
    return 0
  fi

  local node_ver="${NODE_PORTABLE_VERSION:-22.14.0}"
  local os arch dist_name tools_dir node_bin archive_path
  case "$(uname -s)" in
    Darwin) os="darwin" ;;
    Linux)  os="linux" ;;
    *)
      echo "[错误] 暂不支持自动下载当前平台的 Node.js ($(uname -s))，请手动安装 Node.js (>= 20)" >&2
      return 1
      ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64)  arch="x64" ;;
    arm64|aarch64) arch="arm64" ;;
    *)
      echo "[错误] 暂不支持自动下载当前架构的 Node.js ($(uname -m))，请手动安装 Node.js (>= 20)" >&2
      return 1
      ;;
  esac

  dist_name="node-v${node_ver}-${os}-${arch}"
  tools_dir="${REPO_ROOT}/.tools/node"
  node_bin="${tools_dir}/${dist_name}/bin"

  if [[ -x "${node_bin}/node" ]]; then
    export PATH="${node_bin}:${PATH}"
    if node_ready; then
      echo "[3/4] 复用本地便携版 Node.js: $(command -v node)"
      return 0
    fi
  fi

  mkdir -p "${tools_dir}"
  archive_path="${tools_dir}/${dist_name}.tar.gz"
  local mirrors=()
  if [[ -n "${NODE_DIST_MIRROR:-}" ]]; then
    mirrors=("${NODE_DIST_MIRROR%/}")
  else
    mirrors=("https://nodejs.org/dist" "https://npmmirror.com/mirrors/node")
  fi

  echo "[3/4] 未检测到 Node.js (>= 20)，正在自动下载便携版 Node.js v${node_ver} (${os}-${arch})..."
  local downloaded=0
  for mirror in "${mirrors[@]}"; do
    local url="${mirror}/v${node_ver}/${dist_name}.tar.gz"
    if curl -fSL --connect-timeout 10 --max-time 300 -o "${archive_path}" "${url}"; then
      downloaded=1
      break
    fi
    rm -f "${archive_path}"
    echo "  下载源不可用 (${mirror})，尝试下一个镜像..."
  done

  if [[ "${downloaded}" != "1" ]]; then
    echo "[错误] 自动下载便携版 Node.js 失败，请检查网络或设置 NODE_DIST_MIRROR 后重试" >&2
    return 1
  fi

  tar -xzf "${archive_path}" -C "${tools_dir}"
  rm -f "${archive_path}"
  export PATH="${node_bin}:${PATH}"

  if ! node_ready; then
    echo "[错误] 便携版 Node.js 解压后校验失败: ${node_bin}" >&2
    return 1
  fi
  echo "[3/4] 便携版 Node.js 已就绪: $(command -v node)"
}

echo "=== FinArbiter 免 Docker 一键安装与启动 ==="

# 1. 检测或自动安装 uv（uv 会自动下载 Python >= 3.12）
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] 未检测到 uv，正在自动安装..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
echo "[1/4] uv 已就绪: $(command -v uv)"

# 2. 同步 Python >= 3.12 环境与后端依赖
echo "[2/4] 正在同步 Python 运行环境与后端依赖..."
(cd "${REPO_ROOT}" && uv sync --no-dev)

# 3. 构建前端静态产物（单端口由后端直接托管）
if [[ "${REBUILD_WEB}" == "1" || ! -f "${DIST_INDEX}" ]]; then
  ensure_nodejs
  echo "[3/4] 正在构建前端界面..."
  if command -v pnpm >/dev/null 2>&1; then
    (cd "${WEB_DIR}" && (pnpm install --frozen-lockfile || pnpm install) && pnpm build)
  elif command -v npm >/dev/null 2>&1; then
    (cd "${WEB_DIR}" && npm install && npm run build)
  elif command -v corepack >/dev/null 2>&1; then
    (cd "${WEB_DIR}" && corepack pnpm install && corepack pnpm build)
  else
    echo "[错误] 未检测到可用的 pnpm 或 npm" >&2
    exit 1
  fi
else
  echo "[3/4] 检测到已有前端构建产物，跳过编译（设置 REBUILD_WEB=1 可强制重编）"
fi

# 4. 准备本地 SQLite 配置（零数据库安装）
if [[ ! -f "${ENV_FILE}" ]]; then
  cat > "${ENV_FILE}" <<'EOF'
# FinArbiter 本地运行配置（由 quick-start 自动生成）
# LLM API Key 可直接在浏览器首次打开时的引导弹窗中填写并保存
DATABASE_URL=sqlite:///data/finarbiter.db
EOF
  echo "[4/4] 已生成默认配置 .env（使用本地 SQLite: data/finarbiter.db）"
elif ! grep -Eq '^[[:space:]]*DATABASE_URL[[:space:]]*=' "${ENV_FILE}"; then
  export DATABASE_URL="sqlite:///data/finarbiter.db"
  echo "[4/4] 当前 .env 未指定 DATABASE_URL，本次使用本地 SQLite: data/finarbiter.db"
else
  echo "[4/4] 已加载现有 .env 数据库配置"
fi

APP_URL="http://127.0.0.1:${PORT}"
echo ""
echo "正在启动 FinArbiter 服务: ${APP_URL}"
echo "首次打开请在浏览器弹窗中填写 LLM API Key（按 Ctrl+C 停止服务）"
echo ""

if [[ "${NO_BROWSER}" != "1" ]]; then
  (
    for _ in $(seq 1 30); do
      sleep 0.5
      if curl -fsS "${APP_URL}/health" >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then
          open "${APP_URL}" >/dev/null 2>&1 || true
        elif command -v xdg-open >/dev/null 2>&1; then
          xdg-open "${APP_URL}" >/dev/null 2>&1 || true
        fi
        break
      fi
    done
  ) &
fi

cd "${REPO_ROOT}"
exec uv run --no-sync uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port "${PORT}"
