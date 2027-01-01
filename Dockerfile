# Stage 1: 构建 React + Vite 前端静态产物
FROM node:22-alpine AS web-builder

WORKDIR /web
RUN corepack enable && corepack prepare pnpm@10 --activate

COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

COPY web/ ./
RUN pnpm build

# Stage 2: 构建 Python 3.12 运行时镜像并内置前端静态文件
FROM python:3.12-slim AS runtime

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    FIN_ARBITER_STATIC_DIR=/app/web/dist

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata ca-certificates fonts-wqy-zenhei \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY eval/ ./eval/

RUN uv sync --frozen --no-dev \
    && uv pip install --no-cache --python /app/.venv/bin/python scipy

COPY --from=web-builder /web/dist ./web/dist

RUN mkdir -p /app/data /app/charts /app/cache /app/eval_runs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "fin_arbiter.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
