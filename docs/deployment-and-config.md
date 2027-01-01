# 部署、配置与开发运维指南

本文档面向本地部署、二次开发与运维人员，说明 FinArbiter 的运行环境要求、启动流程、数据库初始化、环境变量参考、数据源降级机制、运行时配置持久化、Docker 沙箱构建及常见故障排查。

---

## 1. 环境要求与依赖安装

### 1.1 运行环境要求

| 组件 | 版本 / 要求 | 说明 |
| --- | --- | --- |
| Python | `>= 3.12` | 由 `pyproject.toml`（`requires-python = ">=3.12"`）约束 |
| Python 包管理 | `uv`（推荐）或 `pip` + `venv` | 一键启动脚本优先使用 `uv`，其次回退 `.venv` |
| Node.js | `>= 20 LTS`（推荐） | 前端使用 Vite 6、React 19、TypeScript 5.7 |
| 前端包管理 | `pnpm` | 一键启动脚本默认调用 `pnpm install` / `pnpm dev` |
| Docker | Docker Desktop 或 Docker Engine + Compose v2（可选） | 全栈一键部署（PostgreSQL + pgvector 与全栈镜像）或 Python 沙箱使用 |
| 数据库 | SQLite（内置免安装）或 PostgreSQL 17 + `pgvector` | 个人单机可直接用本地 SQLite；Docker/生产环境推荐 PostgreSQL + `pgvector` |

### 1.2 安装依赖

1. **后端 Python 依赖**（仓库根目录执行）：

```bash
# 使用 uv（推荐，包含 pytest / ruff 开发依赖）
uv sync --extra dev

# 或使用标准 venv + pip
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

2. **前端依赖**（`web/` 目录执行）：

```bash
cd web
pnpm install
```

---

## 2. 快速部署与本地开发启动

### 2.0 全栈 Docker 一键部署（推荐）

`docker-compose.yml` 已编排 `postgres`（`pgvector/pgvector:pg17`）与 `finarbiter`（内置前端构建产物与 FastAPI 后端，单端口 `8000` 服务）两个容器，下载单个 Compose 文件即可启动：

```bash
curl -fsSLO https://raw.githubusercontent.com/StaravenX/FinArbiter/main/docker-compose.yml
docker compose up -d
```

启动后访问 `http://127.0.0.1:8000`，在初始化引导弹窗填入 LLM API Key 即可。若需基于本地代码自行构建镜像：

```bash
docker build -t ghcr.io/staravenx/finarbiter:latest .
docker compose up -d
```

### 2.0.1 免 Docker 一键安装与启动（本地 SQLite）

无需安装 Docker、PostgreSQL、Python 或 Node.js。脚本会自动按需安装 `uv`（管理 `Python >= 3.12`），若本机未检测到 `Node.js >= 20` 则自动下载便携版 `Node.js 22 LTS` 至项目目录 `.tools/node/`（不修改全局环境，可通过 `NODE_DIST_MIRROR` 指定镜像源）编译前端，并默认使用 `DATABASE_URL=sqlite:///data/finarbiter.db` 启动单端口服务（`http://127.0.0.1:8000`）：

```powershell
# Windows（或双击 scripts/quick-start.bat；支持 -Port 8000 -RebuildWeb -NoBrowser）
.\scripts\quick-start.ps1
```

```bash
# macOS / Linux（支持环境变量 PORT / REBUILD_WEB=1 / NO_BROWSER=1）
bash scripts/quick-start.sh
```

### 2.1 准备环境变量文件（开发模式）

在仓库根目录基于模板创建 `.env`：

```bash
cp .env.example .env
```

最低可运行配置如下（本地免 Docker 可直接使用 SQLite，或切换至 PostgreSQL；行情、财报与资讯自动走零密钥免费源）：

```env
# 本地免安装 SQLite（默认）
DATABASE_URL=sqlite:///data/finarbiter.db
# 或切换为 PostgreSQL（与 docker-compose.yml 默认值一致）
# DATABASE_URL=postgresql+psycopg://finarbiter:finarbiter@127.0.0.1:5432/finarbiter

# OpenAI 兼容 LLM 端点与密钥（留空时可在 Web 初始化弹窗中填写并持久化）
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=
QUICK_MODEL_NAME=gpt-4o-mini
DEEP_MODEL_NAME=gpt-4o
```

> 说明：若已配置 `DATABASE_URL` 并启动 PostgreSQL，也可以先留空 `.env` 中的 LLM 密钥，在启动服务后通过 Web 页面的初始化引导弹窗或 `/settings` 页面在线填写并持久化至数据库。若不配置 `DATABASE_URL`，系统仍可启动并响应无状态接口，但投研档案、持仓账本、回测、记忆持久化、异步任务及 Web 配置保存功能均不可用。

### 2.2 方式一：Windows 一键启动脚本

仓库提供 `scripts/start-dev.bat` 与 `scripts/start-dev.ps1`，用于在 Windows 下自动拉起数据库容器、FastAPI 后端与 Vite 前端：

```powershell
# 直接启动（默认启动 PostgreSQL、后端、前端并自动打开浏览器）
.\scripts\start-dev.bat

# 或通过 PowerShell 传入可选参数
powershell -ExecutionPolicy Bypass -File .\scripts\start-dev.ps1 -SkipDb -NoBrowser
```

脚本参数说明：
- `-SkipDb`：跳过 5432 端口检测与 `docker compose up -d`。
- `-NoBrowser`：服务就绪后不自动拉起默认浏览器。

脚本执行流程：
1. 检查本地 `5432` 端口；若未监听且系统存在 `docker` 命令，则执行 `docker compose up -d`。
2. 检查 `8000` 端口；若未监听，在新 PowerShell 窗口中优先以 `uv run uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port 8000 --reload` 启动后端（若无 `uv` 则回退至 `.venv\Scripts\uvicorn.exe`）。
3. 检查 `5173` 端口；若未监听且 `web/node_modules` 不存在，则先自动执行 `pnpm install`，随后在新窗口中执行 `pnpm dev --host 127.0.0.1 --port 5173`。
4. 轮询 `http://127.0.0.1:8000/health` 与 `http://127.0.0.1:5173`（超时各 15 秒），就绪后输出访问地址。

### 2.3 方式二：手动分步启动（Linux / macOS / Windows 通用）

1. **启动 PostgreSQL + pgvector 容器**（仅需数据库时）：

```bash
docker compose up -d postgres
```

2. **启动后端 FastAPI 服务**（默认监听 `127.0.0.1:8000`）：

```bash
uv run uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port 8000 --reload
```

也可直接运行入口模块：

```bash
uv run python -m fin_arbiter.api.app
```

3. **启动前端 Vite 开发服务**（默认监听 `127.0.0.1:5173`）：

```bash
cd web
pnpm dev --host 127.0.0.1 --port 5173
```

### 2.4 服务端口与代理映射

| 服务 | 默认地址 | 说明 |
| --- | --- | --- |
| Web 前端开发服 | `http://127.0.0.1:5173` | `web/vite.config.ts` 自动将 `/api` 与 `/health` 代理至 `http://127.0.0.1:8000` |
| 后端 API 根地址 | `http://127.0.0.1:8000` | 业务路由统一挂载于 `/api/v1` |
| API 文档 | `http://127.0.0.1:8000/docs` / `/redoc` | FastAPI 自动生成的 Swagger UI 与 ReDoc |
| 健康检查探针 | `http://127.0.0.1:8000/health` | 返回服务状态、`version` 与当前数据源模式 `data_mode` |
| PostgreSQL | `127.0.0.1:5432` | 容器名 `fin-arbiter-postgres` |

---

## 3. 数据库初始化与迁移机制

### 3.1 Docker Compose 编排与首次建表

`docker-compose.yml` 定义了单节点 PostgreSQL 服务（默认使用 `pgvector/pgvector:pg17`，时区 `Asia/Shanghai`，健康检查基于 `pg_isready`），并将根目录 `schema.sql` 以只读方式挂载至 `/docker-entrypoint-initdb.d/01-schema.sql`。

首次创建空数据卷 `pg_data` 时，PostgreSQL 容器会自动执行 `schema.sql`，完成以下初始化：
- 启用向量扩展：`CREATE EXTENSION IF NOT EXISTS vector;`
- 创建 12 张业务与运行时表及对应索引、约束：
  - `portfolio_accounts`：持仓账户表（`REAL` / `SIMULATION` / `BACKTEST`）
  - `research_archives`：投研请求与响应归档表
  - `decision_archives`：单股决策归档表
  - `ledger_entries`：不可变账户资金与交易流水账本
  - `backtest_runs`：账本重放与决策模拟回测记录
  - `agent_memories`：决策后验反思记忆及 `pgvector` 向量列 `embedding`
  - `agent_playbooks`：全局反思准则 Playbook 版本表
  - `research_tasks` / `research_task_events`：异步投研任务与顺序事件流
  - `langgraph_checkpoints` / `langgraph_checkpoint_writes`：LangGraph 状态持久化检查点
  - `app_settings`：Web 运行时配置覆盖表

### 3.2 应用启动幂等建表与增量补列

除容器首次启动执行 `schema.sql` 外，FastAPI 生命周期（`src/fin_arbiter/api/app.py` 的 `lifespan`）在每次应用启动时都会调用 `ensure_schema()`（`src/fin_arbiter/core/database.py`）：

1. **未配置跳过**：若 `DATABASE_URL` 为空，返回 `False` 并跳过初始化。
2. **连接串规范化**：`normalize_database_url()` 校验后端为 PostgreSQL，并将 `postgresql://` 或 `postgres://` 自动改写为 `postgresql+psycopg://` 驱动；SQLAlchemy 引擎配置为 `pool_pre_ping=True`、`pool_size=5`、`max_overflow=10`、`connect_timeout=3`。
3. **幂等建表**：注册全部 ORM 模型，对 PostgreSQL 执行 `CREATE EXTENSION IF NOT EXISTS vector`，再执行 `Base.metadata.create_all(bind=engine, checkfirst=True)` 补齐新增表。
4. **老数据卷增量补列**：通过 SQLAlchemy `inspect()` 核对 `_INCREMENTAL_COLUMNS` 清单，对已存在但缺少新列的旧表自动执行 `ALTER TABLE ... ADD COLUMN ...`（当前包含 `agent_playbooks.applicable_regime VARCHAR(16) NOT NULL DEFAULT 'ALL'`）。
5. **加载运行时配置**：建表完成后立即调用 `load_runtime_settings_from_db()`，将 `app_settings` 表内容载入内存覆盖层。
6. **容错降级**：若启动时数据库尚未就绪或不可连接，`lifespan` 仅记录告警日志并继续启动，避免阻断进程拉起。

如需在已有外部 PostgreSQL 实例上手动建表，可直接执行：

```bash
psql "$DATABASE_URL" -f schema.sql
```

---

## 4. 完整环境变量配置参考

所有环境变量均由 `src/fin_arbiter/core/config.py`（`SETTING_SPECS`）统一管理，并结合 `python-dotenv` 在启动时加载根目录 `.env`。

> **网络直连说明**：`config.py` 导入时会执行 `os.environ.setdefault("NO_PROXY", "*")` 以确保国内金融行情接口直连，并为未显式设置超时的 `requests.Session.request` 注入 `20.0` 秒默认超时。若你的 LLM API 需要通过本地代理访问，请显式配置精细化的 `NO_PROXY` 域名白名单，避免通配符 `*` 使代理对 LLM 请求失效。

### 4.1 LLM 核心与分级模型路由

支持任意 OpenAI 兼容接口（OpenAI、DeepSeek、阿里云百炼、Google AI Studio、豆包等）。当调用模型名称等于 `DEEP_MODEL_NAME` 时，系统自动切换至深度模型凭证与思考强度配置。

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `OPENAI_API_BASE` | `None`（使用 SDK 默认端点） | 否（第三方兼容端点必填） | 是 | 主 LLM OpenAI 兼容 API 基础地址（通常以 `/v1` 结尾） |
| `OPENAI_API_KEY` | `""` | **是**（启用投研必填） | 是 | 主 LLM API Key（敏感项，前端脱敏） |
| `QUICK_MODEL_NAME` | `""`（`.env.example` 示例：`gpt-4o-mini`） | **是**（启用投研必填） | 是 | 快速模型名，用于四维分析师、多空辩论、选股规划与主控调度 |
| `QUICK_REASONING_EFFORT` | `""` | 否 | 是 | 快速模型思考强度，仅允许 `low`、`medium`、`high` 或留空（非推理模型请留空） |
| `DEEP_MODEL_NAME` | `""`（`.env.example` 示例：`gpt-4o`） | 否（留空复用快速模型） | 是 | 深度模型名，用于终审裁决、组合管理、深度复盘与 Playbook 蒸馏 |
| `DEEP_API_BASE` | `None`（留空复用 `OPENAI_API_BASE`） | 否 | 是 | 深度模型独立供应商 API 地址 |
| `DEEP_API_KEY` | `""`（留空复用 `OPENAI_API_KEY`） | 否 | 是 | 深度模型独立 API Key（敏感项，前端脱敏） |
| `DEEP_REASONING_EFFORT` | `""` | 否 | 是 | 深度模型思考强度，仅允许 `low`、`medium`、`high` 或留空 |

### 4.2 数据库与默认账户

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `DATABASE_URL` | `None` | 否（启用持久化/配置保存必填） | **否** | PostgreSQL 连接串，仅由启动环境决定；敏感项 |
| `PORTFOLIO_ACCOUNT_ID` | `None` | 否 | 是 | 默认持仓账户 UUID；在未显式指定 `account_id` 时作为默认账本上下文 |

以下变量仅用于 `docker-compose.yml` 容器编排（非应用进程读取）：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `POSTGRES_IMAGE` | `pgvector/pgvector:pg17` | PostgreSQL + pgvector 镜像 |
| `POSTGRES_USER` | `finarbiter` | 数据库用户名 |
| `POSTGRES_PASSWORD` | `finarbiter` | 数据库密码 |
| `POSTGRES_DB` | `finarbiter` | 默认数据库名 |
| `POSTGRES_PORT` | `5432` | 宿主机映射端口 |

### 4.3 金融数据与资讯源

FtShare 与同花顺 Financial-API **均支持免费注册申请 API Key（无需付费）**。留空下方 API Key 也可正常运行实时投研分析（详见第 5 节零密钥降级策略）；执行历史交易日 Point-in-Time（PIT）全市场选股时必须配置 `FTSHARE_API_KEY`。

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `FTSHARE_BASE_URL` | `https://market.ft.tech/gateway/` | 否 | 是 | FtShare 结构化金融数据网关地址 |
| `FTSHARE_API_KEY` | `""` | 否（历史 PIT 全市场选股必填） | 是 | FtShare API Key（敏感项） |
| `HITHINK_FINANCE_BASE_URL` | `https://fuyao.aicubes.cn` | 否 | 是 | 同花顺 Financial-API 基础地址 |
| `HITHINK_FINANCE_API_KEY` | `""` | 否 | 是 | 同花顺 Financial-API 密钥（敏感项） |

### 4.4 通用全网扩展检索（高级选配）

内置同花顺、东财与巨潮接口已覆盖常规个股新闻、公告与 7×24 快讯；仅需补充长尾政策或产业公开网页事实时按需启用。

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `WEB_SEARCH_PROVIDER` | `""` | 否 | 是 | 检索提供方，仅支持 `baidu`、`bocha` 或留空 |
| `WEB_SEARCH_API_KEY` | `""` | 启用检索时必填 | 是 | 联网检索服务 API Key（敏感项） |
| `WEB_SEARCH_BASE_URL` | `""` | 否 | 是 | 自定义检索端点；留空时 `baidu` 默认 `https://qianfan.baidubce.com/v2/ai_search/web_search`，`bocha` 默认 `https://api.bochaai.com/v1/web-search` |

### 4.5 反思记忆 Embedding 向量检索

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `EMBEDDING_MODEL_NAME` | `""` | 否 | 是 | 向量模型名（如 `text-embedding-3-small`）；留空时自动降级为 BM25 词法与结构化评分召回 |
| `EMBEDDING_API_BASE` | `""`（留空复用 `OPENAI_API_BASE`） | 否 | 是 | Embedding 服务独立 API 地址 |
| `EMBEDDING_API_KEY` | `""`（留空复用 `OPENAI_API_KEY`） | 否 | 是 | Embedding 服务独立 API Key（敏感项） |

### 4.6 Docker 计算与绘图沙箱

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `SANDBOX_DOCKER_IMAGE` | `fin-arbiter-sandbox:latest` | 否 | 是 | 沙箱运行镜像名 |
| `SANDBOX_TIMEOUT_SECONDS` | `30`（最小 `5`） | 否 | 是 | 单次沙箱执行超时时间（秒） |
| `SANDBOX_MEMORY_LIMIT` | `512m` | 否 | 是 | 容器内存与 Swap 上限（`--memory` / `--memory-swap`） |
| `SANDBOX_CPU_LIMIT` | `1.0` | 否 | 是 | 容器 CPU 核数配额（`--cpus`） |
| `SANDBOX_PIDS_LIMIT` | `64`（最小 `16`） | 否 | 是 | 容器进程数上限（`--pids-limit`） |
| `SANDBOX_OUTPUT_DIR` | `charts/sandbox` | 否 | **否** | 沙箱生成图表宿主机持久化目录（仅启动环境决定） |

### 4.7 编排预算与 Playbook 治理

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `CONTEXT_WINDOW_TOKENS` | `128000`（最小 `4096`） | 否 | 是 | 上下文窗口 Token 预算 |
| `MAX_DISPATCH_STEPS` | `8`（最小 `1`） | 否 | 是 | 主控调度器单轮最大工具调用步数 |
| `PLAYBOOK_DISTILL_MIN_MEMORIES` | `3`（最小 `1`） | 否 | 是 | 触发 Playbook 蒸馏所需最少记忆条数 |
| `PLAYBOOK_DISTILL_MAX_MEMORIES` | `15`（最小 `1`） | 否 | 是 | 单次 Playbook 蒸馏最多消费的记忆条数 |
| `PLAYBOOK_MAX_ACTIVE_RULES` | `8`（最小 `1`） | 否 | 是 | 单个行情体制桶（`ALL` / `BULLISH` / `NEUTRAL` / `BEARISH`）独立生效的 Playbook 准则上限（注：`.env.example` 注释示例为 `15`，代码默认值为 `8`） |
| `PLAYBOOK_PROMPT_MAX_CHARS` | `1600`（最小 `200`） | 否 | 是 | 注入 Prompt 的 Playbook 文本最大字符数（注：`.env.example` 注释示例为 `1200`，代码默认值为 `1600`） |

### 4.8 Langfuse LLM 链路可观测性

| 变量名 | 默认值 | 是否必填 | 支持热更新 | 说明 |
| --- | --- | --- | --- | --- |
| `LANGFUSE_PUBLIC_KEY` | `""` | 否 | 是 | Langfuse 公钥（须与私钥同时填写才启用） |
| `LANGFUSE_SECRET_KEY` | `""` | 否 | 是 | Langfuse 私钥（敏感项） |
| `LANGFUSE_HOST` | `""`（未填走 Langfuse Cloud `https://cloud.langfuse.com`） | 否 | 是 | Langfuse 服务地址；兼容环境变量别名 `LANGFUSE_BASE_URL` |

> 说明：Langfuse 未配置时零开销；初始化失败或上报异常时静默降级，不阻断主研究链路。任务结束时通过后台守护线程异步 flush，应用停机时自动执行 shutdown/flush。

---

## 5. 数据源分层与零密钥降级策略

系统通过 `GET /health` 暴露当前运行的数据源模式（`data_mode`）：
- `ftshare+hithink`：同时启用 FtShare 与同花顺主源。
- `ftshare+akshare_fallback`：启用 FtShare，资讯与异动归因侧走 AkShare 免费源。
- `hithink+akshare_fallback`：启用同花顺，行情与三表估值走 AkShare + 腾讯免费源。
- `akshare_fallback`：完全零密钥模式，所有常规数据均走免费兜底链路。

各数据维度的实际降级路径如下：

| 数据维度 | 主源（已配置对应 Key） | 零密钥 / 异常降级链路 | 历史 PIT 截断与缓存说明 |
| --- | --- | --- | --- |
| 个股日 K 线 | FtShare (`stock-candlesticks`) | 腾讯财经纯 JSON 接口 -> AkShare 新浪日 K (`stock_zh_a_daily`) | 支持按 `as_of_date` 截断 |
| 实时全市场选股快照 | FtShare（行情 + 估值 + 停牌标记） | AkShare 东财全市场快照 (`stock_zh_a_spot_em`) -> 新浪快照 (`stock_zh_a_spot`) | 降级快照内存缓存 300s；行业板块成分股缓存 600s；市场广度补充涨停池/同花顺行业资金流/上交所两融（300s 缓存） |
| **历史交易日 PIT 选股** | FtShare（并支持写入本地 `cache/ftshare_snapshots/` 磁盘缓存） | **不降级**（明确报错，不以实时快照替代历史横截面） | 必须配置 `FTSHARE_API_KEY` |
| 基本面三表与估值 | FtShare（三大合并报表 + 5 年估值 + 分红）+ 同花顺预计算财务指标 | AkShare 并发拉取同花顺三表摘要/资产负债表/利润表 + 东财 5 年估值 + 新浪分红 | 按 `as_of_date` 与法定披露窗口过滤，避免未来函数 |
| 个股资金流 | FtShare（东财口径 -> 同花顺口径） | 新浪历史资金流 JSON -> AkShare 东财个股资金流 (`stock_individual_fund_flow`) | 支持按 `as_of_date` 截断 |
| 龙虎榜与人气排名 | FtShare（席位明细/机构北向净额 + 人气排名） | 仅实时场景降级：AkShare 近 1 月龙虎榜统计（600s 缓存）、东财 Top100 人气榜（300s 缓存） | 历史日期无 FtShare 时返回空，不阻断分析 |
| 个股两融明细 | FtShare (`margin-trading-details`) | 无降级（返回空，不阻断分析） | 仅 FtShare 提供 |
| 个股新闻 | 同花顺 (`timeline-list`) | AkShare 东财个股新闻 (`stock_news_em`) | 实时资讯 |
| 官方公告 | 同花顺 (`notice/list`) -> FtShare | AkShare 巨潮资讯 (`stock_zh_a_disclosure_report_cninfo`) 顺序补齐去重 | 支持按 `as_of_date` 回溯近 30 日严格截断 |
| 异动归因与热门深度专题 | 同花顺 (`anomaly/analysis`、`topic/hot-list`) | 无降级（返回空，不阻断分析） | 同花顺专属增强能力 |
| 外盘核心基准指数 | FtShare（纳斯达克/标普500/道琼斯/恒生/日经225） | AkShare 新浪美股/港股指数（纳斯达克/标普500/道琼斯/恒生） | 300s 缓存，支持按 `as_of_date` 截断 |
| 7×24 全球财经快讯 | 零密钥四源容错：财联社 -> 同花顺 -> 东财快讯 -> 新浪 7×24 | 依次回退直至命中 | 300s 缓存 |
| 通用全网扩展检索 | `WEB_SEARCH_PROVIDER`（`baidu` / `bocha`） | 未配置时不启用 | 支持起止时间窗与严格 PIT 过滤（缺日期结果在历史模式下剔除） |

---

## 6. 运行时配置持久化与 Web 初始化引导

### 6.1 优先级与热生效机制

`src/fin_arbiter/core/config.py` 采用三层配置解析顺序：

```text
数据库运行时配置 (app_settings)  >  环境变量 (.env / 系统 env)  >  代码默认值
```

- 每次通过 `PUT /api/v1/settings` 更新配置后，后端会持久化至 PostgreSQL `app_settings` 表，立即刷新内存覆盖层并递增配置版本号 `version`。
- 同时触发所有通过 `register_settings_listener()` 注册的监听器（当前包括 `ftshare_client.clear_cache`、`hithink_client.clear_cache`、`reset_langfuse_client` 以及 `src/fin_arbiter/api/routes/dispatch.py` 注册的 `get_dispatcher.cache_clear`），确保新密钥、新端点与调度器实例无需重启进程即可生效。
- `DATABASE_URL` 与 `SANDBOX_OUTPUT_DIR` 标记为 `editable=False`，仅在进程启动时从环境变量读取，不支持运行时覆盖。

### 6.2 Settings API 与脱敏规则

相关接口定义于 `src/fin_arbiter/api/routes/settings.py`（挂载前缀 `/api/v1/settings`）：

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/v1/settings` | 返回配置版本号 `version`、`db_configured`、`needs_onboarding`、各可编辑配置项的脱敏值与来源（`db` / `env` / `default`），以及 7 个功能模块就绪状态（`llm`、`market_data`、`financial_data`、`web_search`、`embedding`、`sandbox`、`langfuse`） |
| `PUT /api/v1/settings` | 校验并持久化配置键值对至 `app_settings` 表并立即热刷新；未连接数据库返回 `503`，非法键名或越界值返回 `422` |
| `POST /api/v1/settings/test` | 并发探测指定模块（或全量 9 个目标：`llm_quick`、`llm_deep`、`ftshare`、`hithink`、`free_sources`、`web_search`、`embedding`、`sandbox`、`langfuse`）；支持传入 `overrides` 对未保存表单值进行保存前预检，LLM 探测采用流式请求测量首字延迟（`ttft_ms`） |

敏感密钥脱敏与写入保护规则：
- **读取脱敏**：空字符串返回 `""`；长度 `<= 8` 的密钥统一显示为 `"****"`；长度 `> 8` 显示为 `前4位****后4位`。
- **防覆盖保护**：提交 `PUT /api/v1/settings` 或 `POST /api/v1/settings/test` 时，若敏感字段传入当前密钥对应的脱敏掩码或 `"****"`，服务端自动识别并保留原值，不会把真实密钥覆盖为掩码。
- **恢复回退**：某字段传入 `null`（整数项传空字符串同样生效）时，会删除该键在 `app_settings` 中的覆盖记录，恢复使用环境变量或代码默认值。

### 6.3 Web 初始化引导流程

当 `OPENAI_API_KEY` 或 `QUICK_MODEL_NAME` 任一未配置时，`GET /api/v1/settings` 返回 `needs_onboarding: true`。

前端应用壳层（`web/src/components/AppShell.tsx`）在用户访问非 `/settings` 页面时自动弹出配置引导弹窗（`web/src/features/settings/OnboardingModal.tsx`）：
- 支持填写任意 OpenAI 兼容 API 地址（留空默认 OpenAI）与 API Key，并支持点击「拉取模型」自动获取端点可用模型列表（或手动填写模型名）。
- 填写 API 地址、API Key 与模型名后，可直接点击 **测速**（调用 `POST /api/v1/settings/test`，目标 `llm_quick`）验证连通性与首字延迟。
- 数据库已连接时点击 **保存** 即可持久化并热生效；点击 **更多设置** 可进入 `/settings` 页面配置数据源、Embedding、沙箱与 Langfuse。

---

## 7. 代码执行沙箱镜像构建与启用

### 7.1 构建沙箱镜像

量化计算与自定义绘图工具通过轻量 Docker 容器隔离执行，Dockerfile 位于 `docker/sandbox.Dockerfile`：
- 基础镜像默认为 `python:3.12-slim`（支持通过 `BASE_IMAGE` 构建参数替换）。
- 预装中文字体 `fonts-wqy-zenhei`（用于 Matplotlib 中文绘图渲染）及 `numpy`、`pandas`、`matplotlib`、`scipy`。
- 使用非 root 用户 `sandbox`（UID `1000`）运行，默认工作目录 `/output`。

在仓库根目录执行构建：

```bash
# 标准构建
docker build -f docker/sandbox.Dockerfile -t fin-arbiter-sandbox:latest .

# 可选：指定国内 APT 与 PyPI 镜像源加速构建
docker build -f docker/sandbox.Dockerfile \
  --build-arg APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  -t fin-arbiter-sandbox:latest .
```

### 7.2 隔离约束与输入输出契约

`src/fin_arbiter/research/sandbox.py` 在运行沙箱脚本时施加以下安全与资源限制：
- **一次性隔离容器**：`--rm`、`--network none`（完全断网）、`--read-only`（只读根文件系统）、`--cap-drop ALL`、`--security-opt no-new-privileges:true`、`--tmpfs /tmp:rw,noexec,nosuid,size=64m`、`python -I`。
- **资源与超时控制**：受 `SANDBOX_MEMORY_LIMIT`（同时限制 `--memory` 与 `--memory-swap`）、`SANDBOX_CPU_LIMIT`、`SANDBOX_PIDS_LIMIT` 与 `SANDBOX_TIMEOUT_SECONDS` 约束；超时后自动执行 `docker rm -f` 强杀容器。
- **最小化宿主机环境透传**：仅向 `docker` CLI 传递白名单系统变量（`PATH`、`DOCKER_*`、`HOME` 等），不透传 `.env` 中的 API Key 与数据库凭据。
- **数据挂载与产物回收**：
  - 宿主机预置股票日 K CSV（单次最多 5 只标的）、基本面 JSON、自定义数据集（总上限 2MB）与 `/data/manifest.json`，以只读方式挂载至 `/data:ro`。
  - 容器将计算输出写入 `/output:rw`，执行结束后回收 `result.json`（上限 64KB）及最多 5 张 `.png` / `.svg` 图表（单张上限 5MB），并持久化至 `SANDBOX_OUTPUT_DIR`（默认 `charts/sandbox`）。

构建完成后，可通过 `POST /api/v1/settings/test`（`{"targets": ["sandbox"]}`）或在 Web `/settings` 页面点击自检验证沙箱状态。

---

## 8. 常用开发命令

### 8.1 后端测试与代码检查

`pyproject.toml` 已配置 `pytest`（`asyncio_mode = "auto"`、`testpaths = ["tests"]`、`pythonpath = ["src"]`）与 `ruff`（`line-length = 100`、`target-version = "py312"`、忽略 `BLE001`）：

```bash
# 运行全部后端单元与集成测试
uv run pytest

# 运行指定测试文件
uv run pytest tests/test_arbiter.py

# 代码规范检查
uv run ruff check .

# 格式检查
uv run ruff format --check .
```

### 8.2 前端构建与预览

```bash
cd web

# TypeScript 类型检查与生产包构建（tsc -b && vite build）
pnpm build

# 本地预览生产构建产物
pnpm preview
```

---

## 9. 常见故障排查

### 9.1 数据库连接失败或接口返回 503

- **现象**：访问 `/api/v1/settings` 保存配置、投研档案、持仓账本或回测接口时返回 `HTTP 503`（`数据库连接未配置` 或 `数据库服务不可用`）。
- **排查步骤**：
  1. 确认 `.env` 中已设置 `DATABASE_URL`（注意 `.env.example` 未默认包含该项，需手动添加）。
  2. 执行 `docker compose ps` 检查 `fin-arbiter-postgres` 容器是否处于 `healthy` 状态。
  3. 检查 `5432` 端口是否被本机其他 PostgreSQL 实例占用；若占用，可在 `.env` 中修改 `POSTGRES_PORT` 并同步更新 `DATABASE_URL`。
  4. 确认连接串中的用户名、密码、库名与 `docker-compose.yml` 一致（默认均为 `finarbiter`）。

### 9.2 无密钥数据源降级与历史选股报错

- **现象 1**：执行带历史交易日的选股时报错 `未配置 FTSHARE_API_KEY，无法获取历史交易日的全市场 PIT 行情快照`。
  - **原因**：历史横截面 PIT 选股要求严格还原历史时点数据，不以免费实时快照替代。配置 `FTSHARE_API_KEY` 后即可使用。
- **现象 2**：免费行情/资讯请求偶发超时或空结果。
  - **排查**：
    - 在 `/settings` 页面或 `POST /api/v1/settings/test` 执行 `free_sources` 自检，确认本机可直连腾讯行情与新浪行情。
    - 东财、同花顺等免费公共源在交易时段可能触发频控，系统已内置新浪/腾讯双源回退与 300s–600s TTL 缓存，可稍后重试或配置 FtShare / 同花顺 Key 提升稳定性。

### 9.3 LLM 模型端点连通失败或参数报错

- **现象 1**：海外 LLM 端点（如 OpenAI / Google AI Studio）连接超时，而本机已开启 HTTP 代理。
  - **原因**：`config.py` 默认设置了 `NO_PROXY=*` 以确保国内金融接口直连，这会导致 `requests` / `httpx` 对海外端点也绕过代理。
  - **解决**：在启动环境或 `.env` 中显式设置精细化的 `NO_PROXY`（仅排除本地与国内金融域名，如 `127.0.0.1,localhost,.gtimg.cn,.sinajs.cn,.sina.com.cn,.eastmoney.com,.10jqka.com.cn,.ft.tech,.aicubes.cn`），覆盖默认 `*`。
- **现象 2**：调用 LLM 报参数不支持 `reasoning_effort`（HTTP 400）。
  - **原因**：对不支持思考强度参数的非推理模型配置了 `QUICK_REASONING_EFFORT` 或 `DEEP_REASONING_EFFORT`。
  - **解决**：将对应环境变量置空（或通过 `/settings` 清除）。
- **现象 3**：配置了 `DEEP_API_BASE` / `DEEP_API_KEY` 但未生效。
  - **原因**：深度模型独立端点仅在配置了 `DEEP_MODEL_NAME` 且实际调用该深度模型时启用；未设置 `DEEP_MODEL_NAME` 时默认全部走快速模型及主端点。

### 9.4 Docker 计算沙箱不可用或 OOM

- **现象 1**：沙箱状态提示 `Docker 服务未启动` 或 `未找到沙箱镜像`。
  - **解决**：确认 Docker Desktop / `dockerd` 已运行，并执行 `docker build -f docker/sandbox.Dockerfile -t fin-arbiter-sandbox:latest .` 构建本地镜像。
- **现象 2**：沙箱执行返回 `exit code 137`（容器因内存超限被终止）或 `TIMEOUT`。
  - **解决**：适当调高 `SANDBOX_MEMORY_LIMIT`（如 `1g`）或 `SANDBOX_TIMEOUT_SECONDS`（如 `60`），可通过 `/settings` 热更新立即生效。

### 9.5 Embedding 或 Langfuse 未生效

- **Embedding**：仅当 `EMBEDDING_MODEL_NAME` 非空且存在有效密钥（`EMBEDDING_API_KEY` 或回退 `OPENAI_API_KEY`）时启用向量检索；未配置时自动以 BM25 词法与结构化评分召回，不影响主流程。
- **Langfuse**：必须同时配置 `LANGFUSE_PUBLIC_KEY` 与 `LANGFUSE_SECRET_KEY` 才会开启链路追踪；自托管部署时请通过 `LANGFUSE_HOST`（或 `LANGFUSE_BASE_URL`）指向实际实例地址，并使用 `POST /api/v1/settings/test`（`targets: ["langfuse"]`）验证凭据。
