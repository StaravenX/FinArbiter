<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg" />
    <img alt="FinArbiter — Multi-Agent AI Equity Research & Investment Arbitration" src="assets/banner-light.svg" width="100%" />
  </picture>

  <p><strong>面向 A 股市场的多智能体金融投研与决策仲裁系统</strong></p>

  <p>
    <a href="https://github.com/StaravenX/FinArbiter/actions/workflows/ci.yml"><img src="https://github.com/StaravenX/FinArbiter/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?logo=python&logoColor=white" alt="Python >=3.12" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/FastAPI-%3E%3D0.115-009688?logo=fastapi&logoColor=white" alt="FastAPI" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/LangGraph-%3E%3D1.0-1C3C3C?logo=langgraph&logoColor=white" alt="LangGraph" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/LangChain-%3E%3D1.4-1C3C3C?logo=langchain&logoColor=white" alt="LangChain" /></a>
    <a href="docker-compose.yml"><img src="https://img.shields.io/badge/PostgreSQL_17-pgvector-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL 17 + pgvector" /></a>
    <a href="web/package.json"><img src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black" alt="React 19" /></a>
    <a href="web/package.json"><img src="https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white" alt="TypeScript 5.7" /></a>
    <a href="Dockerfile"><img src="https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white" alt="Docker Ready" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0" /></a>
  </p>

  <p>
    <a href="#功能简介">功能简介</a> ·
    <a href="#界面预览">界面预览</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#消融评测">消融评测</a> ·
    <a href="#系统架构概览">系统架构</a> ·
    <a href="#专题文档导航">专题文档</a>
  </p>
</div>

> **免责声明**：本项目仅用于金融投研辅助、多智能体编排与工程研究，不构成任何投资建议、收益承诺或交易依据。模型输出与历史回测结果均受限于数据覆盖与假设条件，使用者须自行承担判断与交易风险。

---

## 功能简介

- **用多角色交叉质询替代单次泛泛点评**：输入任意 A 股标的，系统并发拉取基本面、技术面、资金情绪与消息舆情数据，经多空两轮对抗辩论与终审风控测算，输出结构化评级、建仓参考区间、止损/目标价及可追溯依据。
- **按当前市场环境自动筛选候选标的**：结合大盘趋势、市场广度与增量资金状态，动态规划因子权重并执行全市场初筛与趋势复筛；候选过少时自动放宽条件，自适应不同市场风格。
- **结合真实持仓给出可执行仓位方案**：内置复式持仓账本（支持真实、模拟与回测账户），裁决后自动核验可用现金、已有持仓、单票与总仓位上限；多标的场景下交由组合管理师统一配权。
- **让系统从历史对错中沉淀交易纪律**：已归档决策会按交易日窗口自动结算盈亏并经门控生成结构化复盘，后续按市场体制召回相似历史案例，并将跨样本共性规律蒸馏为版本化交易准则（Playbook）。
- **在一个控制台完成对话、算数据、回测与留档**：通过 React Web 控制台用自然语言调度选股、仲裁、回测或可选 Docker Python 计算绘图沙箱，实时查看 SSE 推理轨迹，所有研报与操作完整归档。

---

## 界面预览

> 控制台涵盖 **投研工作台（含执行轨迹与上下文窗口仪表）**、**单股裁决报告与多空辩论视图**、**持仓账本与多基准回测中心**、**记忆复盘与 Playbook 准则**、**投研档案** 与 **系统设置** 六大功能区。

<table>
  <tr>
    <th width="50%" align="center">投研工作台与规则引用</th>
    <th width="50%" align="center">单股裁决报告与执行区间</th>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/preview-workbench.png" alt="投研工作台与规则引用" width="100%" /></td>
    <td width="50%" align="center"><img src="assets/preview-report.png" alt="单股裁决报告与执行区间" width="100%" /></td>
  </tr>
  <tr>
    <th width="50%" align="center">策略回测中心（6 臂净值对比）</th>
    <th width="50%" align="center">记忆复盘与 Playbook 投资准则</th>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/preview-backtest.png" alt="策略回测中心" width="100%" /></td>
    <td width="50%" align="center"><img src="assets/preview-memory-playbook.png" alt="记忆复盘与 Playbook 投资准则" width="100%" /></td>
  </tr>
</table>

---

## 快速开始

### 最小配置 vs 进阶配置能力对照

FinArbiter 内置数据源与检索降级策略，**仅配置一个 OpenAI 兼容 LLM Key 即可运行完整实时研判**：

| 配置档位 | 所需配置 | 解锁能力 |
| --- | --- | --- |
| **最小零密钥模式（推荐上手）** | 仅 OpenAI 兼容 `OPENAI_API_KEY`（一键启动已自动配置数据库，其余留空） | Web 控制台、对话调度、**实时全市场选股**、单股四维分析与多空仲裁（行情/财务/资金/舆情自动降级至 AkShare + 腾讯/新浪免费源）、持仓账本、BM25 词法记忆与 Playbook |
| **专业数据增强** | 追加 `FTSHARE_API_KEY` 和/或 `HITHINK_FINANCE_API_KEY`（**两者均支持免费申请 Key，无需付费**） | **FtShare**：更稳定的全维度行情与财报，以及**历史 PIT 全市场选股与完整历史回测**（实时选股免费源可用）；**同花顺**：核心增强**新闻、公告与盘中/盘后异动归因** |
| **向量记忆增强** | 追加 `EMBEDDING_MODEL_NAME`（及可选独立端点） | 启用向量 + BM25 + RRF 混合记忆召回（PostgreSQL 模式走 `pgvector` 向量索引；免 Docker 的 SQLite 模式自动走本地余弦检索） |
| **工具与可观测扩展** | Docker 沙箱镜像、`WEB_SEARCH_PROVIDER`、`LANGFUSE_*` | 隔离环境 Python 数值计算与绘图、全网信息检索、Langfuse LLM 链路追踪与 Token 审计 |

### 方式一：Docker 一键启动（推荐，零环境依赖）

```bash
curl -fsSLO https://raw.githubusercontent.com/StaravenX/FinArbiter/main/docker-compose.yml
docker compose up -d
```

镜像已预构建并随容器自动建表，数据持久化于 Docker Named Volumes（无需手动准备 `.env` 或 `schema.sql`）。启动后打开 `http://127.0.0.1:8000`，在首次引导弹窗中填入任意 OpenAI 兼容 API 地址与 API Key（支持自动拉取可用模型列表与测速）即可使用。

### 方式二：免 Docker 本地启动（内置 SQLite）

```bash
git clone https://github.com/StaravenX/FinArbiter.git && cd FinArbiter
# Windows（或双击 scripts/quick-start.bat）：.\scripts\quick-start.ps1
# macOS / Linux：bash scripts/quick-start.sh
```

脚本自动按需准备 `uv`（管理 `Python >= 3.12`）与本地便携版 `Node.js 22`（解压至 `.tools/node/`，不污染全局环境）、构建前端并落盘至 `data/finarbiter.db`（支持完整账本、归档、记忆与本地余弦检索），就绪后访问 `http://127.0.0.1:8000`。

### 方式三：开发者热重载模式

```bash
# 克隆后安装前后端依赖
uv sync --extra dev && (cd web && pnpm install) && cp .env.example .env

# Windows 开发一键启动（PostgreSQL + 后端 8000 + Vite 5173）
.\scripts\start-dev.ps1

# macOS / Linux 手动热重载
docker compose up -d postgres                                              # 可选 PG
uv run uvicorn fin_arbiter.api.app:app --host 127.0.0.1 --port 8000 --reload
cd web && pnpm dev --host 127.0.0.1 --port 5173

# 本地源码构建 Docker 镜像
docker build -t ghcr.io/staravenx/finarbiter:latest . && docker compose up -d
```

### 首次使用参考

- **单次耗时与 Token 预期**：轻量行情与指标问答仅需数秒、数千 Token；执行一次**单股完整四维分析 + 两轮多空辩论 + 终审仲裁**，以 `deepseek-v4.1-flash-1214` 基准实测为例，约耗时 **1.5–2 分钟**、消耗 **8 万–12 万 Token**（受标的资讯篇幅与模型思考链长度影响）。
- **启动后可直接尝试的指令**：
  - 单股仲裁：`完整分析 600519，给出多空观点、建仓区间、止损位和仓位建议`
  - 市场选股：`结合当前市场环境，筛选 5 只偏质量防御、流动性较好的候选标的`
  - 持仓决策：`查看当前模拟账户持仓和可用现金，评估现在适不适合加仓宁德时代`

更多环境变量、沙箱镜像构建与排查说明见 [部署与配置指南](docs/deployment-and-config.md)。

---

## 消融评测

仓库在 [`docs/benchmarks/2026-04-01_2026-09-30/`](docs/benchmarks/2026-04-01_2026-09-30/) 保留了一组 6 臂消融实验完整记录。

### 实验条件

- **区间与资金约束**：真实交易日 `2026-04-01` 至 `2026-09-30`（125 交易日、25 次调仓），初始资金 `¥1,000,000`，最多持仓 `5` 只、单票上限 `30%`，行情采用前复权（`qfq`），**严格限价撮合**（与单股报告给出的建议建仓区间完全一致，不附加市价首仓）。
- **PIT 防泄露口径**：数据按公告日截断防未来函数、历史当日截面选股防幸存者偏差；送入模型前将标的代码脱敏为 `STKxxx`、日期平移 `-4` 年（对外呈现为 `2022` 年）并屏蔽自由文本新闻，阻断训练记忆穿越。
- **统一模型与公平对照**：全部 5 个策略臂统一复用同一套动态选股 Planner 产出的每周 3–5 只候选池，实现严格同池单变量消融（`纯选股 → +单LLM → +四维分析师 → +多空辩论 → +反思与Playbook`）；LLM 环节统一使用 `deepseek-v4.1-flash-1214` 与向量缓存 + BM25 混合检索，`baseline_b_analysts_only`、`full_memory_off`、`full_memory_on` 共用约 ~4.90M Token 的共享四维分析师缓存。
- **分期边界与统计口径**：实验分为 **P1 影子预热期**（`04-01` 至 `06-30`，`full_memory_on` 仅积累记忆与演进 Playbook、不注入）与 **P2 记忆验证期**（`07-01` 信号日起正式注入，次交易日 `07-02` 净值开始分叉）。统计检验基于 124 个日收益率（20,000 次置换检验结果一致：`full_memory_on` 相对单 LLM 双尾 `p=0.0863` / 置换 `p=0.0827`，相对纯选股基线 `p=0.0920`；受半年样本窗长度所限，均未达双尾 `0.05` 显著门槛）。

### 实验过程

每 5 个交易日执行一轮完整周频调仓闭环：

1. **历史记忆结算与演进**（仅 `full_memory_on`）：信号日盘前结算已到期决策记忆，经门控生成深度复盘并按需触发 Playbook 蒸馏与熔断；
2. **体制感知与 PIT 选股**：计算信号日全市场状态简报（趋势/广度/资金），动态 Planner 设定因子权重筛选 3–5 只候选股（全部策略臂共享同一候选池，`quant_only` 跳过单股 AI 研判直接等权买入）；
3. **脱敏采掘与共享初审**：对候选股及各臂已有持仓拉取公告日截断事实并脱敏，由共享四维分析师并发输出客观研报；
4. **分臂裁决与组合配权**：各 LLM 臂按各自架构独立裁决，再经组合管理师统一设定总仓位与单票权重并通过确定性风控校验；
5. **次日 T+1 撮合与盯市**：次交易日严格按终审裁决给出的限价区间挂单、遵循涨跌停拒单与 A 股税费规则在真实行情上撮合；非调仓日逐日盯市并仅执行盘中止损防线，止盈与减仓节奏由周度调仓重估决定。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-equity-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-equity-light.svg" />
    <img alt="6 臂消融回测净值曲线（2026-04-01 至 2026-09-30）" src="assets/benchmark-equity-light.svg" width="100%" />
  </picture>
</p>

| 实验臂 | 架构设置 | 总收益率 | 超额 (vs 沪深300) | 最大回撤 | 夏普 | vs 单LLM (双尾 p) | 平仓胜率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `csi300` | 沪深 300 基准 | -3.72% | 0.00% | -14.21% | — | — | — |
| `quant_only`\* | 纯选股基线（等权） | -19.57% | -15.84% | -28.24% | -1.32 | — | 40.4% |
| `baseline_a_single_llm` | 单 LLM 直接决策 | -1.07% | +2.65% | -11.16% | -0.12 | 对照基线 | 54.0% |
| `baseline_b_analysts_only` | 四维分析师 → 直接终审 | +1.23% | +4.96% | -13.34% | 0.13 | 0.8049 | 52.1% |
| `full_memory_off` | 四维 + 两轮多空辩论 + 终审 | +14.40% | +18.12% | -11.74% | 1.24 | 0.1014 | 65.0% |
| `full_memory_on` | 完整架构 + 反思记忆与 Playbook | **+14.70%** | **+18.43%** | -11.74% | **1.25** | 0.0863 | **77.1%** |

> \* `quant_only` 直接复用同套选股打分结果，跳过单股 AI 分析、多空辩论与组合管理师，每周等权买入 Top 候选（单票 20%、最多 5 只，固定 `-8%` 止损 / `+15%` 止盈，跌出候选池自动轮换），用于隔离验证选股漏斗本身的收益与后端多智能体研判的净增量。

- **同池消融呈严格单调递升，超额主要来自后端研判与多空对抗**：在同一套选股池上，不经单股研判直接等权买入录得 `-19.57%`（夏普 `-1.32`），说明超额并非来自“选股池躺赢”；逐层叠加单 LLM（`-1.07%`）→ 四维分析师（`+1.23%`）→ 两轮多空辩论（`+14.40%`，建仓指令从 53 次压至 19–25 次、夏普跃升至 `1.24–1.25`，年化 Alpha `+32.22%~+32.60%` / Beta `0.39–0.42`），收益与风险调整表现严格单调改善。
- **记忆演进呈现初步风控与胜率信号，但当前窗口检验力有限**：P2 验证期（07–09，13 周中有 10 周为熊市/震荡）全程生效的 3 条 `ALL` 通用风控准则帮助 `full_memory_on` 规避了多笔尾部亏损单，平仓胜率由 `65.0%` 提升至 `77.1%`（P2 期间 `13 胜 0 负 / 100.0%` vs `12 胜 6 负 / 66.7%`）、后半程指令 5 日胜率达 `100.0%`。但受限于 P2 仅 3 个月且以低仓位熊市为主（两臂有效买入仅 5–11 次），叠加 P1 牛市预热期攒出的 5 条牛市规则在 P2 多数时间未能触发、以及单只重仓持仓止损放宽回吐的对冲效应，P2 净值差（`-1.77%` vs `-2.03%`，`p = 0.9210`）统计检验力不足，自进化的长期超额收益仍需跨完整牛熊周期或实盘持续验证。
- **代价与局限**：完整链路独立层 Token（~12.73M–12.74M）约为单 LLM（~2.00M）的 6 倍，适合中低频深度研究；单半年窗口样本有限且离线屏蔽自由文本新闻，历史模拟不代表未来表现。

**完整产物与方法论**：[消融评测报告](docs/benchmarks/2026-04-01_2026-09-30/report.md) · [决策与成交明细 (`summary.json`)](docs/benchmarks/2026-04-01_2026-09-30/summary.json) · [逐日净值 (`equity_curves.csv`)](docs/benchmarks/2026-04-01_2026-09-30/equity_curves.csv) · [Playbook 准则 (`playbook_rules.json`)](docs/benchmarks/2026-04-01_2026-09-30/playbook_rules.json) · [评测方法与复现](docs/evaluation-and-benchmarks.md)

---

## 系统架构概览

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="FinArbiter 系统架构图" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

更完整的节点状态流转、工具编排与并发设计请参阅 [系统架构与核心工作流](docs/architecture.md)。

---

## 核心工程设计亮点

- **动态初筛降本、多 Agent 协作与确定性风控护栏**：主控调度 Agent 统一编排全市场低成本动态选股、四维并发深研、两轮多空对抗与组合配权，并通过 `SessionFactStore` 在跨轮对话与角色间复用结构化事实，消除重复拉取与口径漂移；终审后由确定性代码层结合复式账本硬校验现金、仓位与价格逻辑，不将资金安全交由模型自由发挥。
- **上下文预算装配、保序前缀缓存与两步 Compaction**：`ContextAssembler` 将物理槽位顺序与裁剪优先级解耦——静态规则与核心事实前置对齐服务端 KV-Cache 前缀（第二轮辩论实测缓存命中率 `98.74%`），动态轮次指令置后；多轮长会话采用两步压缩（先折叠历史工具大载荷，超阈值再增量结构化摘要），16 轮对话累计省输入 Token `71.53%` 且关键事实零丢失。
- **双层自进化记忆架构（情景复盘 + 程序性准则）**：构建“情景层 + 规则层”两层演进闭环——**情景反思层**在归档决策到期结算后经门控过滤低信息噪声生成可追溯案例，并通过向量（`pgvector` / SQLite 余弦）+ BM25 + RRF 混合检索按需召回相似历史；**程序性 Playbook 层**定期从跨标的复盘中蒸馏可复用交易纪律，按市场体制独立分桶防止休眠体制规则被挤出，并结合显式引用实现精准归因回写与负反馈自动熔断。
- **异步任务运行时、SSE 游标续传与隔离计算沙箱**：长耗时 Agent 调度交由后台 `TaskManager` 执行并持久化细粒度节点轨迹，前端通过 SSE `Last-Event-ID` 断线无损续传，配合 LangGraph Checkpointer 自动修复中断遗留工具调用；数值计算与绘图在断网只读容器（或受限本地子进程）沙箱中执行并直接内联渲染至对话流。

### 工程性能与技术基准摘要

除策略效果消融外，仓库还提供可复现的技术性能基准套件（[`eval/tech_bench.py`](eval/tech_bench.py)）与前缀稳定性回归单测（[`tests/core/test_prompt_cache_prefix.py`](tests/core/test_prompt_cache_prefix.py)），核心实测摘要如下：

| 评测维度 | 核心实测数据 |
| --- | --- |
| **Schema 一次通过率与分位数耗时**（1,272 份缓存聚合） | 四维分析师 `100.0%`（P50 `30.3s` / P95 `41.3s`）、多空辩论 `100.0%`、终审裁判 `99.66%`（P50 `20.1s` / P95 `48.3s`）、组合管理师 `92.96%`（P50 `39.3s` / P95 `89.4s`） |
| **动态槽位 Prompt Cache A/B**（`deepseek-v4.1-flash-1214` 实测） | 保序稳定前缀在第二轮辩论（R2）的缓存命中率达 **`98.74%`**（3,776 / 3,824），朴素动态前置拼接为 **`0.0%`**（净增益 `+98.74%`） |
| **多轮两步 Compaction**（16 轮多工具对话） | 关闭时第 4 轮溢出；开启后 16 轮累计省输入 Token **`71.53%`**（第 16 轮单轮省 `83.49%`），标的代码、价格、评级等核心事实保留率 **`100.0%`** |
| **跨工具复用与 4 路并发** | 同一标的“先两维分析、再完整仲裁”连续对话中，`SessionFactStore` 减少分析师调用 `33.33%`、估算 Token `33.58%`；四维分析师 4 路并发实测加速 **`2.90x`–`3.14x`**；实时数据 IO 并发耗时：专业主源 `14.40s`（`2.52x`）/ 零密钥降级 `4.62s`（`2.33x`） |
| **异步 SSE 与记忆检索扩展性** | SSE 首事件延迟（TTFE）P50 **`283.3ms`** / P95 `386.5ms`，`Last-Event-ID` 断线续传零丢零重；进程内 BM25 词法检索在 `1k` 条为 `305ms`，`10k` 条升至 `4.10s`（已标注为万级以上扩展瓶颈） |

完整技术基准报告、分位数明细与已知瓶颈分析请参阅 [技术性能基准报告](docs/benchmarks/tech_benchmarks/report.md)（原始数据见 [`summary.json`](docs/benchmarks/tech_benchmarks/summary.json)）及 [评测框架与基准测试报告](docs/evaluation-and-benchmarks.md#三技术性能与工程基准评测p0p1)。

---

## 技术栈、目录结构与文档导航

### 技术栈

| 层级 | 主要技术与版本要求 |
| --- | --- |
| 后端运行时 | Python `>= 3.12`、FastAPI `>= 0.115.0`、Uvicorn `>= 0.32.0`、Pydantic `>= 2.10.0` |
| 智能体编排 | LangGraph `>= 1.0.0`、LangChain `>= 1.4.8`、LangChain OpenAI `>= 1.7.3` |
| 数据与持久化 | PostgreSQL 17 + `pgvector`（Docker 全栈默认）或本地 SQLite（免 Docker 单机模式，支持本地余弦检索）、SQLAlchemy `2.0.x`、`psycopg` v3 |
| 金融数据与检索 | AkShare `>= 1.15.0`、pandas `>= 2.2.0`、`rank-bm25`、`jieba`、`tiktoken` |
| Web 前端 | React 19、TypeScript `~5.7`、Vite 6、Tailwind CSS 4、TanStack Query 5、React Router 7、ECharts 5 |
| 可选扩展 | Docker（Python 沙箱）、Langfuse `>= 3.0.0`（LLM 链路追踪） |

<details>
<summary><strong>展开查看仓库目录结构</strong></summary>

```text
FinArbiter/
├── src/fin_arbiter/
│   ├── agent/          # 对话式主控调度器、工具集、会话上下文与两步压缩中间件
│   ├── api/            # FastAPI 应用入口、DTO 与 10 组 v1 REST/SSE 路由
│   ├── backtest/       # PIT 数据冻结、事件驱动回测引擎、交易撮合与绩效指标
│   ├── core/           # 动态配置、数据库管理、快/慢 LLM 路由、Token 预算与 Langfuse 追踪
│   ├── memory/         # 观察结算、门控复盘生成、混合检索引擎与 Playbook 蒸馏
│   ├── records/        # 持仓账户、复式交易账本、执行约束与投研档案持久化
│   ├── research/       # LangGraph 仲裁流水线、四维分析师、多空辩论、裁判、组合管理、选股、数据源与沙箱
│   └── runtime/        # 异步任务管理器、SSE 事件流与 LangGraph Checkpointer
├── web/                # React 19 + TypeScript + Vite 前端 Web 控制台
├── eval/               # 周频 PIT 脱敏历史消融回测、实时模拟盘与技术性能基准（tech_bench.py）
├── docs/               # 专题技术文档与策略/技术基准原始产物（docs/benchmarks/）
├── assets/             # 深浅自适应 Banner、Logo 与消融基准净值图
├── scripts/            # Windows / macOS / Linux 一键启动与开发环境脚本
├── docker/             # Python 计算与绘图沙箱 Dockerfile
├── tests/              # 单元测试、接口测试与回归测试套件
├── docker-compose.yml  # PostgreSQL + pgvector 容器编排配置
├── schema.sql          # PostgreSQL 初始化 DDL（应用启动时亦支持自动建表与增量补列）
├── .env.example        # 环境变量模板
└── pyproject.toml      # 项目元数据、依赖与 Ruff / Pytest 配置
```

</details>

### 专题文档导航

| 文档 | 内容说明 |
| --- | --- |
| [系统架构与核心工作流](docs/architecture.md) | 模块分层职责、LangGraph 仲裁状态机、对话调度 Agent、自适应选股流水线、异步运行时、持仓账本、双层反思记忆与 Playbook 闭环、事件驱动回测引擎 |
| [部署与配置指南](docs/deployment-and-config.md) | 环境准备、数据库初始化、全量环境变量参考、零密钥数据源降级策略、Web 运行时配置、沙箱构建与故障排查 |
| [API 参考与 Web 控制台](docs/api-and-web.md) | 全部 10 组 HTTP/SSE 接口路径与载荷说明、游标续传约定，以及 Web 控制台各页面功能指南 |
| [评测框架与基准测试报告](docs/evaluation-and-benchmarks.md) | `eval/` 离线与周度模拟盘评测框架、6 臂 PIT 脱敏消融评测数据、统计显著性检验与 P0–P1 技术性能基准 |

### 测试与代码检查

仓库在 `tests/` 下维护了完整的后端单元、接口与回归测试套件（基于本地 SQLite 与 Mock，无需外部 API Key 即可运行）：

```bash
# 运行后端全量测试套件
uv run pytest

# 运行离线技术性能基准套件（0 Token；追加 --live 开启实测）
uv run python -m eval.tech_bench --tasks all

# 运行代码静态检查（Ruff）
uv run ruff check src tests eval

# 前端类型检查与生产构建
cd web && pnpm build
```

---

## 致谢

感谢 [TradingAgents](https://github.com/TauricResearch/TradingAgents)，本项目的多智能体角色分工与多空辩论思路深受其启发。

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。
