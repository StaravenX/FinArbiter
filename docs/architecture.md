# FinArbiter 系统架构与核心工作流设计

本文档面向开发者与贡献者，基于当前代码库实现，说明 FinArbiter 的模块化分层职责、多智能体投研仲裁工作流、对话式调度 Agent、自适应选股流水线、异步运行时、持仓账本、双层反思记忆闭环、事件驱动回测引擎与模型可观测性设计。

---

## 1. 总体分层架构与模块职责

FinArbiter 采用面向单机与小团队部署的模块化单体架构（FastAPI + LangChain / LangGraph + SQLAlchemy + PostgreSQL/pgvector 或 SQLite + 轻量 Docker/本地沙箱），核心代码位于 `src/fin_arbiter/` 下，按职责划分为八个子包。

### 核心子包职责边界

| 子包 | 核心职责 | 关键约束与边界 |
| :--- | :--- | :--- |
| `api/` | FastAPI 应用工厂（`create_app`）、生命周期钩子与 `/api/v1` 路由分组 | 负责 DTO 编解码、静态前端托管与 HTTP/SSE 适配，不直接承载推理编排；接口清单见 [API 与 Web](./api-and-web.md) |
| `runtime/` | 异步投研任务表、进程内协程调度器、SSE 游标轮询与 LangGraph 持久化 Checkpointer | 单机进程内执行模型，启动自动收割遗留 `RUNNING`/`CANCELLING` 任务并拉起 `PENDING` 任务 |
| `agent/` | 主控调度智能体 `DispatcherAgent`、8 个原生工具封装、会话状态组装与两步上下文压缩 | 负责意图分解、并发工具调度与权威底稿渲染；买卖参数必须由权威评估工具产出 |
| `research/` | 四维分析师团队、两轮多空辩论、个股裁决、组合管理、自适应选股、跨工具缓存与计算沙箱 | 数据采掘（`*Fact`）与认知解读（`*Interpretation`）分离，风控价位与仓位由 Schema 与确定性护栏校验 |
| `records/` | 组合账户、不可变分录台账、纯内存会计回放、实时估值、T+1 保守可卖、执行约束与研报归档 | `ledger.py` 为财务合法性的单一权威校验层；绑定账户时以服务端账本快照覆盖用户输入 |
| `memory/` | 裁决观察结算、盘后自动调度、结构化复盘记忆、混合检索与全局 Playbook 准则蒸馏 | 严格 Point-in-Time 截断；详细设计见本文第 7 节 |
| `backtest/` | 事件驱动策略组合历史回测与账本回放引擎 | 独立于在线实时分析，不通过沙箱替代；详细设计见本文第 8 节 |
| `core/` | 共享数据契约（`StockHoldingContext` 等）、双模型路由、预算账本、执行控制上下文、动态配置与 Langfuse 适配 | 跨子包无循环依赖的底层底座；所有上下文隔离统一基于 Python `contextvars` |

### 跨协程 / 线程池上下文传播机制

系统内部存在 `asyncio` 事件循环与 `ThreadPoolExecutor` / `asyncio.to_thread` 的混合并发调用（例如四维分析师并发、两轮辩论并发、沙箱与数据库同步操作）。为避免在每个函数签名层层透传运行期状态，FinArbiter 统一通过 `contextvars.ContextVar` 维护以下请求级上下文，并在提交线程池任务时显式通过 `contextvars.copy_context().run` 传播：

- `ExecutionContext`（`core/execution.py`）：承载任务取消信号、截止时间、模型调用/重试预算计数、分阶段 `TokenUsageLedger` 以及 Langfuse 回调句柄。
- `AccountBinding`（`records/context.py`）：单次请求内冻结的不可变账户估值快照与账本版本号。
- `SessionFactStore`（`research/fact_store.py`）：同会话短时效跨工具事实复用容器。
- `MemoryContext`（`memory/service.py`）：Point-in-Time 记忆检索截止时间与开关状态。
- `ToolCallScope` 与 `progress_emitter`（`core/execution.py`）：将嵌套在工具内部的子阶段实时进度归属到父 `tool_call_id` 并回传至外层 SSE 流。

---

## 2. 多智能体投研与仲裁工作流

### 2.1 LangGraph 四阶段状态机（`FinArbiter`）

单只标的的完整投研仲裁由 `src/fin_arbiter/research/workflow.py` 中的 `FinArbiter` 类编排。其内部通过 LangGraph `StateGraph(_ArbitrationGraphState)` 编译出线性四节点状态机，并挂载 `BaseCheckpointSaver`（默认 `InMemorySaver`，支持传入持久化 saver 与 `thread_id` / `resume` 断点续跑）：

```mermaid
flowchart LR
    S(["START"]) --> N1["analysts：四维分析师并发采掘与解读"]
    N1 --> N2["debate：记忆检索 + 两轮多空并行辩论"]
    N2 --> N3["judgement：深度模型终审与风控价位校验"]
    N3 --> N4["execution_check：账户现金与 T+1 可卖约束校验"]
    N4 --> E(["END"])
```

状态结构 `_ArbitrationGraphState` 贯穿全流程，核心字段包括：
- **输入与控制**：`stock_code`、`holding_context`（`StockHoldingContext`）、`include_chart`、`supplementary_facts`、`as_of_date`、`market_regime`、`start_all`。
- **阶段产出**：`bundle`（`AnalystReportsBundle`）、`debate_record`（`FullDebateRecord`）、`playbook_text`、`rag_evidence_text`、`memory_provenance`、`decision`（`FinalArbitrationDecision`）、`execution_check`（`ExecutionCheckResult`）、`stage_elapsed`、`total_elapsed`。

对外暴露两个执行入口：
- `arbitrate_async(...) -> ArbitrationResult`：通过 `ainvoke` 跑完全图并返回完整仲裁对象。
- `stream_arbitrate(...) -> AsyncGenerator[ArbitrateStreamEvent]`：通过 `astream(..., stream_mode="updates")` 按节点更新发射事件帧（`stage_start` -> `analyst_ready` -> `debate_update` -> `judgement_ready` -> `complete`）。

此外，每个节点在执行前都会调用 `check_execution_active()` 检查取消与超时，并通过 `emit_tool_progress` 向外层调度流上报细粒度子进度。如果是非绑定账户的假设分析（`holding_context.source != "ACCOUNT"`），`_node_analysts` 完成后会根据最新收盘价自动刷新浮动盈亏 `unrealized_pnl_pct`。

### 2.2 四维分析师团队（`AnalystTeam`）

`src/fin_arbiter/research/analysts/team.py` 中的 `AnalystTeam` 协调四席独立分析师，默认均采用快模型（`settings.quick_model`）：

| 维度 (`AnalystDimension`) | 数据采掘 Worker | 认知推演 Agent | 事实产物 (`*Fact`) | 解读产物 (`*Interpretation`) |
| :--- | :--- | :--- | :--- | :--- |
| `technical` | `TechnicalAnalyst` | `TechnicalAnalystAgent` (`temp=0.1`) | `TechnicalFact`（日/周 K 线、MA5/10/20/60、乖离率、量比、RSI14、MACD、布林带、ATR14、可选 K 线图路径） | `TechnicalInterpretation`（趋势状态、量价剖析、关键支撑/阻力、破位警戒线、偏多/偏空信号） |
| `fundamental` | `FundamentalAnalyst` | `FundamentalAnalystAgent` (`temp=0.2`) | `FundamentalFact`（PE/PB 及 5 年分位、PS、股息率、ROE/杜邦三因子、营收与扣非增速、负债率与有息负债、净现比、研发费率、一致预期等） | `FundamentalInterpretation`（估值评估、杜邦盈利剖析、成长与现金流、偿债结构、核心优势与财务风险） |
| `sentiment` | `SentimentAnalyst` | `SentimentAnalystAgent` (`temp=0.2`) | `SentimentFact`（1/3/5/20 日主力与散户净流入、两融净买入、龙虎榜席位、人气排名、板块与大盘情绪） | `SentimentInterpretation`（主力意图、散户背离剪刀差、情绪周期定位、偏多/偏空特征） |
| `news` | `NewsAnalyst` | `NewsAnalystAgent` (`temp=0.2`) | `NewsFact`（个股核心新闻、官方公告、行业宏观研报、未来事件日历、外盘基准指数快照、7×24 全球财经快讯） | `NewsInterpretation`（宏观政策传导、公告实质影响、催化与隐患、偏多/偏空特征） |

核心执行机制：
1. **事实与解读分离**：每席分析师均先执行确定性的量化/资讯采集（`worker.analyze`），再将结构化 `*Fact` 送入 LLM 生成受 Pydantic 校验的 `*Interpretation`，禁止分析师直接输出买卖评级或仓位指令。
2. **按需局部维度与 PIT 截断**：`run_parallel` / `run_async` 支持通过 `dimensions` 仅运行指定维度（供 `DispatcherAgent` 的 `run_analysts` 工具按需采掘），并支持透传 `as_of_date` 实现严格历史截断。
3. **会话级切片复用与线程池并发**：执行前先查询当前 `SessionFactStore` 中 `(stock_code, dimension, trade_date)` 的有效缓存（技术面若要求 `generate_chart=True` 但缓存无图则穿透）；仅对未命中的维度启动 `ThreadPoolExecutor(max_workers=len(missing_dims))` 并发执行，完成后回写缓存。

### 2.3 多空辩论 Arena（`DebateArena`）

在进入辩论前，`_node_debate` 通过 `build_memory_query_context` 从四维研报提取行业标签和最多 400 字的四维均衡查询文本，结合市场体制标签（`resolve_regime_label`），调用 `fetch_memory_evidence_for_judge` 检索生效中的全局 Playbook 准则和相似历史复盘案例（详见第 7 节）。

`src/fin_arbiter/research/debate/arena.py` 中的 `DebateArena` 默认使用快模型，组织 `BullResearcher`（多头研究员）与 `BearResearcher`（风险研究员）完成两轮并行交锋与一次结构化综合：
1. **第一轮（并行独立立论）**：`ThreadPoolExecutor(max_workers=2)` 同时运行 `BullResearcher.present_argument` 与 `BearResearcher.cross_examine`，双方严格基于四维研报底稿、持仓上下文、市场简报以及可选的补充事实/历史记忆独立阐述核心看多驱动与下行风险。
2. **第二轮（并行交叉回应）**：双方读取第一轮各自陈述后并发执行 `rebut_and_defend` 与 `final_pushback`，核验对方论据与底稿一致性，并明确各自逻辑的证伪边界。
3. **结构化备忘录提炼（`synthesize_memo`）**：中立汇总两轮记录，输出 `DebateMemo`（包含 `bullish_arguments`、`bearish_arguments`、`consensus_strengths`、`consensus_risk_factors`、`key_disagreements`、`invalidation_triggers`、`debate_verdict`），并显式解耦三个核心状态字段：
   - `thesis_status`：`INTACT`（完好）/ `QUESTIONED`（存在待证伪疑点）/ `BROKEN`（核心逻辑或关键支撑破坏）。
   - `timing_pressure`：`LOW` / `MODERATE` / `HIGH`（独立刻画估值分位、MA20 乖离、短线波动等交易位置压力，防止将节奏分歧误判为底层逻辑破坏）。
   - `dominant_side`：`BULL_DOMINANT` / `BEAR_DOMINANT` / `BALANCED`。

### 2.4 综合裁判（`JudgementJudge`）与 Schema 强风控

`src/fin_arbiter/research/judgement/judge.py` 中的 `JudgementJudge` 默认路由至深度模型（`settings.deep_model`，`temperature=0.1`），汇总四维研报、`DebateMemo`、持仓上下文、市场状态简报、价格/波动率风控锚点（当前基准价、MA60、近 20 日高低点、统计窗口高点回撤、`ATR(14)` 及 `0.8x ATR14` 最小止损距离提示）以及历史记忆与 Playbook，输出 `FinalArbitrationDecision`。

`FinalArbitrationDecision`（`research/judgement/schema.py`）在 Pydantic 模型层内建了不可绕过的硬校验规则（由 `generate_structured_output` 透传 `validation_context` 执行，不通过时会将精确报错回喂模型触发重试）：
- **事实锚定（`anchor_caller_facts`）**：在字段校验前强制以调用方传入的 `stock_code` 与 `current_price` 覆盖模型输出，防止模型幻觉篡改标的与现价。
- **状态与评级合法性**：评级枚举 `RatingAction` 为 `STRONG_BUY`、`BUY`、`WATCH`、`HOLD`、`REDUCE`、`HIGH_RISK_AVOID`。空仓标的禁止输出 `HOLD` 或 `REDUCE`；`WATCH` 与 `HIGH_RISK_AVOID` 仓位强制归零且清除建仓区间；`HOLD` 在已知账户持仓占比时锁定当前占比，未知时规范化为 `None`。
- **买入价位几何顺序与程序化盈亏比**：`BUY` / `STRONG_BUY` 必须给出完整价位且严格满足：
  `stop_loss_price < entry_price_low <= entry_price_high < target_profit_price`
  建仓参考价 `entry_reference_price`（有分批 `entry_tranches` 时取加权均价，否则取区间中点）与预期盈亏比 `risk_reward_ratio` 均由程序直接计算（标记为 `SkipJsonSchema`，不交由 LLM 手算）。
- **波动率止损缓冲下限**：当 `validation_context` 携带 `atr_14_pct > 0` 时，校验 `(entry_reference_price - stop_loss_price) / ATR14 >= 0.8`，防止止损过窄被日常波动噪音扫损并虚高盈亏比。
- **减仓契约**：`REDUCE` 必须同时提供 `exit_price_low`、`exit_price_high` 与 `recommended_position_pct`。

随后，`_node_execution_check` 调用 `records.advice.check_execution_constraints`，结合绑定账户快照校验现金与 T+1 保守可卖数量，产出 `ExecutionCheckResult`（`PASSED` 或 `BLOCKED`）。

### 2.5 组合管理（`PortfolioManagerAgent`）与确定性护栏

个股裁判（`JudgementJudge`）只对单只标的负责，跨标的横向配权、总仓位控制与持仓轮换解耦到 `src/fin_arbiter/research/judgement/portfolio_manager.py` 中的 `PortfolioManagerAgent`（同样默认使用 `settings.deep_model`）。在在线对话链路中，当 `DispatcherAgent` 绑定了可信账户且本轮存在个股裁决时，会在最终答案渲染前统一调用 `PortfolioManagerAgent.allocate`（同时该模块也被回测引擎复用）。

关键机制包括：
1. **三支柱市场状态扩散指数（`compute_regime_composite`）**：综合宽基趋势（优先中证全指 `sh000985` 相对 MA20/MA60 位置）、全市场 5 日/20 日上涨广度、两融余额 5 日增速计算 `[-1, +1]` 扩散分，映射为连续仓位区间：`BEARISH`（`<= -0.35`，0%–40%）、`NEUTRAL`（`(-0.35, +0.35)`，40%–75%）、`BULLISH`（`>= +0.35`，75%–95%）。
2. **两步组合决策与既有持仓扣除**：先定组合目标总仓位 `target_total_position_pct`（0–95%），再结合未参与本次评估的既有固定持仓数（`fixed_holdings_count`）与占仓（`fixed_position_pct`），对全部已评标的分配 `action`（`BUY` / `HOLD` / `REDUCE` / `SELL` / `SKIP`）、`target_position_pct` 与 `priority`。
3. **确定性组合硬护栏（`enforce_portfolio_constraints`）**：在模型输出后强制执行：
   - 排雷否决（`HIGH_RISK_AVOID`）：未持仓强制 `SKIP`（0%），已持仓强制 `SELL`（0%）；未持仓 `WATCH` 强制 `SKIP`。
   - 补齐模型遗漏的标的（已持仓默认维持 `HOLD`，未持仓默认 `SKIP`）。
   - 单票仓位截断（默认上限 30%）与最大持仓槽位裁切（默认 5 只，既有持仓优先占槽，溢出新买转 `SKIP`）。
   - 总仓位上限缩放（默认总上限 95% 扣除未评估固定持仓占比后，超额则按比例等比缩放）。
4. **波动率止损下限与严格限价建仓参考**：
   - `apply_volatility_stop_loss_floor`：按 `clamp(2.5 * ATR14%, 8%, 15%)` 计算最小止损缓冲下限（若原止损更宽则保留）。
   - `build_limit_buy_orders`：为组合层 `BUY` 标的严格按照终审裁决给出的建议建仓区间生成限价挂单参考（不附加无条件市价首仓，回测撮合与单股报告口径完全一致）。

### 2.6 跨工具事实复用（`SessionFactStore`）

`src/fin_arbiter/research/fact_store.py` 实现了线程安全的短时效跨工具事实复用容器 `SessionFactStore` 与按 `thread_id` 管理的 `ThreadFactStoreRegistry`（默认 TTL `900s`，最多保留 `32` 个会话并按最近访问时间淘汰）。

它解决的核心问题是：在一次多轮或复合工具调度中，避免重复拉取与重复推理，并将前序联网检索或沙箱计算结论自动沉淀到后续仲裁中：
- **四类复用数据**：已解析的标的代码-简称映射（`record_resolved_stock`）、分析师按 `(stock_code, dimension, trade_date)` 的 `(fact, report)` 切片（`put_analyst_bundle` / `get_analyst_slice`）、联网检索净摘要（`record_web_search`，最多 5 条）、成功的沙箱计算净摘要（`record_python_analysis`）。
- **相关性过滤注入**：调用 `arbitrate_stock` 时，通过 `build_supplementary_facts(stock_code, explicit_facts=...)` 自动匹配目标标的或无特定他股指向的联网/沙箱摘要，与显式传入的 `supplementary_facts` 去重合并后作为 `P2` 辅助事实注入多空辩论与终审。

### 2.7 上下文槽位组装与 Token 预算控制

辩论与终审环节采用 `src/fin_arbiter/core/context_assembler.py` 与 `src/fin_arbiter/core/token_budget.py` 进行精细的输入预算控制与 KV-Cache 前缀对齐：

- **预算尺（`ContextBudget`）**：默认窗口 `128000` Token（可由 `CONTEXT_WINDOW_TOKENS` 配置），默认预留输出 `4096` Token（即硬上限 `input_limit = window_tokens - output_reserve_tokens`），软警戒水位 `safety_ratio = 0.85`。文本计量统一使用 `tiktoken` 的 `cl100k_base` 编码器。
- **静态前缀优化**：`assemble_system_prompt` 将基础角色 System Prompt 与生效中的全局 Playbook 合并为稳定静态系统前缀，提高服务端 Prompt Caching 命中率。
- **物理顺序与预算优先级解耦（`assemble_context`）**：
  - 槽位按 `ContextSlot(name, priority, content, truncatable)` 声明。辩论与终审物理排列为 `P0 核心事实 -> P2 补充事实/历史记忆 -> P1 辩论记录/备忘录 -> P0 任务指令`。
  - 预算分配严格遵循 **`P0 -> P1 -> P2`**：若整体超限，先卸载全部 `P2` 与可截断 `P1` 校验 `P0 + 不可截断 P1` 是否越界（越界直接报错）；再按 `P1` 优先于 `P2` 的顺序逐槽回填，剩余空间不足时通过 `truncate_text_to_tokens` 按段落 -> 按行 -> 二分截断裁剪，并记录 `truncated_slots` / `dropped_slots`。
- **全链路用量账本（`TokenUsageLedger`）**：挂接在 `ExecutionContext` 中，每次模型调用后通过 `extract_usage_from_message` 提取厂商返回的 `input_tokens`、`output_tokens`、`cached_tokens`（兼容 `usage_metadata` 与 `response_metadata.token_usage`），并与本地估算值按阶段（`dispatcher`、`analysts`、`debate`、`judgement`、`portfolio_manager`、`screener`、`dispatcher_compaction` 等）汇总导出 `TokenUsageSummary`。

### 2.8 隔离 Python 计算沙箱（`sandbox.py`）

`src/fin_arbiter/research/sandbox.py` 为 Agent 提供精确数值计算与自定义图表绘制能力，通过一次性短生命周期 Docker 容器实现物理隔离：

- **容器安全基线（`build_docker_run_command`）**：
  - `--rm` 自动清理、`--network none` 完全断网、`--read-only` 根文件系统只读。
  - `--cap-drop ALL` 与 `--security-opt no-new-privileges:true` 禁止提权。
  - 严格资源配额：`--memory` 与 `--memory-swap` 同值禁用 Swap（默认 `512m`）、`--cpus`（默认 `1.0`）、`--pids-limit`（默认 `64`，最小 `16`）、`--tmpfs /tmp:rw,noexec,nosuid,size=64m`。
  - 宿主机调用 `docker` CLI 仅传递最小环境变量白名单（`_HOST_ENV_ALLOWLIST`），不泄漏任何 API Key 或数据库连接串；容器内以 `python -I /data/_runner.py` 隔离模式运行，并预置中文字体与 `Agg` 后端。
- **数据预置与产物回收**：
  - 宿主机预先将最多 5 只股票的前复权日 K 线（`/data/kline_<code>.csv`）、可选基本面快照（`/data/fundamental_<code>.json`）、自定义数据集（总计 <= 2MB，键名经正则校验且禁保留名）与 `/data/manifest.json` 挂载为只读目录 `/data:ro`。
  - 脚本写入 `/output:rw` 的 `result.json`（<= 64KB，拒收 NaN/Infinity 常量）与最多 5 张 `.png`/`.svg` 图表（单张 <= 5MB，回收时跳过符号链接并校验路径归属防逃逸），持久化至 `settings.sandbox_output_dir`（默认 `charts/sandbox`）。
- **超时与异常处理**：有效超时取沙箱默认超时与任务剩余预算的较小值；超时后强制 `docker rm -f <container_name>` 清理容器并返回 `TIMEOUT` 状态；退出码 `137` 识别为 OOM；Docker 未启动或镜像缺失抛出 `SandboxUnavailableError` 并返回构建命令提示。

---

## 3. 对话式调度 Agent（`agent/`）

### 3.1 `DispatcherAgent` 编排与流式事件透传

`src/fin_arbiter/agent/dispatcher.py` 中的 `DispatcherAgent` 基于 LangChain `create_agent` 构建，挂载 `DispatcherAgentState`、上下文治理中间件与可选持久化 Checkpointer：

1. **工具步数与防死循环**：通过 `settings.max_dispatch_steps`（默认 8 轮）与 LangGraph `recursion_limit = max(2 * resolved_steps + 5, 10)` 双重控制最大推理工具轮次，触及上限或触发 `GraphRecursionError` 时标记 `artifacts.exhausted = True` 并安全收敛。
2. **中断遗留工具修复**：启用持久化 Checkpointer 且复用已有 `thread_id` 时，运行前调用 `_repair_dangling_tool_calls` 扫描最新检查点，若最后一条 `AIMessage` 存在未闭合的 `tool_calls`，自动通过 `aupdate_state(..., as_node="tools")` 补全中断提示 `ToolMessage`，避免下次模型请求因协议不完整报错。
3. **双路并发事件泵**：`stream_chat` 同时监听 LangGraph `astream(stream_mode=["updates", "values"])` 与绑定到 `progress_emitter_scope` 的 `asyncio.Queue`，使嵌套在工具内部的实时进度（如四维分析师单席完成、辩论轮次、组合配置）能够即时作为 `tool_progress` 事件发射，并在发射父级 `tool_done` 前排空队列保证事件时序。
4. **权威结果渲染与合并风控**：Agent 循环结束后，执行三步收尾：
   - `_apply_account_final_checks`：若绑定真实账户，补齐账户快照并对多标的同时增配调用 `check_aggregate_cash_constraints`（总需现金超可用现金时统一标记 `BLOCKED`）。
   - 若绑定真实账户且本轮产出个股裁决，自动调用 `PortfolioManagerAgent` 生成组合配置计划与限价挂单参考。
   - 调用 `render_final_answer`（`agent/formatters.py`）将模型回复正文与结构化 `DispatchArtifacts` 合并渲染，确保价位、评级、数据日期、账户约束等关键事实以权威底稿为准。
   - 计算并返回 `ContextWindowSnapshot`（当前窗口 Token 构成明细、折叠/压缩统计与缓存命中率）。

`DispatchStreamEvent` 支持 6 类事件帧：`think`、`tool_start`、`tool_progress`、`tool_done`（附带结构化前端展示 `card`）、`complete`、`error`。

### 3.2 原生工具集（`DispatchToolExecutor`）

`src/fin_arbiter/agent/tools.py` 中的 `DispatchToolExecutor` 注册了最多 8 个 LangChain `StructuredTool`，统一采用 `response_format="content_and_artifact"`（面向模型返回紧凑文本摘要，面向程序捕获结构化 `artifact` 对象），且所有工具入参均采用 `ConfigDict(extra="forbid", allow_inf_nan=False)` 严格校验：

| 工具名 | 核心能力 | 并发 / 特殊机制 |
| :--- | :--- | :--- |
| `resolve_stock_code` | 在全市场行情表中按简称或代码片段查询 6 位 A 股代码 | 命中结果写入 `SessionFactStore` 简称映射 |
| `filter_stocks` | 调用 `AdaptiveScreenerPipeline` 执行自然语言多因子选股与反馈收敛 | 行情/行业/条件异常封装为 `ScreenerFailureResult` 供主控感知并中止无效重试 |
| `run_analysts` | 按需执行全量或指定维度的四维分析师采掘与解读 | 感知 `get_settings_version()` 热更新重建 `AnalystTeam`；支持 `SessionFactStore` 缓存复用 |
| `get_account_positions` | 读取服务端绑定账户的可用资金、持仓、估值、可卖股数与账本版本 | 仅从服务端 `AccountBinding` 读取，未绑定时返回不可用说明 |
| `arbitrate_stock` | 对单只 A 股执行 `FinArbiter` 全流程四阶段仲裁 | 内置 `asyncio.Semaphore(3)` 限制同时仲裁并发数；自动合并 `SessionFactStore` 补充事实；配置变更自动重建 `FinArbiter` |
| `web_search` | 联网检索垂直接口未覆盖的政策、产业与事件报道（支持 `start_date`/`end_date` 时间窗过滤） | **条件注册**：仅当配置了 `WEB_SEARCH_PROVIDER` 及有效 API Key 时暴露给模型；结果写入 `SessionFactStore` |
| `run_python_analysis` | 在断网隔离 Docker 沙箱中执行 Python 数值计算与自定义绘图 | 成功结果写入 `SessionFactStore` 供下游仲裁引用 |
| `search_historical_memories` | 按严格 Point-in-Time 截止时间混合检索历史反思案例与生效 Playbook | 截止时间受 `MemoryContext.as_of` 控制，防止未来信息泄露 |

### 3.3 会话上下文管理与两步 Compaction 机制

在长对话或多标的深度投研中，工具返回正文极易撑爆模型上下文窗口。`agent/session_context.py` 与 `agent/compaction.py` 通过两个中间件（`build_context_middlewares`）实现了无损事实锚定与渐进式上下文治理：

1. **工具最小事实抽取中间件（`_tool_fact_extractor`）**：在 `SqlAlchemyCheckpointSaver` 落库剥离 `ToolMessage.artifact` 之前，拦截工具返回并抽取结构化最小事实写入 `DispatcherAgentState.session_facts`（经纯函数 `merge_session_facts` 归约）。关键设计包括：
   - 账户事实按 `account_version` 取较新版本。
   - 标的事实按 `as_of_date` 交易日隔离存储（`latest` + `by_date`），新交易日到来时不继承旧评级与旧价位，同时正交保留初筛 PE 与基本面 `PE(TTM)` 两种口径。
   - 记录生效中的筛选约束（如 `allow_relaxation`、`trend_filter`）。
2. **逻辑分组与 P0~P3 优先级（`split_message_groups`）**：将消息历史切分为不可拆散的逻辑组，保证 `AIMessage.tool_calls` 与对应 `ToolMessage` 始终成对存在，按重要性分级：
   - `P0`：系统消息、程序生成的 P0 事实快照（当前账户、筛选约束与各标的最新核验数值）。
   - `P1`：当前用户轮次的消息与最新工具调用组。
   - `P2`：早期轮次中的 `search_historical_memories`、`web_search`、`run_python_analysis` 工具组。
   - `P3`：其余早期工具调用组与普通历史对话。
3. **调用前两步治理与单次溢出恢复（`build_execution_control_guard` + `prepare_model_context`）**：

```mermaid
flowchart TD
    A["主控模型调用前拦截"] --> B["复用稳定前缀组装视图并估算输入 Token (System + Messages + Tools)"]
    B --> C{"估算 <= soft_limit (85%) ?"}
    C -- 是 --> RUN["直接调用主控模型"]
    C -- 否 --> S1["步骤一：按 P3 -> 重复 P2 -> 其余 P2 -> 早期 P1 折叠旧工具正文 + 注入 P0 锚点"]
    S1 --> D{"仍 > soft_limit ?"}
    D -- 否 --> RUN
    D -- 是 --> S2["步骤二：回溯安全切分点，LLM 生成增量摘要 + 程序回填 P0 数值"]
    S2 --> E{"仍 > input_limit ?"}
    E -- 否 --> RUN
    E -- 是 --> S3["兜底激进折叠（含最新 P1）"]
    S3 --> F{"仍 > input_limit ?"}
    F -- 否 --> RUN
    F -- 是 --> ERR["抛出 BudgetExhaustedError"]
    RUN --> G{"上游返回 context_length_exceeded ?"}
    G -- 否 --> DONE["记录 Token 用量并持久化状态更新"]
    G -- 是 --> REC["下调目标上限（<= 70% soft_limit）执行单次紧急重压并重试"]
    REC --> DONE
```

- **数值防篡改**：增量摘要提示词要求模型仅压缩目标、已完成/未完成事项、冲突变化与依据索引，具体的股价、持仓数量、账本版本、PE、目标价等 P0 权威数字由 `build_p0_facts_snapshot` 从 `session_facts` 与实时 `AccountBinding` 中确定性回填。
- **状态同步**：当发生折叠或摘要更新时，守卫中间件返回 `ExtendedModelResponse` 携带 LangGraph `Command(update=...)`，将最新的 `compaction_summary` 与 `folded_tool_groups` 写回图状态并随 Checkpointer 持久化，后续轮次即可直接复用稳定前缀。

---

## 4. 智能选股流水线（`research/screener/`）

智能选股采用「LLM 语义规划 + 本地 0-Token 向量化筛选 + 反馈收敛」架构，避免将数千只全市场股票行情塞入模型上下文。

```mermaid
flowchart LR
    Q["用户自然语言选股诉求"] --> SNAP["QuantScreenerEngine：获取全市场快照 + 计算市场广度/风格/三支柱指数"]
    SNAP --> PLAN["ScreenerPlannerAgent：NL-to-Policy 编译 ScreenerStrategy"]
    PLAN --> F1["阶段一：Pandas 向量化粗筛（行业/概念匹配 + 快照因子 + 多因子打分）"]
    F1 --> CHK{"启用 trend_filter 或阶段二 K 线因子 ?"}
    CHK -- 否 --> EVAL
    CHK -- 是 --> F2["阶段二：分批并发日 K 线复筛（中期下跌趋势剔除 + 8 项时序因子）"]
    F2 --> EVAL{"命中数落入 [min_candidates, max_candidates] ?"}
    EVAL -- 是 --> OUT["输出 ScreeningResult"]
    EVAL -- 过多 --> TIGHT["composite_score 直接截断；否则 TIGHTEN 调参（跌破下限则回退截断）"]
    EVAL -- 过少 --> LOOSEN["allow_relaxation=False 则 RETAIN；否则 LOOSEN 放宽次要约束"]
    TIGHT --> F1
    LOOSEN --> F1
    EVAL -- 达到 max_iterations --> CAP["按 sort_by 截断前 max_candidates 只"]
    CAP --> OUT
```

### 核心组件与算法细节

1. **全市场快照与宏观广度评估（`QuantScreenerEngine` in `engine.py`）**：
   - **数据源与缓存**：实时查询优先 `FtShare`，不可用时自动降级 `AkShare`，进程内缓存 300 秒（线程锁保护）；历史 `trade_date` 强制走 `FtShare` 保证 Point-in-Time。标准化阶段自动派生 `implied_roe`（`pb / pe_ttm * 100%`）、`momentum_20d`、`momentum_5d`、`momentum_20d_ex_5d`。
   - **市场状态画像（`evaluate_market_breadth`）**：统计 1/5/20 日涨跌广度与中位涨跌幅、20 日风格收益差（成长 vs 价值、中小盘 vs 大盘、高波 vs 低波）、行业 20 日分化与领涨/领跌榜、中证全指/沪深300/创业板指趋势与均线位置、短线情绪/北向成交/两融余额，并合成三支柱扩散指数 `regime_composite`。
2. **自然语言策略编译与调参（`ScreenerPlannerAgent` in `planner.py`）**：
   - `compile_strategy` 结合市场状态简报，将自然语言编译为 `ScreenerStrategy`，区分 `MANDATORY` 与 `SECONDARY` 条件，支持 14 个阶段一快照因子（含 `composite_score`）与 8 个阶段二日 K 线因子（`pct_change_5d`、`pct_change_20d`、`bias_ma20`、`rsi_14`、`vol_ratio_5d`、`atr_14_pct`、`drawdown_20d_pct`、`ma_bullish`）。LLM 不可用时自动回退规则生成或确定性阈值微调。
   - `adjust_strategy` 根据当前命中数量与命中池关键因子分位数（P50/P80）执行 `TIGHTEN` 或 `LOOSEN`，同时锁定原策略的 `trend_filter`、`allow_relaxation`、`sort_by`、`target_industry`、`exclude_st`、`industry_neutral` 等不变量。
3. **行业匹配与板块分散（`industry.py` & `engine.py`）**：
   - `match_industry_mask` 按「精确行业名 -> 精确概念名 -> 模糊子串（行业优先）」顺序过滤；若行情快照不含行业列，引擎回退至 `AkShare` 行业成分股列表。
   - `_normalize_industry_bucket` 清理申万行业后缀并将细分子银行归并为统一 `银行` 桶，供 `diversify_by_industry`（按 `max_per_industry` 控制单行业上限）与行业中性打分复用。
4. **多因子综合打分与二阶段 K 线复筛**：
   - `compute_multifactor_score` 按 `factor_weights` 对可用因子（`implied_roe`、`value`、`momentum_20d`、`momentum_5d`、`momentum_20d_ex_5d`、`low_volatility`）百分位排名加权输出 0–100 分；启用 `industry_neutral=True` 时，对 `value` 与 `implied_roe` 在全市场行业内排名并按样本量执行贝叶斯收缩（`weight = n / (n + 10)` 向全市场排名平滑）。
   - `_apply_history_review` 在需要历史因子或开启 `trend_filter` 时，对粗筛池上限（默认 `trend_pool_limit=120`）按批次（默认 30 只/批、6 并发线程）拉取 180 天日 K 线（单股互斥锁 + TTL 缓存），剔除中期下跌趋势（`close < MA20 < MA60` 且 `MA20 五日斜率 < 0` 且 `20 日涨幅 < 0`）并检验历史因子规则，输出完整的覆盖度诊断 `trend_diagnostics`。
5. **自适应漏斗控制（`AdaptiveScreenerPipeline` in `pipeline.py`）**：
   - 最多迭代 `max_iterations` 轮（默认 2 轮，上限 5 轮）。当 `sort_by == "composite_score"` 时，命中过多直接截断排序前排而不额外加严硬门槛；`TIGHTEN` 后若跌破 `min_candidates` 则回退保留上一轮按排序截断的结果；当二阶段历史行情不可用比例 `>= 50%` 时直接终止无意义的 `LOOSEN` 循环。

---

## 5. 异步运行时与状态持久化（`runtime/`）

长耗时多智能体投研任务（可能涉及选股、多股并发仲裁、沙箱计算与归档）通过持久化异步任务系统解耦 HTTP 请求生命周期。

### 5.1 持久化表结构与状态机

`src/fin_arbiter/runtime/models.py` 定义了 4 张核心表：
- `research_tasks`：任务主表，含唯一幂等键 `idempotency_key`、会话 `thread_id`、`request_payload`、当前 `status`、取消标记 `cancelled`、`deadline`、已耗 `model_calls_count` / `model_retries_count`、`stop_reason`、终态 `result_payload` 与 `error_message`。
- `research_task_events`：阶段事件日志表，以 `(task_id, seq)` 唯一约束保证严格有序增量写入。
- `langgraph_checkpoints` & `langgraph_checkpoint_writes`：LangGraph 对话状态与待定写入持久化表。

任务状态机（`TaskStatus`）流转如下：

```mermaid
stateDiagram-v2
    [*] --> PENDING: POST 创建任务 (幂等校验)
    PENDING --> RUNNING: claim_pending_task (FOR UPDATE 原子领取)
    PENDING --> CANCELLED: 用户取消排队中任务
    RUNNING --> CANCELLING: 用户请求取消运行中任务
    RUNNING --> SUCCEEDED: 单事务落库终态 + complete 事件 + 可选归档
    RUNNING --> FAILED: 预算耗尽 / 内部异常 / 结果不完整
    RUNNING --> INTERRUPTED: 进程停机或启动收割遗留任务
    CANCELLING --> CANCELLED: 协作检查触发 TaskCancelledError 或启动收割
    CANCELLING --> INTERRUPTED: 非取消中断异常
```

### 5.2 进程内调度器与容错机制（`TaskManager`）

`src/fin_arbiter/runtime/manager.py` 中的全局单例 `TaskManager` 与 FastAPI `lifespan` 集成：
- **幂等创建**：`create_research_task` 按 `idempotency_key` 查重，同键同参数直接复用原任务，同键不同参数抛出 `TaskPayloadConflictError`（避免重复提交）。
- **启动恢复（`startup`）**：服务启动时通过 `reap_stale_running_tasks` 将上次进程残留的 `RUNNING` 收敛为 `INTERRUPTED`（`stop_reason="PROCESS_RESTART"`）、残留 `CANCELLING` 收敛为 `CANCELLED`，并自动重新提交数据库中遗留的 `PENDING` 任务。
- **协作式取消与预算硬控**：`run_task_pipeline` 为每个任务构造 `ExecutionContext`，注入默认上限（`timeout_seconds=900`、`max_model_calls=64`、`max_retries=4`）与数据库同步回调（`is_task_cancelled`、`record_budget_consumption`）。取消任务时，`cancel_task` 同时在内存置位取消标记并向 `asyncio.Task` 发送 `cancel()`；每个 LLM 调用前均由 `reserve_model_call` 原子预占计数，超限即抛出 `BudgetExhaustedError`。
- **单事务终态提交与归档降级**：`finish_task_success` 在 `FOR UPDATE` 行锁保护的单一事务中完成状态置 `SUCCEEDED`、写入 `complete` 事件与可选的研报归档；若归档回调抛出异常，会回滚并降级记录 `ArchiveReceiptStatus.FAILED` 凭据，确保已完成的投研结论本身不丢失。
- **停机收尾（`shutdown`）**：取消全部在途协程（最长等待 5 秒），并将未完结任务落库为 `INTERRUPTED`（`stop_reason="SHUTDOWN"`），不与用户主动取消混淆。

### 5.3 SSE 事件流与断线续传（`runtime/events.py`）

`task_events_stream_generator` 基于持久化事件表实现可靠的事件重放与断线续传：
- **游标解析（`resolve_event_cursor`）**：优先读取 HTTP `Last-Event-ID` 请求头，其次读取查询参数 `after_seq`，默认从 `0` 开始。
- **增量推送与心跳**：以默认 `0.25s` 轮询间隔每次最多拉取 `100` 条 `seq > cursor` 的事件，以 `id: <seq>`、`event: <event>`、`data: <json>` 格式推送；若满批则立即续拉，空闲达到 `15s` 发送 `: heartbeat` 注释帧维持长连接。
- **终态排空退出**：任务进入 `TERMINAL_TASK_STATUSES`（`SUCCEEDED`/`FAILED`/`CANCELLED`/`INTERRUPTED`）且所有持久化事件排空后，发送一条不带 `id:` 的 `event: task_status` 控制帧，随后结束流。

### 5.4 LangGraph 持久化 Checkpointer（`SqlAlchemyCheckpointSaver`）

`src/fin_arbiter/runtime/checkpointer.py` 继承 `BaseCheckpointSaver[str]`，实现了同步与异步（通过 `asyncio.to_thread` 桥接内部线程锁）全套检查点接口：
- **序列化瘦身（`_strip_tool_artifacts`）**：在 `put` 与 `put_writes` 落盘前，递归浅拷贝并将 `ToolMessage.artifact` 置空，避免把完整的四维研报、选股大表或 K 线结果重复序列化进检查点 BLOB（关键数值已由 `_tool_fact_extractor` 提炼至轻量的 `session_facts` 字段）。
- **历史回读**：提供 `get_thread_messages(thread_id)` 将最新检查点中的 LangChain 消息序列转换为统一字典列表供前端回放多轮对话。

---

## 6. 持仓台账与归档记录（`records/`）

`records/` 层承担可信账本核算、持仓估值与约束校验、以及研究与决策档案闭环追溯。

### 6.1 实体模型与不可变分录台账

`src/fin_arbiter/records/models.py` 包含四张核心表：
- `portfolio_accounts`：投资组合账户，支持 `REAL`、`SIMULATION`、`BACKTEST` 三种模式，维护单调递增的账本版本号 `version`。
- `ledger_entries`：不可变财务分录流水，金额与价格统一采用 `Numeric(28, 8)` 精度，支持 6 种分录类型：`DEPOSIT`（入金）、`WITHDRAW`（出金）、`OPENING_POSITION`（期初持仓）、`BUY`（买入）、`SELL`（卖出）、`REVERSAL`（冲正）。通过 `(account_id, sequence)` 唯一约束保证顺序，通过局部唯一索引保证同一原始分录最多被冲正一次。
- `research_archives`：单次完整投研请求档案，记录 `query`、`stock_codes`、起止时间、完整 `request_payload` / `response_payload` 与 `model_info`（含快慢模型与 `token_usage`）。
- `decision_archives`：挂接在研究档案下的单标的结果明细，记录 `ordinal`、`stock_code`、`rating`、各维度数据源真实日期 `dates`、完整 `ArbitrationResult` 载荷以及当时的 `account_id`、`account_version` 与 `context_source`。

### 6.2 纯内存会计回放引擎（`records/ledger.py`）

`replay_ledger` 是整个系统持仓与现金财务合法性的单一权威校验层：
- 所有计算在 `Decimal` 下以 `ROUND_HALF_UP` 量化至 8 位小数，无浮点精度漂移。
- 回放前先校验所有 `REVERSAL` 分录（目标存在、非重复冲正、目标非冲正本身），剔除冲正与被冲正条目，支持按 `as_of` 时间切片过滤，再按 `(occurred_at, sequence)` 严格业务时序重演。
- 校验规则：资金出入金须为正数且提现不得透支现金；`OPENING_POSITION` 必须为该标的的首笔记录；`BUY` 计入佣金费用扣减现金并累加剩余总成本；`SELL` 校验持仓足够、按卖出比例分摊结转成本并累计已实现盈亏 `total_realized_pnl`。
- 写入路径（`records/accounts.py` 中的 `record_entries`）在落库前将历史分录与新增候选分录合并送入 `replay_ledger` 全量试算，只有通过时序合法性校验才会写入分录并推进 `account.version`。

### 6.3 实时估值、T+1 保守可卖与执行约束（`records/advice.py` & `context.py`）

- **实时估值快照（`build_account_valuation_snapshot`）**：回放得到当前现金与持仓股数后，默认通过新浪财经接口（`default_price_provider`，每批最多 100 只，支持注入自定义 `price_provider`）拉取最新价与交易日，计算市值、浮动盈亏与仓位占比。**设计底线**：若任一持仓缺少有效价格或交易日期，则将 `valuation_complete` 置为 `False` 且 `total_equity = None`，不以陈旧成本伪造总权益。
- **T+1 保守可卖估算（`estimate_sellable_shares`）**：按 `Asia/Shanghai` 业务日统计当日（不含已冲正）`BUY` 与 `OPENING_POSITION` 新增股数并从当前持仓中扣除，得出保守可卖股数。
- **单标与多标合并约束检查**：
  - `check_execution_constraints`：非 `ACCOUNT` 来源直接标为 `BLOCKED`（`is_hypothetical=True`）；`HOLD` 或零持仓目标为 0 直接 `PASSED`；增配校验 `required_cash <= cash`；减配按现价折算卖出股数校验 `required_reduction_shares <= sellable_shares`；估值不完整时阻断依赖总权益的仓位调整。
  - `check_aggregate_cash_constraints`：当单次调度中对多只标的均给出增配建议时，汇总所有通过单标校验的 `required_cash`，若总和超过可用现金，则将这批买入建议统一降级为 `BLOCKED` 并插入合并超限说明。
- **不可变请求级绑定（`records/context.py`）**：启用账户模式时，`resolve_account_binding` 一次性构建冻结的 `AccountBinding` 并挂载至 `bound_account_context`；此后 `build_stock_holding_context` 始终以该可信快照为准，忽略调用方口头传入的持仓参数。

### 6.4 决策建议与成交归档闭环

在通过 `record_entries` 记账时，若 `BUY` 或 `SELL` 分录携带 `decision_id`，`_validate_decision_link` 会强制验证四项因果约束：
1. 非交易类分录禁止关联 `decision_id`；
2. 关联的 `DecisionArchive` 必须真实存在；
3. 成交标的与决策档案标的代码一致，且若决策绑定了账户则账户归属必须一致；
4. 关联研究档案的 `completed_at` 必须早于或等于成交 `occurred_at`。

通过 `records/archives.py` 的 `get_decision_trades(decision_id)` 可反查某次 AI 评估建议实际关联的全部成交分录及其是否已被冲正，形成「投研决策 -> 交易执行 -> 事后复盘」的完整可追溯链路。

---

## 7. 双层反思记忆与 Playbook 演化闭环（`memory/`）

记忆模块位于 `src/fin_arbiter/memory/`，围绕“**决策归档 → 观察期结算 → 门控深度复盘 → 混合检索与体制隔离 → Playbook 蒸馏与反馈熔断**”构建全链路防前视偏差（No Look-Ahead Bias）的双层记忆架构：**第一层为情景反思记忆（Episodic Memory）**，按交易日窗口记录每笔历史裁决的结算事实与可追溯复盘；**第二层为程序性交易准则（Playbook）**，从跨标的复盘中蒸馏版本化投资纪律并按市场体制独立治理。

### 7.1 演化闭环流程

```mermaid
flowchart TD
    A["投研决策归档 (DecisionArchive)"] --> B["创建观察计划 (AgentMemory: PENDING)"]
    B --> C{"到期或提前结算触发"}
    C -- "到期 / 实盘清仓 / 策略退出 / 触及止损止盈" --> D["双轨结算 (settlement.py / batch.py)"]
    D --> D1["建议侧: 单裁决模拟回测 (DECISION_SIMULATION)"]
    D --> D2["实际侧: 关联账本归因 (LEDGER_REPLAY)"]
    D1 --> E{"证据完整且已到期?"}
    D2 --> E
    E -- "否" --> E1["标记 INSUFFICIENT_DATA"]
    E -- "是" --> F["落库 SETTLED / FACT_ONLY & 刷新向量"]
    F --> G["Playbook 正负反馈回写 & 负反馈自动熔断"]
    F --> H{"高信息量反思门控 (evaluate_reflection_gate)"}
    H -- "未命中" --> I["保留 FACT_ONLY 客观事实摘要"]
    H -- "命中" --> J["四维观察期增量事实采集 (evidence.py)"]
    J --> K["构建 ORIG/SUBS 证据目录 & LLM 深度复盘 (generation.py)"]
    K --> L["反篡改与时序校验通过 -> 升级 ANALYZED & 刷新向量"]
    L --> M["增量蒸馏 Playbook 准则 (playbook.py)"]
    M --> N["版本化治理 (ADD / MERGE / REVISE / RETIRE)"]
    I --> O["点时混合检索 (pgvector / 本地余弦 + BM25 + 元数据 RRF)"]
    L --> O
    N --> P["按市场体制过滤活跃 Playbook"]
    O --> Q["跨标的去重 / 体制隔离 / 正反均衡组装"]
    P --> R["辩论与终审阶段注入 (fetch_memory_evidence_for_judge)"]
    Q --> R
```

### 7.2 核心数据模型与状态流转

持久化模型定义于 `src/fin_arbiter/memory/models.py` 与 `src/fin_arbiter/memory/schema.py`，采用两张核心表承载全部生命周期：

| 数据表 / ORM 实体 | 职责 | 状态与枚举 | 关键字段与约束 |
| :--- | :--- | :--- | :--- |
| `agent_memories` (`AgentMemory`) | 单表整合观察计划、双轨结算、反思内容与检索向量 | `status`: `PENDING` / `INSUFFICIENT_DATA` / `SETTLED`<br>`reflection_type`: `FACT_ONLY` / `ANALYZED` | `decision_id`（外键级联）、`observation_days`、`start_date` / `due_date` / `due_at`、`settled_at`、`available_at`、`advice_result`、`actual_result`、`structured_analysis`、`evidence_snapshot`、`embedding`（PostgreSQL `pgvector` 或 SQLite JSON 向量） |
| `agent_playbooks` (`AgentPlaybookRule`) | 版本化跨标的全局交易准则（Procedural Playbook） | `status`: `DRAFT` / `ACTIVE` / `RETIRED`<br>`operation`: `ADD` / `MERGE` / `REVISE` / `RETIRE`<br>`applicable_regime`: `ALL` / `BULLISH` / `NEUTRAL` / `BEARISH` | `(rule_id, version)` 唯一约束、`rule_text`、`applicable_scope`、`invalidation_conditions`、`source_memory_ids`、`replaces_rule_ids`、`helpful_count` / `contradicted_count`、`effective_at` / `retired_at`、`approved_by` |

### 7.3 观察期日历、双轨结算与盘后自动调度

结算逻辑由 `memory/settlement.py`、`memory/service.py`、`memory/batch.py` 与 `memory/scheduler.py` 协同实现：

1. **观察交易日历推算（`resolve_observation_days` / `compute_trading_calendar_timeline`）**
   - 默认按裁决 `holding_horizon` 映射观察期交易日数：`SHORT_TERM = 10`、`MEDIUM_TERM = 30`、`LONG_TERM = 60`（未指定时默认 `30`，创建请求支持显式覆盖 `1–250`）。
   - 以上海时区（UTC+8）推算交易日历：2024–2027 年直接查内置上交所休市表（`SSE_STATUTORY_HOLIDAYS`，零网络开销）；跨出内置年份区间（如 2028 年及以后或 2024 年以前）时自动懒加载并按天缓存 AkShare 交易所真实交易日历（`fetch_sse_trading_calendar`），离线或超出已公布区间时安全回退至工作日规则。若研究完成时间在交易日 `09:30` 前，则当日为观察首日，否则顺延至下一交易日；到期时刻 `due_at` 定为第 N 个交易日收盘 `15:00`（转 UTC）。
2. **提前结算触发（`detect_early_settlement`，按优先级）**
   - `ACTUAL_LIQUIDATION`：观察期内关联实盘成交买入后净持仓归零。
   - `STRATEGY_EXIT`：看多/持有类裁决（`BUY` / `STRONG_BUY` / `HOLD`）后续出现同标的明确退出裁决（`HIGH_RISK_AVOID`，或 `REDUCE` 且建议仓位为 `0%`）。
   - `STOP_LOSS_HIT` / `TARGET_PROFIT_HIT`：未拒单的看多/持有类裁决在观察期内日线触及止损价（`low <= stop_loss` 或 `close <= stop_loss`）或目标价（`high >= target` 或 `close >= target`）。
   - `MATURITY`：未触发提前条件，按原定到期日收口。
3. **建议侧模拟结算（`evaluate_advice_settlement` / `classify_advice_outcome`）**
   - 强制校验关联的 `BacktestRun` 必须为 `DECISION_SIMULATION` 模式、恰好包含当前单一 `decision_id`、区间完整覆盖 `[start_date, effective_end_date]`、各日收盘行情具备可用时间且 `performance.is_complete == True` 无缺口；任一不满足即落 `INSUFFICIENT_DATA`。
   - 结果判定口径（死区 `±0.5%`）：
     - `BUY` / `STRONG_BUY` / `HOLD`：模拟收益率 `>= +0.5%` 记 `PROFIT`，`<= -0.5%` 记 `LOSS`，其间记 `BREAK_EVEN`；挂单被拒/过期或无有效收益记 `UNEXECUTED`。
     - `REDUCE`：按标的涨跌反向判定，观察期标的下跌 `<= -0.5%` 记 `PROFIT`（减仓有效），上涨 `>= +0.5%` 记 `LOSS`（提前减仓机会成本），其间记 `BREAK_EVEN`。
     - `WATCH` / `HIGH_RISK_AVOID`：默认记空仓观望达标 `WATCH_OBSERVED`；仅当同时满足 **标的涨幅 `>= 10.0%`**、**相对沪深 300 超额 `>= 5.0%`**（有基准时）且 **波幅 `>= 2.5x ATR`**（有 ATR 基线时），才判定为 `MISSED_OPPORTUNITY`（踏空错失）。
4. **实际执行侧账本归因（`evaluate_actual_execution`）**
   - 过滤超出截断时间及已被 `REVERSAL` 冲正的关联成交；无有效成交记 `NOT_EXECUTED`。
   - 若存在关联成交，须提供 `LEDGER_REPLAY` 回放证据；若账户在观察期内存在该标的的其它来源分录（持仓归属存在歧义），系统拒绝将整账户盈亏分摊至单次裁决并保留 `INSUFFICIENT_DATA`；无混杂时核算独立 `attributed_pnl` 与相对建议入场区间中值的 `slippage_pct`。
5. **PIT 可见时刻、盘后批量结算与自动调度器（`batch.py` / `scheduler.py`）**
   - 记忆最早可见时间固定为 `available_at = max(due_at, data_available_at, settled_at)`，杜绝未来信息提前可见。
   - `batch.py` 中的 `settle_due_memories` 支持扫描 `PENDING` 记录，缺失模拟回测时自动拉取未复权日线构建 `DECISION_SIMULATION` 运行并完成结算；同批次、同标的、同方向且同收口日触发多次结算时，`_deduplicate_batch_deep_reflections` 仅保留最新裁决记忆进入深度复盘。
   - `scheduler.py`（`EvolutionScheduler`）随 FastAPI `lifespan` 启动后台盘后定时循环，在交易日收盘后自动触发到期结算、门控反思与 Playbook 蒸馏，并通过 `/api/v1/memories/auto-settle/*` 暴露状态与手动触发接口。

### 7.4 反思门控与可追溯深度复盘

为了避免对常规低波动样本进行噪音归因，系统在结算后通过 `evaluate_reflection_gate` 筛选高信息量样本进入 LLM 深度复盘，其余样本仅保留程序生成的客观事实摘要（`FACT_ONLY`）。

**门控触发条件（满足任一即可，且前提为建议侧 `SETTLED`）：**
- 触发终局提前结算：`STOP_LOSS_HIT` 或 `STRATEGY_EXIT`；
- 建议侧判定为 `MISSED_OPPORTUNITY`（踏空）；
- 看多/持有类裁决亏损，且模拟收益率 `<= -5.0%` 或最大回撤幅度 `>= 8.0%`；
- `REDUCE` 盈利且标的观察期跌幅 `<= -5.0%`；
- 核心涨跌幅绝对值 `>= 15.0%`，或超常态波动 `>= 2.5x ATR` 且涨跌幅绝对值 `>= 3.0%`（缺乏 ATR 基线时退化为 `>= 10.0%`）；
- 高置信看多（`STRONG_BUY`，或 `BUY` 且 `confidence_score >= 80`）后出现模拟亏损；
- 实盘滑点绝对值 `>= 3.0%`，或建议模拟盈利 `> 3.0%` 但实盘归因亏损。

**四维增量事实采集与可追溯复盘（`evidence.py` / `generation.py`）：**
- `collect_subsequent_evidence` 严格按 `[min(start_date, completed_at_cst_date), due_date]` 的 PIT 时间窗采集四维客观事实：**大盘基准与量价摘要**、**主力与板块资金流向**、**观察期新披露公告与财报**（上限 8 条）、以及**突发事件**（可选同花顺异动归因及 `enable_web_search` 开启后的严格 PIT 联网检索）；任何缺失维度均写入 `unavailable_dimensions`。
- `build_evidence_catalog` 强制校验 `status == SETTLED`、`due_at <= now`、`available_at <= now`，将决策前原始依据编号为 `ORIG_xx`，将观察期后续事实编号为 `SUBS_xx`。
- `generate_structured_reflection` 生成 `StructuredReflectionAnalysis`（含原判断逐项复核 `judgment_reviews`、结果评价、过程独立评价、归因假设、条件性可复用教训与局限说明），并经 `validate_reflection_analysis` 执行硬校验：严禁引用白名单之外的编号、严禁时序倒错、判定为 `FULFILLED` 或 `FALSIFIED` 时必须同时提供原始与后续双侧证据、`outcome_type` 不得与程序结算冲突，且教训强制区分 `TRADING_RULE` 与 `PROCESS_OR_DATA_NOTE`。校验失败时自动携带失败原因重试 1 次。

### 7.5 点时混合检索与市场体制隔离

检索引擎实现于 `src/fin_arbiter/memory/retrieval.py`，辩论与终审阶段注入编排位于 `src/fin_arbiter/memory/service.py`（`fetch_memory_evidence_for_judge`）：

- **PIT 硬过滤（`_pit_conditions`）**：所有查询首先施加 `status == 'SETTLED'`、`available_at <= as_of`、`settled_at <= as_of`、`due_at <= as_of`。
- **三路召回 + RRF 倒数秩融合（`_search_memories_hybrid`）**：
  - 未传入 `query_text` 时执行结构化精确过滤并按 `available_at DESC` 排序；
  - 传入 `query_text` 时并行执行三路召回（每路取 Top-30）：
    1. **向量召回**（权重 `1.0`）：PostgreSQL 环境下走 `pgvector` 原生 `<=>` 余弦距离（同表 PIT 过滤，相似度阈值 `>= 0.30`）；SQLite 模式自动退化为本地余弦相似度；若未配置 Embedding 或接口不可用则自动降级；
    2. **BM25 召回**（权重 `1.0`）：`jieba.lcut_for_search` 分词 + `BM25Okapi`（对小语料库做平滑 IDF 处理）；
    3. **元数据匹配**（权重 `0.8`）：同标的 `+3`、同行业 `+2`、同策略 `+1`。
  - 融合得分采用 `RRF_K = 60`：$\text{score}(m) = \sum_i \frac{w_i}{60 + \text{rank}_i(m)}$；对 `ANALYZED` 深度复盘记录乘以 `1.15` 加权系数。
- **辩论/终审注入控制与体制隔离**：
  - 支持将静态全局 `Playbook` 与动态个案 `RAG` 分离注入（`JudgeMemoryEvidence`），并写入审计凭据 `MemoryProvenanceRecord`；请求级 `MemoryContext` 支持 `lazy_settle`。
  - **跨标的去重**：非当前标的的候选按 `stock_code` 去重，每只历史标的仅保留 RRF 最高分 1 条。
  - **跨标的体制隔离**：当当前市场体制为 `BEARISH` 或 `NEUTRAL` 时，自动过滤来源于 `BULLISH` 体制且非风险/亏损案例的跨标的上涨样板。
  - **正反对照均衡召回**：有跨标的候选时为跨标的预留槽位（同标的上限 `max(1, max_memories - 1)`）；跨标的槽位 `>= 2` 时，优先从风险池与非风险池各取最高分 1 条，再按 RRF 顺序补齐，并严守 `max_memories`（默认 `3`）与 `max_chars`（默认 `1500`）字符预算。

### 7.6 Playbook 规则蒸馏、反馈归因与自动熔断

Playbook 引擎位于 `src/fin_arbiter/memory/playbook.py`，反馈回写与熔断位于 `src/fin_arbiter/memory/service.py`：

- **蒸馏准入与防噪音（`select_distillable_memories`）**：仅筛选尚未被任何规则消费、非纯噪音归因且包含 `HIGH` 或 `MEDIUM` 置信度 `TRADING_RULE` 的 `ANALYZED` 记忆。默认触发门槛 `PLAYBOOK_DISTILL_MIN_MEMORIES = 3`，单批最大输入 `PLAYBOOK_DISTILL_MAX_MEMORIES = 15`。
- **演进动作与体制分桶配额（`distill_playbook` / `approve_playbook_rule`）**：
  - 支持 `ADD`、`MERGE`、`REVISE`、`RETIRE` 四类动作；全量蒸馏时 `ADD` 须由至少 `2` 条不同记忆支撑，且单批最多新增 `2` 条；`REVISE` 要求输出完整新表述以替代旧条件，代码层自动防止元数据退化。
  - `ALL`、`BULLISH`、`NEUTRAL`、`BEARISH` 四个体制桶各自独立适用上限（默认 `PLAYBOOK_MAX_ACTIVE_RULES = 8`）；自动审批按 `RETIRE → MERGE → REVISE → ADD` 顺序执行，单桶满槽时仅按净分（`helpful_count - contradicted_count`）淘汰同体制桶内最弱规则，不误杀休眠体制中的已沉淀规则。
  - 提示词渲染预算默认 `PLAYBOOK_PROMPT_MAX_CHARS = 1600`，单体制下先按净分稳定排序，再将 `ALL` 通用规则与当前体制规则交替注入。
  - 人工治理能力：支持直接新建、原地更新草案或版本化修订生效规则、审批/淘汰、撤回演进并恢复旧版本（`rollback_playbook_rule`）以及物理删除。
- **实战反馈归因与自动熔断（`apply_playbook_feedback_for_decision` / `evaluate_playbook_circuit_breakers`）**：
  - 记忆结算完成时幂等回写：仅对决策摘要或辩论结论中显式引用了 `PB-xxx` 编号的规则计入反馈，并按 `(rule_id, version)` 精准回写。
  - `PROFIT` 或 `WATCH_OBSERVED` 且标的跌幅 `<= -3.0%` 时 `helpful_count += 1`；`LOSS` 或 `MISSED_OPPORTUNITY` 时 `contradicted_count += 1`；中性结果不计数。
  - **负反馈自动熔断**：对自动审批生效（`approved_by == "AUTO"`）的 `ACTIVE` 规则，当总反馈数 `>= 4` 且 `contradicted_count > helpful_count`，或总反馈数 `>= 6` 且 `contradicted_count >= helpful_count` 时自动置为 `RETIRED`；人工审批规则（`approved_by == "HUMAN"`）不触发自动熔断。

---

## 8. 事件驱动策略回测引擎（`backtest/`）

回测引擎位于 `src/fin_arbiter/backtest/`，采用事件驱动架构与冻结数据快照，支持**账本净值回放（`LEDGER_REPLAY`）**与**投研决策模拟（`DECISION_SIMULATION`）**两种在线模式（运行结果落库 `backtest_runs` 表），同时通过 `pit_runner.py` 封装后台多臂 PIT 历史策略回测任务管理。

### 8.1 PIT 数据构建与时间截断防穿越

数据契约与防穿越校验位于 `src/fin_arbiter/backtest/data.py` 与 `schema.py`：

- **强制未复权口径**：`BacktestDataBundle.price_basis` 固定为 `"UNADJUSTED"`，将除权除息（现金分红、送转股）作为独立企业行动事件按时间点显式核算，避免前复权序列引入未来分红因子或破坏真实手数/现金流守恒。
- **信号起点反穿越（`resolve_signal_time`）**：以研究完成时刻 `ResearchArchive.completed_at`（UTC）作为信号可用时刻 `signal_available_at`，并核查决策底稿快照中的 `trade_date`、`sentiment_date`、`news_date` 不得晚于完成日（上海时区），否则抛出 `PITViolationError`。
- **数据包完整性校验（`IndexedDataBundle`）**：校验交易日历连续无重复、日线开收盘可用时间不早于开收盘时刻、交易规则生效区间不重叠、企业行动公告日期不晚于股权登记日。
- **时点收盘估值（`close_at`）**：仅允许读取 `close_available_at <= at` 的收盘价。标的停牌时允许回溯停牌前最近可用收盘价并标记 `is_stale = True`；若期间跨越已公告除权日或存在数据缺口，直接返回 `None` 不做插值猜测。
- **自动数据包组装（`build_auto_data_bundle`）**：请求未显式传入 `data_bundle` 时，引擎自动并发拉取未复权日 K、交易日历（FtShare → 沪深 300 指数日期 → 工作日回退）、按板块计算涨跌停（主板 `10%`、创业板/科创板 `20%`、北交所 `30%`）以及分红送转企业行动（FtShare 优先，无 Key 时降级 AkShare）。

### 8.2 事件时间轴、两阶段撮合与成本模型

核心撮合逻辑位于 `src/fin_arbiter/backtest/engine.py`（全程采用 `Decimal` 38 位十进制精度与 8 位小数截断 `quantize_8`）：

1. **确定性事件时间轴（`_build_timeline_events`）**：按 `(timestamp, priority, tie_breaker)` 全局排序回放：基线初始化（`5`）→ 除权（`10`）→ 派息（`20`）→ 送转上市（`21`）→ 开盘撮合（`25`）→ 账本流水（`30`）→ 决策信号入队（`40`）→ 收盘条件单结算（`60`）→ 股权登记（`70`）→ 日终估值切片（`90`）。决策信号统一排期至严格晚于信号日的下一个交易日执行。
2. **两阶段撮合机制**：
   - **Stage 1 开盘撮合（09:30，先卖后买）**：校验信号可用性、停牌、涨跌停与交易规则。市价清仓单及开盘价落入建议区间的买卖单按开盘价加滑点成交（买入若开盘价 `<= stop_loss_price` 直接拒单）；未触及区间的条件单转入盘中队列。
   - **Stage 2 盘中 OHL 条件单结算（15:00，先买后卖）**：采用先买后卖防止买单透支同日盘中卖出释放的现金，依据当日 `low <= max_price` 或 `high >= min_price` 判定触达并拦截全天一字涨跌停订单。
3. **A 股规则、滑点与费用模型**：
   - 买入最低 `100` 股、买卖步长 `100` 股、允许零股一次性清仓、`T+1` 按买入批次锁定、最小变动价位 `0.01` 元。
   - 滑点按基点与 tick 叠加偏移（自动数据包默认买卖各 `5 bps`，记忆批量结算默认 `0 bps`），偏移后超出涨跌停价拒单。
   - 默认费率：佣金成交额 × `0.025%`（最低 `5.00` 元）、过户费双边 `0.001%`、印花税卖出 `0.05%`。
   - 完整核算现金分红与送转股；`LEDGER_REPLAY` 模式同步输出合规诊断 `DiagnosticViolation`；每笔状态变更强制校验资金、持仓与批次守恒不变量。

### 8.3 核心绩效指标与缺口保护

绩效核算位于 `src/fin_arbiter/backtest/metrics.py`（`PerformanceCalculator`）：

- **事件时点份额净值法（Unitized Time-Weighted NAV）**：以初始总权益初始化等额份额（初始 `NAV = 1.0`），外部出入金或期初持仓转入时按瞬时净值增减份额 $\Delta U = \frac{\text{CF}}{\text{NAV}_{t^-}}$，准确剔除资金进出对收益曲线的扰动。
- **核心汇总指标**：`total_return`（$\text{NAV}_{\text{end}} - 1$）、`max_drawdown`、`total_pnl`（已实现 + 未实现 + 分红）、`total_fees`、`total_trades`、`filled_trades`、`rejected_trades`。
- **估值缺口保护（`is_complete` / `data_gaps`）**：区间内出现任意一日持仓或资金流估值缺失、未公布企业行动或不支持的配股事件时，`is_complete` 置为 `False` 且 `total_return` / `max_drawdown` / `total_pnl` 置为 `None`。

---

## 9. 模型路由、动态配置与可观测性（`core/`）

### 9.1 快/慢双模型路由与深度思考支持（`core/llm.py`）

FinArbiter 通过 `get_chat_model` 将不同认知复杂度的节点路由至两档模型，以平衡延迟、成本与决策质量：

| 模型档位 | 配置项 | 默认承担模块 | 独立凭证与思考强度 |
| :--- | :--- | :--- | :--- |
| **快模型**（Quick） | `QUICK_MODEL_NAME` | `DispatcherAgent`、四维分析师团队、`DebateArena`（多空双研究员与备忘录汇总）、`ScreenerPlannerAgent`、会话增量摘要 | 使用 `OPENAI_API_KEY` / `OPENAI_API_BASE` 与 `QUICK_REASONING_EFFORT` |
| **深度模型**（Deep） | `DEEP_MODEL_NAME` | `JudgementJudge`（终审裁判）、`PortfolioManagerAgent`（组合管理师）、深度复盘生成（`memory/generation.py`）与 Playbook 准则蒸馏（`memory/playbook.py`，未配置时回退快模型） | 当目标模型等于 `deep_model` 时，优先使用 `DEEP_API_KEY` / `DEEP_API_BASE`（未设则回退主网关）与 `DEEP_REASONING_EFFORT` |

关键实现细节：
- **推理字段透传（`_ReasoningChatOpenAI`）**：继承 `ChatOpenAI`，覆写 `_create_chat_result` 与 `_convert_chunk_to_generation_chunk`，将 OpenAI 兼容网关返回的扩展 `reasoning_content` / `reasoning` 字段透传至 `AIMessage.additional_kwargs["reasoning_content"]`，供 `DispatcherAgent` 拆分为折叠思考轨迹与对外可见正文。
- **结构化输出与容错（`generate_structured_output`）**：统一使用 `with_structured_output(response_model, method="function_calling", include_raw=True)`，兼容原样提取 `tool_calls` 参数并自动补全缺失的 `stock_code`/`summary`；Pydantic 校验失败时（超时与取消信号除外）将异常原因与上一次生成的参数回喂模型重试一次。
- **预算接管重试**：当 `ExecutionContext.enforce_budget=True` 时，`get_chat_model` 会将 `timeout` 裁剪为剩余预算并将底层 SDK `max_retries` 设为 `0`，避免客户端静默重试绕过预算账本计数。

### 9.2 三级动态配置与热生效（`core/config.py`）

`Settings` 通过非数据描述符动态解析配置，生效优先级为：
**数据库运行时覆盖（`app_settings` 表） > 环境变量（`.env` / 进程环境） > 内置默认值**。

支持在不重启服务的情况下通过配置接口热更新模型、数据源、沙箱参数与 Langfuse 密钥；更新时会递增 `_settings_version` 并触发注册的监听器（例如清空 Langfuse 缓存客户端、促使 `DispatchToolExecutor` 重建 `AnalystTeam` 与 `FinArbiter`）。注意 `DATABASE_URL` 与 `SANDBOX_OUTPUT_DIR` 标记为 `editable=False`，仅允许启动环境决定。完整的环境变量清单与配置方式请参阅 [部署与配置](./deployment-and-config.md)。

### 9.3 Langfuse 可选链路追踪（`core/observability.py`）

Langfuse 集成遵循「未配置零开销、异常静默降级」原则：
- **开关条件**：仅当 `LANGFUSE_PUBLIC_KEY` 与 `LANGFUSE_SECRET_KEY` 均非空时惰性初始化进程级 `Langfuse` 客户端单例（配置热更新时自动重置）。
- **零侵入注入**：`ExecutionContext` 初始化时创建关联的 LangChain `CallbackHandler`；所有 LangChain/LangGraph 调用通过 `build_langchain_config` 注入回调与追踪元数据（`langfuse_session_id`、`fin_arbiter_task_id`、`stage`、`stock_code` 与去重 `langfuse_tags`）。无活跃回调时不向调用配置注入额外键。
- **异步刷新与关闭**：独立仲裁或异步任务结束时通过守护线程调用 `flush_langfuse_async()` 异步上报，不阻塞主链路；FastAPI 停机阶段调用 `shutdown_langfuse()` 完成最终刷新与清理。

---

## 10. 设计取舍与已知边界

1. **单机协程调度而非分布式队列**：`TaskManager` 将在途任务保存在进程内存字典中，依托 PostgreSQL / SQLite 实现状态持久化、幂等去重与重启收割。这大幅降低了个人与小团队的部署复杂度（无需额外部署 Redis/Celery），但也意味着当前架构面向单进程实例，不支持多副本水平扩展抢占同一任务队列。
2. **数据可得性与 PIT 边界**：全市场实时选股在未配置 `FtShare` 时会降级至 `AkShare`，但历史 `as_of_date` / `trade_date` 回溯严格依赖 `FtShare` 的 PIT 快照；账户实时估值依赖新浪批量行情，行情缺失或无交易日期时宁可阻断仓位校验也不使用陈旧成本估算总权益。
3. **LLM 决策与程序化风控的职责划分**：模型负责多维证据整合、语义规划与定性权衡；所有涉及财务账本合法性、现价/标的锁定、买卖价位几何顺序、ATR 止损缓冲、现金与 T+1 可卖校验、组合槽位与仓位上限的硬约束，均由 Pydantic 校验器与确定性护栏代码强制执行，模型无法越权改写。
4. **上下文压缩的精度权衡**：两步 Compaction 通过 P0 权威事实回填防止数字幻觉，但早期工具的冗长论述在折叠或增量摘要后会损失细节；当单轮原始输入本身已超过 `ContextBudget.input_limit` 时，系统会直接抛出 `BudgetExhaustedError` 提示精简输入或新建会话，而不是静默截断当前用户核心事实。
