# FinArbiter HTTP API 与 Web 控制台使用说明

本文档基于后端 FastAPI 路由实现与前端 React Web 应用源码整理，提供完整的 HTTP 接口参考、SSE 流式事件协议说明以及 Web 控制台各页面功能指南。

---

## 1. API 概览与通用约定

### 1.1 服务入口与路由前缀

后端服务基于 FastAPI 构建（入口模块 `fin_arbiter.api.app:app`，默认开发监听 `http://127.0.0.1:8000`）：

- **交互式文档**：Swagger UI 位于 `/docs`，ReDoc 位于 `/redoc`。
- **存活探针**：`GET /health` 直接挂载在根路径，不带版本前缀。
- **业务接口**：所有业务路由统一挂载在 `/api/v1` 前缀下，共包含 10 个路由模块（含记忆模块下的 `/memories` 与 `/playbooks` 两组路由）。
- **生命周期行为**：服务启动时自动执行数据库幂等建表、从数据库加载运行时配置覆盖项、恢复未完成的持久化异步任务并启动盘后自动进化结算调度器；若检测到前端构建产物（`FIN_ARBITER_STATIC_DIR` 或 `web/dist`），自动挂载静态资源与 SPA 路由回退；停机时关闭定时调度器、终止在途 PIT 回测与研究任务、刷新 Langfuse 追踪并释放数据库连接池。

### 1.2 响应格式约定

API 存在两种响应体风格，调用方需注意区分：

1. **标准业务封装（`ApiResponse<T>`）**：除 `/api/v1/tasks/*` 与 SSE 流式端点外，其余 JSON 接口统一返回 `ApiResponse` 外壳：
   ```json
   {
     "code": 200,
     "message": "success",
     "data": {}
   }
   ```
2. **裸 DTO 响应**：`/api/v1/tasks/*` 任务运行时接口直接返回对应的 Pydantic 响应对象（无 `code/message/data` 包装），以便与 HTTP 状态码（`202 Accepted`、`204 No Content`、`409 Conflict` 等）及流式订阅语义直接对齐。

### 1.3 同步、直连流式与异步任务模式

系统针对投研交互提供三种调用模式：

| 模式 | 对应端点 | 适用场景 | 持久化与续传 |
| --- | --- | --- | --- |
| 同步对话 / 评估 | `POST /api/v1/dispatch/chat`、`POST /api/v1/arbitrate` | 脚本集成、短耗时单次调用 | 可通过 `archive=true` 归档结果，不支持断线续传 |
| 直连 SSE 流式 | `POST /api/v1/dispatch/stream`、`POST /api/v1/arbitrate/stream` | 无需任务队列的实时流式消费 | 无事件序号持久化，断连即中断 |
| 异步持久化任务 | `POST /api/v1/tasks` + `GET /api/v1/tasks/{task_id}/events` | Web 控制台主流程、长耗时多轮研究 | 持久化至数据库，支持幂等创建、取消、会话多轮记忆及 `Last-Event-ID` 断线续传 |

### 1.4 SSE 流式事件协议

所有 SSE 端点均返回 `Content-Type: text/event-stream`，并携带 `Cache-Control: no-cache`、`Connection: keep-alive`、`X-Accel-Buffering: no` 响应头。不同端点的帧结构如下：

#### （1）调度直连流（`POST /api/v1/dispatch/stream`）

每帧仅输出 `data: <JSON>\n\n`，载荷结构为 `DispatchStreamEvent`：
- 字段：`event`、`stage`、`message`、`data`
- `event` 取值：
  - `think`：意图研判、推理规划或综合推理阶段
  - `tool_start`：原子工具开始执行
  - `tool_progress`：工具内部子阶段进度（如四维分析进度、组合配置进度）
  - `tool_done`：工具执行完成并附带耗时与结构化卡片摘要
  - `complete`：全部流程结束，`data` 为完整 `DispatchResponse`（若 `archive=true`，已附带落库后的 `archive` 凭据）
  - `error`：预算耗尽或流程异常中断

#### （2）综合评估直连流（`POST /api/v1/arbitrate/stream`）

每帧输出 `data: <JSON>\n\n`，载荷结构为 `ArbitrateStreamEvent`：
- 字段：`event`、`stage`、`message`、`data`、`timestamp`
- `event` 取值：`stage_start`、`analyst_ready`、`debate_update`、`judgement_ready`、`complete`、`error`

#### （3）异步任务持久化事件流（`GET /api/v1/tasks/{task_id}/events`）

支持通过 `Last-Event-ID` 请求头或 `after_seq` 查询参数指定起始游标（`Last-Event-ID` 优先），按序号顺序重放历史事件并持续轮询新事件：
- **业务事件帧**（带持久化递增序号 `id`）：
  ```text
  id: 3
  event: tool_start
  data: {"event":"tool_start","stage":"工具调用","message":"...","data":{...}}
  ```
- **保活心跳注释**：无新事件时每 15 秒发送一次 `: heartbeat\n\n`，客户端应忽略注释行且不更新游标。
- **终态控制帧**（无 `id` 字段，事件排空后发送并关闭流）：
  ```text
  event: task_status
  data: {"task_id":"...","status":"SUCCEEDED","error_message":null,"stop_reason":null}
  ```
- **流读取异常帧**：数据库读取失败时发送 `event: error` 并终止流。

### 1.5 CORS 与错误处理机制

- **CORS 策略**：当前应用默认启用 `CORSMiddleware`，配置为 `allow_origins=["*"]`、`allow_credentials=True`、`allow_methods=["*"]`、`allow_headers=["*"]`。生产环境暴露公网前建议在反向代理层或源码中收敛允许来源。
- **错误响应格式**：HTTP 异常遵循 FastAPI 标准格式 `{"detail": "<错误信息或校验错误列表>"}`。常见状态码语义如下：
  - `400 Bad Request`：业务参数非法（如时间范围倒置、无效行业筛选、非法记忆或回测操作）。
  - `404 Not Found`：目标资源不存在（任务、账户、档案、回测记录、记忆或准则 ID 不存在）。
  - `409 Conflict`：状态冲突（同 `idempotency_key` 载荷不一致、任务未进入终态时请求 `/result`、SSE 游标超出 `max_seq`）。
  - `422 Unprocessable Content`：请求体 Schema 校验失败、非法标的代码、非法账本操作、调度预算耗尽（`BudgetExhaustedError`）或不支持动态修改的配置键。
  - `500 Internal Server Error`：未捕获的服务端内部异常。
  - `503 Service Unavailable`：PostgreSQL 未配置或不可连接、外部行情快照服务不可用、账户配置异常。

---

## 2. 分模块 HTTP API 参考

### 2.1 健康检查（Health）

| 方法 | 路径 | 用途 | 关键返回字段（`data`） |
| --- | --- | --- | --- |
| `GET` | `/health` | 服务存活探针与当前数据源模式查询 | `status`（`"UP"`）、`timestamp`、`version`（`"0.1.0"`）、`data_mode` |

`data_mode` 取值反映当前生效的行情与财报数据源组合：`ftshare+hithink`、`ftshare+akshare_fallback`、`hithink+akshare_fallback` 或 `akshare_fallback`。

---

### 2.2 研究调度交互（`/api/v1/dispatch`）

基于 LangChain 主控智能体解析自然语言诉求，动态编排标的检索、量化选股、四维分析、多空辩论、联网检索、Python 沙箱计算与历史记忆召回等原子工具。

| 方法 | 路径 | 用途 | 响应类型 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/dispatch/chat` | 同步自然语言投研交互，返回完整结论、轨迹与底稿 | `ApiResponse[DispatchResponse]` |
| `POST` | `/api/v1/dispatch/stream` | SSE 流式推送思考规划、工具执行进度与最终结果 | `text/event-stream` |
| `POST` | `/api/v1/dispatch/attachments` | 上传对话图片附件（PNG/JPG/WEBP/GIF Data URL，≤ 8MB） | `ApiResponse[AttachmentUploadResponse]` |
| `GET` | `/api/v1/dispatch/attachments/{filename}` | 读取已上传的对话图片附件 | `FileResponse`（图片二进制） |
| `GET` | `/api/v1/dispatch/sandbox-charts/{filename}` | 读取 Python 沙箱生成的 `.png` / `.svg` 图表文件 | `FileResponse`（图片二进制） |

**请求体（`DispatchChatRequest`）**：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `query` | `string` | 是 | - | 自然语言投研问题（`min_length=1`） |
| `history` | `list[dict] \| null` | 否 | `null` | 历史对话消息序列 |
| `use_account` | `bool` | 否 | `false` | 是否绑定当前配置的持仓账本账户进行持仓上下文与执行约束校验 |
| `account_id` | `UUID \| null` | 否 | `null` | 指定绑定的持仓账户 ID；留空按默认规则解析 |
| `use_memory` | `bool` | 否 | `false` | 是否启用基于 Point-in-Time 反思经验与 Playbook 注入 |
| `archive` | `bool` | 否 | `false` | 是否将研究与裁决结果持久化归档；与 `use_memory=true` 同时开启时，会自动为新产出裁决建立观察计划 |

**请求示例**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/dispatch/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "深度分析 600519 贵州茅台的配置价值与操作区间",
    "use_account": true,
    "use_memory": true,
    "archive": true
  }'
```

**响应核心字段（`DispatchResponse`）**：
- `query` / `answer`：原始问题与最终 Markdown 投研答复。
- `thinking_steps`：主控分轮思考步骤（含 `round`、`stage`、`content`、`reasoning`、`planned_tools`、`code_blocks`）。
- `tool_records`：工具调用轨迹（`tool_call_id`、`tool_name`、`arguments`、`output_summary`、`elapsed`）。
- `artifacts`：结构化业务底稿，包含 `resolved_stocks`、`screening_candidates`、`screening_summaries`、`analyst_bundles`、`arbitration_reports`、`account_positions`、`portfolio_plan`、`portfolio_buy_tranches`、`web_search_results`、`analysis_results`、`failed_arbitrations`、`screener_failure`、`exhausted`。
- `total_elapsed` / `token_usage` / `context_window`：耗时、全链路 Token 账本与上下文窗口快照。
- `archive`：归档凭据（`status`: `NOT_REQUESTED | SAVED | FAILED`、`research_id`、`decision_ids`、`error`）。

---

### 2.3 个股综合评估（`/api/v1/arbitrate`）

直接调用多智能体个股综合评估工作流（四维分析师并行采掘 -> 多空对抗辩论 -> 终审裁决与程序化风控校验），跳过主控意图调度层。

| 方法 | 路径 | 用途 | 响应类型 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/arbitrate` | 同步执行个股综合评估，返回完整 `ArbitrationResult` | `ApiResponse[ArbitrationResult]` |
| `POST` | `/api/v1/arbitrate/stream` | SSE 流式推送各审级阶段事件与最终结果 | `text/event-stream` |

**请求体（`ArbitrateRequest`）**：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `ticker` | `string` | 是 | - | A 股股票代码（6~10 字符，如 `600519` 或 `002475`） |
| `as_of_date` | `string \| null` | 否 | `null` | DTO 预留的历史切片基准日字段（格式 `YYYY-MM-DD`） |
| `holding_context` | `StockHoldingContext \| null` | 否 | `null` | 可选存量持仓上下文（`stock_code`、`is_holding`、`cost_price`、`holding_shares`、`unrealized_pnl_pct`、`current_position_pct`、`source` 等）；流式端点缺省时默认空仓假设上下文 |

**请求示例**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/arbitrate \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "600519",
    "holding_context": {
      "stock_code": "600519",
      "is_holding": true,
      "cost_price": 1520.0,
      "holding_shares": 100
    }
  }'
```

**响应核心字段（`ArbitrationResult`）**：
- `stock_code`：标的代码。
- `bundle`：四维分析师底稿聚合体（技术面、基本面、消息面、资金与情绪面的客观 `Fact` 与解读 `Report`）。
- `debate_record`：多空多轮辩论实录（`rounds`）及总结备忘录（`memo`：主导方、共识优势、共识风险、核心分歧、证伪离场条件）。
- `decision`（`FinalArbitrationDecision`）：
  - `rating`：`STRONG_BUY` / `BUY` / `WATCH` / `HOLD` / `REDUCE` / `HIGH_RISK_AVOID`
  - `holding_horizon`：`SHORT_TERM` / `MEDIUM_TERM` / `LONG_TERM`
  - `confidence_score`（0~100）、`current_price`、`recommended_position_pct`
  - 买入价位约束：`entry_price_low`、`entry_price_high`、`stop_loss_price`、`target_profit_price`、`entry_tranches`、`entry_reference_price`、`entry_reference_basis`、`risk_reward_ratio`（买入类评级严格满足 `止损价 < 建仓下沿 <= 建仓上沿 < 目标价` 且止损间距不小于 `0.8 * ATR14`）
  - 减仓价位：`exit_price_low`、`exit_price_high`（`REDUCE` 评级必填）
  - `executive_summary`、`position_sizing_rationale`、`review_conditions`
- `holding_context` / `execution_check`（`PASSED | BLOCKED` 及资金/可卖股数校验原因）/ `memory_provenance` / `stage_elapsed` / `total_elapsed`。

---

### 2.4 自适应量化选股（`/api/v1/screener`）

将自然语言选股诉求编译为多因子策略，执行本地量化初筛（支持快照因子与日 K 线复筛因子），并在候选数过多或过少时按反馈回路自动收敛。

| 方法 | 路径 | 用途 | 响应类型 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/screener/run` | 执行自然语言自适应选股 | `ApiResponse[ScreeningResult]` |

**请求体（`ScreenRequest`）**：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `query` | `string` | 是 | - | 自然语言选股意图或策略偏好 |
| `max_iterations` | `int` | 否 | `2` | 自适应反馈调节最大迭代轮次（范围 `1..5`） |

**请求示例**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/screener/run \
  -H "Content-Type: application/json" \
  -d '{
    "query": "低估值高股息蓝筹，市盈率低于15倍且未处于中期下跌趋势",
    "max_iterations": 2
  }'
```

**响应核心字段（`ScreeningResult`）**：
- `strategy`（`ScreenerStrategy`）：编译后的策略名、目标行业、宏观情绪、多因子 `criteria`、排序字段 `sort_by`、动态权重 `factor_weights`、行业中性开关与单行业上限等。
- `iterations`（`FeedbackIteration[]`）：每轮调节动作（`INITIAL` / `TIGHTEN` / `LOOSEN` / `CAP` / `RETAIN`）及前后候选数变化。
- `candidates`（`ScreeningCandidate[]`）：最终命中的候选股票池（含代码、简称、现价、涨跌幅、换手率、PE(TTM)、成交额、总/流通市值、命中因子及入选简评）。
- `summary`、`market_breadth`、`snapshot_metadata`、`trend_diagnostics`、`factor_quantiles`。

---

### 2.5 异步投研任务运行时（`/api/v1/tasks`）

Web 控制台工作台的核心后端支撑，提供持久化任务队列、LangGraph 检查点多轮对话、预算控制、取消与断线续传能力。**本模块所有 JSON 接口直接返回裸 DTO，不包裹 `ApiResponse`。**

任务状态枚举 `TaskStatus`：
- **非终态**：`PENDING`、`RUNNING`、`CANCELLING`
- **终态**：`SUCCEEDED`、`FAILED`、`CANCELLED`、`INTERRUPTED`

| 方法 | 路径 | HTTP 成功码 | 用途 | 关键参数 / 返回说明 |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/tasks` | `202` | 创建或幂等复用异步投研任务并后台执行 | 请求体 `TaskCreateRequest`；返回 `TaskCreateResponse`；同幂等键不同载荷返回 `409` |
| `GET` | `/api/v1/tasks` | `200` | 分页查询投研任务列表 | 查询：`status`、`thread_id`、`limit`(1~100, 默认20)、`offset`(>=0)；返回 `TaskListResponse` |
| `GET` | `/api/v1/tasks/{task_id}` | `200` | 获取单个任务详情与最近事件（最多 200 条） | 返回 `TaskDetailResponse`（含 `request_payload`、`budget_limits`、`budget_usage`、`events`） |
| `POST` | `/api/v1/tasks/{task_id}/cancel` | `200` | 标记取消意图并通知后台协程停止 | 返回更新后的 `TaskDetailResponse` |
| `GET` | `/api/v1/tasks/{task_id}/result` | `200` | 获取终态任务最终产出 `DispatchResponse` | 返回 `TaskResultResponse`；任务未进入终态时返回 `409` |
| `GET` | `/api/v1/tasks/{task_id}/events` | `200` | 订阅持久化任务事件流（SSE） | 查询 `after_seq`(默认0)、请求头 `Last-Event-ID`（优先）；游标超界返回 `409` |
| `GET` | `/api/v1/tasks/threads/{thread_id}/messages` | `200` | 获取会话线程持久化多轮消息及最近一次上下文窗口快照 | 返回 `ThreadMessagesResponse`（`thread_id`、`messages`、`context_window`） |
| `POST` | `/api/v1/tasks/threads/{thread_id}/truncate` | `200` | 按轮次截断会话检查点历史以便覆盖重新生成 | 请求体 `{ "keep_turns": int }`；若会话存在在途任务返回 `409`；返回截断后的 `ThreadMessagesResponse` |
| `DELETE` | `/api/v1/tasks/threads/{thread_id}` | `204` | 取消该线程在途任务并删除检查点、任务历史与线程事实缓存 | 无响应体；不影响已归档至 `archives` 的投研档案 |

**创建任务请求体（`TaskCreateRequest`，禁止额外字段）**：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `query` | `string` | 否 | `""` | 自然语言投研问题（与 `images` 至少提供一项） |
| `images` | `list[string]` | 否 | `[]` | 通过 `/api/v1/dispatch/attachments` 上传的图片附件文件名列表（最多 4 张） |
| `idempotency_key` | `string` | 是 | - | 客户端幂等键（1~128 字符） |
| `thread_id` | `string \| null` | 否 | `null` | 会话线程 ID（1~128 字符）；复用同一 ID 可延续多轮上下文或续接中断进度 |
| `history` | `list[dict] \| null` | 否 | `null` | 历史对话消息序列 |
| `archive` | `bool` | 否 | `false` | 是否归档研究与裁决结果 |
| `use_account` | `bool` | 否 | `false` | 是否启用服务端绑定账户持仓约束 |
| `account_id` | `UUID \| null` | 否 | `null` | 指定绑定的持仓账户 ID；留空按默认规则解析 |
| `use_memory` | `bool` | 否 | `false` | 是否启用反思经验记忆 |
| `timeout_seconds` | `int` | 否 | `900` | 总执行时长预算（10~3600 秒） |
| `max_model_calls` | `int` | 否 | `64` | 最大模型调用次数预算（1~200） |
| `max_retries` | `int` | 否 | `4` | 格式错误或空回复最大重试次数（0~20） |

**异步任务调用流程示例**：

```bash
# 1. 提交异步任务（返回 202 与 task_id）
curl -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "query": "结合当前账户持仓分析 600519 贵州茅台",
    "idempotency_key": "req-20260501-001",
    "thread_id": "thread-demo-01",
    "use_account": true,
    "use_memory": true,
    "archive": true
  }'

# 2. 订阅 SSE 事件流（断线重连时携带 Last-Event-ID 或 after_seq）
curl -N -H "Last-Event-ID: 0" \
  "http://127.0.0.1:8000/api/v1/tasks/<task_id>/events?after_seq=0"

# 3. 收到终态 task_status 后获取最终结果
curl "http://127.0.0.1:8000/api/v1/tasks/<task_id>/result"
```

---

### 2.6 持仓账本与交易流水（`/api/v1/portfolio`）

采用仅追加（Append-Only）的复式分录模型管理实盘、模拟盘与回测账本，支持任意历史时刻（`as_of`）状态还原及分录冲正。

| 方法 | 路径 | 用途 | 关键参数 / 请求与响应 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/portfolio/accounts` | 创建投资组合账户 | 请求：`name`、`mode`（`REAL` / `SIMULATION` / `BACKTEST`）；返回 `AccountResponse` |
| `GET` | `/api/v1/portfolio/accounts` | 查询全部账户列表 | 返回 `list[AccountResponse]` |
| `DELETE` | `/api/v1/portfolio/accounts/{account_id}` | 删除账户及其名下全部分录流水（解绑已归档研报，`204 No Content`） | 无响应体 |
| `GET` | `/api/v1/portfolio/accounts/{account_id}/snapshot` | 获取账户持仓与资金成本快照 | 查询：`as_of`（可选 ISO 8601 时间戳）；返回 `SnapshotResponse`（`cash`、`positions`、`total_realized_pnl`、`account_version`） |
| `GET` | `/api/v1/portfolio/accounts/{account_id}/valuation` | 拉取最新行情并计算账户实时市值、浮盈、仓位占比与止损/止盈预警 | 查询：`as_of`（可选）；返回 `AccountPositionsSnapshot` |
| `GET` | `/api/v1/portfolio/accounts/{account_id}/equity-curve` | 基于账本流水与历史日线动态核算收盘净值曲线与沪深 300 对比 | 查询：`days`（0~365，默认 `90`，`0` 表示全部历史）；返回 `AccountEquityCurveResponse` |
| `GET` | `/api/v1/portfolio/accounts/{account_id}/entries` | 获取账户按序号升序排列的分录流水 | 返回 `list[LedgerEntryResponse]` |
| `POST` | `/api/v1/portfolio/accounts/{account_id}/entries` | 原子写入 1~100 笔账本分录 | 请求：`RecordEntriesRequest`；返回 `RecordEntriesResponse`（含 `version_before`、`version_after`、`entries`） |
| `GET` | `/api/v1/portfolio/quote-hint` | 查询标的最新参考收盘价与简称（供前端登记流水预填） | 查询：`stock_code`；返回 `QuoteHintResponse` |
| `POST` | `/api/v1/portfolio/parse-entries` | 用模型解析自然语言/交割单文本或持仓截图为待确认分录草案并匹配同标的研判档案 | 请求：`text`、`images`；返回 `ParseEntriesResponse` |

**分录类型（`LedgerEntryKind`）**：`DEPOSIT`（入金）、`WITHDRAW`（出金）、`OPENING_POSITION`（期初持仓）、`BUY`（买入）、`SELL`（卖出）、`REVERSAL`（冲正）。单笔分录支持 `amount`、`price`、`fees`、`quantity`、`stock_code`（6 位股票代码）、`decision_id`（关联评估档案 ID）、`reverses_entry_id`（冲正目标分录 ID）、`note`、`occurred_at`。

---

### 2.7 投研与决策档案（`/api/v1/archives`）

只读查询持久化落库的专题研究快照、个股裁决快照及其关联的实际成交分录，严格保留原分析时点的数据基准日。

| 方法 | 路径 | 用途 | 关键查询参数 | 响应数据类型（`data`） |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/archives/stats` | 统计筛选条件下的全量投研与决策档案汇总指标 | `stock_code`、`rating`、`completed_from`、`completed_to` | `ArchiveStatsResponse` |
| `GET` | `/api/v1/archives/research` | 分页查询研究档案列表 | `limit`(1~100, 默认20)、`offset`、`stock_code`、`completed_from`、`completed_to` | `list[ResearchArchiveSummary]` |
| `GET` | `/api/v1/archives/research/{research_id}` | 查询单条研究档案完整实录 | - | `ResearchArchiveDetail`（含 `request_payload`、`response_payload`、`model_info`、`decisions`） |
| `GET` | `/api/v1/archives/decisions` | 分页查询评估裁决档案列表 | `limit`(1~100, 默认20)、`offset`、`stock_code`、`rating`、`completed_from`、`completed_to` | `list[DecisionArchiveSummary]` |
| `GET` | `/api/v1/archives/decisions/{decision_id}` | 查询单条裁决档案完整底稿 | - | `DecisionArchiveDetail`（含 `report_payload`） |
| `GET` | `/api/v1/archives/decisions/{decision_id}/trades` | 查询裁决关联的实际成交与冲正状态 | - | `list[LinkedTradeDetail]` |

---

### 2.8 回测、账本回放与 PIT 策略回测（`/api/v1/backtests`）

支持基于历史评估档案的 `DECISION_SIMULATION`（决策模拟撮合）、基于既有账户流水的 `LEDGER_REPLAY`（账本净值回放），以及面向多臂历史策略消融的 PIT 后台回测任务管理；详细撮合规则与指标口径见 [系统架构与核心工作流](./architecture.md#8-事件驱动策略回测引擎backtest)。

| 方法 | 路径 | 用途 | 关键参数 / 请求体 | 响应数据类型（`data`） |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/backtests/runs` | 创建并执行决策模拟回测或账本回放 | `CreateBacktestRunRequest` | `BacktestRunResponse`（含 `daily_equity`、`orders`、`diagnostics`、`performance`） |
| `GET` | `/api/v1/backtests/runs` | 分页查询回测运行记录列表 | `mode`、`account_id`、`limit`(1~100, 默认20)、`offset` | `list[BacktestRunSummaryResponse]` |
| `GET` | `/api/v1/backtests/runs/{run_id}` | 查询单条回测运行完整明细 | - | `BacktestRunResponse` |
| `GET` | `/api/v1/backtests/pit/benchmarks/series` | 拉取指定区间宽基基准指数归一化净值序列 | `start_date`、`end_date`、`benchmark`（默认 `csi300`） | `PitBenchmarkSeriesResponse` |
| `GET` | `/api/v1/backtests/pit/runs` | 列出 `eval_runs` 下的全部 PIT 多臂策略回测记录 | - | `list[PitBacktestRunSummary]` |
| `POST` | `/api/v1/backtests/pit/runs` | 启动新的时间段 PIT 历史策略回测后台任务（`202 Accepted`） | `PitBacktestCreateRequest` | `PitBacktestRunSummary` |
| `GET` | `/api/v1/backtests/pit/runs/{run_id}` | 获取单条 PIT 回测的多臂曲线、绩效、周度日志与运行日志 | - | `PitBacktestRunDetail` |
| `POST` | `/api/v1/backtests/pit/runs/{run_id}/cancel` | 停止运行中的 PIT 回测任务（保留缓存供断点续跑） | - | `PitBacktestRunSummary` |
| `POST` | `/api/v1/backtests/pit/runs/{run_id}/resume` | 复用已有缓存目录断点续跑已停止或失败的 PIT 回测 | - | `PitBacktestRunSummary` |
| `DELETE` | `/api/v1/backtests/pit/runs/{run_id}` | 删除非运行中的 PIT 策略回测记录及目录（`204 No Content`） | - | 无响应体 |

**`CreateBacktestRunRequest` 模式约束**：
- `LEDGER_REPLAY`：必须传入 `account_id`，不得传 `decision_ids`、`initial_positions` 或 `save_as_account_name`。
- `DECISION_SIMULATION`：必须传入非空 `decision_ids` 且 `account_id` 为空；支持指定 `initial_cash`（默认 `1000000`）、`initial_positions`、`start_date`、`end_date`、`save_as_account_name`（另存为独立回测账本）及可选离线冻结数据包 `data_bundle`。

---

### 2.9 反思记忆与全局准则（`/api/v1/memories` & `/api/v1/playbooks`）

#### （1）观察结算与情景反思记忆（`/api/v1/memories`）

| 方法 | 路径 | 用途 | 关键参数 / 请求体 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/memories` | 为评估档案创建观察计划 | `decision_id`、`observation_days`(1~250)、`industry`、`strategy` |
| `GET` | `/api/v1/memories` | 分页查询观察与反思记忆列表 | 查询：`decision_id`、`status`（`PENDING`/`INSUFFICIENT_DATA`/`SETTLED`）、`stock_code`、`reflection_type`、`limit`(1~100)、`offset` |
| `GET` | `/api/v1/memories/auto-settle/status` | 查询每日盘后自动进化结算调度器状态与上次运行摘要 | 返回 `AutoSettleStatusResponse` |
| `POST` | `/api/v1/memories/auto-settle/run` | 手动立即触发一次完整进化结算并刷新运行摘要 | 返回 `AutoSettleLastResult \| null` |
| `GET` | `/api/v1/memories/search` | Point-in-Time 混合语义经验检索 | 查询：`q`、`stock_code`、`industry`、`strategy`、`as_of`、`limit`(1~20, 默认5)、`offset` |
| `POST` | `/api/v1/memories/settle-due` | 盘后批量扫描并结算到期观察记忆 | `stock_code`、`as_of`、`limit`(1~200, 默认50)、`auto_reflect`、`reflection_model_name`、`enable_web_search`、`auto_distill`、`auto_approve_playbook` |
| `GET` | `/api/v1/memories/{memory_id}` | 查询单条记忆详情 | 返回 `AgentMemoryResponse` |
| `POST` | `/api/v1/memories/{memory_id}/settle` | 对单条观察记忆执行建议侧与实际成交侧结算 | `backtest_run_id`、`replay_run_id`、`as_of`、`benchmark_return_pct` |
| `POST` | `/api/v1/memories/{memory_id}/reflect` | 对已结算记忆生成结构化可追溯复盘报告 | `model_name`、`collect_evidence`(默认true)、`enable_web_search`(默认false)、`auto_distill`(默认true) |
| `PATCH` | `/api/v1/memories/{memory_id}` | 人工纠偏反思解读字段（不改客观结算事实与 PIT 字段） | `summary`、`reusable_lessons`、`evidence_limitations` |
| `DELETE` | `/api/v1/memories/{memory_id}` | 人工物理删除失真或噪音情景记忆 | 返回被删除的 `AgentMemoryResponse` |

#### （2）全局交易准则 Playbook（`/api/v1/playbooks`）

| 方法 | 路径 | 用途 | 关键参数 / 请求体 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/playbooks` | 查询 Playbook 准则列表（支持 PIT 历史还原） | 查询：`status`（`DRAFT`/`ACTIVE`/`RETIRED`）、`as_of` |
| `POST` | `/api/v1/playbooks` | 人工直接新建并激活准则 | `rule_text`、`applicable_scope`(默认`"ALL"`)、`applicable_regime`(`ALL`/`BULLISH`/`NEUTRAL`/`BEARISH`)、`invalidation_conditions`、`rationale`、`as_of` |
| `POST` | `/api/v1/playbooks/distill` | 从增量高质量 `ANALYZED` 记忆蒸馏准则草案 | `memory_ids`、`auto_approve`(默认true)、`as_of`、`model_name` |
| `POST` | `/api/v1/playbooks/{playbook_id}/approve` | 人工审批启用 `DRAFT` 准则 | 可选请求体 `{ "as_of": "..." }` |
| `POST` | `/api/v1/playbooks/{playbook_id}/retire` | 淘汰过时或失效准则 | 无请求体 |
| `POST` | `/api/v1/playbooks/{playbook_id}/feedback` | 记录实战正/负验证反馈 | `{ "helpful": true \| false }` |
| `PATCH` | `/api/v1/playbooks/{playbook_id}` | 人工修改准则（`DRAFT` 原地更新，`ACTIVE` 生成新版本） | `rule_text`、`applicable_scope`、`applicable_regime`、`invalidation_conditions`、`rationale`、`as_of` |
| `POST` | `/api/v1/playbooks/{playbook_id}/rollback` | 撤回已生效演进或淘汰动作，恢复被替换旧版 | 可选请求体 `{ "as_of": "..." }`；返回 `PlaybookRollbackResponse` |
| `DELETE` | `/api/v1/playbooks/{playbook_id}` | 物理删除指定准则记录 | 返回被删除的 `PlaybookRuleResponse` |

---

### 2.10 运行时系统配置与连通性自检（`/api/v1/settings`）

支持在 Web 端动态管理配置项、持久化至数据库（PostgreSQL 或 SQLite）并即时热生效，无需重启服务。各环境变量详细说明见 [部署与配置文档](./deployment-and-config.md)。

| 方法 | 路径 | 用途 | 关键请求与响应字段 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/settings` | 获取脱敏后的运行时配置与各模块就绪状态 | 返回 `SettingsSnapshotResponse`（`version`、`db_configured`、`needs_onboarding`、`items`、`modules`、`links`） |
| `PUT` | `/api/v1/settings` | 持久化更新配置并热刷新内存与客户端实例 | 请求体 `{ "values": { "<ENV_KEY>": "<val> \| null" } }`；传 `null` 恢复环境变量/默认值，敏感项传脱敏掩码保持原值不变 |
| `POST` | `/api/v1/settings/models` | 根据当前配置或临时输入的端点与密钥在线拉取可用模型列表 | 请求体 `{ "target": "llm_quick" \| "llm_deep" \| "embedding", "overrides": {...} }`；返回 `SettingsModelsResponse` |
| `POST` | `/api/v1/settings/test` | 并发探测模块连通性与凭证有效性（支持保存前预检） | 请求体 `{ "targets": [...], "overrides": {...} }`；返回 `SettingsTestResponse`（`overall_ok`、`results` 含 `status`、`latency_ms`、`ttft_ms`、`message`） |

`modules` 覆盖 7 个功能域：`llm`、`market_data`、`financial_data`、`web_search`、`embedding`、`sandbox`、`langfuse`（状态为 `ready` / `fallback` / `unconfigured` / `disabled` / `unavailable`）。  
`POST /api/v1/settings/test` 的 `targets` 支持 9 个探测项（留空执行全量探测）：`llm_quick`、`llm_deep`、`ftshare`、`hithink`、`free_sources`、`web_search`、`embedding`、`sandbox`、`langfuse`。

---

## 3. Web 控制台功能说明

### 3.1 技术栈与工程结构

前端位于 `web/` 目录，采用现代 React 单页应用架构：

- **框架与构建**：React 19 + TypeScript 5.7 + Vite 6（开发端口 `5173`，Vite 代理将 `/api` 与 `/health` 转发至 `http://127.0.0.1:8000`）。
- **样式与图标**：Tailwind CSS v4（支持白昼 / 极夜双主题切换）+ Lucide React 图标库。
- **数据层与可视化**：TanStack React Query v5（状态缓存与轮询）、React Router v7（路由管理）、ECharts 5（净值与回撤图表）、`react-markdown` + `remark-gfm`（研报与对话 Markdown 渲染）、自研 SVG 价格阶梯与资产配置环图组件。
- **API 与流式封装**：
  - `web/src/api/client.ts`：`requestApi` 自动解包 `ApiResponse<T>`，`requestRaw` 直连 `/api/v1/tasks/*` 裸 DTO 接口。
  - `web/src/api/sse.ts`：基于 `fetch` + `ReadableStream` 实现任务事件流订阅，自动维护 `Last-Event-ID` 游标、忽略 `: heartbeat` 心跳，并在非终态断连时进行指数退避重试（最多 5 次）。

### 3.2 全局导航与首次启动引导（Onboarding）

顶部导航栏（`AppShell`）提供六个主工作区入口（投研工作台、投研档案、持仓账本、回测中心、记忆与准则、系统设置），右侧实时展示服务健康状态、当前数据源模式、在途运行任务数以及白昼/极夜主题切换按钮。

**路由映射**：
- `/workbench`：投研工作台（`/`、`/screener` 及未知路径自动重定向至此）
- `/archives`：投研档案（`/reports` 自动重定向至此）
- `/reports/:decisionId`：个股深度裁决研报详情（支持 `/reports/preview` 预览未归档报告）
- `/portfolio`：持仓账本
- `/backtest`：量化回测中心
- `/memory`：记忆与准则（`/lab` 自动重定向至此）
- `/settings`：系统设置

**首次启动引导（`OnboardingModal`）**：
- 当 `/api/v1/settings` 返回 `needs_onboarding: true`（即未配置 `OPENAI_API_KEY` 或 `QUICK_MODEL_NAME`）且当前不在 `/settings` 页时，全局自动弹出极简配置弹窗。
- 填写任意 OpenAI 兼容 API 地址（留空默认 OpenAI）与 API Key 后，支持一键自动拉取可用模型列表（也可手动输入模型名）并点击「测速」预检连通性与首字延迟（TTFT），确认后保存即可热生效并进入工作台，行情与财报默认走免费源兜底。

---

### 3.3 投研工作台（Workbench — `/workbench`）

工作台采用三栏式自适应布局，面向多轮自然语言投研交互与实时过程观测：

1. **左侧会话历史与账户遥测栏**：
   - 按 `thread_id` 聚合历史会话，展示运行中/失败状态标识与相对时间；支持新建会话及二次确认删除会话历史（调用 `DELETE /api/v1/tasks/threads/{thread_id}`，不影响已归档决策报告）。
   - 底部卡片展示默认持仓账户名称、运行模式、持仓只数、仓位比例条及可用现金，点击可跳转持仓账本。
2. **中间对话舞台与命令输入台**：
   - 空态展示四类快捷场景模板卡（个股深度仲裁、多维量化选股、持仓风险诊断、同业横向对比）。
   - 底部输入栏支持 `Enter` 发送 / `Shift+Enter` 换行、任务运行中一键「停止」（取消在途任务），并提供「结合持仓」「经验记忆」「自动归档」三个行内开关。
   - **执行轨迹面板（`ExecutionTracePanel`）**：实时订阅 `/api/v1/tasks/{task_id}/events`，以时间线形式展示主控推理规划（可展开原始推理过程）及各工具调用节点（标的识别、四维分析、综合评估、联网检索、Python 沙箱计算、量化选股、历史案例检索等）。执行中自动展开并呈现嵌套子进度芯片（如四维分析师并发耗时/缓存状态）；支持展开查看结构化卡片（联网检索命中事实、Python 沙箱代码与结构化输出/stdout/生成图表、四维分析摘要与多空要点）。历史轮次通过检查点消息还原工具轨迹。
   - **上下文窗口仪表（`ContextWindowPopover`）**：位于输入栏右侧的环形水位徽章，点击弹出详情面板，实时展示当前会话的 Token 占用率、剩余容量、软警戒线、对话轮次、工具次数、折叠/压缩统计与节省 Token 数，以及缓存命中率；支持在**环图 / 条形 / 清单**三种视图与**百分比 / Token / 两者**三种数值格式之间切换，查看按模块分类（工具结果、系统提示词、工具定义、锚点摘要、用户消息、助手回复与思考等）的输入构成。
3. **右侧结构化产物栏**：
   - 产出个股裁决时展示裁决摘要卡（评级、置信度、紧凑价格阶梯 SVG、现价与建仓/减仓区间偏离提示、2×2 核心执行参数矩阵、核心摘要、证伪离场触发器），支持跳转完整研报详情。
   - 产出选股结果时展示候选股票池列表，支持对任意候选标的一键「发起仲裁」。
   - 下方联动展示近期已归档决策记录快捷入口。

---

### 3.4 研报详情（Report — `/reports/:decisionId`）

完整呈现单次个股综合评估的结构化档案，支持从档案页打开已落库报告或从工作台预览未归档报告：

- **机构研报封面与风控通行证**：展示标的代码、终审评级、数据基准日与裁决时间、置信度圆环、核心参数矩阵（现价、持有周期、建议仓位、预期盈亏比与参考价口径），以及右侧程序化风控校验结果（`PASSED`/`BLOCKED`、所需资金 vs 可用现金、建议减仓 vs 可卖股数、账本版本号）。
- **价格阶梯与执行区间**：交互式 `PriceLadderSvg` 直观标示止损价、建仓/减仓区间、现价与目标止盈价的相对位置，下方呈现完整核心裁决摘要、仓位说明与观察重估条件。
- **四维分析师底稿**：通过标签页切换技术面（均线结构、MA20 乖离率、关键支撑/阻力/破位警戒位、RSI14、MACD、ATR14、5 日量比及多空信号）、基本面（报告期、PE/PB/5 年分位、ROE、毛利率及四段深度分析）、消息面（新闻摘要、官方公告与实质影响）与资金情绪面（1/3 日主力净流入、人气排名、大盘情绪与博弈解读）。
- **多空对抗辩论实录与备忘录**：按轮次左右双栏对照呈现多方阵营立论与空方阵营质询，底部以四栏结构汇总共识优势、共识风险、核心分歧与证伪条件。
- **阶段耗时与反思记忆溯源**：可视化各审级耗时分布与分析师并发耗时，展示本次仲裁的记忆注入状态、命中数量与注入文本快照。
- **关联成交核对与导出**：弹窗查看关联至该 `decision_id` 的账户实际成交分录及冲正状态，支持一键导出完整报告 JSON。

---

### 3.5 持仓账本（Portfolio — `/portfolio`）

用于管理多模式投资组合账户、登记资金与交易流水并还原历史净值曲线：

- **账户切换与时点回溯**：支持新建 `REAL`（实盘）、`SIMULATION`（模拟）、`BACKTEST`（回测）账户，支持选择任意历史 `as_of` 时间点查看当时的账户持仓与成本快照，并展示账本版本号。
- **资产概览仪表盘**：主卡展示账面总资产、持仓成本与可用现金比例堆叠条，以及「登记入金」「买入建仓」「录入期初持仓」快捷入口；右侧展示可用现金、持仓剩余成本（附最近回放浮盈）与累计已实现盈亏。
- **收益与净值曲线**：可按起止日期触发 `LEDGER_REPLAY` 账本回放，自动拉取历史日 K 还原单位净值曲线与累计收益率、最大回撤、期末总权益、费用及分红统计。
- **持仓明细与资产配置环图**：表格与右侧多色交互式甜甜圈图实时双向悬停联动，展示各标的持股数量、加权成本价、剩余总成本与成本占比。
- **分录流水台账**：支持按「全部 / 买卖交易 / 出入金 / 期初与冲正」筛选全部六类分录，支持在登记流水时关联 `decision_id`（点击可直接跳转对应研报）或指定 `reverses_entry_id` 执行账本冲正。

---

### 3.6 量化回测中心（Backtest — `/backtest`）

双栏工作区，左侧按模式（全部 / 决策模拟 / 账本回放）筛选历史回测记录，右侧展示绩效与撮合明细：

- **空态引导与双模式新建弹窗**：无记录时展示策略净值预览图与双模式启动卡；新建弹窗支持：
  - **决策模拟（`DECISION_SIMULATION`）**：搜索并多选历史决策档案，设置初始资金、起止日期、可选另存为独立回测账本名称，并支持传入自定义离线 `data_bundle` JSON。
  - **账本回放（`LEDGER_REPLAY`）**：选择既有持仓账户与起止区间重算净值与回撤。
- **绩效 KPI 与净值回撤图**：展示总收益率（附年化收益与累计盈亏）、最大回撤（附 Calmar 比率与交易日胜率）、期末总权益、成交/拒单数（附成交率、费用与分红）；`EquityChart` 支持在单位净值、累计收益与总权益口径间切换。
- **模拟撮合订单与完整性诊断**：按「全部 / 已成交 / 拒单或未成」筛选逐笔模拟订单明细及拒单/缩放原因；若存在行情缺口或账本规则违规诊断，在底部面板集中展示。若回测关联或生成了账户，支持一键跳转持仓账本查看。

---

### 3.7 记忆与准则（Memory — `/memory`）

通过顶部双标签页管理两层长期记忆体系：

1. **反思记忆（时间线知识库）**：
   - 支持关键词混合语义检索（展示命中依据标签）与按结算状态（待结算 / 已结算 / 数据不足）筛选。
   - 支持「一键批量结算到期记忆」（自动触发深度复盘），以及针对单条记忆的「结算」「生成反思」「人工纠偏」（仅修改反思摘要，保护客观结算事实）与「删除」操作。
   - 每条卡片呈现观察期起止日、观察期模拟收益、超额收益、最大回撤、程序判定结论、反思摘要及可展开的可复用复盘要点。
2. **Playbook 准则（投资宪章卡片网格）**：
   - 支持按状态（生效中 / 草案 / 已淘汰）及 Point-in-Time 历史时刻（`as_of`）回溯查看当时生效的准则集合。
   - 支持「增量蒸馏草案」（从高质量已复盘记忆提炼规则草案）与「新建准则」。
   - 每张准则卡片展示规则编号、版本号、状态、适用范围、溯源记忆数、准则正文、推导依据、失效边界及实盘有效/证伪比例条；支持行内「审批启用」「淘汰」「回滚至上一版本」「有效/证伪反馈」「编辑」与「删除」全生命周期治理。

---

### 3.8 投研档案（Archives — `/archives`）

提供「决策档案」与「研究档案」双视图台账：

- **统计概览与组合筛选**：顶部 4 格统计条实时汇总当前页记录分布（决策视图统计总数、看多/买入、持有/观望、高风险排雷；研究视图统计研究数、涉及去重标的、关联裁决数与最近归档日）；支持按 6 位股票代码、终审评级（决策视图）与起止日期组合筛选并分页浏览。
- **决策档案列表**：展示标的代码、评级色条与徽章、原时点基准日、财报期、上下文来源与账本版本号、归档时间，点击行或按钮直接进入 `/reports/:decisionId` 研报详情。
- **研究档案列表与实录弹窗**：展示研究问句、涉及标的、关联裁决数与归档时间；点击打开实录弹窗，查看原始问句、模型配置、完整 Markdown 回答，并可一键跳转至关联的任意份终审裁决报告。

---

### 3.9 系统设置（Settings — `/settings`）

单页分组配置中心，所有改动持久化至 PostgreSQL 后即时热生效（未连接数据库时自动降级为只读模式）：

- **顶部状态指示灯条与一键自检**：单行展示模型、行情、财报资讯、全网检索、向量、沙箱、追踪 7 个模块当前状态与探测延迟，支持点击单个状态胶囊单点测试或点击「一键自检」并发探测全部模块；支持表单未保存前携带临时值预检。
- **普通模型（必填）与深度模型（可选）**：支持任意 OpenAI 兼容 API 地址、脱敏密钥显隐切换、在线拉取可用模型列表、手动指定模型名及 `reasoning_effort`（`low` / `medium` / `high`）思考强度配置；凡已被数据库覆盖的配置项均提供一键「重置」以恢复环境变量或默认值。
- **免费数据源**：支持选填 FtShare Key 与同花顺 Key（附文档注册入口），留空自动回退免费行情与财报源，提供数据源组合连通测试。
- **高级增强（默认折叠）**：按需配置全网扩展检索（百度千帆 / 博查）、Embedding 语义向量模型（留空自动降级 BM25 词法检索）、Docker 计算与绘图沙箱（镜像名、超时、内存限额及本机镜像检测）、Langfuse 链路追踪以及自定义数据源网关地址。
