export interface ApiResponse<T> {
  code: number;
  message: string;
  data: T | null;
}

export type TaskStatus =
  | "PENDING"
  | "RUNNING"
  | "CANCELLING"
  | "CANCELLED"
  | "INTERRUPTED"
  | "SUCCEEDED"
  | "FAILED";

export interface TaskCreateRequest {
  query: string;
  images?: string[];
  idempotency_key: string;
  thread_id?: string | null;
  history?: Array<Record<string, unknown>> | null;
  archive?: boolean;
  use_account?: boolean;
  account_id?: string | null;
  use_memory?: boolean;
  timeout_seconds?: number;
  max_model_calls?: number;
  max_retries?: number;
}

export interface TaskCreateResponse {
  task_id: string;
  thread_id: string | null;
  status: TaskStatus;
  created_at: string;
}

export interface TaskEventItem {
  seq: number;
  stage: string;
  event: string;
  message: string;
  payload: Record<string, unknown> | null;
  created_at: string;
}

export interface TaskBudgetLimits {
  timeout_seconds?: number;
  max_model_calls?: number;
  max_retries?: number;
  [key: string]: unknown;
}

export interface TaskBudgetUsage {
  model_calls?: number;
  retries?: number;
  [key: string]: number | undefined;
}

export interface TaskSummaryResponse {
  id: string;
  idempotency_key: string;
  thread_id: string | null;
  query?: string | null;
  status: TaskStatus;
  stop_reason: string | null;
  budget_limits: TaskBudgetLimits;
  budget_usage: TaskBudgetUsage;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface TaskDetailResponse extends TaskSummaryResponse {
  request_payload: Record<string, unknown>;
  events: TaskEventItem[];
}

export interface TaskListResponse {
  items: TaskSummaryResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface TaskResultResponse {
  task_id: string;
  status: TaskStatus;
  result: DispatchResponse | Record<string, unknown> | null;
  error_message: string | null;
  completed_at: string | null;
}

export interface ThreadMessageItem {
  role: string;
  content: string;
  images?: string[] | null;
  tool_calls?: Array<Record<string, unknown>> | null;
  tool_call_id?: string | null;
  name?: string | null;
}

export interface AttachmentUploadResponse {
  filename: string;
  url: string;
  mime_type: string;
  size_bytes: number;
}

export interface ContextBreakdownItem {
  key: string;
  label: string;
  tokens: number;
  count?: number;
}

export interface ContextWindowSnapshot {
  estimated_input_tokens: number;
  input_limit_tokens: number;
  soft_limit_tokens?: number | null;
  model_name?: string | null;
  turn_count?: number;
  tool_call_count?: number;
  folded_tool_groups?: number;
  compaction_count?: number;
  saved_input_tokens?: number;
  cache_hit_rate?: number | null;
  total_model_calls?: number;
  by_category?: ContextBreakdownItem[];
}

export interface ThreadMessagesResponse {
  thread_id: string;
  messages: ThreadMessageItem[];
  context_window?: ContextWindowSnapshot | null;
}

export type RatingAction =
  | "STRONG_BUY"
  | "BUY"
  | "WATCH"
  | "HOLD"
  | "REDUCE"
  | "HIGH_RISK_AVOID";

export type ExecutionCheckStatus = "PASSED" | "BLOCKED";

export interface ExecutionCheckResult {
  status: ExecutionCheckStatus;
  reasons: string[];
  required_cash: string | number | null;
  available_cash: string | number | null;
  required_reduction_shares: number | null;
  sellable_shares: number | null;
  account_version_at_check: number | null;
  is_hypothetical: boolean;
}

export interface EntryTranche {
  price: number;
  weight: number;
}

export interface FinalArbitrationDecision {
  stock_code: string;
  current_price: number;
  rating: RatingAction;
  holding_horizon: string;
  confidence_score: number;
  entry_price_low: number | null;
  entry_price_high: number | null;
  stop_loss_price: number | null;
  target_profit_price: number | null;
  entry_tranches: EntryTranche[];
  exit_price_low: number | null;
  exit_price_high: number | null;
  entry_reference_price?: number | null;
  entry_reference_basis?: string | null;
  risk_reward_ratio?: number | null;
  recommended_position_pct: number | null;
  pm_action?: string | null;
  position_sizing_rationale: string;
  executive_summary: string;
  review_conditions: string[];
  timestamp?: string;
}

export interface FundamentalFact {
  stock_code: string;
  industry: string | null;
  report_period: string | null;
  market_cap_bn: number | null;
  pe_ttm: number | null;
  pe_ttm_source: string | null;
  pe_ttm_date: string | null;
  pe_percentile_5y: number | null;
  pb: number | null;
  pb_percentile_5y: number | null;
  ps_ttm: number | null;
  dividend_yield: number | null;
  roe: number | null;
  roe_ttm: number | null;
  asset_turnover: number | null;
  equity_multiplier: number | null;
  gross_margin: number | null;
  gross_margin_diff_yoy: number | null;
  net_margin: number | null;
  total_revenue_bn: number | null;
  revenue_growth_yoy: number | null;
  net_profit_growth_yoy: number | null;
  deducted_np_growth_yoy: number | null;
  latest_q_deducted_np_yoy: number | null;
  debt_to_assets: number | null;
  current_ratio: number | null;
  interest_bearing_debt_ratio: number | null;
  operating_cash_flow_bn: number | null;
  cash_to_profit_ratio: number | null;
  rd_expense_ratio: number | null;
  industry_pe_median: number | null;
  consensus_summary: string | null;
  governance_and_business: string | null;
  summary: string;
}

export interface FundamentalInterpretation {
  stock_code: string;
  report_period: string;
  valuation_assessment: string;
  profitability_analysis: string;
  growth_and_cash_flow: string;
  solvency_and_debt: string;
  fundamental_strengths: string[];
  fundamental_risks: string[];
  summary: string;
}

export interface TechnicalFact {
  stock_code: string;
  trade_date: string;
  current_price: number;
  pct_change_1d: number;
  pct_change_5d: number | null;
  pct_change_20d: number | null;
  ma5: number;
  ma10: number | null;
  ma20: number;
  ma60: number | null;
  bias_ma20: number | null;
  ma_trend: string;
  turnover_rate: number | null;
  vol_ratio_5d: number | null;
  volume_price_pattern: string | null;
  rsi_14: number;
  macd_signal: string;
  bollinger_status: string | null;
  recent_20d_low: number | null;
  recent_20d_high: number | null;
  period_high: number | null;
  drawdown_from_high_pct: number | null;
  atr_14: number | null;
  atr_14_pct: number | null;
  chart_path: string | null;
  summary: string;
}

export interface TechnicalInterpretation {
  stock_code: string;
  trade_date: string;
  trend_state: string;
  volume_price_analysis: string;
  bullish_signals: string[];
  bearish_signals: string[];
  key_supports: number[];
  key_resistances: number[];
  breakdown_level: number | null;
  summary: string;
}

export interface SentimentFact {
  stock_code: string;
  trade_date: string;
  main_net_inflow_1d: number | null;
  main_net_inflow_3d: number | null;
  main_inflow_pct_3d: number | null;
  retail_net_inflow_3d: number | null;
  margin_net_buy_3d: number | null;
  lhb_summary: string | null;
  hot_rank: number | null;
  hot_rank_change: number | null;
  sector_sentiment: string | null;
  market_sentiment: string;
  summary: string;
}

export interface SentimentInterpretation {
  stock_code: string;
  trade_date: string;
  main_force_intent: string;
  retail_divergence: string;
  market_heat_cycle: string;
  bullish_signals: string[];
  bearish_signals: string[];
  summary: string;
}

export interface NewsFact {
  stock_code: string;
  as_of_date: string;
  headline_summaries: string[];
  official_announcements: string[];
  industry_macro_events: string[];
  upcoming_calendar_events: string[];
  summary: string;
}

export interface NewsInterpretation {
  stock_code: string;
  as_of_date: string;
  macro_policy_impact: string;
  company_announcement_impact: string;
  catalysts_and_risks: string;
  bullish_signals: string[];
  bearish_signals: string[];
  summary: string;
}

export interface AnalystReportsBundle {
  stock_code: string;
  technical_fact: TechnicalFact | null;
  technical_report: TechnicalInterpretation | null;
  fundamental_fact: FundamentalFact | null;
  fundamental_report: FundamentalInterpretation | null;
  sentiment_fact: SentimentFact | null;
  sentiment_report: SentimentInterpretation | null;
  news_fact: NewsFact | null;
  news_report: NewsInterpretation | null;
  elapsed_times: Record<string, number>;
  total_elapsed: number;
}

export interface EvidenceAssessment {
  claim: string;
  basis: string;
  impact: string;
  uncertainty: string;
  time_horizon: string;
  status: string;
}

export interface DebateRound {
  round_num: number;
  bull_statement: string;
  bear_statement: string;
}

export interface DebateMemo {
  stock_code: string;
  bullish_arguments: string[];
  bearish_arguments: string[];
  consensus_strengths: string[];
  consensus_risk_factors: string[];
  key_disagreements: string[];
  dominant_side: "BULL_DOMINANT" | "BEAR_DOMINANT" | "BALANCED" | string;
  invalidation_triggers: string[];
  debate_verdict: string;
  supporting_evidence: EvidenceAssessment[];
  risk_evidence: EvidenceAssessment[];
}

export interface FullDebateRecord {
  stock_code: string;
  rounds: DebateRound[];
  memo: DebateMemo;
}

export interface StockHoldingContext {
  stock_code: string;
  stock_name: string | null;
  is_holding: boolean;
  cost_price: number | null;
  holding_shares: number;
  unrealized_pnl_pct: number | null;
  current_position_pct: number | null;
  source: string;
  account_id: string | null;
  account_version: number | null;
  sellable_shares: number | null;
}

export interface ArbitrationResult {
  stock_code: string;
  bundle: AnalystReportsBundle;
  debate_record: FullDebateRecord;
  decision: FinalArbitrationDecision;
  holding_context: StockHoldingContext;
  execution_check: ExecutionCheckResult | null;
  memory_provenance: MemoryProvenanceRecord | Record<string, unknown> | null;
  stage_elapsed: Record<string, number>;
  total_elapsed: number;
}

export interface ExtractedWebFact {
  event_date: string;
  category: string;
  fact: string;
  source: string;
  url: string;
}

export interface WebSearchResult {
  query: string;
  provider: string;
  start_date: string | null;
  end_date: string | null;
  raw_hit_count: number;
  time_filtered_out: number;
  facts: ExtractedWebFact[];
  summary: string;
  limitations: string[];
}

export interface SandboxChartArtifact {
  filename: string;
  path: string;
  mime_type: string;
  size_bytes: number;
}

export interface PythonAnalysisResult {
  title: string;
  code: string;
  status: "SUCCEEDED" | "FAILED" | "TIMEOUT";
  exit_code: number | null;
  stdout: string;
  stderr: string;
  structured_output: Record<string, unknown> | unknown[] | null;
  charts: SandboxChartArtifact[];
  staged_files: string[];
  warnings: string[];
  elapsed: number;
}

export interface ArchiveReceipt {
  status: "NOT_REQUESTED" | "SAVED" | "FAILED";
  research_id: string | null;
  decision_ids: string[];
  error: string | null;
}

export interface ScreenerFailureResult {
  message: string;
  category: "market_data" | "industry" | "unsupported_filter";
}

export interface CodeBlock {
  title: string;
  language: string;
  code: string;
}

export interface ThinkingStep {
  round: number;
  stage: string;
  content: string;
  reasoning: string;
  planned_tools: string[];
  code_blocks: CodeBlock[];
}

export interface ToolCallRecord {
  tool_call_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  output_summary: string;
  elapsed: number;
}

export interface DispatchArtifacts {
  resolved_stocks: Array<Record<string, unknown>>;
  screening_candidates: ScreeningCandidate[];
  screening_summaries: string[];
  analyst_bundles: AnalystReportsBundle[];
  arbitration_reports: ArbitrationResult[];
  account_positions: Record<string, unknown> | null;
  failed_arbitrations: ToolCallRecord[];
  screener_failure: ScreenerFailureResult | null;
  web_search_results: WebSearchResult[];
  analysis_results: PythonAnalysisResult[];
  exhausted: boolean;
}

export interface DispatchResponse {
  query: string;
  answer: string;
  thinking_steps: ThinkingStep[];
  tool_records: ToolCallRecord[];
  artifacts: DispatchArtifacts;
  total_elapsed: number;
  context_window?: ContextWindowSnapshot | null;
  archive: ArchiveReceipt;
}

export interface ScreeningCandidate {
  stock_code: string;
  stock_name: string;
  current_price: number;
  pct_change_1d: number;
  turnover_rate: number | null;
  pe_ttm: number | null;
  amount: number | null;
  market_cap_bn: number | null;
  float_market_cap_bn: number | null;
  matched_factors: Record<string, unknown>;
  selection_rationale: string;
}

export type AccountMode = "REAL" | "SIMULATION" | "BACKTEST";

export type LedgerEntryKind =
  | "DEPOSIT"
  | "WITHDRAW"
  | "OPENING_POSITION"
  | "BUY"
  | "SELL"
  | "REVERSAL";

export interface AccountFeeConfig {
  stock_commission_rate: string | number;
  stock_min_commission: string | number;
  stock_transfer_fee_rate: string | number;
  stock_stamp_tax_rate: string | number;
  etf_commission_rate: string | number;
  etf_min_commission: string | number;
  etf_transfer_fee_rate: string | number;
}

export interface CreateAccountRequest {
  name: string;
  mode: AccountMode;
  fee_config?: AccountFeeConfig;
}

export interface UpdateAccountRequest {
  name?: string;
  fee_config?: AccountFeeConfig;
}

export interface AccountResponse {
  id: string;
  name: string;
  mode: AccountMode;
  version: number;
  fee_config: AccountFeeConfig;
  created_at: string;
}

export interface LedgerEntryCreateRequest {
  kind: LedgerEntryKind;
  amount?: string | number | null;
  price?: string | number | null;
  fees?: string | number;
  quantity?: number | null;
  stock_code?: string | null;
  decision_id?: string | null;
  reverses_entry_id?: string | null;
  note?: string | null;
  occurred_at?: string | null;
}

export interface RecordEntriesRequest {
  entries: LedgerEntryCreateRequest[];
}

export interface LedgerEntryResponse {
  id: string;
  account_id: string;
  sequence: number;
  kind: LedgerEntryKind;
  amount: string | null;
  price: string | null;
  fees: string;
  quantity: number | null;
  stock_code: string | null;
  decision_id: string | null;
  reverses_entry_id: string | null;
  note: string | null;
  occurred_at: string;
}

export interface RecordEntriesResponse {
  account_id: string;
  version_before: number;
  version_after: number;
  entries: LedgerEntryResponse[];
}

export interface QuoteHintResponse {
  stock_code: string;
  stock_name: string | null;
  latest_price: string | null;
  trade_date: string | null;
}

export interface CandidateDecisionOption {
  id: string;
  stock_code: string;
  rating: string;
  completed_at: string | null;
  stop_loss_price: string | null;
  target_profit_price: string | null;
}

export interface ParsedEntryDraft {
  kind: LedgerEntryKind;
  stock_code: string | null;
  stock_name: string | null;
  price: string | null;
  quantity: number | null;
  amount: string | null;
  fees: string;
  occurred_at: string | null;
  note: string | null;
  suggested_decision_id?: string | null;
  candidate_decisions?: CandidateDecisionOption[];
}

export interface ParseEntriesResponse {
  entries: ParsedEntryDraft[];
  warnings: string[];
}

export interface AccountEquityCurvePoint {
  trade_date: string;
  total_equity: number;
  cash: number;
  market_value: number;
  cum_return_pct: number;
  benchmark_return_pct: number | null;
  drawdown_pct: number;
}

export interface AccountEquityCurveResponse {
  account_id: string;
  start_date: string | null;
  end_date: string | null;
  trading_days: number;
  total_return_pct: number | null;
  benchmark_return_pct: number | null;
  excess_return_pct: number | null;
  max_drawdown_pct: number | null;
  points: AccountEquityCurvePoint[];
}

export interface PositionSnapshot {
  stock_code: string;
  quantity: number;
  remaining_total_cost: string;
  average_cost: string;
}

export interface SnapshotResponse {
  account_id: string;
  account_version: number;
  cash: string;
  positions: PositionSnapshot[];
  total_realized_pnl: string;
  as_of: string | null;
}

export type PositionRiskAlertLevel =
  | "STOP_LOSS_BREACHED"
  | "STOP_LOSS_NEAR"
  | "TARGET_PROFIT_HIT"
  | "TARGET_PROFIT_NEAR";

export interface AccountValuationPosition {
  stock_code: string;
  stock_name: string | null;
  quantity: number;
  average_cost: string;
  remaining_total_cost: string;
  current_price: string | null;
  market_value: string | null;
  unrealized_pnl: string | null;
  unrealized_pnl_pct: string | null;
  position_pct: string | null;
  quote_source: string | null;
  trade_date: string | null;
  sellable_shares: number;
  latest_decision_id?: string | null;
  latest_decision_rating?: string | null;
  latest_decision_at?: string | null;
  stop_loss_price?: string | null;
  target_profit_price?: string | null;
  risk_alert_level?: PositionRiskAlertLevel | null;
  risk_alert_message?: string | null;
}

export interface AccountPositionsSnapshot {
  account_id: string;
  account_name: string;
  mode: AccountMode;
  account_version: number;
  cash: string;
  positions: AccountValuationPosition[];
  total_cost: string;
  total_market_value: string | null;
  total_equity: string | null;
  total_unrealized_pnl: string | null;
  total_unrealized_pnl_pct: string | null;
  total_realized_pnl: string;
  valuation_complete: boolean;
  as_of: string | null;
}

export interface DecisionArchiveSummary {
  id: string;
  research_id: string;
  ordinal: number;
  stock_code: string;
  rating: string;
  dates: Record<string, string | null>;
  completed_at: string | null;
  account_id: string | null;
  account_version: number | null;
  context_source: string | null;
}

export interface DecisionArchiveDetail extends DecisionArchiveSummary {
  report_payload: ArbitrationResult;
}

export interface LinkedTradeDetail {
  id: string;
  account_id: string;
  sequence: number;
  kind: string;
  stock_code: string;
  quantity: number;
  price: string;
  fees: string;
  occurred_at: string;
  decision_id: string;
  is_reversed: boolean;
  reversal_entry_id: string | null;
}

export interface ArchiveStatsResponse {
  decision_total: number;
  decision_bullish: number;
  decision_watch: number;
  decision_high_risk: number;
  research_total: number;
  research_unique_stocks: number;
  research_linked_decisions: number;
  research_latest_at: string | null;
}

export interface ResearchArchiveSummary {
  id: string;
  query: string;
  started_at: string;
  completed_at: string;
  decision_ids: string[];
  stock_codes: string[];
}

export interface ResearchArchiveDetail {
  id: string;
  query: string;
  started_at: string;
  completed_at: string;
  request_payload: Record<string, unknown>;
  response_payload: DispatchResponse | Record<string, unknown>;
  model_info: Record<string, unknown>;
  decisions: DecisionArchiveSummary[];
}

export type BacktestMode = "LEDGER_REPLAY" | "DECISION_SIMULATION";

export interface CreateBacktestRunRequest {
  mode: BacktestMode;
  account_id?: string | null;
  decision_ids?: string[];
  initial_cash?: string | number;
  initial_positions?: Array<{ stock_code: string; quantity: number; cost_price: string | number }>;
  start_date?: string | null;
  end_date?: string | null;
  data_bundle?: Record<string, unknown> | null;
  save_as_account_name?: string | null;
}

export interface DiagnosticViolation {
  occurred_at: string;
  stock_code: string;
  violation_type: string;
  message: string;
  entry_id: string | null;
}

export interface SimulatedOrder {
  order_id: string;
  decision_id: string;
  stock_code: string;
  side: "BUY" | "SELL";
  order_date: string;
  executed_at: string | null;
  target_quantity: number;
  target_amount: string;
  price_limit: string | null;
  target_position_ratio: string | null;
  signal_time: string;
  status: "FILLED" | "REJECTED" | "EXPIRED";
  executed_quantity: number;
  executed_price: string | null;
  executed_fees: string;
  trigger_type: string | null;
  rejection_reason: string | null;
  scaling_reason: string | null;
}

export interface DailyEquityPoint {
  trade_date: string;
  is_trading_day: boolean;
  cash: string;
  total_market_value: string | null;
  total_equity: string | null;
  nav: string | null;
  daily_return: string | null;
  cumulative_return: string | null;
  max_drawdown: string | null;
  realized_pnl: string;
  unrealized_pnl: string | null;
  fees: string;
  has_valuation_gap: boolean;
  gap_reason: string | null;
}

export interface PerformanceSummary {
  is_complete: boolean;
  data_gaps: string[];
  start_date: string | null;
  end_date: string | null;
  initial_equity: string | null;
  final_equity: string | null;
  total_return: string | null;
  max_drawdown: string | null;
  total_fees: string;
  total_realized_pnl: string;
  total_unrealized_pnl: string | null;
  total_pnl: string | null;
  total_dividend_income: string;
  total_trades: number;
  filled_trades: number;
  rejected_trades: number;
}

export interface BacktestResultPayload {
  mode: BacktestMode;
  data_version: string;
  source_account_id: string | null;
  source_account_version: number | null;
  daily_equity: DailyEquityPoint[];
  orders: SimulatedOrder[];
  diagnostics: DiagnosticViolation[];
  performance: PerformanceSummary;
}

export interface BacktestRunResponse {
  id: string;
  mode: BacktestMode;
  source_account_id: string | null;
  source_account_version: number | null;
  created_at: string;
  result: BacktestResultPayload;
}

export interface BacktestRunSummaryResponse {
  id: string;
  mode: BacktestMode;
  source_account_id: string | null;
  created_at: string;
  is_complete: boolean;
  total_return: string | null;
  max_drawdown: string | null;
}

export type MemoryStatus = "PENDING" | "INSUFFICIENT_DATA" | "SETTLED";
export type PlaybookStatus = "DRAFT" | "ACTIVE" | "RETIRED";
export type PlaybookRegime = "ALL" | "BULLISH" | "NEUTRAL" | "BEARISH";

export interface ReusableLessonItem {
  lesson: string;
  applicability_conditions: string[];
  invalidation_conditions: string[];
  confidence: string;
  evidence_ids: string[];
}

export interface StructuredReflectionAnalysis {
  judgment_reviews: Array<{
    statement: string;
    verdict: string;
    reasoning: string;
  }>;
  outcome_evaluation: { outcome_type: string; narrative: string };
  process_evaluation: { process_quality: string; narrative: string };
  causal_hypotheses: Array<{ category: string; hypothesis: string; evidence_strength: string }>;
  reusable_lessons: ReusableLessonItem[];
  evidence_limitations: string[];
}

export interface AgentMemoryResponse {
  id: string;
  decision_id: string | null;
  observation_days: number;
  industry: string;
  strategy: string;
  start_date: string;
  due_date: string;
  due_at: string;
  status: MemoryStatus;
  backtest_run_id: string | null;
  replay_run_id: string | null;
  settled_at: string | null;
  available_at: string | null;
  advice_result: {
    status: string;
    outcome: string;
    simulated_return_pct: string | null;
    max_drawdown_pct: string | null;
    excess_return_pct: string | null;
    settlement_trigger: string;
    narrative: string;
  } | null;
  actual_result: {
    status: string;
    has_linked_trades: boolean;
    executed_quantity: number;
    attributed_pnl: string | null;
    narrative: string;
  } | null;
  data_gaps: string[];
  reflection_type: "FACT_ONLY" | "ANALYZED" | null;
  stock_code: string;
  rating: string;
  summary: string | null;
  structured_analysis: StructuredReflectionAnalysis | null;
  evidence_limitations: string[];
  model_name: string | null;
  created_at: string;
  updated_at: string;
}

export interface MemorySearchItem {
  memory: AgentMemoryResponse;
  match_reasons: string[];
  score: number | null;
}

export interface MemorySearchResponse {
  items: MemorySearchItem[];
  total: number;
  as_of: string;
}

export interface MemoryProvenanceRecord {
  use_memory: boolean;
  as_of: string | null;
  hit_memory_ids: string[];
  playbook_rule_ids: string[];
  injected_text_snapshot: string | null;
  status: string;
  error_reason: string | null;
}

export interface AutoSettleLastResult {
  run_date: string;
  ran_at: string;
  trigger: string;
  scanned_count: number;
  settled_count: number;
  reflected_count: number;
  distilled_count: number;
  error: string | null;
}

export interface AutoSettleStatusResponse {
  enabled: boolean;
  schedule_time: string;
  auto_approve_playbook: boolean;
  running: boolean;
  last_result: AutoSettleLastResult | null;
}

export interface BatchSettleResponse {
  as_of: string;
  scanned_count: number;
  settled_count: number;
  insufficient_data_count: number;
  skipped_not_due: number;
  deep_reflection_candidate_ids: string[];
  reflected_memory_ids: string[];
  reflection_errors: Record<string, string>;
  distilled_playbook_rule_ids: string[];
  items: AgentMemoryResponse[];
}

export interface PlaybookRuleResponse {
  id: string;
  rule_id: string;
  version: number;
  rule_text: string;
  applicable_scope: string;
  applicable_regime: PlaybookRegime;
  invalidation_conditions: string[];
  source_memory_ids: string[];
  operation: string;
  replaces_rule_ids: string[];
  helpful_count: number;
  contradicted_count: number;
  status: PlaybookStatus;
  effective_at: string | null;
  retired_at: string | null;
  approved_by: string | null;
  rationale: string | null;
  created_at: string;
  updated_at: string;
}

export interface PlaybookDistillResponse {
  triggered: boolean;
  skipped_reason: string | null;
  consumed_memory_ids: string[];
  draft_rules: PlaybookRuleResponse[];
  activated_rules: PlaybookRuleResponse[];
  retired_rule_ids: string[];
  warnings: string[];
}

export interface PlaybookRollbackResponse {
  rolled_back_rule: PlaybookRuleResponse;
  restored_rules: PlaybookRuleResponse[];
}

export type SettingSource = "db" | "env" | "default";

export type ModuleStatusKind =
  | "ready"
  | "fallback"
  | "unconfigured"
  | "disabled"
  | "unavailable";

export type ProbeStatusKind = "ok" | "error" | "skipped";

export type SettingsTestTarget =
  | "llm_quick"
  | "llm_deep"
  | "ftshare"
  | "hithink"
  | "free_sources"
  | "web_search"
  | "embedding"
  | "sandbox"
  | "langfuse";

export interface SettingItemView {
  key: string;
  value: string;
  configured: boolean;
  secret: boolean;
  source: SettingSource;
  group: string;
}

export interface ModuleStatusView {
  status: ModuleStatusKind;
  label: string;
  detail: string;
}

export interface SettingsSnapshotResponse {
  version: number;
  db_configured: boolean;
  needs_onboarding: boolean;
  items: Record<string, SettingItemView>;
  modules: Record<string, ModuleStatusView>;
  links: Record<string, string>;
}

export interface ProbeResultItem {
  target: SettingsTestTarget;
  name: string;
  status: ProbeStatusKind;
  latency_ms: number | null;
  ttft_ms: number | null;
  message: string;
}

export interface SettingsTestResponse {
  overall_ok: boolean;
  results: ProbeResultItem[];
}

export type SettingsModelsTarget = "quick" | "deep" | "embedding";

export interface SettingsModelsResponse {
  ok: boolean;
  models: string[];
  message: string;
}

export type PitRunStatus = "RUNNING" | "SUCCEEDED" | "FAILED" | "CANCELLED";
export type PitBenchmarkKey = "csi300" | "sse" | "szse" | "chinext" | "csi500" | "star50";

export interface PitBacktestCreateRequest {
  start_date: string;
  end_date: string;
  initial_cash?: number;
  arms?: string[];
  benchmark?: PitBenchmarkKey;
  rebalance_every?: number;
  max_holdings?: number;
  top_candidates?: number;
  screener_mode?: "static" | "dynamic";
  portfolio_manager?: boolean;
  max_single_position_pct?: number;
  name?: string | null;
}

export interface PitBenchmarkPoint {
  trade_date: string;
  close: number;
  nav: number;
  cumulative_return_pct: number;
  drawdown_pct: number;
}

export interface PitBenchmarkSeriesResponse {
  benchmark: PitBenchmarkKey;
  symbol: string;
  label: string;
  start_date: string;
  end_date: string;
  total_return_pct: number | null;
  max_drawdown_pct: number | null;
  points: PitBenchmarkPoint[];
}

export interface PitEquityPoint {
  trade_date: string;
  values: Record<string, number>;
}

export interface PitBacktestRunSummary {
  run_id: string;
  name: string | null;
  status: PitRunStatus;
  start_date: string | null;
  end_date: string | null;
  initial_cash: number;
  arms: string[];
  benchmark?: PitBenchmarkKey | string;
  screener_mode: string;
  portfolio_manager: boolean;
  rebalance_count: number | null;
  completed_weeks: number;
  primary_arm: string | null;
  primary_return_pct: number | null;
  benchmark_return_pct: number | null;
  excess_return_pct: number | null;
  max_drawdown_pct: number | null;
  created_at: string | null;
  completed_at: string | null;
  error_message: string | null;
}

export interface PitArmSummary {
  final_equity?: number;
  total_return_pct?: number;
  excess_return_pct?: number;
  max_drawdown_pct?: number;
  sharpe?: number | null;
  filled_trades?: number;
  buy_attempts?: number;
  buy_filled?: number;
  limit_fill_rate_pct?: number | null;
  closed_trades?: number;
  win_rate_pct?: number | null;
  total_fees?: number;
  ending_holdings?: Record<string, unknown>;
  decision_quality?: {
    bull_signals?: number;
    bull_hit_rate_5d_pct?: number | null;
    avoid_signals?: number;
    avoid_down_rate_pct?: number | null;
    calmar?: number | null;
    profit_loss_ratio?: number | null;
  };
}

export interface PitTradeRecord {
  date?: string;
  trade_date?: string;
  side?: string;
  stock_code?: string;
  price?: number;
  shares?: number;
  quantity?: number;
  amount?: number;
  fees?: number;
  reason?: string;
  pnl?: number | null;
  pnl_pct?: number | null;
}

export interface PitBacktestRunDetail extends PitBacktestRunSummary {
  config: Record<string, unknown>;
  meta: Record<string, unknown>;
  summaries: Record<string, PitArmSummary>;
  stats: Record<string, Record<string, unknown>>;
  equity_curves: PitEquityPoint[];
  weekly_logs: Array<Record<string, unknown>>;
  trades: Record<string, PitTradeRecord[]>;
  log_tail: string[];
}
