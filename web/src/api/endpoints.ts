import { buildQueryString, requestApi, requestRaw } from "./client";
import type {
  AccountEquityCurveResponse,
  AccountPositionsSnapshot,
  AccountResponse,
  AgentMemoryResponse,
  ArchiveStatsResponse,
  AttachmentUploadResponse,
  AutoSettleLastResult,
  AutoSettleStatusResponse,
  BacktestMode,
  BacktestRunResponse,
  BacktestRunSummaryResponse,
  BatchSettleResponse,
  CreateAccountRequest,
  CreateBacktestRunRequest,
  DecisionArchiveDetail,
  DecisionArchiveSummary,
  LedgerEntryResponse,
  LinkedTradeDetail,
  MemorySearchResponse,
  MemoryStatus,
  ParseEntriesResponse,
  PitBacktestCreateRequest,
  PitBacktestRunDetail,
  PitBacktestRunSummary,
  PitBenchmarkKey,
  PitBenchmarkSeriesResponse,
  PlaybookDistillResponse,
  PlaybookRegime,
  PlaybookRollbackResponse,
  PlaybookRuleResponse,
  PlaybookStatus,
  QuoteHintResponse,
  RecordEntriesRequest,
  RecordEntriesResponse,
  ResearchArchiveDetail,
  ResearchArchiveSummary,
  SettingsModelsResponse,
  SettingsModelsTarget,
  SettingsSnapshotResponse,
  SettingsTestResponse,
  SettingsTestTarget,
  SnapshotResponse,
  TaskCreateRequest,
  TaskCreateResponse,
  TaskDetailResponse,
  TaskListResponse,
  TaskResultResponse,
  ThreadMessagesResponse,
  UpdateAccountRequest,
} from "./types";

// 进程探针
export function fetchHealth() {
  return requestApi<{ status: string; timestamp: string; version: string; data_mode?: string }>(
    "/health",
  );
}

// 运行时系统配置与连通性自检
export function getSettings() {
  return requestApi<SettingsSnapshotResponse>("/api/v1/settings");
}

export function updateSettings(values: Record<string, string | null>) {
  return requestApi<SettingsSnapshotResponse>("/api/v1/settings", {
    method: "PUT",
    body: JSON.stringify({ values }),
  });
}

export function fetchSettingsModels(body: {
  target: SettingsModelsTarget;
  overrides?: Record<string, string | null>;
}) {
  return requestApi<SettingsModelsResponse>("/api/v1/settings/models", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function testSettings(body?: {
  targets?: SettingsTestTarget[];
  overrides?: Record<string, string | null>;
}) {
  return requestApi<SettingsTestResponse>("/api/v1/settings/test", {
    method: "POST",
    body: JSON.stringify(body ?? {}),
  });
}

// 运行时任务与线程
export function createTask(body: TaskCreateRequest) {
  return requestRaw<TaskCreateResponse>("/api/v1/tasks", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function listTasks(params?: {
  status?: string;
  thread_id?: string;
  limit?: number;
  offset?: number;
}) {
  const qs = buildQueryString(params ?? {});
  return requestRaw<TaskListResponse>(`/api/v1/tasks${qs}`);
}

export function getTask(taskId: string) {
  return requestRaw<TaskDetailResponse>(`/api/v1/tasks/${taskId}`);
}

export function cancelTask(taskId: string) {
  return requestRaw<TaskDetailResponse>(`/api/v1/tasks/${taskId}/cancel`, {
    method: "POST",
  });
}

export function getTaskResult(taskId: string) {
  return requestRaw<TaskResultResponse>(`/api/v1/tasks/${taskId}/result`);
}

export function getThreadMessages(threadId: string) {
  return requestRaw<ThreadMessagesResponse>(`/api/v1/tasks/threads/${encodeURIComponent(threadId)}/messages`);
}

export function deleteThread(threadId: string) {
  return requestRaw<void>(`/api/v1/tasks/threads/${encodeURIComponent(threadId)}`, {
    method: "DELETE",
  });
}

export function truncateThread(threadId: string, keepTurns: number) {
  return requestRaw<ThreadMessagesResponse>(
    `/api/v1/tasks/threads/${encodeURIComponent(threadId)}/truncate`,
    {
      method: "POST",
      body: JSON.stringify({ keep_turns: keepTurns }),
    },
  );
}

export function uploadDispatchAttachment(dataUrl: string) {
  return requestApi<AttachmentUploadResponse>("/api/v1/dispatch/attachments", {
    method: "POST",
    body: JSON.stringify({ data_url: dataUrl }),
  });
}

// 持仓账本
export function listAccounts() {
  return requestApi<AccountResponse[]>("/api/v1/portfolio/accounts");
}

export function createAccount(body: CreateAccountRequest) {
  return requestApi<AccountResponse>("/api/v1/portfolio/accounts", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function updateAccount(accountId: string, body: UpdateAccountRequest) {
  return requestApi<AccountResponse>(`/api/v1/portfolio/accounts/${encodeURIComponent(accountId)}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export function deleteAccount(accountId: string) {
  return requestRaw<void>(`/api/v1/portfolio/accounts/${encodeURIComponent(accountId)}`, {
    method: "DELETE",
  });
}

export function getAccountSnapshot(accountId: string, asOf?: string) {
  const qs = buildQueryString({ as_of: asOf });
  return requestApi<SnapshotResponse>(`/api/v1/portfolio/accounts/${accountId}/snapshot${qs}`);
}

export function getAccountValuation(accountId: string, asOf?: string) {
  const qs = buildQueryString({ as_of: asOf });
  return requestApi<AccountPositionsSnapshot>(
    `/api/v1/portfolio/accounts/${accountId}/valuation${qs}`,
  );
}

export function getAccountEntries(accountId: string) {
  return requestApi<LedgerEntryResponse[]>(`/api/v1/portfolio/accounts/${accountId}/entries`);
}

export function recordAccountEntries(accountId: string, body: RecordEntriesRequest) {
  return requestApi<RecordEntriesResponse>(`/api/v1/portfolio/accounts/${accountId}/entries`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function getPortfolioQuoteHint(stockCode: string) {
  const qs = buildQueryString({ stock_code: stockCode });
  return requestApi<QuoteHintResponse>(`/api/v1/portfolio/quote-hint${qs}`);
}

export function getAccountEquityCurve(accountId: string, days = 90) {
  const qs = buildQueryString({ days });
  return requestApi<AccountEquityCurveResponse>(
    `/api/v1/portfolio/accounts/${accountId}/equity-curve${qs}`,
  );
}

export function parsePortfolioEntries(text: string, images: string[] = [], accountId?: string) {
  return requestApi<ParseEntriesResponse>("/api/v1/portfolio/parse-entries", {
    method: "POST",
    body: JSON.stringify({
      text,
      images,
      ...(accountId ? { account_id: accountId } : {}),
    }),
  });
}

// 投研与决策档案
export function getArchiveStats(params?: {
  stock_code?: string;
  rating?: string;
  completed_from?: string;
  completed_to?: string;
}) {
  const qs = buildQueryString(params ?? {});
  return requestApi<ArchiveStatsResponse>(`/api/v1/archives/stats${qs}`);
}

export function listResearchArchives(params?: {
  limit?: number;
  offset?: number;
  stock_code?: string;
  completed_from?: string;
  completed_to?: string;
}) {
  const qs = buildQueryString(params ?? {});
  return requestApi<ResearchArchiveSummary[]>(`/api/v1/archives/research${qs}`);
}

export function getResearchArchive(researchId: string) {
  return requestApi<ResearchArchiveDetail>(`/api/v1/archives/research/${researchId}`);
}

export function listDecisionArchives(params?: {
  limit?: number;
  offset?: number;
  stock_code?: string;
  rating?: string;
  completed_from?: string;
  completed_to?: string;
}) {
  const qs = buildQueryString(params ?? {});
  return requestApi<DecisionArchiveSummary[]>(`/api/v1/archives/decisions${qs}`);
}

export function getDecisionArchive(decisionId: string) {
  return requestApi<DecisionArchiveDetail>(`/api/v1/archives/decisions/${decisionId}`);
}

export function getDecisionTrades(decisionId: string) {
  return requestApi<LinkedTradeDetail[]>(`/api/v1/archives/decisions/${decisionId}/trades`);
}

// 回测
export function listBacktestRuns(params?: {
  mode?: BacktestMode;
  account_id?: string;
  limit?: number;
  offset?: number;
}) {
  const qs = buildQueryString(params ?? {});
  return requestApi<BacktestRunSummaryResponse[]>(`/api/v1/backtests/runs${qs}`);
}

export function getBacktestRun(runId: string) {
  return requestApi<BacktestRunResponse>(`/api/v1/backtests/runs/${runId}`);
}

export function createBacktestRun(body: CreateBacktestRunRequest) {
  return requestApi<BacktestRunResponse>("/api/v1/backtests/runs", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

// 反思记忆
export function listMemories(params?: {
  decision_id?: string;
  status?: MemoryStatus;
  stock_code?: string;
  reflection_type?: "FACT_ONLY" | "ANALYZED";
  limit?: number;
  offset?: number;
}) {
  const qs = buildQueryString(params ?? {});
  return requestApi<AgentMemoryResponse[]>(`/api/v1/memories${qs}`);
}

export function searchMemories(params: {
  q?: string;
  stock_code?: string;
  industry?: string;
  strategy?: string;
  as_of?: string;
  limit?: number;
  offset?: number;
}) {
  const qs = buildQueryString(params);
  return requestApi<MemorySearchResponse>(`/api/v1/memories/search${qs}`);
}

export function getAutoSettleStatus() {
  return requestApi<AutoSettleStatusResponse>("/api/v1/memories/auto-settle/status");
}

export function runAutoSettleNow() {
  return requestApi<AutoSettleLastResult | null>("/api/v1/memories/auto-settle/run", {
    method: "POST",
  });
}

export function settleDueMemories(body: {
  memory_id?: string;
  stock_code?: string;
  limit?: number;
  auto_reflect?: boolean;
  auto_distill?: boolean;
  auto_approve_playbook?: boolean;
}) {
  return requestApi<BatchSettleResponse>("/api/v1/memories/settle-due", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function reflectMemory(
  memoryId: string,
  body?: { collect_evidence?: boolean; enable_web_search?: boolean; auto_distill?: boolean },
) {
  return requestApi<AgentMemoryResponse>(`/api/v1/memories/${memoryId}/reflect`, {
    method: "POST",
    body: JSON.stringify(body ?? { collect_evidence: true, auto_distill: true }),
  });
}

export function updateMemory(
  memoryId: string,
  body: { summary?: string; evidence_limitations?: string[] },
) {
  return requestApi<AgentMemoryResponse>(`/api/v1/memories/${memoryId}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export function deleteMemory(memoryId: string) {
  return requestApi<AgentMemoryResponse>(`/api/v1/memories/${memoryId}`, {
    method: "DELETE",
  });
}

// Playbook 全局准则
export function listPlaybooks(params?: { status?: PlaybookStatus; as_of?: string }) {
  const qs = buildQueryString(params ?? {});
  return requestApi<PlaybookRuleResponse[]>(`/api/v1/playbooks${qs}`);
}

export function createPlaybook(body: {
  rule_text: string;
  applicable_scope?: string;
  applicable_regime?: PlaybookRegime;
  invalidation_conditions?: string[];
  rationale?: string;
}) {
  return requestApi<PlaybookRuleResponse>("/api/v1/playbooks", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function distillPlaybook(body?: { auto_approve?: boolean }) {
  return requestApi<PlaybookDistillResponse>("/api/v1/playbooks/distill", {
    method: "POST",
    body: JSON.stringify(body ?? { auto_approve: false }),
  });
}

export function approvePlaybook(playbookId: string) {
  return requestApi<PlaybookRuleResponse>(`/api/v1/playbooks/${playbookId}/approve`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function retirePlaybook(playbookId: string) {
  return requestApi<PlaybookRuleResponse>(`/api/v1/playbooks/${playbookId}/retire`, {
    method: "POST",
  });
}

export function feedbackPlaybook(playbookId: string, helpful: boolean) {
  return requestApi<PlaybookRuleResponse>(`/api/v1/playbooks/${playbookId}/feedback`, {
    method: "POST",
    body: JSON.stringify({ helpful }),
  });
}

export function updatePlaybook(
  playbookId: string,
  body: {
    rule_text?: string;
    applicable_scope?: string;
    applicable_regime?: PlaybookRegime;
    invalidation_conditions?: string[];
    rationale?: string;
  },
) {
  return requestApi<PlaybookRuleResponse>(`/api/v1/playbooks/${playbookId}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export function rollbackPlaybook(playbookId: string) {
  return requestApi<PlaybookRollbackResponse>(`/api/v1/playbooks/${playbookId}/rollback`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function deletePlaybook(playbookId: string) {
  return requestApi<PlaybookRuleResponse>(`/api/v1/playbooks/${playbookId}`, {
    method: "DELETE",
  });
}

// PIT 历史策略周期回测
export function getPitBenchmarkSeries(params: {
  benchmark: PitBenchmarkKey;
  start_date: string;
  end_date: string;
}) {
  const qs = new URLSearchParams({
    benchmark: params.benchmark,
    start_date: params.start_date,
    end_date: params.end_date,
  });
  return requestApi<PitBenchmarkSeriesResponse>(
    `/api/v1/backtests/pit/benchmarks/series?${qs.toString()}`,
  );
}

export function listPitBacktestRuns() {
  return requestApi<PitBacktestRunSummary[]>("/api/v1/backtests/pit/runs");
}

export function createPitBacktestRun(body: PitBacktestCreateRequest) {
  return requestApi<PitBacktestRunSummary>("/api/v1/backtests/pit/runs", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function getPitBacktestRun(runId: string) {
  return requestApi<PitBacktestRunDetail>(
    `/api/v1/backtests/pit/runs/${encodeURIComponent(runId)}`,
  );
}

export function cancelPitBacktestRun(runId: string) {
  return requestApi<PitBacktestRunSummary>(
    `/api/v1/backtests/pit/runs/${encodeURIComponent(runId)}/cancel`,
    { method: "POST" },
  );
}

export function resumePitBacktestRun(runId: string) {
  return requestApi<PitBacktestRunSummary>(
    `/api/v1/backtests/pit/runs/${encodeURIComponent(runId)}/resume`,
    { method: "POST" },
  );
}

export function deletePitBacktestRun(runId: string) {
  return requestRaw<void>(`/api/v1/backtests/pit/runs/${encodeURIComponent(runId)}`, {
    method: "DELETE",
  });
}
