"""研究服务调度领域模型与流式事件契约定义。"""

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fin_arbiter.core.token_budget import ContextWindowSnapshot, TokenUsageSummary
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.data.web_search import WebSearchResult
from fin_arbiter.research.judgement.portfolio_manager import PortfolioAllocationPlan
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.sandbox import PythonAnalysisResult
from fin_arbiter.research.screener.schema import ScreeningCandidate


class ArchiveReceiptStatus(StrEnum):
    """持久化归档状态枚举。"""

    NOT_REQUESTED = "NOT_REQUESTED"
    SAVED = "SAVED"
    FAILED = "FAILED"


class ArchiveReceipt(BaseModel):
    """投研研究与评估结果持久化归档凭据。"""

    status: ArchiveReceiptStatus = Field(
        default=ArchiveReceiptStatus.NOT_REQUESTED,
        description="归档状态: NOT_REQUESTED | SAVED | FAILED",
    )
    research_id: uuid.UUID | None = Field(default=None, description="研究档案 ID")
    decision_ids: list[uuid.UUID] = Field(default_factory=list, description="评估结果档案 ID 列表")
    error: str | None = Field(default=None, description="归档失败时的错误提示")


class ScreenerFailureResult(BaseModel):
    """选股工具底层失败信息。"""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(description="失败详情")
    category: Literal["market_data", "industry", "unsupported_filter"] = Field(
        default="market_data",
        description="失败类别: market_data | industry | unsupported_filter",
    )

    @property
    def summary(self) -> str:
        """返回面向模型与终端用户的结构化失败摘要。"""
        clean_msg = self.message.strip().rstrip("。.")
        if self.category == "industry":
            return (
                f"【行业分类不可用】{clean_msg}。"
                "本次行业筛选已中止，请检查行业数据源或明确行业名称。"
            )
        if self.category == "unsupported_filter":
            return f"【筛选条件暂不支持】{clean_msg}。请确认筛选条件后重新发起研究。"
        return f"【行情数据不可用】{self.message.strip()}"


class CodeBlock(BaseModel):
    """模型生成的待执行代码块。"""

    title: str = Field(default="", description="代码块标题")
    language: str = Field(default="python", description="编程语言")
    code: str = Field(default="", description="源代码正文")


class ThinkingStep(BaseModel):
    """主控调度单轮思考过程记录。"""

    round: int = Field(ge=1, description="推理轮次")
    stage: str = Field(default="推理规划", description="当前思考阶段")
    content: str = Field(default="", description="面向用户的简明行动与规划说明")
    reasoning: str = Field(default="", description="模型原生推理独白（用于折叠展示或排错）")
    planned_tools: list[str] = Field(default_factory=list, description="本轮计划调用的工具列表")
    code_blocks: list[CodeBlock] = Field(
        default_factory=list, description="本轮生成并待执行的沙箱代码块列表"
    )


class ToolCallRecord(BaseModel):
    """单次工具调用执行轨迹记录。"""

    tool_call_id: str = Field(description="工具调用 ID")
    tool_name: str = Field(description="调用的工具名称")
    arguments: dict[str, Any] = Field(default_factory=dict, description="工具入参")
    output_summary: str = Field(description="工具执行摘要")
    elapsed: float = Field(default=0.0, description="执行耗时(秒)")


class DispatchArtifacts(BaseModel):
    """调度执行过程中捕获的结构化业务产出。"""

    resolved_stocks: list[dict[str, Any]] = Field(
        default_factory=list, description="股票代码检索命中的标的信息列表"
    )
    screening_candidates: list[ScreeningCandidate] = Field(
        default_factory=list, description="量化选股初筛命中的候选标的列表"
    )
    screening_summaries: list[str] = Field(
        default_factory=list, description="量化选股初筛生成的文本摘要列表"
    )
    analyst_bundles: list[AnalystReportsBundle] = Field(
        default_factory=list, description="四维分析师采掘生成的报告聚合体"
    )
    arbitration_reports: list[ArbitrationResult] = Field(
        default_factory=list, description="多空分析与综合评估报告列表"
    )
    account_positions: AccountPositionsSnapshot | None = Field(
        default=None, description="可信账户持仓与资金快照"
    )
    portfolio_plan: PortfolioAllocationPlan | None = Field(
        default=None, description="绑定账户时由组合管理师生成的组合级仓位与调仓方案"
    )
    portfolio_buy_tranches: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict, description="组合管理师 BUY 标的的两档建仓挂单参考"
    )
    failed_arbitrations: list[ToolCallRecord] = Field(
        default_factory=list, description="综合评估失败的工具调用记录"
    )
    screener_failure: ScreenerFailureResult | None = Field(
        default=None, description="选股初筛失败记录"
    )
    web_search_results: list[WebSearchResult] = Field(
        default_factory=list, description="联网客观事实检索结果列表"
    )
    analysis_results: list[PythonAnalysisResult] = Field(
        default_factory=list, description="隔离沙箱数值计算与绘图结果列表"
    )
    exhausted: bool = Field(default=False, description="工具调度是否触及最大步数上限")


class DispatchResponse(BaseModel):
    """研究服务同步调度响应结果。"""

    query: str = Field(description="用户输入原始诉求")
    answer: str = Field(description="最终投研结论或综合回复")
    thinking_steps: list[ThinkingStep] = Field(
        default_factory=list, description="模型分轮思考过程与代码生成轨迹"
    )
    tool_records: list[ToolCallRecord] = Field(
        default_factory=list, description="工具调用轨迹列表"
    )
    artifacts: DispatchArtifacts = Field(
        default_factory=DispatchArtifacts, description="结构化业务底稿"
    )
    total_elapsed: float = Field(default=0.0, description="总耗时(秒)")
    token_usage: TokenUsageSummary | None = Field(
        default=None, description="全链路 Token 用量账本摘要"
    )
    context_window: ContextWindowSnapshot | None = None
    archive: ArchiveReceipt = Field(default_factory=ArchiveReceipt, description="持久化归档凭据")


class DispatchStreamEvent(BaseModel):
    """研究服务流式事件帧。"""

    event: str = Field(
        description="事件类型: think | tool_start | tool_progress | tool_done | complete | error"
    )
    stage: str = Field(default="研究服务", description="当前阶段说明")
    message: str = Field(default="", description="用户可见状态描述")
    data: dict[str, Any] | None = Field(default=None, description="事件载荷数据")
