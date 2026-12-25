"""多空分析领域模型定义。"""

from typing import Literal

from pydantic import BaseModel, Field


class EvidenceAssessment(BaseModel):
    """记录一项观点的依据、影响和不确定性。"""

    claim: str
    basis: str = ""
    impact: str = ""
    uncertainty: str = ""
    time_horizon: str = ""
    status: str = ""


class DebateRound(BaseModel):
    """单轮多空对话记录。"""

    round_num: int = Field(description="辩论轮次")
    bull_statement: str = Field(description="多方立论或答辩")
    bear_statement: str = Field(description="空方分析风险或反驳")


class DebateMemo(BaseModel):
    """多空分析备忘录。记录多空观点、共识、分歧焦点与胜负倾向。"""

    stock_code: str = Field(description="股票代码")
    bullish_arguments: list[str] = Field(description="多方核心看多论据")
    bearish_arguments: list[str] = Field(description="空方风险分析")
    consensus_strengths: list[str] = Field(default_factory=list, description="双方公认的核心优势")
    consensus_risk_factors: list[str] = Field(default_factory=list, description="双方公认的核心风险点")
    key_disagreements: list[str] = Field(default_factory=list, description="多空双方核心博弈焦点")
    dominant_side: str = Field(description="论据更占优的一方: BULL_DOMINANT / BEAR_DOMINANT / BALANCED")
    thesis_status: Literal["INTACT", "QUESTIONED", "BROKEN"] = Field(
        default="INTACT",
        description="底层盈利与中期趋势逻辑状态: INTACT(完好) / QUESTIONED(存在待证伪疑点) / BROKEN(核心逻辑或关键支撑破坏)",
    )
    timing_pressure: Literal["LOW", "MODERATE", "HIGH"] = Field(
        default="MODERATE",
        description="估值分位、均线乖离或短线资金节奏压力: LOW / MODERATE / HIGH",
    )
    invalidation_triggers: list[str] = Field(default_factory=list, description="核心逻辑证伪条件")
    debate_verdict: str = Field(description="辩论总结与胜负判定")
    supporting_evidence: list[EvidenceAssessment] = Field(default_factory=list)
    risk_evidence: list[EvidenceAssessment] = Field(default_factory=list)


class FullDebateRecord(BaseModel):
    """多空分析记录。包含全轮次交锋与结构化备忘录。"""

    stock_code: str = Field(description="股票代码")
    rounds: list[DebateRound] = Field(default_factory=list, description="多轮交锋对话列表")
    memo: DebateMemo = Field(description="结构化辩论备忘录")
