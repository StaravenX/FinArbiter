"""投资研究总综合评估引擎模块。

统筹四维分析师并发初审、多空分析与综合评估，
形成完整研究流程，输出结构化综合评估结果 ArbitrationResult。
"""

import asyncio
import time

from collections.abc import AsyncGenerator
from datetime import datetime

from openai import OpenAI

from fin_arbiter.analysts.team import AnalystTeam
from fin_arbiter.core.config import settings
from fin_arbiter.analysts.schema import AnalystReportsBundle
from fin_arbiter.core.schema import ArbitrateStreamEvent, StockHoldingContext
from fin_arbiter.debate.schema import FullDebateRecord
from fin_arbiter.judgement.schema import (
    ArbitrationResult,
    FinalArbitrationDecision,
)
from fin_arbiter.debate.arena import DebateArena
from fin_arbiter.judgement.judge import JudgementJudge


class FinArbiter:
    """投资研究总综合评估引擎。"""

    def __init__(
        self,
        analyst_team: AnalystTeam | None = None,
        debate_arena: DebateArena | None = None,
        judge: JudgementJudge | None = None,
        client: OpenAI | None = None,
        deep_model: str | None = None,
        quick_model: str | None = None,
    ) -> None:
        self.client = client
        self.deep_model = deep_model or settings.deep_model
        self.quick_model = quick_model or settings.quick_model

        self.analyst_team = analyst_team or AnalystTeam(
            client=self.client,
            model_name=self.quick_model,
        )
        self.debate_arena = debate_arena or DebateArena(
            client=self.client,
            model_name=self.deep_model,
        )
        self.judge = judge or JudgementJudge(
            client=self.client,
            model_name=self.quick_model,
        )

    async def arbitrate_async(
        self,
        stock_code: str,
        holding_context: StockHoldingContext | None = None,
        include_chart: bool = False,
    ) -> ArbitrationResult:
        """执行异步综合评估流水线。"""
        start_all = time.perf_counter()
        stage_elapsed: dict[str, float] = {}
        holding_ctx = holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False)

        # 阶段一：四大分析师异步初审
        t0 = time.perf_counter()
        tech_kwargs = {"include_chart": include_chart} if include_chart else None
        bundle: AnalystReportsBundle = await self.analyst_team.run_async(
            stock_code=stock_code,
            technical_kwargs=tech_kwargs,
        )
        stage_elapsed["analysts"] = round(time.perf_counter() - t0, 2)

        # 阶段二与阶段三在线程池中运行同步 LLM 流程
        t1 = time.perf_counter()
        loop = asyncio.get_running_loop()
        debate_record: FullDebateRecord = await loop.run_in_executor(
            None,
            lambda: self.debate_arena.conduct_debate(
                stock_code=stock_code,
                bundle=bundle,
                holding_context=holding_ctx,
            ),
        )
        stage_elapsed["debate"] = round(time.perf_counter() - t1, 2)

        t2 = time.perf_counter()
        decision: FinalArbitrationDecision = await loop.run_in_executor(
            None,
            lambda: self.judge.judge(
                stock_code=stock_code,
                bundle=bundle,
                debate_record=debate_record,
                holding_context=holding_ctx,
                current_price=bundle.technical_fact.current_price,
            ),
        )
        stage_elapsed["judgement"] = round(time.perf_counter() - t2, 2)

        total_elapsed = round(time.perf_counter() - start_all, 2)

        return ArbitrationResult(
            stock_code=stock_code,
            bundle=bundle,
            debate_record=debate_record,
            decision=decision,
            holding_context=holding_ctx,
            stage_elapsed=stage_elapsed,
            total_elapsed=total_elapsed,
        )

    async def stream_arbitrate(
        self,
        stock_code: str,
        holding_context: StockHoldingContext | None = None,
        include_chart: bool = False,
    ) -> AsyncGenerator[ArbitrateStreamEvent, None]:
        """执行流式综合评估推演生成器，按阶段发射各审级事件帧。"""
        start_all = time.perf_counter()
        stage_elapsed: dict[str, float] = {}
        holding_ctx = holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False)

        # 阶段一：四大分析师并发初审
        yield ArbitrateStreamEvent(
            event="stage_start",
            stage="四维分析",
            message=f"正在分析 {stock_code} 的基本面、技术面、资金面和消息面...",
        )

        t0 = time.perf_counter()
        tech_kwargs = {"include_chart": include_chart} if include_chart else None
        bundle: AnalystReportsBundle = await self.analyst_team.run_async(
            stock_code=stock_code,
            technical_kwargs=tech_kwargs,
        )
        stage_elapsed["analysts"] = round(time.perf_counter() - t0, 2)

        yield ArbitrateStreamEvent(
            event="analyst_ready",
            stage="四维分析完成",
            message=f"四席分析师客观事实采掘完成，并发总耗时 {stage_elapsed['analysts']} 秒",
            data={
                "current_price": bundle.technical_fact.current_price,
                "ma_trend": bundle.technical_fact.ma_trend,
                "market_sentiment": bundle.sentiment_fact.market_sentiment,
                "pe_ttm": bundle.fundamental_fact.pe_ttm,
                "elapsed_times": bundle.elapsed_times,
            },
        )

        # 阶段二：多空分析
        yield ArbitrateStreamEvent(
            event="debate_update",
            stage="多空分析",
            message="正在分析支持因素与风险...",
        )

        t1 = time.perf_counter()
        loop = asyncio.get_running_loop()
        debate_record: FullDebateRecord = await loop.run_in_executor(
            None,
            lambda: self.debate_arena.conduct_debate(
                stock_code=stock_code,
                bundle=bundle,
                holding_context=holding_ctx,
            ),
        )
        stage_elapsed["debate"] = round(time.perf_counter() - t1, 2)

        yield ArbitrateStreamEvent(
            event="debate_update",
            stage="多空观点汇总",
            message=f"多空观点汇总完成，当前多空倾向为: {debate_record.memo.dominant_side}",
            data={
                "dominant_side": debate_record.memo.dominant_side,
                "consensus_strengths": debate_record.memo.consensus_strengths,
                "consensus_risk_factors": debate_record.memo.consensus_risk_factors,
                "debate_verdict": debate_record.memo.debate_verdict,
            },
        )

        # 阶段三：综合评估人员评估结果
        yield ArbitrateStreamEvent(
            event="judgement_ready",
            stage="风险评估",
            message="首席综合评估人员审阅全案卷宗，执行买方风控一票否决门校验与量化价格区间测算...",
        )

        t2 = time.perf_counter()
        decision: FinalArbitrationDecision = await loop.run_in_executor(
            None,
            lambda: self.judge.judge(
                stock_code=stock_code,
                bundle=bundle,
                debate_record=debate_record,
                holding_context=holding_ctx,
                current_price=bundle.technical_fact.current_price,
            ),
        )
        stage_elapsed["judgement"] = round(time.perf_counter() - t2, 2)
        total_elapsed = round(time.perf_counter() - start_all, 2)

        # 全流程闭环完成
        yield ArbitrateStreamEvent(
            event="complete",
            stage="评估完成",
            message=f"评估完成：评级为 {decision.rating.value}，建议仓位 {decision.recommended_position_pct}%，总耗时 {total_elapsed} 秒",
            data={
                "rating": decision.rating.value,
                "is_vetoed": decision.is_vetoed,
                "veto_reason": decision.veto_reason,
                "recommended_position_pct": decision.recommended_position_pct,
                "entry_price_low": decision.entry_price_low,
                "entry_price_high": decision.entry_price_high,
                "stop_loss_price": decision.stop_loss_price,
                "executive_summary": decision.executive_summary,
                "total_elapsed": total_elapsed,
            },
        )


async def arbitrate_stock(
    stock_code: str,
    holding_context: StockHoldingContext | None = None,
    include_chart: bool = False,
    client: OpenAI | None = None,
    deep_model: str | None = None,
    quick_model: str | None = None,
) -> ArbitrationResult:
    """个股投研全流程综合评估异步便捷函数。"""
    arbiter = FinArbiter(
        client=client,
        deep_model=deep_model,
        quick_model=quick_model,
    )
    return await arbiter.arbitrate_async(
        stock_code=stock_code,
        holding_context=holding_context,
        include_chart=include_chart,
    )
