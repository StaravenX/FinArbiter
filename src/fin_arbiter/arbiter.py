"""投资研究总综合评估引擎模块。

统筹四维分析师并发初审、多空分析与综合评估，
形成完整研究流程，输出结构化综合评估结果 ArbitrationResult。
"""

import asyncio
import time

from openai import OpenAI

from fin_arbiter.analysts.team import AnalystTeam
from fin_arbiter.core.config import settings
from fin_arbiter.analysts.schema import AnalystReportsBundle
from fin_arbiter.core.schema import StockHoldingContext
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

    def arbitrate(
        self,
        stock_code: str,
        holding_context: StockHoldingContext | None = None,
        include_chart: bool = False,
    ) -> ArbitrationResult:
        """执行同步综合评估流水线。"""
        start_all = time.perf_counter()
        stage_elapsed: dict[str, float] = {}
        holding_ctx = holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False)

        # 阶段一：四大分析师并发初审
        t0 = time.perf_counter()
        tech_kwargs = {"include_chart": include_chart} if include_chart else None
        bundle: AnalystReportsBundle = self.analyst_team.run_parallel(
            stock_code=stock_code,
            technical_kwargs=tech_kwargs,
        )
        stage_elapsed["analysts"] = round(time.perf_counter() - t0, 2)

        # 阶段二：多空分析
        t1 = time.perf_counter()
        debate_record: FullDebateRecord = self.debate_arena.conduct_debate(
            stock_code=stock_code,
            bundle=bundle,
            holding_context=holding_ctx,
        )
        stage_elapsed["debate"] = round(time.perf_counter() - t1, 2)

        # 阶段三：综合评估人员评估结果
        t2 = time.perf_counter()
        decision: FinalArbitrationDecision = self.judge.judge(
            stock_code=stock_code,
            bundle=bundle,
            debate_record=debate_record,
            holding_context=holding_ctx,
            current_price=bundle.technical_fact.current_price,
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


def arbitrate_stock(
    stock_code: str,
    holding_context: StockHoldingContext | None = None,
    include_chart: bool = False,
    client: OpenAI | None = None,
    deep_model: str | None = None,
    quick_model: str | None = None,
) -> ArbitrationResult:
    """个股投研全流程综合评估便捷函数。"""
    arbiter = FinArbiter(
        client=client,
        deep_model=deep_model,
        quick_model=quick_model,
    )
    return arbiter.arbitrate(
        stock_code=stock_code,
        holding_context=holding_context,
        include_chart=include_chart,
    )
