"""策略自适应规划智能体（Planner Agent）。

负责自然语言策略编译（NL-to-Policy）、大盘周期感知与反馈收紧/放宽决策。
"""

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """你是一名资深买方量化策略配置总监与首席宏观策略师。
你的职责是将用户的自然语言选股偏好编译为结构化多因子量化选股规则（ScreenerStrategy）。

【支持的多因子字段】
阶段一·全市场快照因子：
1. pct_change_1d: 当日涨跌幅(%)
2. amount: 当日成交额(元)
3. turnover_rate: 当日换手率(%)
4. pe_ttm: 动态市盈率 PE(TTM)(倍)
5. pb: 市净率(倍)
6. current_price: 最新股价(元)
7. market_cap_bn: 总市值(亿元)
8. float_market_cap_bn: 流通市值(亿元)
9. amplitude_1d: 当日振幅(%)

阶段二·日K线周期与量价因子（自动触发近180日K线复筛）：
10. pct_change_5d: 近5日涨跌幅(%)
11. pct_change_20d: 近20日涨跌幅(%)
12. bias_ma20: 现价相对MA20乖离率(%)
13. rsi_14: 14日RSI指标
14. vol_ratio_5d: 5日量比（今日成交量/前5日均量）
15. atr_14_pct: 14日ATR波动率占现价比例(%)
16. drawdown_20d_pct: 相对近20日高点回撤(%)，为非正数
17. ma_bullish: 是否全多头排列(close>=MA5>MA10>MA20>MA60)，取 1 或 0

【约束与设计准则】
1. 因子优先级：用户明确的行业、核心估值、市值或趋势要求设为 MANDATORY；辅助修饰与买点控制条件可设为 SECONDARY 以便候选不足时放宽。
2. 估值过滤有效性：过滤低估值或安全边际（pe_ttm、pb）时，应使用带正值下限的 between 区间，避免零值或亏损负估值混入。
3. 策略风格与排序匹配：依据用户策略风格自主选择 sort_by、sort_ascending、trend_filter 及阶段二防追高因子（避免一刀切按成交额挤向超大盘权重股）。
"""

FEEDBACK_ADJUST_SYSTEM_PROMPT = """你是一名资深买方量化策略风险控制总监。
你的职责是针对上一轮量化初筛的命中数量结果，对 ScreenerStrategy 进行自适应收紧或放宽调整，使其落入期望区间 [min_candidates, max_candidates]。

【调整原则】
1. 命中数过多时（N > max_candidates）：围绕原策略核心风格与买点质量收紧门槛，避免单纯靠不断抬高 amount 或 market_cap_bn 把候选池挤压成少数超大盘权重股。
2. 命中数过少时（N < min_candidates）：优先放宽次要约束（SECONDARY）或适度调宽区间上限，保持用户核心行业、正值估值下限与必选逻辑不变。
"""


class ScreenerPlannerAgent:
    """自适应策略规划智能体。负责策略编译与反馈调节。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.2,
            max_tokens=4096,
        )

    def compile_strategy(
        self,
        user_query: str,
        market_breadth: dict[str, Any] | None = None,
        trend_filter: bool | None = None,
        allow_relaxation: bool | None = None,
    ) -> ScreenerStrategy:
        """将用户自然语言意图编译为结构化 ScreenerStrategy。"""
        breadth_text = ""
        if market_breadth:
            total = market_breadth.get("total_count", 0)
            dec_ratio = market_breadth.get("decline_ratio", 0.0) * 100
            breadth_text = (
                f"\n【当前大盘广度快照】: 统计股票总数 {total} 只，下跌股票占比 {dec_ratio:.1f}%\n"
            )

        trend_hint = ""
        if trend_filter is True:
            trend_hint = "\n【参数约束】: trend_filter 必须设为 true。\n"
        elif trend_filter is False:
            trend_hint = "\n【参数约束】: trend_filter 必须设为 false。\n"

        relaxation_hint = ""
        if allow_relaxation is True:
            relaxation_hint = "\n【参数约束】: allow_relaxation 必须设为 true。\n"
        elif allow_relaxation is False:
            relaxation_hint = "\n【参数约束】: allow_relaxation 必须设为 false。\n"

        user_prompt = (
            f"【用户自然语言选股诉求】:\n{user_query}\n"
            f"{breadth_text}{trend_hint}{relaxation_hint}\n"
            "请结合用户意图生成结构化选股策略（ScreenerStrategy）：\n"
            "1. 提取目标行业（全市场为 null）并从支持因子构造合理的筛选条件（低估值过滤优先使用正值 between 区间，区分 MANDATORY 与 SECONDARY）；\n"
            "2. 根据策略风格自主选择 sort_by、sort_ascending、trend_filter 与合理的候选数量上下限（用户显式指定数量或禁止放宽/排除 ST 时严格保留）；\n"
            "3. 遵循输出 Schema 契约返回完整对象。"
        )

        try:
            strategy = generate_structured_output(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=ScreenerStrategy,
                model=self.model,
                temperature=0.2,
            )
            if trend_filter is not None:
                strategy.trend_filter = trend_filter
            if allow_relaxation is not None:
                strategy.allow_relaxation = allow_relaxation
            return strategy
        except Exception as exc:
            logger.warning("选股策略编译调用 LLM 失败，回退规则生成: %s", exc)
            return self._build_fallback_strategy(
                user_query,
                trend_filter=trend_filter,
                allow_relaxation=allow_relaxation,
            )

    def adjust_strategy(
        self,
        strategy: ScreenerStrategy,
        current_candidate_count: int,
        action: str,
    ) -> ScreenerStrategy:
        """根据初筛候选数量执行针对性收紧或放宽调整。"""
        user_prompt = (
            f"【上一轮执行策略】:\n{strategy.model_dump_json(indent=2)}\n\n"
            f"【当前初筛命中数量】: {current_candidate_count} 只\n"
            f"【期望候选数量区间】: [{strategy.min_candidates}, {strategy.max_candidates}] 只\n"
            f"【需要执行动作】: {action} (TIGHTEN 为加严收敛，LOOSEN 为适度放宽)\n\n"
            "请重新调整策略的 criteria 阈值或增删约束，使其能够更精准收敛到期望区间。\n"
            "确保返回完整的 ScreenerStrategy 结构化对象。"
        )

        try:
            adjusted = generate_structured_output(
                system_prompt=FEEDBACK_ADJUST_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=ScreenerStrategy,
                model=self.model,
                temperature=0.2,
            )
            adjusted.trend_filter = strategy.trend_filter
            adjusted.allow_relaxation = strategy.allow_relaxation
            adjusted.sort_by = strategy.sort_by
            adjusted.sort_ascending = strategy.sort_ascending
            return adjusted
        except Exception as exc:
            logger.warning("选股策略微调调用 LLM 失败，回退规则微调: %s", exc)
            return self._apply_rule_based_adjustment(strategy, action)

    @staticmethod
    def _apply_rule_based_adjustment(
        strategy: ScreenerStrategy,
        action: str,
    ) -> ScreenerStrategy:
        """在 LLM 调整不可用时执行确定性阈值微调。"""
        adjusted_criteria: list[ScreenerFactorCriteria] = []
        if action == "TIGHTEN":
            for c in strategy.criteria:
                if c.factor_name == "amount" and isinstance(c.value, (int, float)):
                    adjusted_criteria.append(
                        ScreenerFactorCriteria(
                            factor_name="amount",
                            operator=FactorOperator.GTE,
                            value=float(c.value) * 1.5,
                            priority=FactorPriority.MANDATORY,
                            description="提高流动性门槛",
                        )
                    )
                elif c.factor_name == "pct_change_1d" and c.operator in (
                    FactorOperator.GTE,
                    FactorOperator.GT,
                ):
                    adjusted_criteria.append(
                        ScreenerFactorCriteria(
                            factor_name="pct_change_1d",
                            operator=FactorOperator.GTE,
                            value=float(c.value) + 1.0,
                            priority=FactorPriority.MANDATORY,
                            description="提高涨幅动量门槛",
                        )
                    )
                else:
                    adjusted_criteria.append(c)
        else:
            for c in strategy.criteria:
                if c.priority == FactorPriority.SECONDARY:
                    continue
                adjusted_criteria.append(c)

        strategy_copy = strategy.model_copy(deep=True)
        strategy_copy.criteria = adjusted_criteria
        strategy_copy.trend_filter = strategy.trend_filter
        strategy_copy.allow_relaxation = strategy.allow_relaxation
        return strategy_copy

    @staticmethod
    def _build_fallback_strategy(
        user_query: str,
        trend_filter: bool | None = None,
        allow_relaxation: bool | None = None,
    ) -> ScreenerStrategy:
        """规则兜底生成基准量化策略。"""
        industry = next(
            (
                cand
                for cand in ("半导体", "芯片", "医药", "白酒", "消费", "新能源", "汽车", "电力", "银行")
                if cand in user_query
            ),
            None,
        )
        criteria = [
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=0.5,
                priority=FactorPriority.MANDATORY,
                description="当日股价红盘上涨",
            ),
            ScreenerFactorCriteria(
                factor_name="amount",
                operator=FactorOperator.GTE,
                value=50000000.0,
                priority=FactorPriority.MANDATORY,
                description="成交金额大于等于5000万元保障流动性",
            ),
        ]
        is_trend = (
            trend_filter
            if trend_filter is not None
            else any(kw in user_query for kw in ("趋势", "均线", "多头", "右侧", "上升通道"))
        )
        return ScreenerStrategy(
            strategy_name=f"{industry or '全市场'}量化筛选策略",
            target_industry=industry,
            market_sentiment="NEUTRAL",
            macro_reasoning="基于用户诉求规则提取的基准策略",
            criteria=criteria,
            exclude_st=False,
            trend_filter=is_trend,
            min_candidates=3,
            max_candidates=8,
            allow_relaxation=True if allow_relaxation is None else allow_relaxation,
        )
