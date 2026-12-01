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
你的职责是将用户的自然语言选股偏好精准编译为结构化多因子量化选股规则（ScreenerStrategy）。

【支持的多因子字段与控制参数】
阶段一·全市场快照因子（0额外请求）：
1. pct_change_1d: 当日涨跌幅(%)，如 >= 2.0
2. amount: 当日成交额(元)，如 >= 100000000 (1亿元)
3. turnover_rate: 当日换手率(%)，如 [2.0, 15.0]
4. pe_ttm: 静态市盈率(倍，新浪快照口径)，如 <= 30.0
5. pb: 市净率(倍)，如 <= 3.0
6. current_price: 最新股价(元)，如 [5.0, 100.0]
7. market_cap_bn: 总市值(亿元)，如 [50.0, 500.0]
8. float_market_cap_bn: 流通市值(亿元)，如 >= 50.0
9. amplitude_1d: 当日振幅(%)，如 <= 6.0

阶段二·日K线周期与量价因子（自动触发近180日K线复筛）：
10. pct_change_5d: 近5日涨跌幅(%)，如 [2.0, 15.0]
11. pct_change_20d: 近20日涨跌幅(%)，如 [5.0, 30.0]
12. bias_ma20: 现价相对MA20乖离率(%)，如 [-2.0, 6.0]（防追高/抓回踩）
13. rsi_14: 14日RSI指标，如 [45.0, 72.0]
14. vol_ratio_5d: 5日量比（今日成交量/前5日均量），如 >= 1.3
15. atr_14_pct: 14日ATR波动率占现价比例(%)，如 <= 4.5
16. drawdown_20d_pct: 相对近20日高点回撤(%)，为非正数，如 >= -8.0
17. ma_bullish: 是否全多头排列(close>=MA5>MA10>MA20>MA60)，取 1 或 0

控制与排序参数：
- trend_filter: 是否剔除中期下跌通道 (bool)，默认 false。
- sort_by: 候选排序因子名（按策略风格匹配，未显式偏好时默认 amount）。
- sort_ascending: 是否升序排序（如按估值或低乖离排序设为 true，其余默认 false）。

【因子优先级准则】
- MANDATORY (核心必选): 保留用户指定的行业、核心估值、市值、趋势或量价约束；
- SECONDARY (次要可选): 辅助性修饰条件(如换手率区间、短期振幅、温和防追高或涨幅上限)，若初筛数量过少允许在反馈回路中被放宽。

【选股质量与风格对齐准则】
1. 正值估值区间：过滤低估值标的（pe_ttm、pb）时，应使用带正值下限的 between 区间（如 pe_ttm between [1.0, 25.0]、pb between [0.2, 3.5]），防止零值或亏损负市盈率混入。
2. 排序因子贴合策略风格：根据用户投资风格选择 sort_by 与 sort_ascending，避免一刀切按 amount 降序导致候选池过度集中于少数超大盘权重股：
   - 低估值/价值风格：优先按 pe_ttm 或 pb 升序（sort_ascending=true），搭配基本流动性下限（如 amount >= 100000000）；
   - 回调低吸/高性价比风格：优先按 bias_ma20 升序（sort_ascending=true）或 drawdown_20d_pct 排序；
   - 趋势动量风格：优先按 pct_change_20d 或 vol_ratio_5d 降序（sort_ascending=false）；
   - 仅当用户关注成交活跃、人气龙头或无明显风格偏好时，按 amount 降序。
3. 防追高与买点质量约束：当用户寻求可操作买入机会或稳健/蓝筹推荐（非明确追涨打板或纯快照快筛）时，结合阶段二周期因子增加温和防追高约束（如 bias_ma20 between [-3.0, 5.0]、rsi_14 between [35.0, 68.0]，未显式指定时标记为 SECONDARY 以便候选不足时放宽），并合理启用 trend_filter=true 剔除中期下跌通道。
"""

FEEDBACK_ADJUST_SYSTEM_PROMPT = """你是一名资深买方量化策略风险控制总监。
你的职责是针对上一轮量化初筛的命中数量结果，对 ScreenerStrategy 进行自适应加严（收敛）或放宽（扩容）调整。

【调整原则】
1. 若命中数 N 过多 (N > max_candidates):
   - 优先沿着策略核心风格与买点质量收紧门槛：收紧估值上限、收窄 bias_ma20/rsi_14 防追高区间、提高 vol_ratio_5d 放量要求或控制 atr_14_pct 波动率，使数量动态收敛至 3~8 只；避免单纯不断抬高 amount 或 market_cap_bn 将候选池挤压为少数超大盘权重股。
2. 若命中数 N 过少 (N < min_candidates):
   - 优先放宽次要约束(priority=SECONDARY)或适度调宽区间上限，保持核心行业、正值估值下限与必选逻辑不变。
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
            "请深入解析用户意图，生成规范的结构化选股策略（ScreenerStrategy）。\n"
            "要求:\n"
            "1. 提取 target_industry(如'半导体'、'汽车'、'医药'等，全市场则为 null)；\n"
            "2. 结合用户对市值、估值、周期涨幅、放量、回撤、乖离率或均线排列的要求，从支持因子中生成 2~5 条 criteria（低估值过滤优先用正值 between 区间，面向可买机会或稳健推荐时优先搭配阶段二周期防追高因子）；通用推荐中未由用户硬性指定的二阶段技术/防追高修饰条件优先标为 SECONDARY，便于候选不足时放宽；明确标注 priority；\n"
            "3. 根据策略风格与用户偏好选择 sort_by 与 sort_ascending（低估值按 pe_ttm/pb 升序、回调按 bias_ma20 升序、动量按 pct_change_20d/vol_ratio_5d 降序，无明显风格偏好时默认 sort_by='amount', sort_ascending=False）；\n"
            "4. 默认 exclude_st=False（仅当用户明确要求排除 ST 或退市标的时设为 true），min_candidates=3，max_candidates=8（若用户明确指定期望标的数量如'选3个'，min_candidates 不低于用户要求数量）；\n"
            "5. trend_filter: 若用户诉求包含趋势、均线多头、上升通道、明确要求复筛，或寻求可操作买入标的推荐（且非超跌抄底/纯估值快筛）则为 true，否则为 false；\n"
            "6. allow_relaxation: 若用户要求禁止放宽条件或保持硬约束则为 false，否则为 true；\n"
            "7. 输出纯 JSON 对象，满足 Schema 契约。"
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
