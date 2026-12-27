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
10. implied_roe: 隐含ROE(pb/pe_ttm*100%，%)
11. momentum_20d: 近20日涨跌幅(%)
12. momentum_5d: 近5日涨跌幅(%)
13. momentum_20d_ex_5d: 20日剔除近5日动量(%)
14. composite_score: 按 factor_weights 动态加权的截面综合评分排序键(0-100，仅用于 sort_by)

阶段二·日K线周期与量价因子（启用后触发近180日K线复筛并收缩候选池）：
15. pct_change_5d: 近5日涨跌幅(%)
16. pct_change_20d: 近20日涨跌幅(%)
17. bias_ma20: 现价相对MA20乖离率(%)
18. rsi_14: 14日RSI指标
19. vol_ratio_5d: 5日量比（今日成交量/前5日均量）
20. atr_14_pct: 14日ATR波动率占现价比例(%)
21. drawdown_20d_pct: 相对近20日高点回撤(%)，为非正数
22. ma_bullish: 是否全多头排列(close>=MA5>MA10>MA20>MA60)，取 1 或 0

【动态打分与行业分散字段】
- factor_weights: 搭配 sort_by="composite_score" 使用的非负权重映射，可选键为 implied_roe（盈利质量）、value（PE/PB 倒数）、momentum_20d（20日相对强度）、momentum_5d（5日短端强度）、momentum_20d_ex_5d（20日剔除近5日动量）、low_volatility（基于当日换手率与当日振幅）。可按市场状态将不适用因子权重设为 0（或省略）。
- industry_neutral: 布尔开关，默认 false。false 为全市场横截面百分位排名，保留行业间估值差；true 为全市场行业内百分位排名，消除行业间 PE/PB/ROE 中枢差异（仅作用于 value 与 implied_roe，并对小样本行业做平滑收缩）。
- max_per_industry: 单行业最多保留候选数量（1-10），用于控制板块集中度（引擎会对银行等申万三级子行业自动归并）。

【约束与设计准则】
1. 因子分工：阶段一快照字段承担可交易性与核心准入底线（通常 3–5 条，区分 MANDATORY 与 SECONDARY）；添加阶段二日 K 线字段会触发 K 线复筛与候选池收缩，短端买点与回踩限价区间由下游技术分析与终审阶段评估。标的之间的相对优劣由 sort_by 与 factor_weights 截面排序承担。
2. 估值与市值口径：pe_ttm 与 pb 不设默认硬上下限，估值高低偏好由 factor_weights["value"] 排序体现；仅当策略显式筛选正盈利或低估值标的时，使用 pe_ttm > 0（或正值下限）排除负值亏损股；用户未限定市值上限时，market_cap_bn 仅设流动性下限。
3. 市场状态适配：结合注入的市场状态简报中的中期与周度宽基趋势（20日/5日涨跌与均线位置）、20日/5日市场广度与20日风格收益差，匹配相应的 market_sentiment、factor_weights、max_per_industry 与准入条件；用户明确指定行业或风格时以用户诉求为准。
"""

FEEDBACK_ADJUST_SYSTEM_PROMPT = """你是一名资深买方量化策略风险控制总监。
你的职责是针对上一轮量化初筛的命中数量结果，对 ScreenerStrategy 进行自适应收紧或放宽调整，使其落入期望区间 [min_candidates, max_candidates]。

【调整原则】
1. 命中数过多时（N > max_candidates）：围绕原策略核心风格与因子定位收紧门槛，保持原策略方向一致，使候选数落入期望区间。
2. 命中数过少时（N < min_candidates）：优先放宽 SECONDARY 条件或调宽区间边界，保持用户明确的行业、正值估值下限与必选逻辑不变。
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
        )

    def compile_strategy(
        self,
        user_query: str,
        market_breadth: dict[str, Any] | None = None,
        trend_filter: bool | None = None,
        allow_relaxation: bool | None = None,
    ) -> ScreenerStrategy:
        """将用户自然语言意图编译为结构化 ScreenerStrategy。"""
        breadth_text = self._format_market_breadth_prompt(market_breadth)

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
            "1. 提取目标行业（全市场为 null）并从支持因子构造合理的筛选条件（区分 MANDATORY 与 SECONDARY）；\n"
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

    @staticmethod
    def _format_market_breadth_prompt(market_breadth: dict[str, Any] | None) -> str:
        """将市场广度与扩展状态画像格式化为紧凑提示文本。"""
        if not market_breadth:
            return ""
        total = market_breadth.get("total_count", 0)
        dec_ratio = market_breadth.get("decline_ratio", 0.0) * 100
        trend_keys = (
            "index_trends",
            "adv_5d_ratio",
            "median_pct_5d",
            "adv_20d_ratio",
            "median_pct_20d",
        )
        extended_keys = (
            *trend_keys,
            "regime_composite",
            "style_spreads",
            "top_industries_20d",
            "industry_dispersion_20d",
            "market_sentiment_stats",
            "northbound_amount_bn",
            "exchange_margin",
            "top_concepts_1d",
        )
        if not any(k in market_breadth for k in extended_keys):
            return (
                f"\n【当前市场广度快照】: 统计股票总数 {total} 只，下跌股票占比 {dec_ratio:.1f}%\n"
            )

        has_multi_period = any(k in market_breadth for k in trend_keys)
        if has_multi_period:
            lines = [f"\n【当前市场趋势与状态简报】(统计股票总数 {total} 只)"]
        else:
            lines = [
                f"\n【当前市场状态简报】: 统计股票总数 {total} 只，当日下跌占比 {dec_ratio:.1f}%"
            ]

        if isinstance(composite := market_breadth.get("regime_composite"), dict) and composite.get("score") is not None:
            c_parts = [f"综合 {float(composite['score']):+.2f} ({composite.get('regime_label', '')})"]
            if composite.get("trend_score") is not None:
                anchor = composite.get("trend_anchor") or "index"
                c_parts.append(f"趋势({anchor}) {float(composite['trend_score']):+.2f}")
            if composite.get("breadth_score") is not None:
                c_parts.append(f"广度 {float(composite['breadth_score']):+.2f}")
            if composite.get("liquidity_score") is not None:
                c_parts.append(f"资金 {float(composite['liquidity_score']):+.2f}")
            lines.append("- 三支柱状态扩散指数: " + " | ".join(c_parts))

        if index_trends := market_breadth.get("index_trends"):
            idx_parts: list[str] = []
            for sym, info in index_trends.items():
                name = info.get("name", sym)
                seg = [f"{name}({sym}) 20日{info.get('pct_20d', 0.0):+.2f}%"]
                if info.get("pct_5d") is not None:
                    seg.append(f"5日{info['pct_5d']:+.2f}%")
                if info.get("above_ma20") is not None:
                    seg.append("站上MA20" if info["above_ma20"] else "跌破MA20")
                if info.get("above_ma60") is not None:
                    seg.append("站上MA60" if info["above_ma60"] else "跌破MA60")
                if info.get("ma20_above_ma60") is not None:
                    seg.append("MA20>=MA60" if info["ma20_above_ma60"] else "MA20<MA60")
                if info.get("bias_ma20_pct") is not None:
                    seg.append(f"乖离MA20 {info['bias_ma20_pct']:+.2f}%")
                if info.get("drawdown_20d_pct") is not None:
                    seg.append(f"20日回撤 {info['drawdown_20d_pct']:+.2f}%")
                idx_parts.append(" ".join(seg))
            lines.append("- 宽基趋势: " + "；".join(idx_parts))

        snapshot_parts: list[str] = []
        if has_multi_period:
            if market_breadth.get("adv_20d_ratio") is not None:
                snapshot_parts.append(f"20日上涨占比 {market_breadth['adv_20d_ratio'] * 100:.1f}%")
            if market_breadth.get("median_pct_20d") is not None:
                snapshot_parts.append(f"20日中位涨跌 {market_breadth['median_pct_20d']:+.2f}%")
            if market_breadth.get("adv_5d_ratio") is not None:
                snapshot_parts.append(f"5日上涨占比 {market_breadth['adv_5d_ratio'] * 100:.1f}%")
            if market_breadth.get("median_pct_5d") is not None:
                snapshot_parts.append(f"5日中位涨跌 {market_breadth['median_pct_5d']:+.2f}%")
        else:
            if market_breadth.get("median_pct_1d") is not None:
                snapshot_parts.append(f"当日中位涨跌 {market_breadth['median_pct_1d']:+.2f}%")
        if market_breadth.get("median_turnover_rate") is not None:
            snapshot_parts.append(f"中位换手 {market_breadth['median_turnover_rate']:.2f}%")
        if market_breadth.get("total_amount_bn") is not None:
            snapshot_parts.append(f"总成交额 {market_breadth['total_amount_bn']:.0f}亿元")
        if snapshot_parts:
            label = "多周期广度与活跃度" if has_multi_period else "广度与活跃度"
            lines.append(f"- {label}: " + " | ".join(snapshot_parts))

        if spreads := market_breadth.get("style_spreads"):
            spread_labels = {
                "growth_vs_value_20d": "成长(PE25-100)-价值(PE5-15)",
                "small_vs_large_20d": "中小盘(50-200亿)-大盘(>=500亿)",
                "high_vol_vs_low_vol_20d": "高波-低波(振幅分位)",
            }
            sp_parts = [
                f"{spread_labels.get(k, k)} {v:+.2f}pct" for k, v in spreads.items()
            ]
            lines.append("- 20日风格收益差: " + " | ".join(sp_parts))

        if market_breadth.get("industry_dispersion_20d") is not None:
            lines.append(f"- 行业20日分化(前5-后5): {market_breadth['industry_dispersion_20d']:+.2f}pct")
        if top_inds := market_breadth.get("top_industries_20d"):
            lines.append(
                "- 领涨行业(20日): "
                + "、".join(f"{it['industry']}({it['avg_pct_20d']:+.2f}%)" for it in top_inds)
            )
        if bot_inds := market_breadth.get("bottom_industries_20d"):
            lines.append(
                "- 领跌行业(20日): "
                + "、".join(f"{it['industry']}({it['avg_pct_20d']:+.2f}%)" for it in bot_inds)
            )
        if not has_multi_period and (m_stats := market_breadth.get("market_sentiment_stats")):
            s_parts = []
            if m_stats.get("limit_up_count") is not None or m_stats.get("limit_down_count") is not None:
                s_parts.append(f"涨停 {m_stats.get('limit_up_count', '-')} / 跌停 {m_stats.get('limit_down_count', '-')}")
            if m_stats.get("max_boards") is not None:
                s_parts.append(f"最高连板 {m_stats['max_boards']}")
            if m_stats.get("break_rate") is not None:
                s_parts.append(f"炸板率 {float(m_stats['break_rate']) * 100:.1f}%")
            if m_stats.get("promo_rate_2") is not None:
                s_parts.append(f"2板晋级率 {float(m_stats['promo_rate_2']) * 100:.1f}%")
            if m_stats.get("prev_zt_perf") is not None:
                s_parts.append(f"昨日涨停溢价 {float(m_stats['prev_zt_perf']):+.2f}%")
            if s_parts:
                lines.append("- 短线情绪指标: " + " | ".join(s_parts))
        capital_parts: list[str] = []
        if market_breadth.get("northbound_amount_bn") is not None:
            capital_parts.append(f"北向成交 {market_breadth['northbound_amount_bn']:.1f}亿元")
        if (mg := market_breadth.get("exchange_margin")) and mg.get("balance_bn") is not None:
            seg = f"两融余额 {mg['balance_bn']:.0f}亿元"
            if mg.get("delta_5d_bn") is not None:
                seg += f"(5日{mg['delta_5d_bn']:+.0f}亿元)"
            capital_parts.append(seg)
        if capital_parts:
            lines.append("- 全市场资金面: " + " | ".join(capital_parts))
        if not has_multi_period and (top_concepts := market_breadth.get("top_concepts_1d")):
            c_parts: list[str] = []
            for it in top_concepts:
                detail = [f"主力{it['main_net_bn']:+.2f}亿"]
                if it.get("change_rate") is not None:
                    detail.insert(0, f"{it['change_rate']:+.2f}%")
                c_parts.append(f"{it['board_name']}({', '.join(detail)})")
            lines.append("- 当日概念资金前3: " + "、".join(c_parts))
        if avail := market_breadth.get("available_snapshot_factors"):
            lines.append("- 当期快照可用阶段一因子: " + ", ".join(str(f) for f in avail))
        return "\n".join(lines) + "\n"

    def adjust_strategy(
        self,
        strategy: ScreenerStrategy,
        current_candidate_count: int,
        action: str,
        *,
        market_breadth: dict[str, Any] | None = None,
        factor_quantiles: dict[str, dict[str, float]] | None = None,
    ) -> ScreenerStrategy:
        """根据初筛候选数量及可选市场/分位数客观信息执行收紧或放宽调整。"""
        breadth_text = self._format_market_breadth_prompt(market_breadth)
        quantiles_text = ""
        if factor_quantiles:
            q_parts = [
                f"{factor}(P50={vals.get('p50')}, P80={vals.get('p80')})"
                for factor, vals in factor_quantiles.items()
            ]
            quantiles_text = f"\n【命中池因子分位数参考】: {'; '.join(q_parts)}\n"
        user_prompt = (
            f"【上一轮执行策略】:\n{strategy.model_dump_json(indent=2)}\n"
            f"{breadth_text}{quantiles_text}\n"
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
            adjusted.min_candidates = strategy.min_candidates
            adjusted.max_candidates = strategy.max_candidates
            adjusted.target_industry = strategy.target_industry
            adjusted.exclude_st = strategy.exclude_st
            adjusted.industry_neutral = strategy.industry_neutral
            if strategy.sort_by == "composite_score":
                adjusted.factor_weights = (
                    dict(strategy.factor_weights)
                    if strategy.factor_weights is not None
                    else None
                )
            adjusted.criteria = self._dedupe_criteria(adjusted.criteria)
            return adjusted
        except Exception as exc:
            logger.warning("选股策略微调调用 LLM 失败，回退规则微调: %s", exc)
            return self._apply_rule_based_adjustment(strategy, action)

    @staticmethod
    def _dedupe_criteria(criteria: list[ScreenerFactorCriteria]) -> list[ScreenerFactorCriteria]:
        """按 (factor_name, operator) 去重并保留后者，维持原有顺序。"""
        last_index: dict[tuple[str, FactorOperator], int] = {}
        for idx, crit in enumerate(criteria):
            last_index[(crit.factor_name, crit.operator)] = idx
        return [
            crit
            for idx, crit in enumerate(criteria)
            if last_index[(crit.factor_name, crit.operator)] == idx
        ]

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
