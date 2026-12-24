"""自适应选股流程协调器。

整合宏观大盘广度感知、策略编译、0 Token 量化初筛与自适应反馈循环。
"""

from typing import Any

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.research.screener.engine import HISTORY_FACTORS, QuantScreenerEngine
from fin_arbiter.research.screener.planner import ScreenerPlannerAgent
from fin_arbiter.research.screener.schema import (
    FeedbackIteration,
    ScreenerStrategy,
    ScreeningCandidate,
    ScreeningResult,
)


class AdaptiveScreenerPipeline:
    """自适应选股漏斗流水线。"""

    def __init__(
        self,
        engine: QuantScreenerEngine | None = None,
        planner: ScreenerPlannerAgent | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.engine = engine or QuantScreenerEngine()
        self.planner = planner or ScreenerPlannerAgent(model=model, model_name=model_name)

    @staticmethod
    def _uses_history(strategy: ScreenerStrategy) -> bool:
        return bool(strategy.trend_filter) or strategy.sort_by in HISTORY_FACTORS or any(
            c.factor_name in HISTORY_FACTORS for c in strategy.criteria
        )

    def _execute_screening(
        self,
        strategy: ScreenerStrategy,
        market_df: pd.DataFrame,
    ) -> tuple[
        list[ScreeningCandidate],
        dict[str, Any] | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]:
        """执行单轮策略筛选并提取覆盖度诊断、元数据与因子分位数。"""
        preview_limit = max(strategy.max_candidates + 1, 20)
        stats = self.engine.filter_with_stats(
            strategy=strategy,
            market_df=market_df,
            preview_limit=preview_limit,
            include_breadth=False,
        )
        return (
            stats["candidates"],
            stats.get("trend_diagnostics"),
            stats.get("snapshot_metadata"),
            stats.get("factor_quantiles"),
        )

    def run(
        self,
        user_query: str,
        custom_df: pd.DataFrame | None = None,
        max_iterations: int = 2,
        trend_filter: bool | None = None,
        allow_relaxation: bool | None = None,
        market_breadth: dict[str, Any] | None = None,
        max_candidates_cap: int | None = None,
    ) -> ScreeningResult:
        """执行端到端自适应选股流程。"""
        market_df = self.engine.get_market_snapshot(custom_df)
        if market_breadth is None:
            market_breadth = self.engine.evaluate_market_breadth(
                market_df,
                include_index_trend=(custom_df is None),
            )
        strategy = self.planner.compile_strategy(
            user_query,
            market_breadth,
            trend_filter=trend_filter,
            allow_relaxation=allow_relaxation,
        )
        if max_candidates_cap is not None and max_candidates_cap >= 1:
            strategy.min_candidates = max(1, min(int(strategy.min_candidates), max_candidates_cap))
            strategy.max_candidates = max(
                strategy.min_candidates,
                min(int(strategy.max_candidates), max_candidates_cap),
            )

        candidates, trend_diagnostics, snapshot_metadata, factor_quantiles = self._execute_screening(
            strategy, market_df
        )
        iterations: list[FeedbackIteration] = [
            FeedbackIteration(
                round_num=1,
                action="INITIAL",
                candidate_count_before=len(market_df),
                candidate_count_after=len(candidates),
                adjustment_details=f"初始策略执行，筛选出 {len(candidates)} 只符合条件标的",
            )
        ]

        current_round = 1

        while current_round <= max_iterations:
            count = len(candidates)
            if strategy.min_candidates <= count <= strategy.max_candidates:
                break

            if count > strategy.max_candidates:
                # 综合打分排序模式下直接按排序截断，不通过加严硬门槛压缩候选池
                if strategy.sort_by == "composite_score":
                    break
                current_round += 1
                action = "TIGHTEN"
                detail_tpl = "初筛命中 {before} 只过多，加严门槛收敛至 {after} 只"
            else:
                current_round += 1
                if not strategy.allow_relaxation:
                    iterations.append(
                        FeedbackIteration(
                            round_num=current_round,
                            action="RETAIN",
                            candidate_count_before=count,
                            candidate_count_after=count,
                            adjustment_details="用户明确要求禁止放宽条件，保持原始硬约束终止调参",
                        )
                    )
                    break

                if not strategy.criteria:
                    break

                if self._uses_history(strategy) and trend_diagnostics:
                    unavailable = trend_diagnostics.get("unavailable_count", 0)
                    reviewed = trend_diagnostics.get("reviewed_count", 0)
                    if unavailable > 0 and reviewed > 0 and unavailable * 2 >= reviewed:
                        break

                action = "LOOSEN"
                detail_tpl = "初筛命中 {before} 只过少，适度放宽次要约束扩容至 {after} 只"

            new_strategy = self.planner.adjust_strategy(
                strategy,
                count,
                action=action,
                market_breadth=market_breadth,
                factor_quantiles=factor_quantiles,
            )
            new_candidates, new_trend_diag, new_snapshot_meta, new_quantiles = self._execute_screening(
                new_strategy, market_df
            )
            iterations.append(
                FeedbackIteration(
                    round_num=current_round,
                    action=action,
                    candidate_count_before=count,
                    candidate_count_after=len(new_candidates),
                    adjustment_details=detail_tpl.format(before=count, after=len(new_candidates)),
                )
            )
            if action == "TIGHTEN" and len(new_candidates) < strategy.min_candidates:
                # 加严后跌破期望下限时回退保留上一轮按排序因子截断的结果
                candidates = candidates[: strategy.max_candidates]
                iterations.append(
                    FeedbackIteration(
                        round_num=current_round + 1,
                        action="CAP",
                        candidate_count_before=count,
                        candidate_count_after=len(candidates),
                        adjustment_details=(
                            f"加严后命中 {len(new_candidates)} 只低于期望下限 {strategy.min_candidates} 只，"
                            f"保留上一轮按 {strategy.sort_by} 排序的前 {strategy.max_candidates} 只"
                        ),
                    )
                )
                break
            strategy = new_strategy
            candidates = new_candidates
            trend_diagnostics = new_trend_diag
            if new_snapshot_meta:
                snapshot_metadata = new_snapshot_meta
            if new_quantiles:
                factor_quantiles = new_quantiles

        count = len(candidates)
        if count > strategy.max_candidates:
            candidates = candidates[: strategy.max_candidates]
            cap_detail = (
                f"按 {strategy.sort_by} 综合排序保留前 {strategy.max_candidates} 只"
                if strategy.sort_by == "composite_score"
                else f"调参轮次耗尽仍命中 {count} 只，按 {strategy.sort_by} 保留前 {strategy.max_candidates} 只"
            )
            iterations.append(
                FeedbackIteration(
                    round_num=current_round + 1,
                    action="CAP",
                    candidate_count_before=count,
                    candidate_count_after=len(candidates),
                    adjustment_details=cap_detail,
                )
            )

        summary = self._generate_summary(
            strategy=strategy,
            candidates=candidates,
            market_breadth=market_breadth,
            trend_diagnostics=trend_diagnostics,
            snapshot_metadata=snapshot_metadata,
            factor_quantiles=factor_quantiles,
        )

        return ScreeningResult(
            user_query=user_query,
            strategy=strategy,
            iterations=iterations,
            candidates=candidates,
            summary=summary,
            market_breadth=market_breadth,
            snapshot_metadata=snapshot_metadata,
            trend_diagnostics=trend_diagnostics,
            factor_quantiles=factor_quantiles,
        )

    @staticmethod
    def _generate_summary(
        strategy: ScreenerStrategy,
        candidates: list[ScreeningCandidate],
        market_breadth: dict[str, Any] | None = None,
        trend_diagnostics: dict[str, Any] | None = None,
        snapshot_metadata: dict[str, Any] | None = None,
        factor_quantiles: dict[str, Any] | None = None,
    ) -> str:
        """生成选股报告总结说明。"""
        count = len(candidates)
        parts = [f"【选股初筛完成】命中数量: {count} 只"]
        if market_breadth:
            multi_parts: list[str] = []
            if market_breadth.get("adv_20d_ratio") is not None:
                multi_parts.append(f"20日上涨占比 {market_breadth['adv_20d_ratio'] * 100:.1f}%")
            if market_breadth.get("adv_5d_ratio") is not None:
                multi_parts.append(f"5日上涨占比 {market_breadth['adv_5d_ratio'] * 100:.1f}%")
            if multi_parts:
                parts.append("全市场广度: " + " / ".join(multi_parts))
            else:
                parts.append(f"全市场广度: 下跌占比 {market_breadth.get('decline_ratio', 0.0) * 100:.1f}%")

        if snapshot_metadata:
            source = snapshot_metadata.get("source")
            dates = snapshot_metadata.get("trade_dates") or []
            pe_basis = snapshot_metadata.get("pe_basis")
            if source:
                parts.append(f"行情数据源: {source}")
            if dates:
                parts.append(f"行情日期: {', '.join(dates)}")
            if pe_basis == "STATIC":
                parts.append("估值口径: 静态市盈率（上一财年年报口径，非TTM/动态）")
            elif pe_basis:
                parts.append(f"估值口径: {pe_basis}")

        trend_enabled = bool(trend_diagnostics and trend_diagnostics.get("enabled"))
        unavailable_count = 0
        unreviewed_count = 0
        if trend_enabled and trend_diagnostics is not None:
            coarse_count = trend_diagnostics.get("coarse_matched_count", 0)
            reviewed_count = trend_diagnostics.get("reviewed_count", 0)
            rejected_count = trend_diagnostics.get("rejected_count", 0)
            unavailable_count = trend_diagnostics.get("unavailable_count", 0)
            unreviewed_count = trend_diagnostics.get("unreviewed_count", 0)
            parts.append(
                "中期下跌趋势复筛: "
                f"审核 {reviewed_count}/{coarse_count} 只，"
                f"剔除下跌趋势 {rejected_count} 只，"
                f"历史数据不可用 {unavailable_count} 只，"
                f"未复筛 {unreviewed_count} 只。"
            )
            if trend_diagnostics.get("is_partial_pool"):
                parts.append("局部候选池结果。")
            for label, key in (
                ("下跌趋势剔除原因", "rejected_reasons"),
                ("历史数据不可用原因", "unavailable_reasons"),
            ):
                if reasons := trend_diagnostics.get(key):
                    parts.append(
                        f"{label}: " + "; ".join(f"{code}: {reason}" for code, reason in reasons.items())
                    )

        if count == 0:
            if trend_enabled and (unavailable_count > 0 or unreviewed_count > 0):
                parts.append("暂无候选：趋势复筛数据覆盖度不足。")
            elif not trend_enabled and not strategy.allow_relaxation:
                parts.append("暂无候选（筛选条件已保持）。")
            else:
                parts.append("暂无候选。")
        else:
            top_names = "、".join(f"{c.stock_name}({c.stock_code})" for c in candidates[:3])
            parts.append(f"策略: {strategy.strategy_name}；候选示例: {top_names}")

        if factor_quantiles:
            q_text = "; ".join(
                f"{f}(P50={vals.get('p50')}, P80={vals.get('p80')})"
                for f, vals in factor_quantiles.items()
            )
            parts.append(f"命中池因子分位数参考: {q_text}")

        if candidates:
            cand_texts: list[str] = []
            for c in candidates[:8]:
                desc = (
                    f"{c.stock_name}({c.stock_code}) 现价:{c.current_price} "
                    f"涨幅:{c.pct_change_1d}% 成交额:{round((c.amount or 0) / 1e8, 2)}亿"
                )
                if c.market_cap_bn is not None:
                    desc += f" 总市值:{c.market_cap_bn}亿"
                if c.pe_ttm is not None:
                    is_static = c.matched_factors.get("pe_basis") == "STATIC" or (
                        snapshot_metadata and snapshot_metadata.get("pe_basis") == "STATIC"
                    )
                    desc += f" {'静态PE' if is_static else 'PE'}:{c.pe_ttm}"
                if trade_date := c.matched_factors.get("snapshot_trade_date"):
                    desc += f" 行情日期:{trade_date}"
                cand_texts.append(desc)
            parts.append(f"前排候选快照: {', '.join(cand_texts)}")
            label = "复筛依据" if trend_enabled else "选拔依据"
            parts.extend(f"{c.stock_code} {label}: {c.selection_rationale}" for c in candidates[:8])

        return "\n".join(parts)
