"""组合管理师智能体与确定性仓位/止损护栏。

将个股投研决议与组合级总仓位、横向配权、持仓轮换解耦，并提供基于 ATR 的结构性止损下限保护。
"""

from __future__ import annotations

import json
import logging
from math import isfinite
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationInfo, model_validator

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.research.screener.engine import compute_regime_composite

logger = logging.getLogger(__name__)

PORTFOLIO_MANAGER_SYSTEM_PROMPT = """你是一名买方股票组合管理师（Portfolio Manager）。
你的职责基于全市场状态简报、当前组合账户状态以及全部候选与持仓标的的个股决议摘要，独立完成组合级总仓位设定与跨标的资金分配。

【评估目标】
- 相对沪深 300 基准的风险调整后收益。
- 基准沪深 300 恒为 100% 满仓。

【市场状态标尺与连续仓位区间】
市场状态依据「宽基指数趋势（中证全指相对 MA20/MA60）、全市场广度（5日/20日上涨占比）、增量资金（两融余额5日增速）」三支柱扩散指数（regime_composite，范围 [-1, +1]）及简报全貌综合界定，三档仓位区间连续无断层：
- BEARISH（防守状态，0%–40%）：综合扩散分 <= -0.35，趋势、广度与增量资金整体偏弱。
- NEUTRAL（中性状态，40%–75%）：综合扩散分位于 (-0.35, +0.35)，趋势、广度与资金存在分歧或处于修复与震荡过渡阶段。
- BULLISH（进攻状态，75%–95%）：综合扩散分 >= +0.35，全市场趋势向上、广度与增量资金形成共振。

【输入事实】
1. 市场状态简报：全市场广度、宽基指数趋势与均线位置、20日风格收益差与行业分化度。
2. 当前账户状态：总权益、当前股票总仓位、可用现金占比及现有持仓数量与盈亏分布。
3. 标的决议列表：全部既有持仓股与本期候选股的个股评级、置信度、现价、波动率（ATR14%）、参考价位区间、核心摘要与风险提示。
4. 历史反馈与全局准则（可选）：近期已结算活跃决策的滚动胜率、止损率与平均收益统计，以及当前体制下生效的 Playbook 规则，作为总仓位松紧度与跨标的配权依据。

【两步决策流程】
第一步：确定市场环境判断（market_regime_view）与组合目标总仓位（target_total_position_pct，范围 0–95）。在制定总仓位时同时权衡资金闲置的机会成本与组合回撤风险。
第二步：在单票上限、总仓上限与最大持仓数量的约束下，对全部标的进行横向排序、仓位分配与持仓轮换（action 取 BUY / HOLD / REDUCE / SELL / SKIP，priority 从 1 开始递增表示优先顺序）：
- HIGH_RISK_AVOID 标的处于排雷否决状态：未持仓标的不分配买入仓位（SKIP，目标仓位 0），已持仓标的清仓（SELL，目标仓位 0）。
- 新建仓（BUY）仅面向个股评级为 BUY 或 STRONG_BUY 的标的；未持仓 WATCH 标的保持观望（SKIP，目标仓位 0）。
- 优先向 BUY、STRONG_BUY 及保留的 HOLD 标的分配目标仓位。
- 持仓标的若在综合性价比上低于新候选，可通过 REDUCE 或 SELL 腾出槽位与资金。
- 单只有效持仓权重保持在合理区间（通常不低于 8%）；计划权重低于有效下限时直接清仓（SELL，目标仓位 0）以腾出槽位。
- 对浮盈持仓结合趋势强弱与止损安全垫区分小幅再平衡与趋势转弱减仓。
- 在单票上限与持仓只数上限内，所分配各标的 target_position_pct 之和与 target_total_position_pct 保持一致。
"""


class StockVerdictInput(BaseModel):
    """提交给组合管理师的单只标的个股决议摘要。"""

    stock_code: str = Field(description="标的代码或匿名代号")
    current_price: float = Field(gt=0, description="当前基准价")
    rating: str = Field(description="个股裁判评级")
    confidence_score: int = Field(ge=0, le=100, description="个股裁判置信度")
    is_holding: bool = Field(default=False)
    current_position_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    unrealized_pnl_pct: float | None = Field(default=None)
    atr_14_pct: float | None = Field(default=None, description="14日ATR占现价比例(%)")
    stop_loss_price: float | None = Field(default=None)
    target_profit_price: float | None = Field(default=None)
    entry_price_low: float | None = Field(default=None)
    entry_price_high: float | None = Field(default=None)
    executive_summary: str = Field(default="")
    risk_warnings: list[str] = Field(default_factory=list)


class PortfolioAllocationOrder(BaseModel):
    """组合管理师输出的单只标的调仓与目标仓位指令。"""

    stock_code: str = Field(description="标的代码或匿名代号")
    action: Literal["BUY", "HOLD", "REDUCE", "SELL", "SKIP"] = Field(description="组合层执行动作")
    target_position_pct: float = Field(default=0.0, ge=0.0, le=100.0, description="目标仓位占总权益百分比")
    priority: int = Field(default=1, ge=1, description="优先级，数字越小越优先")
    rationale: str = Field(default="", description="配权或轮换依据")


class PortfolioAllocationPlan(BaseModel):
    """组合管理师输出的周度组合配置方案。"""

    market_regime_view: Literal["BULLISH", "NEUTRAL", "BEARISH"] = Field(description="组合层市场环境判断")
    target_total_position_pct: float = Field(ge=0.0, le=100.0, description="组合目标股票总仓位(%)")
    allocation_rationale: str = Field(default="", description="总仓位与横向配权理由")
    orders: list[PortfolioAllocationOrder] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_plan(self, info: ValidationInfo) -> PortfolioAllocationPlan:
        zero_active = [
            o.stock_code
            for o in self.orders
            if o.action in {"BUY", "HOLD", "REDUCE"} and float(o.target_position_pct) <= 0.0
        ]
        if zero_active:
            raise ValueError(
                f"action 为 BUY/HOLD/REDUCE 的标的须给出 >0 的 target_position_pct: {', '.join(zero_active)}"
            )
        ctx = info.context
        if not isinstance(ctx, dict):
            return self
        required = ctx.get("required_stock_codes")
        if required:
            present = {o.stock_code for o in self.orders}
            missing = [code for code in required if code not in present]
            if missing:
                raise ValueError(
                    f"orders 缺少以下标的的配置指令，请补齐全部标的: {', '.join(missing)}"
                )
        locked_regime = ctx.get("locked_regime_view")
        if locked_regime and self.market_regime_view != locked_regime:
            raise ValueError(
                f"market_regime_view 须保持为 {locked_regime}，当前输出为 {self.market_regime_view}"
            )
        return self


def apply_volatility_stop_loss_floor(
    entry_price: float,
    stop_loss_price: float | None,
    *,
    atr_14_pct: float | None = None,
    atr_multiplier: float = 2.5,
    min_stop_loss_pct: float = 8.0,
    max_stop_loss_pct: float = 15.0,
) -> float | None:
    """结合 ATR14 对止损价施加最小波动缓冲下限；原止损已更宽时保持不变。"""
    if not isfinite(entry_price) or entry_price <= 0:
        return stop_loss_price
    atr_val = float(atr_14_pct) if (atr_14_pct is not None and isfinite(atr_14_pct) and atr_14_pct > 0) else 0.0
    floor_pct = min(max_stop_loss_pct, max(min_stop_loss_pct, atr_val * atr_multiplier))
    floor_price = round(entry_price * (1.0 - floor_pct / 100.0), 2)
    if stop_loss_price is None or not isfinite(stop_loss_price) or stop_loss_price <= 0:
        return floor_price
    if stop_loss_price > floor_price:
        return floor_price
    return round(float(stop_loss_price), 2)


def build_two_tranche_buy_orders(
    *,
    stock_code: str,
    signal_price: float,
    target_position_pct: float,
    entry_price_high: float | None,
    entry_price_low: float | None = None,
    stop_loss_price: float | None = None,
    target_profit_price: float | None = None,
    atr_14_pct: float | None = None,
    starter_ratio: float | None = None,
    market_regime_view: str | None = None,
    reason: str = "BUY",
) -> list[dict[str, Any]]:
    """构造两档 GTC 买入订单：自适应波动保护首仓档 + 当周限价回踩档。"""
    if target_position_pct <= 0 or not isfinite(signal_price) or signal_price <= 0:
        return []
    atr_val = float(atr_14_pct) if (atr_14_pct is not None and isfinite(atr_14_pct) and atr_14_pct > 0) else 0.0
    gap_cap_pct = min(6.0, max(2.5, atr_val * 1.0))
    starter_cap = round(signal_price * (1.0 + gap_cap_pct / 100.0), 2)
    safe_sl = apply_volatility_stop_loss_floor(
        entry_price_high or signal_price,
        stop_loss_price,
        atr_14_pct=atr_14_pct,
    )
    tp = target_profit_price or round(signal_price * 1.15, 2)

    if entry_price_high is None:
        return [
            {
                "side": "BUY",
                "stock_code": stock_code,
                "target_position_pct": round(target_position_pct, 2),
                "entry_price_low": entry_price_low,
                "entry_price_high": starter_cap,
                "open_only": False,
                "stop_loss_price": safe_sl,
                "target_profit_price": tp,
                "reason": f"{reason}_STARTER",
            }
        ]

    if starter_ratio is not None:
        eff_ratio = float(starter_ratio)
    elif market_regime_view == "BEARISH" and entry_price_high < signal_price * 0.985:
        eff_ratio = 0.70
    else:
        eff_ratio = 0.85

    starter_order = {
        "side": "BUY",
        "stock_code": stock_code,
        "target_position_pct": round(target_position_pct * eff_ratio, 2),
        "entry_price_low": entry_price_low,
        "entry_price_high": round(max(entry_price_high, starter_cap), 2),
        "open_only": False,
        "stop_loss_price": safe_sl,
        "target_profit_price": tp,
        "reason": f"{reason}_STARTER",
    }
    if eff_ratio >= 0.999:
        starter_order["target_position_pct"] = round(target_position_pct, 2)
        return [starter_order]

    return [
        starter_order,
        {
            "side": "BUY",
            "stock_code": stock_code,
            "target_position_pct": round(target_position_pct, 2),
            "entry_price_low": entry_price_low,
            "entry_price_high": entry_price_high,
            "open_only": False,
            "stop_loss_price": safe_sl,
            "target_profit_price": tp,
            "reason": f"{reason}_LIMIT",
        },
    ]


def enforce_portfolio_constraints(
    plan: PortfolioAllocationPlan,
    verdicts: list[StockVerdictInput],
    *,
    max_holdings: int = 5,
    max_single_position_pct: float = 30.0,
    max_total_position_pct: float = 95.0,
    fixed_holdings_count: int = 0,
    fixed_position_pct: float = 0.0,
) -> PortfolioAllocationPlan:
    """执行确定性组合硬护栏：禁买排雷与未持仓 WATCH、单票上限、持仓槽位上限与总仓缩放。"""
    verdict_map = {v.stock_code: v for v in verdicts}
    normalized: list[PortfolioAllocationOrder] = []
    seen: set[str] = set()

    for order in plan.orders:
        if order.stock_code in seen:
            continue
        verdict = verdict_map.get(order.stock_code)
        if verdict is None:
            continue
        seen.add(order.stock_code)

        action = order.action
        target_pct = float(order.target_position_pct)

        if verdict.rating == "HIGH_RISK_AVOID":
            action = "SELL" if verdict.is_holding else "SKIP"
            target_pct = 0.0
        elif verdict.rating == "WATCH" and not verdict.is_holding:
            action = "SKIP"
            target_pct = 0.0
        elif action in {"SELL", "SKIP"}:
            target_pct = 0.0
        else:
            target_pct = min(max(target_pct, 0.0), max_single_position_pct)
            if target_pct <= 0.0:
                action = "SELL" if verdict.is_holding else "SKIP"

        normalized.append(
            order.model_copy(
                update={
                    "action": action,
                    "target_position_pct": round(target_pct, 2),
                }
            )
        )

    # 补齐模型遗漏的标的：已持仓默认维持 HOLD，未持仓默认 SKIP
    for verdict in verdicts:
        if verdict.stock_code in seen:
            continue
        if verdict.rating == "HIGH_RISK_AVOID":
            normalized.append(
                PortfolioAllocationOrder(
                    stock_code=verdict.stock_code,
                    action="SELL" if verdict.is_holding else "SKIP",
                    target_position_pct=0.0,
                    priority=99,
                    rationale="排雷否决默认处理",
                )
            )
        elif verdict.is_holding:
            normalized.append(
                PortfolioAllocationOrder(
                    stock_code=verdict.stock_code,
                    action="HOLD",
                    target_position_pct=round(min(verdict.current_position_pct, max_single_position_pct), 2),
                    priority=50,
                    rationale="未显式调仓，保留现有持仓",
                )
            )
        else:
            normalized.append(
                PortfolioAllocationOrder(
                    stock_code=verdict.stock_code,
                    action="SKIP",
                    target_position_pct=0.0,
                    priority=99,
                    rationale="未纳入本期配置",
                )
            )

    # 槽位上限裁切：保留的既有持仓优先占槽，溢出新买转为 SKIP
    active_orders = [o for o in normalized if o.action in {"BUY", "HOLD", "REDUCE"} and o.target_position_pct > 0]
    active_orders.sort(
        key=lambda o: (
            0 if verdict_map[o.stock_code].is_holding else 1,
            o.priority,
            -o.target_position_pct,
        )
    )
    if fixed_holdings_count > 0:
        remaining_slots = max(0, max_holdings - fixed_holdings_count)
        holding_active = [o for o in active_orders if verdict_map[o.stock_code].is_holding]
        new_active = [o for o in active_orders if not verdict_map[o.stock_code].is_holding]
        new_allowed = max(0, remaining_slots - len(holding_active))
        allowed_codes = {o.stock_code for o in holding_active} | {
            o.stock_code for o in new_active[:new_allowed]
        }
    else:
        allowed_codes = {o.stock_code for o in active_orders[: max(1, max_holdings)]}
    for idx, order in enumerate(normalized):
        if order.action in {"BUY", "HOLD", "REDUCE"} and order.stock_code not in allowed_codes:
            v = verdict_map[order.stock_code]
            normalized[idx] = order.model_copy(
                update={
                    "action": "SELL" if v.is_holding else "SKIP",
                    "target_position_pct": 0.0,
                    "rationale": (order.rationale + "；超出最大持仓槽位上限").strip("；"),
                }
            )

    # 总仓位上限按比例缩放（方式 A 扣除未参与评估的既有持仓占用）
    available_pct_budget = max(0.0, max_total_position_pct - max(0.0, fixed_position_pct))
    total_pct = sum(o.target_position_pct for o in normalized if o.target_position_pct > 0)
    if total_pct > available_pct_budget and total_pct > 0:
        if available_pct_budget <= 0.0:
            for idx, order in enumerate(normalized):
                if order.target_position_pct > 0 and not verdict_map[order.stock_code].is_holding:
                    normalized[idx] = order.model_copy(
                        update={
                            "action": "SKIP",
                            "target_position_pct": 0.0,
                            "rationale": (order.rationale + "；超出剩余总仓位上限").strip("；"),
                        }
                    )
        else:
            scale = available_pct_budget / total_pct
            for idx, order in enumerate(normalized):
                if order.target_position_pct > 0:
                    normalized[idx] = order.model_copy(
                        update={"target_position_pct": round(order.target_position_pct * scale, 2)}
                    )

    clamped_total = round(min(plan.target_total_position_pct, max_total_position_pct), 2)
    return plan.model_copy(
        update={
            "target_total_position_pct": clamped_total,
            "orders": normalized,
        }
    )


def _format_regime_for_pm(market_regime: dict[str, Any]) -> dict[str, Any]:
    """存在多周期趋势指标时剔除单日涨跌比字段，并将三支柱扩散指数与趋势键前置。"""
    enriched = dict(market_regime)
    if "regime_composite" not in enriched:
        composite = compute_regime_composite(enriched)
        if composite is not None:
            enriched["regime_composite"] = composite

    trend_keys = ("index_trends", "adv_20d_ratio", "median_pct_20d", "adv_5d_ratio", "median_pct_5d")
    if not any(k in enriched for k in trend_keys):
        return enriched

    drop_keys = {
        "decline_count",
        "decline_ratio",
        "median_pct_1d",
        "market_sentiment_stats",
        "top_concepts_1d",
    }
    ordered_keys = ("regime_composite", *trend_keys, "style_spreads")
    cleaned: dict[str, Any] = {}
    for key in ordered_keys:
        if key in enriched:
            cleaned[key] = enriched[key]
    for key, val in enriched.items():
        if key not in drop_keys and key not in cleaned:
            cleaned[key] = val
    return cleaned


class PortfolioManagerAgent:
    """组合管理师智能体。负责组合总仓位设定、跨股配权与持仓轮换。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.deep_model,
            temperature=0.1,
        )

    def allocate(
        self,
        *,
        market_regime: dict[str, Any],
        account_summary: dict[str, Any],
        verdicts: list[StockVerdictInput],
        max_holdings: int = 5,
        max_single_position_pct: float = 30.0,
        max_total_position_pct: float = 95.0,
        fixed_holdings_count: int = 0,
        fixed_position_pct: float = 0.0,
        locked_regime_view: Literal["BULLISH", "NEUTRAL", "BEARISH"] | None = None,
        playbook_text: str | None = None,
        recent_feedback: dict[str, Any] | None = None,
    ) -> PortfolioAllocationPlan:
        """基于市场状态、账户现状与全部个股决议输出受硬约束保护的组合配置计划。"""
        if not verdicts:
            return PortfolioAllocationPlan(
                market_regime_view=locked_regime_view or "NEUTRAL",
                target_total_position_pct=0.0,
                allocation_rationale="无待配置标的",
                orders=[],
            )

        fixed_line = ""
        if fixed_holdings_count > 0:
            fixed_line = (
                f"- 未参与本次个股评估的既有持仓: {fixed_holdings_count} 只"
                f"（合计占比 {fixed_position_pct:.2f}%，保持不动；本轮新增/调整仓位须落在剩余总仓位上限内）\n"
            )
        regime_lock_line = (
            f"- 市场环境定性锁定: {locked_regime_view}（market_regime_view 须等于 {locked_regime_view}，总仓位落在对应连续区间内）\n"
            if locked_regime_view
            else ""
        )
        feedback_block = (
            f"【近期滚动结算反馈】:\n{json.dumps(recent_feedback, ensure_ascii=False, indent=2)}\n\n"
            if recent_feedback
            else ""
        )
        playbook_block = f"{playbook_text.strip()}\n\n" if (playbook_text and playbook_text.strip()) else ""
        user_prompt = (
            f"【硬性组合参数】\n"
            f"- 最大持仓只数: {max_holdings}\n"
            f"- 单票仓位上限: {max_single_position_pct:.1f}%\n"
            f"- 总仓位上限: {max_total_position_pct:.1f}%\n"
            f"{regime_lock_line}"
            f"{fixed_line}\n"
            f"【当前市场状态简报】:\n{json.dumps(_format_regime_for_pm(market_regime), ensure_ascii=False, indent=2)}\n\n"
            f"【当前账户状态】:\n{json.dumps(account_summary, ensure_ascii=False, indent=2)}\n\n"
            f"{feedback_block}"
            f"{playbook_block}"
            f"【本期全部标的个股决议（共 {len(verdicts)} 只）】:\n"
            f"{json.dumps([v.model_dump() for v in verdicts], ensure_ascii=False, indent=2)}\n\n"
            "请按两步决策流程输出完整的 PortfolioAllocationPlan。"
        )
        val_ctx: dict[str, Any] = {"required_stock_codes": [v.stock_code for v in verdicts]}
        if locked_regime_view:
            val_ctx["locked_regime_view"] = locked_regime_view
        raw_plan = generate_structured_output(
            system_prompt=PORTFOLIO_MANAGER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=PortfolioAllocationPlan,
            model=self.model,
            temperature=0.1,
            validation_context=val_ctx,
        )
        return enforce_portfolio_constraints(
            raw_plan,
            verdicts,
            max_holdings=max_holdings,
            max_single_position_pct=max_single_position_pct,
            max_total_position_pct=max_total_position_pct,
            fixed_holdings_count=fixed_holdings_count,
            fixed_position_pct=fixed_position_pct,
        )
