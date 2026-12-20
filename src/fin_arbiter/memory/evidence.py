"""观察期内四维增量客观事实（PIT 时间窗严格受控）采集模块。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.schema import SubsequentEvidencePack
from fin_arbiter.memory.settlement import SHANGHAI
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive
from fin_arbiter.research.data.hithink import hithink_client
from fin_arbiter.research.data.news_data import fetch_stock_notices
from fin_arbiter.research.data.sentiment_data import fetch_stock_fund_flow
from fin_arbiter.research.data.web_search import (
    WebSearchResult,
    WebSearchUnavailableError,
    parse_published_date,
    run_web_fact_search,
)

logger = logging.getLogger(__name__)

_PRIORITY_NOTICE_KEYWORDS = (
    "业绩",
    "财报",
    "快报",
    "预告",
    "年报",
    "季报",
    "半年报",
    "减持",
    "增持",
    "回购",
    "问询",
    "处罚",
    "风险",
    "定增",
    "并购",
)


def _summarize_market_dimension(
    memory: AgentMemory,
    window_start: date,
    window_end: date,
) -> str | None:
    adv = memory.advice_result or {}
    bars = [
        b
        for b in ((memory.evidence_snapshot or {}).get("observation_bars") or [])
        if str(b.get("trade_date") or "")[:10]
    ]
    in_win_bars = [
        b
        for b in bars
        if window_start.isoformat() <= str(b.get("trade_date"))[:10] <= window_end.isoformat()
    ]
    in_win_bars.sort(key=lambda b: str(b["trade_date"])[:10])

    parts: list[str] = []
    if adv.get("stock_return_pct") is not None:
        parts.append(f"标的区间涨跌 {adv['stock_return_pct']}%")
    if adv.get("benchmark_return_pct") is not None:
        parts.append(f"沪深300 {adv['benchmark_return_pct']}%")
    if adv.get("excess_return_pct") is not None:
        parts.append(f"相对超额 {adv['excess_return_pct']}%")
    if adv.get("atr_pct_baseline") is not None:
        parts.append(f"常态日均ATR {adv['atr_pct_baseline']}%")
    if adv.get("volatility_multiple") is not None:
        parts.append(f"波幅倍数 {adv['volatility_multiple']}x")
    if adv.get("max_drawdown_pct") is not None:
        parts.append(f"模拟最大回撤 {adv['max_drawdown_pct']}%")

    if in_win_bars:
        highs = [Decimal(str(b["high_price"])) for b in in_win_bars if b.get("high_price") is not None]
        lows = [Decimal(str(b["low_price"])) for b in in_win_bars if b.get("low_price") is not None]
        first_open = in_win_bars[0].get("open_price")
        last_close = in_win_bars[-1].get("close_price")
        price_span = f"有效K线 {len(in_win_bars)} 日"
        if first_open is not None and last_close is not None:
            price_span += f"（首日开 {first_open} -> 末日收 {last_close}"
            if highs and lows:
                price_span += f"，区间最高 {max(highs)} / 最低 {min(lows)}"
            price_span += "）"
        parts.append(price_span)

    return "；".join(parts) if parts else None


def _collect_fund_flow_dimension(
    stock_code: str,
    window_start: date,
    window_end: date,
    observation_days: int,
    fetcher: Callable[[str, int], list[dict[str, Any]]],
) -> tuple[str | None, str | None]:
    span_days = min(max((date.today() - window_start).days + 15, observation_days + 20), 180)
    try:
        raw_rows = fetcher(stock_code, span_days)
    except Exception as exc:
        logger.warning("采集 %s 观察期资金流向失败: %s", stock_code, exc)
        return None, "观察期资金流向数据采集失败"

    matched: list[tuple[date, dict[str, Any]]] = []
    for row in raw_rows or []:
        parsed = parse_published_date(str(row.get("opendate") or ""))
        if parsed is not None and window_start <= parsed <= window_end:
            matched.append((parsed, row))

    if not matched:
        return None, "观察期内无可用资金流向记录"

    matched.sort(key=lambda pair: pair[0])
    net_wan = [float(r.get("netamount") or 0.0) / 10000.0 for _, r in matched]
    total_net = round(sum(net_wan), 2)
    pos_days = sum(1 for v in net_wan if v > 0)
    last_row = matched[-1][1]
    cate_wan = round(float(last_row.get("cate_na") or 0.0) / 10000.0, 2)
    summary = (
        f"观察期 {len(matched)} 个交易日主力累计净流入 {total_net:+.2f} 万元，"
        f"净流入天数 {pos_days}/{len(matched)}；末日所属板块主力净流入 {cate_wan:+.2f} 万元。"
    )
    return summary, None


def _collect_notices_dimension(
    stock_code: str,
    window_start: date,
    window_end: date,
    fetcher: Callable[[str, int, int], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], str | None]:
    lookback_days = max((date.today() - window_start).days + 5, 60)
    try:
        raw_notices = fetcher(stock_code, 30, lookback_days)
    except Exception as exc:
        logger.warning("采集 %s 观察期公告失败: %s", stock_code, exc)
        return [], "观察期新披露公告与财报采集失败"

    filtered: list[tuple[int, date, dict[str, Any]]] = []
    for item in raw_notices or []:
        n_date = parse_published_date(str(item.get("date") or ""))
        if n_date is None or not window_start <= n_date <= window_end:
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        is_priority = 0 if any(kw in title for kw in _PRIORITY_NOTICE_KEYWORDS) else 1
        filtered.append((is_priority, n_date, {
            "date": n_date.isoformat(),
            "category": str(item.get("category") or "公告").strip(),
            "title": title,
        }))

    filtered.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in filtered[:8]], None


def _build_web_query(decision: DecisionArchive) -> str:
    fund = ((decision.report_payload or {}).get("bundle") or {}).get("fundamental_fact") or {}
    name = str(fund.get("stock_name") or fund.get("company_name") or "").strip()
    head = f"{name} {decision.stock_code}".strip()
    return f"{head} 公告 业绩 政策 产业链 突发事件"


def _collect_web_dimension(
    decision: DecisionArchive,
    window_start: date,
    window_end: date,
    search_fn: Callable[..., WebSearchResult],
) -> tuple[list[dict[str, Any]], str | None]:
    query = _build_web_query(decision)
    try:
        res = search_fn(
            query,
            start_date=window_start,
            end_date=window_end,
            max_results=6,
            strict_pit=True,
        )
    except WebSearchUnavailableError:
        return [], "观察期联网突发事件未采集（搜索源未配置或不可用）"
    except Exception as exc:
        logger.warning("采集 %s 观察期联网事件失败: %s", decision.stock_code, exc)
        return [], "观察期联网突发事件采集异常"

    valid: list[dict[str, Any]] = []
    for fact in res.facts:
        ev_date = parse_published_date(fact.event_date)
        if ev_date is not None and not window_start <= ev_date <= window_end:
            continue
        valid.append(
            {
                "event_date": ev_date.isoformat() if ev_date else "未知",
                "category": fact.category,
                "fact": fact.fact,
                "source": fact.source,
            }
        )
        if len(valid) >= 6:
            break
    return valid, None


def collect_subsequent_evidence(
    memory: AgentMemory,
    decision: DecisionArchive,
    completed_at: datetime,
    *,
    fund_flow_fetcher: Callable[[str, int], list[dict[str, Any]]] | None = None,
    notices_fetcher: Callable[[str, int, int], list[dict[str, Any]]] | None = None,
    web_search_fn: Callable[..., WebSearchResult] | None = None,
    enable_web_search: bool = False,
) -> SubsequentEvidencePack:
    """按 [completed_at, due_date] PIT 时间窗采集四维观察期增量客观事实。"""
    comp_utc = ensure_utc(completed_at) or completed_at
    window_start = min(memory.start_date, comp_utc.astimezone(SHANGHAI).date())
    window_end = memory.due_date
    unavailable: list[str] = []

    market_summary = _summarize_market_dimension(memory, window_start, window_end)
    if market_summary is None:
        unavailable.append("观察期大盘基准与量价事实缺失")

    flow_fn = fund_flow_fetcher or (lambda code, days: fetch_stock_fund_flow(code, num_days=days))
    fund_flow_summary, flow_gap = _collect_fund_flow_dimension(
        memory.stock_code, window_start, window_end, memory.observation_days, flow_fn
    )
    if flow_gap:
        unavailable.append(flow_gap)

    notice_fn = notices_fetcher or fetch_stock_notices
    notices, notice_gap = _collect_notices_dimension(
        memory.stock_code, window_start, window_end, notice_fn
    )
    if notice_gap:
        unavailable.append(notice_gap)

    web_facts: list[dict[str, Any]] = []
    if hithink_client.is_enabled:
        anomalies = hithink_client.fetch_anomaly_analysis(
            memory.stock_code,
            window_start.isoformat(),
            window_end.isoformat(),
            limit=6,
        )
        for item in anomalies:
            web_facts.append(
                {
                    "event_date": item["date"],
                    "category": "COMPANY_EVENT",
                    "fact": f"[{item['tag']}] {item['content']}",
                    "source": "同花顺异动归因",
                }
            )

    if enable_web_search:
        search_impl = web_search_fn or run_web_fact_search
        searched, web_gap = _collect_web_dimension(decision, window_start, window_end, search_impl)
        web_facts.extend(searched)
        if web_gap and not web_facts:
            unavailable.append(web_gap)
    elif not web_facts:
        unavailable.append("离线模式未启用联网事件检索（仅基于行情/资金流/公告核验）")

    return SubsequentEvidencePack(
        window_start=window_start,
        window_end=window_end,
        market_summary=market_summary,
        fund_flow_summary=fund_flow_summary,
        notices=notices,
        web_facts=web_facts,
        unavailable_dimensions=unavailable,
    )
