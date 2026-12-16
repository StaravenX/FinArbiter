"""Dispatcher 会话输入组装、状态管理与 P0~P3 事实提取模块。"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents import AgentState
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from fin_arbiter.core.token_budget import _extract_content_text
from fin_arbiter.records.context import AccountBinding, get_current_account_binding
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.web_search import WebSearchResult
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.sandbox import PythonAnalysisResult
from fin_arbiter.research.screener.schema import ScreeningResult

_STOCK_CODE_RE = re.compile(r"\b(?:00|30|60|68|8[2378]|43|92)\d{4}\b")
_INTERNAL_USER_NAMES = frozenset({"session_compaction_summary", "session_p0_facts"})

GroupKind = Literal["system", "user", "assistant", "tool_group", "orphan_tool"]
PriorityLevel = Literal["P0", "P1", "P2", "P3"]


def msg_role(msg: Any) -> str:
    """读取消息归一化角色标识。"""
    if isinstance(msg, SystemMessage):
        return "system"
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, ToolMessage):
        return "tool"
    if isinstance(msg, Mapping):
        return str(msg.get("role") or "")
    return str(getattr(msg, "type", "") or "")


def msg_content(msg: Any) -> str:
    """提取消息纯文本内容。"""
    raw = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", None)
    return _extract_content_text(raw)


def msg_name(msg: Any) -> str:
    """读取消息 name 属性。"""
    val = msg.get("name") if isinstance(msg, Mapping) else getattr(msg, "name", None)
    return str(val or "")


def msg_tool_call_id(msg: Any) -> str:
    """读取 ToolMessage 对应的 tool_call_id。"""
    val = msg.get("tool_call_id") if isinstance(msg, Mapping) else getattr(msg, "tool_call_id", None)
    return str(val or "")


def msg_tool_calls(msg: Any) -> list[Any]:
    """读取 AIMessage 发起的 tool_calls 列表。"""
    val = msg.get("tool_calls") if isinstance(msg, Mapping) else getattr(msg, "tool_calls", None)
    return list(val) if isinstance(val, Sequence) and not isinstance(val, str | bytes) else []


def message_id(msg: Any, fallback_idx: int) -> str:
    """读取消息稳定 ID；缺失时生成基于下标的回退标识。"""
    mid = msg.get("id") if isinstance(msg, Mapping) else getattr(msg, "id", None)
    if isinstance(mid, str) and mid.strip():
        return mid.strip()
    return f"idx-{fallback_idx}"


def is_real_user_msg(msg: Any) -> bool:
    """判断是否为真实用户输入消息（排除系统注入的摘要与 P0 锚点消息）。"""
    return msg_role(msg) == "user" and msg_name(msg) not in _INTERNAL_USER_NAMES


def last_real_user_idx(messages: Sequence[Any]) -> int:
    """返回最后一条真实用户消息下标，不存在时返回 -1。"""
    for idx in range(len(messages) - 1, -1, -1):
        if is_real_user_msg(messages[idx]):
            return idx
    return -1


def _safe_norm_code(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        return normalize_stock_code(text)
    except ValueError:
        return text


def merge_folded_tool_groups(
    left: Mapping[str, Mapping[str, Any]] | None,
    right: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """合并已折叠工具组记录，支持显式重置被摘要覆盖的历史组。"""
    if not right:
        return {str(k): dict(v) for k, v in (left or {}).items() if isinstance(v, Mapping)}
    if right.get("__reset__"):
        items = right.get("items")
        if isinstance(items, Mapping):
            return {str(k): dict(v) for k, v in items.items() if isinstance(v, Mapping)}
        return {}
    merged = {str(k): dict(v) for k, v in (left or {}).items() if isinstance(v, Mapping)}
    for key, val in right.items():
        if key != "__reset__" and isinstance(val, Mapping):
            merged[str(key)] = dict(val)
    return merged


def _pick_newer_stock_latest(
    current: dict[str, Any] | None,
    incoming: dict[str, Any],
) -> dict[str, Any]:
    """按交易日期隔离新旧估值/评估字段，并保留正交的初筛 PE 与 PE(TTM) 口径。"""
    if not current:
        return dict(incoming)

    cur_date = str(current.get("as_of_date") or "")
    new_date = str(incoming.get("as_of_date") or "")
    cur_known = bool(cur_date and cur_date != "未知")
    new_known = bool(new_date and new_date != "未知")

    if cur_known and not new_known:
        merged = dict(current)
        for k, v in incoming.items():
            if k == "rating":
                continue
            if v is not None and v != "未知" and merged.get(k) in (None, "", "未知"):
                merged[k] = v
        return merged

    if cur_known and new_known and new_date < cur_date:
        return dict(current)

    if cur_known and new_known and new_date > cur_date:
        # 严格更新的交易日：仅继承标的静态名/行业及与当次来源正交的 PE 口径，不继承旧评级与价位
        merged = dict(incoming)
        for key in ("stock_name", "industry"):
            if merged.get(key) in (None, "", "未知") and current.get(key) not in (None, "", "未知"):
                merged[key] = current[key]
        if incoming.get("data_scope") == "screener_snapshot":
            for key in ("pe_ttm", "pe_ttm_source", "pe_ttm_date"):
                if current.get(key) not in (None, "", "未知") and merged.get(key) in (None, "", "未知"):
                    merged[key] = current[key]
        else:
            for key in ("screener_pe", "screener_pe_basis", "screener_pe_source", "screener_pe_date"):
                if current.get(key) not in (None, "", "未知") and merged.get(key) in (None, "", "未知"):
                    merged[key] = current[key]
        return merged

    merged = dict(current)
    for k, v in incoming.items():
        if v is not None and v != "":
            if v == "未知" and merged.get(k) not in (None, "", "未知") and new_date == cur_date:
                continue
            merged[k] = v
    return merged


def merge_session_facts(
    left: Mapping[str, Any] | None,
    right: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """无损合并单会话结构化最小事实（纯函数，支持并发工具节点归约）。"""
    base: dict[str, Any] = {
        "account": None,
        "stocks": {},
        "constraints": [],
        "by_tool_call": {},
    }
    for src in (left, right):
        if not isinstance(src, Mapping):
            continue
        acc = src.get("account")
        if isinstance(acc, Mapping):
            prev_ver = (base["account"] or {}).get("account_version", -1)
            new_ver = acc.get("account_version", -1)
            if base["account"] is None or new_ver >= prev_ver:
                base["account"] = dict(acc)

        for code, stock_val in (src.get("stocks") or {}).items():
            if not isinstance(stock_val, Mapping):
                continue
            target = base["stocks"].setdefault(code, {"latest": {}, "by_date": {}})
            if isinstance(stock_val.get("latest"), Mapping) and stock_val["latest"]:
                target["latest"] = _pick_newer_stock_latest(
                    target.get("latest"), dict(stock_val["latest"])
                )
            for dt_key, dt_val in (stock_val.get("by_date") or {}).items():
                if isinstance(dt_val, Mapping):
                    merged_dt = dict(target["by_date"].get(dt_key) or {})
                    for k, v in dt_val.items():
                        if v is not None and (v != "未知" or merged_dt.get(k) in (None, "", "未知")):
                            merged_dt[k] = v
                    target["by_date"][dt_key] = merged_dt

        seen = {json.dumps(item, ensure_ascii=False, sort_keys=True) for item in base["constraints"]}
        for item in src.get("constraints") or []:
            if not isinstance(item, Mapping):
                continue
            sig = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if sig not in seen:
                seen.add(sig)
                base["constraints"].append(dict(item))

        for tc_id, tc_val in (src.get("by_tool_call") or {}).items():
            if isinstance(tc_val, Mapping):
                base["by_tool_call"][tc_id] = dict(tc_val)

    return base


class DispatcherAgentState(AgentState[Any]):
    """扩展上下文治理状态的 Dispatcher AgentState。"""

    compaction_summary: NotRequired[dict[str, Any] | None]
    folded_tool_groups: NotRequired[
        Annotated[dict[str, dict[str, Any]], merge_folded_tool_groups]
    ]
    session_facts: NotRequired[Annotated[dict[str, Any], merge_session_facts]]


def _serialize_account_snapshot(
    *,
    account_id: str,
    account_name: str,
    mode: str,
    snapshot: AccountPositionsSnapshot,
) -> dict[str, Any]:
    return {
        "account_id": account_id,
        "account_name": account_name,
        "mode": mode,
        "account_version": snapshot.account_version,
        "cash": str(snapshot.cash),
        "total_equity": str(snapshot.total_equity) if snapshot.total_equity is not None else "未知",
        "positions": [
            {
                "stock_code": _safe_norm_code(p.stock_code),
                "quantity": p.quantity,
                "average_cost": str(p.average_cost),
                "current_price": str(p.current_price) if p.current_price is not None else "未知",
                "position_pct": str(p.position_pct) if p.position_pct is not None else "未知",
                "sellable_shares": p.sellable_shares,
                "trade_date": p.trade_date or "未知",
                "quote_source": p.quote_source or "未知",
            }
            for p in snapshot.positions
        ],
    }


def _build_stock_fact_entry(
    *,
    stock_code: str,
    as_of_date: str,
    data_scope: str,
    source: str,
    tool_call_id: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    date_label = as_of_date.strip() if as_of_date and as_of_date.strip() else "未知"
    latest_payload = {
        "stock_code": stock_code,
        "as_of_date": date_label,
        "data_scope": data_scope,
        "source": source,
        "tool_call_id": tool_call_id,
        **fields,
    }
    return {"latest": latest_payload, "by_date": {date_label: dict(latest_payload)}}


def extract_tool_minimal_fact(
    tool_msg: ToolMessage,
    tool_call: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """在剥离 artifact 之前从工具结构化产物提取最小事实增量。"""
    tc_id = tool_msg.tool_call_id or (str(tool_call.get("id") or "") if tool_call else "")
    tc_name = tool_msg.name or (str(tool_call.get("name") or "") if tool_call else "")
    msg_id = tool_msg.id or str(uuid.uuid4())
    artifact = getattr(tool_msg, "artifact", None)
    content = str(getattr(tool_msg, "content", "") or "")
    binding = get_current_account_binding()

    delta: dict[str, Any] = {"stocks": {}, "constraints": [], "by_tool_call": {}}
    record_entry: dict[str, Any] = {
        "tool_call_id": tc_id,
        "tool_name": tc_name,
        "source_msg_id": msg_id,
        "error": any(mark in content[:40] for mark in ("失败", "异常", "不可用")),
    }

    if tc_name == "resolve_stock_code" and isinstance(artifact, list):
        matches = [
            {
                "stock_code": _safe_norm_code(m.get("stock_code")),
                "stock_name": str(m.get("stock_name") or "未知"),
                "current_price": m.get("current_price"),
                "industry": m.get("industry") or "未知",
            }
            for m in artifact
            if isinstance(m, Mapping) and m.get("stock_code")
        ]
        for it in matches:
            code = it["stock_code"]
            if code:
                delta["stocks"][code] = _build_stock_fact_entry(
                    stock_code=code,
                    as_of_date="未知",
                    data_scope="market_snapshot",
                    source="resolve_stock_code",
                    tool_call_id=tc_id,
                    fields={
                        "stock_name": it["stock_name"],
                        "current_price": it["current_price"],
                        "industry": it["industry"],
                    },
                )

    elif tc_name == "filter_stocks" and isinstance(artifact, ScreeningResult):
        args = (tool_call.get("args") if isinstance(tool_call, Mapping) else None) or {}
        constraint_item: dict[str, Any] = {
            "tool": "filter_stocks",
            "strategy_name": artifact.strategy.strategy_name,
        }
        if isinstance(args, Mapping):
            if args.get("query"):
                constraint_item["query"] = str(args["query"])[:120]
            if args.get("allow_relaxation") is not None:
                constraint_item["allow_relaxation"] = bool(args["allow_relaxation"])
            if args.get("trend_filter") is not None:
                constraint_item["trend_filter"] = bool(args["trend_filter"])
        delta["constraints"].append(constraint_item)
        record_entry["strategy"] = artifact.strategy.strategy_name
        for c in artifact.candidates:
            code = _safe_norm_code(c.stock_code)
            if not code:
                continue
            factors = c.matched_factors or {}
            snap_dt = str(factors.get("snapshot_trade_date") or "未知")
            src = str(factors.get("source") or "screener")
            delta["stocks"][code] = _build_stock_fact_entry(
                stock_code=code,
                as_of_date=snap_dt,
                data_scope="screener_snapshot",
                source=src,
                tool_call_id=tc_id,
                fields={
                    "stock_name": c.stock_name,
                    "current_price": c.current_price,
                    "screener_pe": c.pe_ttm,
                    "screener_pe_basis": factors.get("pe_basis") or "未知",
                    "screener_pe_source": src,
                    "screener_pe_date": snap_dt,
                },
            )

    elif tc_name == "get_account_positions" and isinstance(artifact, AccountPositionsSnapshot):
        delta["account"] = _serialize_account_snapshot(
            account_id=str(artifact.account_id),
            account_name=artifact.account_name,
            mode=str(artifact.mode),
            snapshot=artifact,
        )
        record_entry["account_version"] = artifact.account_version

    elif tc_name == "run_analysts" and isinstance(artifact, AnalystReportsBundle):
        code = _safe_norm_code(artifact.stock_code)
        tf, ff, sf, nf = (
            artifact.technical_fact,
            artifact.fundamental_fact,
            artifact.sentiment_fact,
            artifact.news_fact,
        )
        trade_date = (
            (tf.trade_date if tf else None)
            or (sf.trade_date if sf else None)
            or (nf.as_of_date if nf else None)
            or "未知"
        )
        cur_price = tf.current_price if tf else None
        delta["stocks"][code] = _build_stock_fact_entry(
            stock_code=code,
            as_of_date=trade_date,
            data_scope="analysts",
            source="run_analysts",
            tool_call_id=tc_id,
            fields={
                "trade_date": trade_date,
                "report_period": ff.report_period if ff and ff.report_period else "未知",
                "current_price": cur_price,
                "pe_ttm": ff.pe_ttm if ff else None,
                "pe_ttm_source": ff.pe_ttm_source if ff and ff.pe_ttm_source else "未知",
                "pe_ttm_date": ff.pe_ttm_date if ff and ff.pe_ttm_date else "未知",
            },
        )
        record_entry.update({"stock_code": code, "trade_date": trade_date, "current_price": cur_price})

    elif tc_name == "arbitrate_stock" and isinstance(artifact, ArbitrationResult):
        code = _safe_norm_code(artifact.stock_code)
        dec = artifact.decision
        tf, ff = artifact.bundle.technical_fact, artifact.bundle.fundamental_fact
        trade_date = (tf.trade_date if tf and tf.trade_date else None) or "未知"
        hc, chk = artifact.holding_context, artifact.execution_check
        acc_ver = (
            (chk.account_version_at_check if chk else None)
            or (hc.account_version if hc else None)
            or (binding.version if binding is not None else None)
        )
        delta["stocks"][code] = _build_stock_fact_entry(
            stock_code=code,
            as_of_date=trade_date,
            data_scope="arbitration",
            source="arbitrate_stock",
            tool_call_id=tc_id,
            fields={
                "trade_date": trade_date,
                "report_period": ff.report_period if ff and ff.report_period else "未知",
                "current_price": dec.current_price,
                "rating": dec.rating.value,
                "recommended_position_pct": dec.recommended_position_pct,
                "holding_horizon": dec.holding_horizon,
                "entry_price_low": dec.entry_price_low,
                "entry_price_high": dec.entry_price_high,
                "stop_loss_price": dec.stop_loss_price,
                "target_profit_price": dec.target_profit_price,
                "exit_price_low": dec.exit_price_low,
                "exit_price_high": dec.exit_price_high,
                "pe_ttm": ff.pe_ttm if ff else None,
                "pe_ttm_source": ff.pe_ttm_source if ff and ff.pe_ttm_source else "未知",
                "pe_ttm_date": ff.pe_ttm_date if ff and ff.pe_ttm_date else "未知",
                "account_version": acc_ver,
                "execution_check_status": chk.status if chk else None,
            },
        )
        record_entry.update(
            {
                "stock_code": code,
                "trade_date": trade_date,
                "current_price": dec.current_price,
                "rating": dec.rating.value,
                "account_version": acc_ver,
            }
        )

    elif tc_name == "web_search" and isinstance(artifact, WebSearchResult):
        record_entry["query"] = artifact.query
    elif tc_name == "run_python_analysis" and isinstance(artifact, PythonAnalysisResult):
        record_entry["title"] = artifact.title

    if tc_id:
        delta["by_tool_call"][tc_id] = record_entry
    return delta


@dataclass
class MessageGroup:
    """不可分割的消息逻辑组（用户提问、普通回复或完整工具调用配对组）。"""

    group_id: str
    kind: GroupKind
    messages: list[Any]
    start_idx: int
    end_idx: int
    tool_names: list[str]
    tool_call_ids: list[str]
    stock_codes: list[str]
    priority: PriorityLevel


def _infer_group_priority(kind: GroupKind, tool_names: Sequence[str], is_recent_turn: bool) -> PriorityLevel:
    if is_recent_turn:
        return "P1"
    if kind == "tool_group" and (set(tool_names) & {"search_historical_memories", "web_search", "run_python_analysis"}):
        return "P2"
    return "P3"


def split_message_groups(messages: Sequence[Any]) -> list[MessageGroup]:
    """将对话历史拆分为保持 AIMessage.tool_calls 与 ToolMessage 配对完整的逻辑组。"""
    n = len(messages)
    last_u = last_real_user_idx(messages)
    groups: list[MessageGroup] = []
    i = 0
    while i < n:
        msg = messages[i]
        mid = message_id(msg, i)
        role = msg_role(msg)
        is_recent = i >= last_u if last_u >= 0 else True

        if role == "system":
            groups.append(MessageGroup(mid, "system", [msg], i, i, [], [], [], "P0"))
            i += 1
            continue

        if role == "user":
            codes = list(dict.fromkeys(_safe_norm_code(c) for c in _STOCK_CODE_RE.findall(msg_content(msg))))
            groups.append(
                MessageGroup(mid, "user", [msg], i, i, [], [], codes, _infer_group_priority("user", [], is_recent))
            )
            i += 1
            continue

        tcs = msg_tool_calls(msg)
        if role == "assistant" and tcs:
            expected_ids = [str(tc["id"]) for tc in tcs if isinstance(tc, Mapping) and tc.get("id")]
            tool_names = [str(tc.get("name") or "") for tc in tcs if isinstance(tc, Mapping) and tc.get("name")]
            expected_set = set(expected_ids)
            group_msgs: list[Any] = [msg]
            j = i + 1
            while j < n and msg_role(messages[j]) == "tool":
                nxt_tc_id = msg_tool_call_id(messages[j])
                if expected_set and nxt_tc_id not in expected_set:
                    break
                group_msgs.append(messages[j])
                j += 1

            blob = "\n".join(msg_content(m) for m in group_msgs) + json.dumps(tcs, ensure_ascii=False, default=str)
            codes = list(dict.fromkeys(_safe_norm_code(c) for c in _STOCK_CODE_RE.findall(blob)))
            groups.append(
                MessageGroup(
                    mid,
                    "tool_group",
                    group_msgs,
                    i,
                    j - 1,
                    tool_names,
                    expected_ids,
                    codes,
                    _infer_group_priority("tool_group", tool_names, is_recent),
                )
            )
            i = j
            continue

        if role == "tool":
            tc_id = msg_tool_call_id(msg)
            tc_name = msg_name(msg)
            groups.append(
                MessageGroup(
                    mid,
                    "orphan_tool",
                    [msg],
                    i,
                    i,
                    [tc_name] if tc_name else [],
                    [tc_id] if tc_id else [],
                    [],
                    _infer_group_priority("orphan_tool", [tc_name] if tc_name else [], is_recent),
                )
            )
            i += 1
            continue

        groups.append(
            MessageGroup(mid, "assistant", [msg], i, i, [], [], [], _infer_group_priority("assistant", [], is_recent))
        )
        i += 1
    return groups


def build_p0_facts_snapshot(
    session_facts: Mapping[str, Any],
    *,
    binding: AccountBinding | None = None,
) -> str:
    """生成稳定的 P0 权威事实快照（结构化约束、当前账户快照与标的最新核验数值）。"""
    lines: list[str] = ["【P0 核心约束与已核验事实快照】"]

    constraints = session_facts.get("constraints") or []
    if constraints:
        lines.append("结构化筛选约束:")
        for c in constraints[-4:]:
            flags: list[str] = []
            if "allow_relaxation" in c:
                flags.append(f"allow_relaxation={c['allow_relaxation']}")
            if "trend_filter" in c:
                flags.append(f"trend_filter={c['trend_filter']}")
            flag_str = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"- {c.get('strategy_name', '筛选策略')}: {c.get('query', '')}{flag_str}")

    acc: Mapping[str, Any] | None = None
    if binding is not None:
        acc = _serialize_account_snapshot(
            account_id=str(binding.account_id),
            account_name=binding.account_name,
            mode=binding.account_mode,
            snapshot=binding.snapshot,
        )
    elif isinstance(session_facts.get("account"), Mapping):
        acc = session_facts["account"]

    if acc is not None:
        lines.append(
            f"当前账户: {acc.get('account_name', '未知')} (账本版本:v{acc.get('account_version', '未知')}，"
            f"可用现金:{acc.get('cash', '未知')} 元，总权益:{acc.get('total_equity', '未知')} 元)"
        )
        positions = acc.get("positions") or []
        if positions:
            for p in positions:
                lines.append(
                    f"  - 持仓 {p.get('stock_code')}: {p.get('quantity')} 股，成本 {p.get('average_cost')} 元，"
                    f"现价 {p.get('current_price', '未知')}，仓位 {p.get('position_pct', '未知')}%，"
                    f"可卖 {p.get('sellable_shares', '未知')} 股，行情日期 {p.get('trade_date', '未知')} ({p.get('quote_source', '未知')})"
                )
        else:
            lines.append("  - 当前无持仓（零持仓）")

    stocks = session_facts.get("stocks") or {}
    if stocks:
        lines.append("相关标的权威数值（更新交易日优先，缺失标未知）:")
        for code, entry in sorted(stocks.items()):
            latest = entry.get("latest") or {}
            parts = [
                f"标的 {code}",
                f"现价:{latest.get('current_price') if latest.get('current_price') is not None else '未知'} 元",
                f"基准日:{latest.get('as_of_date', '未知')}",
                f"财报期:{latest.get('report_period', '未知')}",
            ]
            if latest.get("screener_pe") is not None:
                parts.append(
                    f"初筛PE:{latest['screener_pe']}({latest.get('screener_pe_basis', '未知')},"
                    f"来源:{latest.get('screener_pe_source', '未知')},"
                    f"日期:{latest.get('screener_pe_date', '未知')})"
                )
            pe_src = latest.get("pe_ttm_source", "未知")
            pe_dt = latest.get("pe_ttm_date")
            pe_meta = f"{pe_src}@{pe_dt}" if pe_dt and pe_dt != "未知" else pe_src
            parts.append(
                f"PE(TTM):{latest.get('pe_ttm') if latest.get('pe_ttm') is not None else '未知'}({pe_meta})"
            )
            if latest.get("rating"):
                parts.append(f"最新评级:{latest['rating']}")
                if latest.get("recommended_position_pct") is not None:
                    parts.append(f"建议仓位:{latest['recommended_position_pct']}%")
                if latest.get("stop_loss_price") is not None or latest.get("target_profit_price") is not None:
                    parts.append(
                        f"止损/目标:{latest.get('stop_loss_price', '未知')}/{latest.get('target_profit_price', '未知')}"
                    )
                if latest.get("account_version") is not None:
                    parts.append(f"校验账户v{latest['account_version']}")
            lines.append("- " + " | ".join(parts))

            by_date = entry.get("by_date") or {}
            if len(by_date) > 1:
                hist_items = [
                    f"{dt}(现价:{val.get('current_price', '未知')}, 评级:{val.get('rating', '未知')})"
                    for dt, val in sorted(by_date.items())
                    if dt != latest.get("as_of_date")
                ]
                if hist_items:
                    lines.append(f"  历史日期快照: {'; '.join(hist_items)}")

    return "\n".join(lines) if len(lines) > 1 else ""


def validate_compaction_summary(
    compaction_summary: Mapping[str, Any] | None,
    messages: Sequence[Any],
) -> tuple[bool, int]:
    """校验摘要首条保留消息 ID 是否仍有效，返回 (is_valid, first_kept_idx)。"""
    if not isinstance(compaction_summary, Mapping):
        return False, 0
    first_kept_id = str(compaction_summary.get("first_kept_msg_id") or "")
    if not first_kept_id:
        return False, 0
    for idx, m in enumerate(messages):
        if message_id(m, idx) == first_kept_id:
            return (True, idx) if idx > 0 else (False, 0)
    return False, 0


def apply_folded_tool_groups(
    messages: Sequence[Any],
    folded_tool_groups: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[list[Any], int]:
    """按组 ID 替换模型可见的已折叠工具正文（保持配对结构不变），返回 (消息列表, 命中折叠组数)。"""
    if not folded_tool_groups:
        return list(messages), 0

    groups = split_message_groups(messages)
    result: list[Any] = []
    applied_groups = 0
    for grp in groups:
        folded = folded_tool_groups.get(grp.group_id)
        if (
            grp.kind == "tool_group"
            and isinstance(folded, Mapping)
            and isinstance(folded.get("folded_texts"), Mapping)
            and folded["folded_texts"]
        ):
            folded_texts = folded["folded_texts"]
            hit_in_group = False
            for m in grp.messages:
                if isinstance(m, ToolMessage) and m.tool_call_id in folded_texts:
                    result.append(
                        m.model_copy(
                            update={"content": str(folded_texts[m.tool_call_id]), "artifact": None}
                        )
                    )
                    hit_in_group = True
                elif (
                    isinstance(m, Mapping)
                    and msg_role(m) == "tool"
                    and msg_tool_call_id(m) in folded_texts
                ):
                    patched = dict(m)
                    patched["content"] = str(folded_texts[msg_tool_call_id(m)])
                    result.append(patched)
                    hit_in_group = True
                else:
                    result.append(m)
            if hit_in_group:
                applied_groups += 1
        else:
            result.extend(grp.messages)
    return result, applied_groups


def assemble_session_messages(
    *,
    messages: Sequence[Any],
    compaction_summary: Mapping[str, Any] | None = None,
    folded_tool_groups: Mapping[str, Mapping[str, Any]] | None = None,
    session_facts: Mapping[str, Any] | None = None,
    binding: AccountBinding | None = None,
) -> tuple[list[Any], bool]:
    """按稳定前缀原则组装模型输入视图，返回 (model_messages, summary_used)。"""
    valid, kept_idx = validate_compaction_summary(compaction_summary, messages)
    if valid and isinstance(compaction_summary, Mapping):
        version = int(compaction_summary.get("version") or 1)
        summary_msg = HumanMessage(
            content=str(compaction_summary.get("summary_text") or "").strip(),
            name="session_compaction_summary",
            id=f"compaction-summary-v{version}",
        )
        kept_messages, _ = apply_folded_tool_groups(messages[kept_idx:], folded_tool_groups)
        last_u = last_real_user_idx(messages)
        if 0 <= last_u < kept_idx:
            return [summary_msg, messages[last_u], *kept_messages], True
        return [summary_msg, *kept_messages], True

    assembled, applied_folds = apply_folded_tool_groups(messages, folded_tool_groups)
    if applied_folds > 0 and (session_facts or binding is not None):
        p0_text = build_p0_facts_snapshot(session_facts or {}, binding=binding)
        if p0_text:
            p0_msg = HumanMessage(
                content=p0_text,
                name="session_p0_facts",
                id="session-p0-facts",
            )
            return [p0_msg, *assembled], False
    return assembled, False
