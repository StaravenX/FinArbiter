"""AkShare 零密钥降级数据源客户端。

当未配置 FTSHARE_API_KEY / HITHINK_FINANCE_API_KEY 或主源临时不可用时，
提供标准化、带 TTL 缓存与双源容错的免费数据兜底能力。
"""

from __future__ import annotations

import contextvars
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import requests

from fin_arbiter.research.data.ftshare import _normalize_date_str, _to_float
from fin_arbiter.research.data.symbols import get_exchange_prefix, is_etf_code

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_SIX_DIGITS_RE = re.compile(r"(\d{6})")
_SINA_FUND_FLOW_URL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb"
_SINA_GLOBAL_HQ_URL = "https://hq.sinajs.cn/list=gb_ixic,gb_inx,gb_dji,rt_hkHSI"
# AkShare 新浪系接口底层调用 py_mini_racer (V8)，多线程并发初始化会触发 C++ 断言崩溃
_MINI_RACER_LOCK = Lock()


def _extract_six_digits(raw: Any) -> str:
    m = _SIX_DIGITS_RE.search(str(raw or ""))
    return m.group(1) if m else ""


def _market_prefix(code: str) -> str:
    return get_exchange_prefix(code)


class AkShareFallbackClient:
    """统一封装 AkShare 零密钥降级接口，内置分级 TTL 缓存与异常收敛。"""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _cached(self, key: str, ttl: float, loader: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and (now - hit[0]) < ttl:
                val = hit[1]
                return val.copy() if isinstance(val, pd.DataFrame) else val
        val = loader()
        should_cache = (not val.empty) if isinstance(val, pd.DataFrame) else bool(val)
        if should_cache:
            with self._lock:
                self._cache[key] = (time.monotonic(), val.copy() if isinstance(val, pd.DataFrame) else val)
        return val.copy() if isinstance(val, pd.DataFrame) else val

    def fetch_daily_kline(
        self,
        stock_code: str,
        *,
        days: int = 180,
        adjust: str = "qfq",
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """通过新浪日 K 接口获取个股历史行情并标准化列名。"""
        code = _extract_six_digits(stock_code)
        if not code:
            return pd.DataFrame()
        symbol = f"{_market_prefix(code)}{code}"
        end_iso = _normalize_date_str(as_of_date) or datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        end_dt = date.fromisoformat(end_iso)
        lookback_cal = max(int(days * 1.8) + 30, 120)
        start_dt = end_dt - timedelta(days=lookback_cal)
        ak_adjust = adjust if adjust in {"qfq", "hfq"} else ""

        with _MINI_RACER_LOCK:
            if is_etf_code(code):
                df = ak.fund_etf_hist_sina(symbol=symbol)
            else:
                df = ak.stock_zh_a_daily(
                    symbol=symbol,
                    start_date=start_dt.strftime("%Y%m%d"),
                    end_date=end_dt.strftime("%Y%m%d"),
                    adjust=ak_adjust,
                )
        if df is None or df.empty:
            return pd.DataFrame()

        close_s = pd.to_numeric(df["close"], errors="coerce")
        vol_s = pd.to_numeric(df["volume"], errors="coerce")
        amount_s = (
            pd.to_numeric(df["amount"], errors="coerce")
            if "amount" in df.columns
            else close_s * vol_s
        )
        turnover_s = (
            pd.to_numeric(df["turnover"], errors="coerce") * 100.0
            if "turnover" in df.columns
            else pd.Series([float("nan")] * len(df))
        )
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d"),
                "open": pd.to_numeric(df["open"], errors="coerce"),
                "high": pd.to_numeric(df["high"], errors="coerce"),
                "low": pd.to_numeric(df["low"], errors="coerce"),
                "close": close_s,
                "volume": vol_s,
                "amount": amount_s,
                "turnover_rate": turnover_s,
            }
        )
        out = out.dropna(subset=["date", "open", "high", "low", "close"])
        out = out[
            (out["date"] >= start_dt.strftime("%Y-%m-%d")) & (out["date"] <= end_iso)
        ].sort_values("date").reset_index(drop=True)
        return out

    def fetch_market_snapshot(self) -> pd.DataFrame:
        """获取实时全市场 A 股行情快照（东财优先，断连自动回退新浪）。"""

        def _load() -> pd.DataFrame:
            try:
                df_em = ak.stock_zh_a_spot_em()
                if df_em is not None and not df_em.empty:
                    out = df_em.copy()
                    for col in ("总市值", "流通市值"):
                        if col in out.columns:
                            out[col] = pd.to_numeric(out[col], errors="coerce") / 1e8
                    out.attrs["source"] = "AkShare(EM)"
                    out.attrs["pe_basis"] = "PE(动态)"
                    return out
            except Exception as exc:
                logger.warning("AkShare 东财全市场快照失败，回退新浪全市场接口: %s", exc)

            df_sina = ak.stock_zh_a_spot()
            if df_sina is None or df_sina.empty:
                return pd.DataFrame()
            out = pd.DataFrame(
                {
                    "stock_code": df_sina["代码"].map(_extract_six_digits),
                    "stock_name": df_sina["名称"].astype(str),
                    "current_price": pd.to_numeric(df_sina["最新价"], errors="coerce"),
                    "pct_change_1d": pd.to_numeric(df_sina["涨跌幅"], errors="coerce"),
                    "volume": pd.to_numeric(df_sina["成交量"], errors="coerce"),
                    "amount": pd.to_numeric(df_sina["成交额"], errors="coerce"),
                }
            )
            high_s = pd.to_numeric(df_sina.get("最高"), errors="coerce")
            low_s = pd.to_numeric(df_sina.get("最低"), errors="coerce")
            prev_s = pd.to_numeric(df_sina.get("昨收"), errors="coerce")
            amp = ((high_s - low_s) / prev_s.where(prev_s > 0) * 100.0).round(2)
            out["amplitude_1d"] = amp
            out.attrs["source"] = "AkShare(Sina)"
            return out

        return self._cached("market_snapshot", 300.0, _load)

    def fetch_industry_constituents(self, target_industry: str) -> tuple[set[str], str] | None:
        """当降级快照缺少行业列时，通过东财行业板块成分股接口按名称匹配代码集合。"""
        query = re.sub(r"(?:行业|板块|概念)+$", "", target_industry.strip()).strip()
        if not query:
            return None
        try:
            boards = self._cached("em_industry_boards", 600.0, ak.stock_board_industry_name_em)
            if boards is None or boards.empty or "板块名称" not in boards.columns:
                return None
            names = [str(n).strip() for n in boards["板块名称"].dropna() if str(n).strip()]
            matched = next((n for n in names if n == query or n == target_industry.strip()), None)
            if matched is None:
                matched = next((n for n in names if query in n or n in query), None)
            if matched is None:
                return None
            cons = self._cached(
                f"em_industry_cons:{matched}",
                600.0,
                lambda: ak.stock_board_industry_cons_em(symbol=matched),
            )
            if cons is None or cons.empty or "代码" not in cons.columns:
                return None
            codes = {_extract_six_digits(c) for c in cons["代码"].dropna()}
            codes.discard("")
            return (codes, matched) if codes else None
        except Exception as exc:
            logger.debug("AkShare 行业板块成分股匹配 %s 失败: %s", target_industry, exc)
            return None

    def fetch_fundamental_frames(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> dict[str, pd.DataFrame | None]:
        """并发拉取同花顺三表摘要与东财 5 年估值序列，并严格按 as_of_date 截断。"""
        code = _extract_six_digits(stock_code)
        cutoff = _normalize_date_str(as_of_date)

        def _filter_by_date(df: pd.DataFrame | None, col: str, *, ascending: bool) -> pd.DataFrame | None:
            if df is None or df.empty or col not in df.columns:
                return df
            res = df.copy()
            d_str = pd.to_datetime(res[col], errors="coerce").dt.strftime("%Y-%m-%d")
            res = res[d_str.notna()].copy()
            res["_sort_date"] = d_str[d_str.notna()]
            if cutoff:
                res = res[res["_sort_date"] <= cutoff]
            res = res.sort_values("_sort_date", ascending=ascending).drop(columns=["_sort_date"])
            return res.reset_index(drop=True)

        def _load_abstract() -> pd.DataFrame | None:
            df = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
            return _filter_by_date(df, "报告期", ascending=True)

        def _load_value() -> pd.DataFrame | None:
            try:
                df = ak.stock_value_em(symbol=code)
                return _filter_by_date(df, "数据日期", ascending=True)
            except Exception as exc:
                logger.debug("AkShare 东财估值 %s 失败: %s", code, exc)
                return None

        def _load_debt() -> pd.DataFrame | None:
            try:
                df = ak.stock_financial_debt_ths(symbol=code, indicator="按报告期")
                return _filter_by_date(df, "报告期", ascending=False)
            except Exception as exc:
                logger.debug("AkShare 同花顺资产负债表 %s 失败: %s", code, exc)
                return None

        def _load_benefit() -> pd.DataFrame | None:
            try:
                df = ak.stock_financial_benefit_ths(symbol=code, indicator="按报告期")
                return _filter_by_date(df, "报告期", ascending=False)
            except Exception as exc:
                logger.debug("AkShare 同花顺利润表 %s 失败: %s", code, exc)
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_abs = pool.submit(contextvars.copy_context().run, _load_abstract)
            f_val = pool.submit(contextvars.copy_context().run, _load_value)
            f_debt = pool.submit(contextvars.copy_context().run, _load_debt)
            f_ben = pool.submit(contextvars.copy_context().run, _load_benefit)
            return {
                "df_abstract": f_abs.result(),
                "df_value": f_val.result(),
                "df_debt": f_debt.result(),
                "df_benefit": f_ben.result(),
            }

    def fetch_dividends(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """拉取新浪分红送转明细并映射为与 FtShare 兼容的字典结构。"""
        code = _extract_six_digits(stock_code)
        cutoff = _normalize_date_str(as_of_date)
        try:
            df = ak.stock_history_dividend_detail(symbol=code, indicator="分红")
        except Exception as exc:
            logger.debug("AkShare 分红明细 %s 失败: %s", code, exc)
            return []
        if df is None or df.empty:
            return []

        records: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            progress = str(row.get("进度") or "").strip()
            if progress and progress not in {"实施", "股东大会通过", "董事会预案"}:
                continue
            ann_str = _normalize_date_str(str(row.get("公告日期") or ""))
            if not ann_str:
                continue
            if cutoff and ann_str > cutoff:
                continue
            ex_str = _normalize_date_str(str(row.get("除权除息日") or ""))
            records.append(
                {
                    "ann_date": ann_str,
                    "ex_dividend_date": ex_str or "",
                    "cash_dividend_ratio": _to_float(row.get("派息")) or 0.0,
                    "bonus_issue_ratio": _to_float(row.get("送股")) or 0.0,
                    "bonus_issue_from_capital_reserves_ratio": _to_float(row.get("转增")) or 0.0,
                }
            )
        return records

    def fetch_stock_fund_flow(
        self,
        stock_code: str,
        *,
        days: int = 20,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """拉取个股历史主力资金流（按日期降序，严格按 as_of_date 截断；新浪优先，东财兜底）。"""
        code = _extract_six_digits(stock_code)
        cutoff = _normalize_date_str(as_of_date)
        symbol = f"{_market_prefix(code)}{code}"
        limit = max(1, days)

        # 1. 优先尝试新浪历史资金流 JSON（低延迟、不受 push2his 限流影响）
        try:
            num_req = max(limit, 60) if cutoff else limit
            resp = requests.get(
                _SINA_FUND_FLOW_URL,
                params={"page": 1, "num": num_req, "sort": "opendate", "asc": 0, "daima": symbol},
                timeout=(5.0, 8.0),
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list) and payload:
                flows: list[dict[str, Any]] = []
                for row in payload:
                    if not isinstance(row, dict):
                        continue
                    d_str = _normalize_date_str(str(row.get("opendate") or ""))
                    if not d_str:
                        continue
                    if cutoff and d_str > cutoff:
                        continue
                    net_val = _to_float(row.get("netamount"))
                    ratio_val = _to_float(row.get("ratioamount"))
                    flows.append(
                        {
                            "opendate": d_str,
                            "netamount": net_val if net_val is not None else 0.0,
                            "ratioamount": ratio_val if ratio_val is not None else 0.0,
                        }
                    )
                    if len(flows) >= limit:
                        break
                if flows:
                    return flows
        except Exception as exc:
            logger.debug("新浪个股资金流 %s 失败，回退 AkShare 东财接口: %s", code, exc)

        # 2. 兜底走 AkShare 东财个股资金流
        df = ak.stock_individual_fund_flow(stock=code, market=_market_prefix(code))
        if df is None or df.empty:
            return []

        res = df.copy()
        res["_d"] = pd.to_datetime(res["日期"], errors="coerce").dt.strftime("%Y-%m-%d")
        res = res[res["_d"].notna()]
        if cutoff:
            res = res[res["_d"] <= cutoff]
        res = res.sort_values("_d", ascending=False).head(limit)

        flows = []
        for _, row in res.iterrows():
            net_val = _to_float(row.get("主力净流入-净额"))
            pct_val = _to_float(row.get("主力净流入-净占比"))
            flows.append(
                {
                    "opendate": str(row["_d"]),
                    "netamount": net_val if net_val is not None else 0.0,
                    "ratioamount": (pct_val / 100.0) if pct_val is not None else 0.0,
                }
            )
        return flows

    def fetch_lhb_statistics(self) -> pd.DataFrame:
        """拉取近 1 月个股龙虎榜统计表（600s 缓存）。"""
        try:
            df = self._cached(
                "lhb_statistic_1m",
                600.0,
                lambda: ak.stock_lhb_stock_statistic_em(symbol="近一月"),
            )
            if isinstance(df, pd.DataFrame) and not df.empty and "代码" in df.columns:
                out = df.copy()
                out["代码"] = out["代码"].map(_extract_six_digits)
                return out
        except Exception as exc:
            logger.debug("AkShare 龙虎榜统计获取失败: %s", exc)
        return pd.DataFrame()

    def fetch_hot_rank(self, stock_code: str) -> tuple[int | None, int | None]:
        """查询东财 Top100 人气榜排名（300s 缓存）。"""
        code = _extract_six_digits(stock_code)
        try:
            df = self._cached("hot_rank_em", 300.0, ak.stock_hot_rank_em)
            if not isinstance(df, pd.DataFrame) or df.empty:
                return None, None
            for _, row in df.iterrows():
                if _extract_six_digits(row.get("代码")) == code:
                    rank = _to_float(row.get("当前排名"))
                    return (int(rank), None) if rank is not None else (None, None)
        except Exception as exc:
            logger.debug("AkShare 人气榜查询 %s 失败: %s", code, exc)
        return None, None

    def fetch_industry_fund_flow(self) -> pd.DataFrame:
        """拉取同花顺即时行业资金流（300s 缓存）。"""
        try:
            df = self._cached(
                "ths_industry_fund_flow",
                300.0,
                lambda: ak.stock_fund_flow_industry(symbol="即时"),
            )
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:
            logger.debug("AkShare 行业资金流获取失败: %s", exc)
            return pd.DataFrame()

    def fetch_market_breadth_extras(self) -> dict[str, Any]:
        """为无 Key 实时选股补充涨停家数、热门行业资金流与上交所两融汇总。"""

        def _load() -> dict[str, Any]:
            extras: dict[str, Any] = {}
            today = datetime.now(_SHANGHAI_TZ).date()

            # 1. 近期涨停家数（向前回溯最多 5 个自然日适配周末与节假日）
            for offset in range(5):
                d_str = (today - timedelta(days=offset)).strftime("%Y%m%d")
                try:
                    zt_df = ak.stock_zt_pool_em(date=d_str)
                    if zt_df is not None and not zt_df.empty:
                        stats: dict[str, Any] = {"limit_up_count": len(zt_df)}
                        if "连板数" in zt_df.columns:
                            boards = pd.to_numeric(zt_df["连板数"], errors="coerce").dropna()
                            if not boards.empty:
                                stats["max_boards"] = int(boards.max())
                        extras["market_sentiment_stats"] = stats
                        break
                except Exception as exc:
                    logger.debug("AkShare 涨停池 %s 查询跳过: %s", d_str, exc)
                    continue

            # 2. 同花顺即时行业资金流 Top 3
            try:
                ind_df = self.fetch_industry_fund_flow()
                if not ind_df.empty and "行业" in ind_df.columns and "净额" in ind_df.columns:
                    ranked = ind_df.assign(
                        _net=pd.to_numeric(ind_df["净额"], errors="coerce")
                    ).dropna(subset=["_net"]).sort_values("_net", ascending=False)
                    top_items: list[dict[str, Any]] = []
                    for _, r in ranked.head(3).iterrows():
                        item: dict[str, Any] = {
                            "board_name": str(r["行业"]).strip(),
                            "main_net_bn": round(float(r["_net"]), 2),
                        }
                        if (chg := _to_float(r.get("行业-涨跌幅"))) is not None:
                            item["change_rate"] = round(chg, 2)
                        top_items.append(item)
                    if top_items:
                        extras["top_concepts_1d"] = top_items
            except Exception as exc:
                logger.debug("AkShare 行业资金流汇总跳过: %s", exc)

            # 3. 上交所两融余额及近 5 日变化
            try:
                start_s = (today - timedelta(days=20)).strftime("%Y%m%d")
                end_s = today.strftime("%Y%m%d")
                mg_df = ak.stock_margin_sse(start_date=start_s, end_date=end_s)
                if mg_df is not None and not mg_df.empty and "融资融券余额" in mg_df.columns:
                    mg_sorted = mg_df.sort_values("信用交易日期", ascending=True).reset_index(drop=True)
                    vals = pd.to_numeric(mg_sorted["融资融券余额"], errors="coerce").dropna()
                    if not vals.empty:
                        bal_now = round(float(vals.iloc[-1]) / 1e8, 2)
                        delta_5d = (
                            round((float(vals.iloc[-1]) - float(vals.iloc[max(0, len(vals) - 5)])) / 1e8, 2)
                            if len(vals) >= 2
                            else None
                        )
                        extras["exchange_margin"] = {
                            "balance_bn": bal_now,
                            "delta_5d_bn": delta_5d,
                        }
            except Exception as exc:
                logger.debug("AkShare 上交所两融汇总跳过: %s", exc)

            return extras

        return self._cached("market_breadth_extras", 300.0, _load)

    def fetch_stock_news(self, stock_code: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """拉取东财个股最新财经新闻。"""
        code = _extract_six_digits(stock_code)
        try:
            df = ak.stock_news_em(symbol=code)
        except Exception as exc:
            logger.debug("AkShare 个股新闻 %s 失败: %s", code, exc)
            return []
        if df is None or df.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df.head(max(1, limit)).iterrows():
            title = str(row.get("新闻标题") or "").strip()
            if not title:
                continue
            body = re.sub(r"\s+", " ", str(row.get("新闻内容") or "")).strip()
            if len(body) > 120:
                body = body[:119] + "…"
            items.append(
                {
                    "date": str(row.get("发布时间") or "").strip()[:10],
                    "source": str(row.get("文章来源") or "东财资讯").strip(),
                    "title": title,
                    "summary": body,
                }
            )
        return items

    def fetch_stock_notices(
        self,
        stock_code: str,
        *,
        limit: int = 5,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """拉取巨潮资讯个股近 30 日官方公告（支持严格 PIT 截止日期）。"""
        code = _extract_six_digits(stock_code)
        end_iso = _normalize_date_str(as_of_date) or datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        end_dt = date.fromisoformat(end_iso)
        start_dt = end_dt - timedelta(days=30)
        try:
            df = ak.stock_zh_a_disclosure_report_cninfo(
                symbol=code,
                market="沪深京",
                start_date=start_dt.strftime("%Y%m%d"),
                end_date=end_dt.strftime("%Y%m%d"),
            )
        except Exception as exc:
            logger.debug("AkShare 巨潮公告 %s 失败: %s", code, exc)
            return []
        if df is None or df.empty:
            return []

        items: list[dict[str, Any]] = []
        for _, row in df.head(max(1, limit)).iterrows():
            title = str(row.get("公告标题") or "").strip()
            if not title:
                continue
            pub_date = _normalize_date_str(str(row.get("公告时间") or "")) or str(row.get("公告时间") or "")[:10]
            if as_of_date and pub_date and pub_date > end_iso:
                continue
            items.append({"date": pub_date, "category": "公告", "title": title})
        return items

    def fetch_global_indices(self, *, as_of_date: str | None = None) -> list[str]:
        """获取新浪美股与港股核心外盘基准指数涨跌幅（实时优先轻量 HTTP，历史走串行加锁 AkShare）。"""
        cutoff = _normalize_date_str(as_of_date)
        cache_key = f"global_indices:{cutoff or 'latest'}"

        def _fetch_live_http() -> list[str]:
            try:
                resp = requests.get(
                    _SINA_GLOBAL_HQ_URL,
                    headers={"Referer": "https://finance.sina.com.cn"},
                    timeout=6.0,
                )
                resp.raise_for_status()
                resp.encoding = "gbk"
                text = resp.text
            except Exception as exc:
                logger.debug("新浪实时外盘行情 HTTP 获取失败，回退 AkShare: %s", exc)
                return []

            us_labels = {"gb_ixic": "纳斯达克", "gb_inx": "标普500", "gb_dji": "道琼斯"}
            parsed: dict[str, str] = {}
            for line in text.splitlines():
                m = re.match(r'^var hq_str_([A-Za-z0-9_]+)="(.*)";?$', line.strip())
                if not m:
                    continue
                code, raw = m.group(1), m.group(2)
                if not raw:
                    continue
                parts = raw.split(",")
                if code in us_labels and len(parts) >= 4:
                    px = _to_float(parts[1])
                    pct = _to_float(parts[2])
                    d_str = parts[3].strip()[:10]
                    if px is not None and px > 0 and pct is not None:
                        suffix = f" ({d_str})" if d_str else ""
                        parsed[code] = f"{us_labels[code]}: {px:.2f} ({pct:+.2f}%){suffix}"
                elif code == "rt_hkHSI" and len(parts) >= 18:
                    px = _to_float(parts[6])
                    pct = _to_float(parts[8])
                    d_str = parts[17].strip().replace("/", "-")[:10]
                    if px is not None and px > 0 and pct is not None:
                        suffix = f" ({d_str})" if d_str else ""
                        parsed[code] = f"恒生指数: {px:.2f} ({pct:+.2f}%){suffix}"

            order = ("gb_ixic", "gb_inx", "gb_dji", "rt_hkHSI")
            return [parsed[k] for k in order if k in parsed]

        def _fetch_one(label: str, loader: Callable[[], pd.DataFrame]) -> str | None:
            try:
                with _MINI_RACER_LOCK:
                    df = loader()
                if df is None or df.empty or "close" not in df.columns:
                    return None
                frame = df.copy()
                frame["_d"] = pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                frame = frame[frame["_d"].notna()]
                if cutoff:
                    frame = frame[frame["_d"] <= cutoff]
                frame = frame.sort_values("_d", ascending=True).reset_index(drop=True)
                if len(frame) < 2:
                    return None
                c_now = float(frame["close"].iloc[-1])
                c_prev = float(frame["close"].iloc[-2])
                if c_prev <= 0:
                    return None
                pct = (c_now / c_prev - 1.0) * 100.0
                return f"{label}: {c_now:.2f} ({pct:+.2f}%) ({frame['_d'].iloc[-1]})"
            except Exception as exc:
                logger.debug("AkShare 外盘指数 %s 获取失败: %s", label, exc)
                return None

        def _load_all() -> list[str]:
            if not cutoff:
                live = _fetch_live_http()
                if live:
                    return live
            specs: tuple[tuple[str, Callable[[], pd.DataFrame]], ...] = (
                ("纳斯达克", lambda: ak.index_us_stock_sina(symbol=".IXIC")),
                ("标普500", lambda: ak.index_us_stock_sina(symbol=".INX")),
                ("道琼斯", lambda: ak.index_us_stock_sina(symbol=".DJI")),
                ("恒生指数", lambda: ak.stock_hk_index_daily_sina(symbol="HSI")),
            )
            results: list[str] = []
            for lbl, fn in specs:
                item = _fetch_one(lbl, fn)
                if item:
                    results.append(item)
            return results

        return self._cached(cache_key, 300.0, _load_all)

    def fetch_sse_trading_calendar(self) -> tuple[frozenset[date], date, date] | None:
        """获取上交所历史及已公布年度交易日集合，按天缓存，失败时短时退避。"""
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get("sse_trading_calendar")
            if hit is not None:
                cached_at, val = hit
                ttl = 86400.0 if val is not None else 600.0
                if (now - cached_at) < ttl:
                    return val

        result: tuple[frozenset[date], date, date] | None = None
        try:
            with _MINI_RACER_LOCK:
                df = ak.tool_trade_date_hist_sina()
            if df is not None and not df.empty and "trade_date" in df.columns:
                dates = frozenset(
                    ts.date()
                    for ts in pd.to_datetime(df["trade_date"], errors="coerce").dropna()
                )
                if dates:
                    result = (dates, min(dates), max(dates))
        except Exception as exc:
            logger.debug("AkShare 交易日历获取失败: %s", exc)

        with self._lock:
            self._cache["sse_trading_calendar"] = (time.monotonic(), result)
        return result


akshare_fallback_client = AkShareFallbackClient()
