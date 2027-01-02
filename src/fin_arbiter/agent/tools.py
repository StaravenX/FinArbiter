"""研究服务原生工具集定义与异步分发执行器。"""

import asyncio
import inspect
import logging
import time
from asyncio import Semaphore
from collections.abc import Callable, Coroutine
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from fin_arbiter.agent.formatters import (
    format_account_positions,
    format_bundle_data_dates,
    format_execution_check_line,
)
from fin_arbiter.agent.schema import ScreenerFailureResult
from fin_arbiter.core.database import get_db_session
from fin_arbiter.core.execution import (
    ExecutionControlSignal,
    execution_stage_scope,
    get_current_execution_context,
)
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.context import (
    build_stock_holding_context,
    get_current_account_binding,
)
from fin_arbiter.research.analysts.schema import AnalystDimension, AnalystReportsBundle
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.web_search import (
    WebSearchResult,
    WebSearchUnavailableError,
    format_web_search_summary,
    is_web_search_configured,
    run_web_fact_search,
)
from fin_arbiter.research.fact_store import get_current_fact_store
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.sandbox import (
    PythonAnalysisResult,
    SandboxUnavailableError,
    format_python_analysis_summary,
    run_python_analysis,
)
from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
)
from fin_arbiter.research.screener.industry import IndustryLookupError
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline

if TYPE_CHECKING:
    from fin_arbiter.research.workflow import FinArbiter

logger = logging.getLogger(__name__)


class _ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _ResolveArguments(_ToolArguments):
    keyword: str = Field(
        min_length=1,
        description="股票简称或代码片段，如 '贵州茅台'、'688981'",
    )


class _FilterArguments(_ToolArguments):
    query: str = Field(
        min_length=1,
        description="用户原始自然语言选股诉求，例如 '寻找半导体板块低估值高股息优质蓝筹'",
    )
    trend_filter: StrictBool | None = Field(
        default=None,
        description="显式指定中期下跌趋势复筛开关；为 None 时由策略规划器自动判断",
    )
    allow_relaxation: StrictBool | None = Field(
        default=None,
        description="是否允许初筛候选过少时自动放宽条件；为 None 时由策略规划器自动判断",
    )
    max_iterations: int = Field(
        default=2,
        ge=1,
        le=5,
        description="自适应调参最大迭代轮次",
    )


class _AnalystArguments(_ToolArguments):
    stock_code: str = Field(min_length=1, description="6位A股或场内ETF代码，例如 '600519' 或 '510300'")
    dimensions: list[AnalystDimension] | None = Field(
        default=None,
        min_length=1,
        description=(
            "按需执行的分析师维度列表，可选值: fundamental(基本面)、technical(技术面)、"
            "sentiment(资金情绪)、news(消息舆情)；不传时执行全部四个维度"
        ),
    )
    force_refresh: StrictBool = Field(
        default=False,
        description="是否跳过跨会话缓存强制重新拉取最新数据与重跑分析师，仅当用户明确要求刷新数据时设为 true",
    )


class _ArbitrateArguments(_ToolArguments):
    stock_code: str = Field(min_length=1, description="6位A股或场内ETF代码，例如 '600519' 或 '510300'")
    is_holding: StrictBool = Field(default=False, description="当前是否已持有该标的")
    cost_price: float | None = Field(default=None, ge=0, description="持仓成本价，未持仓填 null")
    holding_shares: int = Field(default=0, ge=0, description="当前持仓股数")
    current_position_pct: float | None = Field(
        default=None, ge=0, le=100, description="当前持仓仓位占比百分比(0~100)"
    )
    include_chart: StrictBool = Field(default=False, description="是否绘制K线形态图表")
    force_refresh: StrictBool = Field(
        default=False,
        description="是否跳过分析师缓存强制重新拉取最新数据，仅当用户明确要求刷新数据时设为 true",
    )
    supplementary_facts: str | None = Field(
        default=None,
        description="可选的联网检索或沙箱计算补充客观事实摘要，将在多空辩论与终审阶段作为参考事实注入",
    )


class _AccountPositionsArguments(_ToolArguments):
    pass


class _WebSearchArguments(_ToolArguments):
    query: str = Field(
        min_length=1,
        description="检索关键词，建议包含标的简称/代码、产业链/产品或事件关键词（如 '贵州茅台 飞天批价 产能'）",
    )
    start_date: str | None = Field(
        default=None,
        description="可选起始日期（YYYY-MM-DD）",
    )
    end_date: str | None = Field(
        default=None,
        description="可选截止日期（YYYY-MM-DD），传入后将丢弃超期条目防止未来信息泄露",
    )
    max_results: int = Field(
        default=6,
        ge=1,
        le=15,
        description="最大召回条数，默认 6",
    )


class _PythonAnalysisArguments(_ToolArguments):
    title: str = Field(
        default="量化计算分析",
        min_length=1,
        description="本次数值计算或图表绘制的简短标题",
    )
    code: str = Field(
        min_length=1,
        description=(
            "待在隔离沙箱中执行的 Python 脚本正文。可从 /data 读取预置的 manifest.json、"
            "kline_<代码>.csv、fundamental_<代码>.json 与 <dataset>.json；"
            "可将结构化结果写入 /output/result.json，图表保存为 /output/*.png 或 .svg。"
            "沙箱已预装中文字体（WenQuanYi Zen Hei）、负号显示与研报级 Matplotlib 样式基线，"
            "图表标题、坐标轴标签及图例直接使用简体中文。"
            "绘图契约：涉及仓位占比、涨跌幅与盈亏比的图表在脚本内基于原始输入或 /data 文件公式计算，"
            "并将核对值同步写入 /output/result.json；价格位展示采用收盘价时序折线叠加水平参考线"
            "（条形对比以现价 0% 为中轴作有序双向涨跌幅条形图）；占比对比纵轴从 0% 起步并包含当前基线项；"
            "单图主色控制在 2~3 种并遵循 A 股红涨绿跌语义"
        ),
    )
    stock_codes: list[str] | None = Field(
        default=None,
        max_length=5,
        description="可选需要预置行情与基本面数据的 6 位 A 股代码列表，最多 5 只",
    )
    kline_days: int = Field(
        default=250,
        ge=10,
        le=1200,
        description="为 stock_codes 预置前复权日K线的最近交易日天数，默认 250",
    )
    include_financials: StrictBool = Field(
        default=False,
        description="是否为 stock_codes 同步预置基本面财务快照 fundamental_<代码>.json",
    )
    datasets: dict[str, Any] | None = Field(
        default=None,
        description="可选自定义结构化 JSON 数据集映射，每个键名将保存为 /data/<key>.json",
    )


class _SearchMemoriesArguments(_ToolArguments):
    query: str | None = Field(
        default=None,
        description="自然语言检索关键词'",
    )
    stock_code: str | None = Field(
        default=None,
        description="可选 6 位 A 股标的代码，如 '600519'",
    )
    industry: str | None = Field(
        default=None,
        description="可选行业名称，用于跨标的同行业案例召回",
    )
    strategy: str | None = Field(
        default=None,
        description="可选策略名称",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="最大返回条数，默认 5",
    )


_TOOL_SPECS: tuple[tuple[str, type[BaseModel], str], ...] = (
    (
        "resolve_stock_code",
        _ResolveArguments,
        "在全市场行情表中按股票名称或代码片段查询对应的 6 位 A 股代码。用户提供股票名称时调用此工具确认代码。",
    ),
    (
        "filter_stocks",
        _FilterArguments,
        (
            "在全市场 A 股中执行自适应量化选股流程。"
            "自动解析自然语言诉求并执行本地多因子初筛与动态调参收敛；"
            "可选通过 trend_filter 显式控制中期下跌趋势复筛。"
        ),
    ),
    (
        "run_analysts",
        _AnalystArguments,
        (
            "对单只 A 股按需并发调用指定维度分析师（fundamental/technical/sentiment/news），"
            "仅做事实采掘与研报解读（含财经垂直资讯、7×24 全球快讯与外盘快照）；"
            "个股近期动态与异动归因优先调用此工具，全面分析时留空 dimensions。"
        ),
    ),
    (
        "get_account_positions",
        _AccountPositionsArguments,
        "读取当前服务端绑定的可信投资组合账户可用资金、持仓标的、持仓股数、成本、市值与账本版本。",
    ),
    (
        "arbitrate_stock",
        _ArbitrateArguments,
        (
            "对单只 A 股进行完整投研评估（四维分析 -> 多空辩论 -> 风险与价格区间测算），"
            "返回评估评级、目标价、止损价与建议仓位。"
        ),
    ),
    (
        "web_search",
        _WebSearchArguments,
        (
            "联网检索垂直接口未覆盖的政策草案、产业动态与海外关联事件，"
            "按时间窗过滤并直出财经报道/研报摘要；仅作增量补充，不替代量化行情与财报数据。"
        ),
    ),
    (
        "run_python_analysis",
        _PythonAnalysisArguments,
        (
            "在断网隔离沙箱中运行 Python（numpy/pandas/matplotlib/scipy）执行精确二次数值计算与自定义图表绘制。"
            "宿主机可预置净数据至只读目录 /data，脚本可将结构化结果写入 /output/result.json、图表保存至 /output/*.png；"
            "绘图面向时间序列走势、多标的归一化对比、分布/相关性分析或用户明确作图需求，静态少项数值对比直接使用 Markdown 表格；"
            "严禁用于常规历史回测或联网抓取。"
        ),
    ),
    (
        "search_historical_memories",
        _SearchMemoriesArguments,
        (
            "按严格 Point-in-Time 截止时间检索历史裁决观察结算案例、可追溯复盘教训与全局交易准则 Playbook。"
            "支持标的代码、行业、策略与自然语言混合语义召回，用于复盘历史教训或以史为鉴对比当前场景。"
        ),
    ),
)


class DispatchToolExecutor:
    """研究服务工具异步执行器。"""

    def __init__(
        self,
        screener_engine: QuantScreenerEngine | None = None,
        analyst_team: AnalystTeam | None = None,
        arbitrate_handler: Callable[..., Coroutine[Any, Any, ArbitrationResult]] | None = None,
        screener_pipeline: AdaptiveScreenerPipeline | None = None,
        web_search_handler: Callable[..., WebSearchResult] | None = None,
        python_analysis_handler: Callable[..., PythonAnalysisResult] | None = None,
        max_arbitrate_concurrency: int = 3,
    ) -> None:
        self.screener_engine = screener_engine or QuantScreenerEngine()
        self.screener_pipeline = screener_pipeline or AdaptiveScreenerPipeline(
            engine=self.screener_engine
        )
        self._custom_analyst_team = analyst_team is not None
        self.analyst_team = analyst_team or AnalystTeam()
        self.arbitrate_handler = arbitrate_handler
        self.web_search_handler = web_search_handler or run_web_fact_search
        self.python_analysis_handler = python_analysis_handler or run_python_analysis
        self._default_arbiter: FinArbiter | None = None
        self._analyst_config_version: int = -1
        self._config_version: int = -1
        self._arbitrate_semaphore = Semaphore(max(1, max_arbitrate_concurrency))
        self._market_regime_cache: tuple[float, dict[str, Any]] | None = None

    def _get_market_regime_snapshot(self) -> dict[str, Any] | None:
        """获取带 5 分钟缓存的全市场状态简报，供工作台个股评估消除牛熊信息不对称。"""
        now = time.monotonic()
        if self._market_regime_cache is not None and (now - self._market_regime_cache[0]) < 300.0:
            return dict(self._market_regime_cache[1])
        try:
            df = self.screener_engine.get_market_snapshot()
            breadth = self.screener_engine.evaluate_market_breadth(
                df,
                include_index_trend=True,
                include_industry_names=False,
            )
            if isinstance(breadth, dict) and breadth:
                self._market_regime_cache = (now, dict(breadth))
                return dict(breadth)
        except Exception as exc:
            logger.debug("工作台获取市场状态简报跳过: %s", exc)
        return None

    async def resolve_stock_code(self, **kwargs: Any) -> tuple[str, Any]:
        """按股票名称或代码片段查询对应的 6 位 A 股代码。"""
        args = _ResolveArguments.model_validate(kwargs)
        kw = args.keyword.strip()
        try:
            matches = await asyncio.to_thread(self.screener_engine.resolve_stock_code, kw)
        except MarketSnapshotUnavailableError as exc:
            logger.warning("股票检索快照不可用: %s", exc)
            failure = ScreenerFailureResult(message=str(exc))
            return failure.summary, failure

        if matches and (store := get_current_fact_store()) is not None:
            for m in matches:
                store.record_resolved_stock(str(m.get("stock_code") or ""), str(m.get("stock_name") or ""))

        def _format_match(m: dict[str, Any]) -> str:
            amt = m.get("amount")
            amt_part = ""
            if isinstance(amt, (int, float)) and amt > 0:
                amt_part = f" 成交额:{amt / 1e8:.2f}亿" if amt >= 1e8 else f" 成交额:{amt / 1e4:.0f}万"
            return (
                f"{m['stock_name']}({m['stock_code']}) 现价:{m['current_price']}"
                f"{amt_part} 行业:{m.get('industry')}"
            )

        summary = (
            f"股票检索 '{kw}' 命中 {len(matches)} 条结果: "
            + ", ".join(_format_match(m) for m in matches)
            if matches
            else f"未检索到与 '{kw}' 匹配的A股标的，请确认股票简称或代码。"
        )
        return summary, matches

    async def filter_stocks(self, **kwargs: Any) -> tuple[str, Any]:
        """在全市场 A 股中执行自适应量化选股。"""
        args = _FilterArguments.model_validate(kwargs)
        query = args.query.strip()
        try:
            with execution_stage_scope("screener"):
                res = await asyncio.to_thread(
                    self.screener_pipeline.run,
                    user_query=query,
                    max_iterations=args.max_iterations,
                    trend_filter=args.trend_filter,
                    allow_relaxation=args.allow_relaxation,
                )
        except MarketSnapshotUnavailableError as exc:
            logger.warning("全市场行情快照数据源不可用: %s", exc)
            failure = ScreenerFailureResult(message=str(exc))
            return failure.summary, failure
        except IndustryLookupError as exc:
            logger.warning("行业分类获取失败: %s", exc)
            failure = ScreenerFailureResult(message=str(exc), category="industry")
            return failure.summary, failure
        except ValueError as exc:
            logger.warning("筛选条件执行失败: %s", exc)
            failure = ScreenerFailureResult(message=str(exc), category="unsupported_filter")
            return failure.summary, failure
        return res.summary, res

    async def run_analysts(self, **kwargs: Any) -> tuple[str, Any]:
        """对单只 A 股按需并发执行指定维度分析师研报采掘。"""
        args = _AnalystArguments.model_validate(kwargs)
        code = args.stock_code.strip()
        if not self._custom_analyst_team:
            from fin_arbiter.core.config import get_settings_version

            cur_ver = get_settings_version()
            if self._analyst_config_version != cur_ver:
                self.analyst_team = AnalystTeam()
                self._analyst_config_version = cur_ver
        try:
            with execution_stage_scope("analysts"):
                run_kwargs: dict[str, Any] = {
                    "stock_code": code,
                    "dimensions": args.dimensions,
                }
                if args.force_refresh:
                    run_kwargs["force_refresh"] = True
                bundle: AnalystReportsBundle = await self.analyst_team.run_async(**run_kwargs)
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except Exception as exc:
            logger.exception("分析师执行失败: %s", code)
            return f"{code} 分析失败：{exc}", None

        parts = [f"【分析师采掘报告: {code}】耗时: {bundle.total_elapsed}秒"]
        if data_dates := format_bundle_data_dates(bundle):
            parts.append(data_dates)
        if bundle.fundamental_report:
            parts.append(f"基本面解读: {bundle.fundamental_report.summary}")
        if bundle.technical_report:
            parts.append(
                f"技术面解读: {bundle.technical_report.trend_state}，"
                f"{bundle.technical_report.volume_price_analysis}。{bundle.technical_report.summary}"
            )
        if bundle.sentiment_report:
            parts.append(
                f"资金情绪解读: 主力意图={bundle.sentiment_report.main_force_intent}，"
                f"{bundle.sentiment_report.summary}"
            )
        if bundle.news_fact and bundle.news_fact.global_market_snapshot:
            parts.append(f"外盘基准: {'；'.join(bundle.news_fact.global_market_snapshot)}")
        if bundle.news_report:
            nr = bundle.news_report
            news_parts = [f"消息舆情解读: {nr.summary}"]
            if nr.macro_policy_impact:
                news_parts.append(f"宏观与传导: {nr.macro_policy_impact}")
            if nr.catalysts_and_risks:
                news_parts.append(f"催化与隐患: {nr.catalysts_and_risks}")
            if nr.bullish_signals:
                news_parts.append(f"偏多信号: {'；'.join(nr.bullish_signals[:2])}")
            if nr.bearish_signals:
                news_parts.append(f"偏空风险: {'；'.join(nr.bearish_signals[:2])}")
            parts.append(" | ".join(news_parts))

        return "\n".join(parts), bundle

    async def get_account_positions(self, **kwargs: Any) -> tuple[str, Any]:
        """读取当前服务端绑定的投资组合账户持仓与可用资金。"""
        _AccountPositionsArguments.model_validate(kwargs)
        binding = get_current_account_binding()
        if binding is None:
            return "【账户不可用】当前会话未绑定可信投资组合账户，无法读取持仓与资金事实。", None

        return format_account_positions(
            binding.snapshot,
            title_prefix="可信投资组合账户",
            include_market_value=True,
        ), binding.snapshot

    async def arbitrate_stock(self, **kwargs: Any) -> tuple[str, Any]:
        """对单只 A 股执行四维分析、多空辩论与综合风险评估。"""
        args = _ArbitrateArguments.model_validate(kwargs)
        code = args.stock_code.strip()
        binding = get_current_account_binding()
        if binding is not None:
            ctx = build_stock_holding_context(stock_code=code, binding=binding)
        else:
            ctx = StockHoldingContext(
                stock_code=code,
                is_holding=args.is_holding,
                cost_price=float(args.cost_price) if args.cost_price is not None else 0.0,
                holding_shares=args.holding_shares,
                current_position_pct=args.current_position_pct,
            )

        handler = self.arbitrate_handler
        if handler is None:
            from fin_arbiter.core.config import get_settings_version

            cur_ver = get_settings_version()
            if self._default_arbiter is None or self._config_version != cur_ver:
                from fin_arbiter.research.workflow import FinArbiter

                self._default_arbiter = FinArbiter()
                self._config_version = cur_ver
            handler = self._default_arbiter.arbitrate_async

        try:
            async with self._arbitrate_semaphore:
                store = get_current_fact_store()
                merged_sup = (
                    store.build_supplementary_facts(code, explicit_facts=args.supplementary_facts)
                    if store is not None
                    else (
                        args.supplementary_facts.strip()
                        if args.supplementary_facts and args.supplementary_facts.strip()
                        else None
                    )
                )
                extra_kwargs: dict[str, Any] = {}
                if merged_sup:
                    extra_kwargs["supplementary_facts"] = merged_sup
                if args.force_refresh:
                    extra_kwargs["force_refresh"] = True
                accepts_regime = self.arbitrate_handler is None or (
                    "market_regime" in inspect.signature(handler).parameters
                )
                if accepts_regime:
                    regime = await asyncio.to_thread(self._get_market_regime_snapshot)
                    if regime is not None:
                        extra_kwargs["market_regime"] = regime
                res: ArbitrationResult = await handler(
                    stock_code=code,
                    holding_context=ctx,
                    include_chart=args.include_chart,
                    **extra_kwargs,
                )
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except Exception as exc:
            logger.exception("综合评估执行失败: %s", code)
            reason = "研究请求超时" if isinstance(exc, TimeoutError) else "研究数据或评估处理失败"
            return f"{reason}，请稍后重试。", None

        dec = res.decision
        lines = [f"【{code} 综合评估完成】"]
        if data_dates := format_bundle_data_dates(res.bundle):
            lines.append(data_dates)
        lines.extend(
            [
                f"评估评级: {dec.rating.value}",
                f"评估摘要: {dec.executive_summary}",
            ]
        )
        if check_line := format_execution_check_line(res):
            lines.append(check_line)
        return "\n".join(lines), res

    async def web_search(self, **kwargs: Any) -> tuple[str, Any]:
        """执行联网资讯检索并按时间窗过滤直出摘要。"""
        args = _WebSearchArguments.model_validate(kwargs)
        try:
            start_dt = date.fromisoformat(args.start_date.strip()) if args.start_date else None
            end_dt = date.fromisoformat(args.end_date.strip()) if args.end_date else None
        except ValueError:
            return "【联网检索参数错误】日期格式无效，请使用 YYYY-MM-DD。", None

        if start_dt is not None and end_dt is not None and start_dt > end_dt:
            return "【联网检索参数错误】start_date 不能晚于 end_date。", None

        try:
            res = await asyncio.to_thread(
                self.web_search_handler,
                args.query.strip(),
                start_date=start_dt,
                end_date=end_dt,
                max_results=args.max_results,
            )
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except WebSearchUnavailableError as exc:
            logger.warning("联网检索服务不可用: %s", exc)
            return f"【联网检索不可用】{exc}", None
        except Exception as exc:
            logger.exception("联网检索执行失败: %s", args.query)
            return f"【联网检索失败】{exc}", None

        if isinstance(res, WebSearchResult) and (store := get_current_fact_store()) is not None:
            store.record_web_search(res)

        return format_web_search_summary(res), res

    async def run_python_analysis(self, **kwargs: Any) -> tuple[str, Any]:
        """在轻量 Docker 隔离沙箱中运行 Python 数值计算与自定义图表绘制。"""
        args = _PythonAnalysisArguments.model_validate(kwargs)
        try:
            res = await asyncio.to_thread(
                self.python_analysis_handler,
                args.code,
                title=args.title.strip(),
                stock_codes=args.stock_codes,
                kline_days=args.kline_days,
                include_financials=args.include_financials,
                datasets=args.datasets,
            )
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except SandboxUnavailableError as exc:
            logger.warning("隔离计算沙箱不可用: %s", exc)
            return f"【隔离计算沙箱不可用】{exc}", None
        except ValueError as exc:
            logger.warning("沙箱计算参数或数据预置失败: %s", exc)
            return f"【沙箱计算参数错误】{exc}", None
        except Exception as exc:
            logger.exception("沙箱计算执行失败: %s", args.title)
            return f"【沙箱计算失败】{exc}", None

        if (
            isinstance(res, PythonAnalysisResult)
            and res.status == "SUCCEEDED"
            and (store := get_current_fact_store()) is not None
        ):
            store.record_python_analysis(res, stock_codes=args.stock_codes)

        return format_python_analysis_summary(res), res

    async def search_historical_memories(self, **kwargs: Any) -> tuple[str, Any]:
        """按严格 Point-in-Time 约束执行混合语义历史记忆与全局 Playbook 检索。"""
        args = _SearchMemoriesArguments.model_validate(kwargs)
        norm_code: str | None = None
        if args.stock_code and args.stock_code.strip():
            try:
                norm_code = normalize_stock_code(args.stock_code.strip())
            except ValueError as exc:
                return f"【历史记忆检索参数错误】{exc}", None

        q_text = args.query.strip() if args.query and args.query.strip() else None
        industry = args.industry.strip() if args.industry and args.industry.strip() else None
        strategy = args.strategy.strip() if args.strategy and args.strategy.strip() else None

        from fin_arbiter.memory.playbook import render_active_playbook_prompt
        from fin_arbiter.memory.schema import MemorySearchQuery
        from fin_arbiter.memory.service import get_current_memory_context, search_memories

        mem_ctx = get_current_memory_context()
        as_of = mem_ctx.as_of if mem_ctx is not None else datetime.now(UTC)
        factory = mem_ctx.session_factory if mem_ctx is not None else None

        def _query_sync() -> tuple[str, Any]:
            gen = factory() if factory is not None else get_db_session()
            s = next(gen)
            try:
                playbook_text, rule_ids = render_active_playbook_prompt(s, as_of=as_of)
                search_res = search_memories(
                    s,
                    MemorySearchQuery(
                        query_text=q_text,
                        stock_code=norm_code,
                        industry=industry,
                        strategy=strategy,
                        as_of=as_of,
                        limit=args.limit,
                        offset=0,
                    ),
                )
                sections: list[str] = []
                if playbook_text:
                    sections.append(playbook_text)
                if search_res.items:
                    case_lines = [f"【命中历史反思案例（共 {len(search_res.items)} / {search_res.total} 条，截止 {as_of.date().isoformat()}）】:"]
                    for item in search_res.items:
                        mem = item.memory
                        score_tag = f" | 相关性:{item.score:.2f}" if item.score is not None else ""
                        reason_tag = f" | 匹配:{'、'.join(item.match_reasons)}" if item.match_reasons else ""
                        case_lines.append(
                            f"- [{mem.stock_code} | {mem.industry}/{mem.strategy} | 评级:{mem.rating}{score_tag}{reason_tag}] {mem.summary or ''}"
                        )
                        if mem.structured_analysis and mem.structured_analysis.reusable_lessons:
                            top_lessons = "；".join(
                                le.lesson for le in mem.structured_analysis.reusable_lessons[:2]
                            )
                            case_lines.append(f"  核心反思: {top_lessons}")
                    sections.append("\n".join(case_lines))
                if not sections:
                    return "未检索到符合条件的点时历史反思记忆或生效中的 Playbook 准则。", {
                        "as_of": as_of.isoformat(),
                        "playbook_rule_ids": [],
                        "items": [],
                    }
                artifact = {
                    "as_of": as_of.isoformat(),
                    "playbook_rule_ids": rule_ids,
                    "total": search_res.total,
                    "items": [it.model_dump(mode="json") for it in search_res.items],
                }
                return "\n\n".join(sections), artifact
            finally:
                try:
                    next(gen)
                except StopIteration:
                    pass

        try:
            return await asyncio.to_thread(_query_sync)
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except Exception as exc:
            logger.warning("历史记忆检索不可用: %s", exc)
            return f"【历史记忆检索不可用】{exc}", None

    async def _safe_tool_call(
        self,
        tool_name: str,
        fn: Callable[..., Coroutine[Any, Any, tuple[str, Any]]],
        **kwargs: Any,
    ) -> tuple[str, Any]:
        """捕获工具执行异常并转换为模型可读提示，不吞没取消或执行控制信号。"""
        ctx = get_current_execution_context()
        if ctx is not None:
            ctx.check_active()
        try:
            return await fn(**kwargs)
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except Exception as exc:
            logger.exception("工具 %s 执行异常", tool_name)
            return f"工具 {tool_name} 执行异常: {exc}", None

    def create_tools(self) -> list[BaseTool]:
        """创建绑定当前执行器的 LangChain 原生工具列表。"""
        tools: list[BaseTool] = []
        for name, schema, description in _TOOL_SPECS:
            if (
                name == "web_search"
                and getattr(self, "web_search_handler", run_web_fact_search) is run_web_fact_search
                and not is_web_search_configured()
            ):
                continue
            fn = getattr(self, name)

            async def _invoke(
                _name: str = name,
                _fn: Callable[..., Coroutine[Any, Any, tuple[str, Any]]] = fn,
                **kwargs: Any,
            ) -> tuple[str, Any]:
                return await self._safe_tool_call(_name, _fn, **kwargs)

            tools.append(
                StructuredTool.from_function(
                    coroutine=_invoke,
                    name=name,
                    description=description,
                    args_schema=schema,
                    response_format="content_and_artifact",
                )
            )
        return tools
