"""自适应选股漏斗模块。

提供自然语言意图编译、0 Token 量化多因子初筛、行业成份股过滤与自适应反馈收敛。
"""

from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
)
from fin_arbiter.research.screener.industry import (
    EastmoneyIndustryProvider,
    IndustryLookupError,
)
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.planner import ScreenerPlannerAgent
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    FeedbackIteration,
    ScreenerFactorCriteria,
    ScreenerStrategy,
    ScreeningCandidate,
    ScreeningResult,
)

__all__ = [
    "AdaptiveScreenerPipeline",
    "EastmoneyIndustryProvider",
    "FactorOperator",
    "FactorPriority",
    "FeedbackIteration",
    "IndustryLookupError",
    "MarketSnapshotUnavailableError",
    "QuantScreenerEngine",
    "ScreenerFactorCriteria",
    "ScreenerPlannerAgent",
    "ScreenerStrategy",
    "ScreeningCandidate",
    "ScreeningResult",
]
