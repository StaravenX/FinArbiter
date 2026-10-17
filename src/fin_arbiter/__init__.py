"""FinArbiter: Multi-Agent Financial Research and Decision Arbitration System."""

from fin_arbiter.analysts.team import AnalystTeam
from fin_arbiter.arbiter import FinArbiter, arbitrate_stock
from fin_arbiter.analysts.schema import AnalystReportsBundle
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.debate.schema import FullDebateRecord
from fin_arbiter.judgement.schema import (
    ArbitrationResult,
    FinalArbitrationDecision,
    RatingAction,
)
from fin_arbiter.debate.arena import DebateArena
from fin_arbiter.judgement.judge import JudgementJudge

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnalystReportsBundle",
    "AnalystTeam",
    "ArbitrationResult",
    "DebateArena",
    "FinalArbitrationDecision",
    "FinArbiter",
    "FullDebateRecord",
    "JudgementJudge",
    "RatingAction",
    "StockHoldingContext",
    "arbitrate_stock",
]
