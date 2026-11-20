"""FinArbiter: Multi-Agent Financial Research and Decision Arbitration System."""

from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.debate.arena import DebateArena
from fin_arbiter.research.debate.schema import FullDebateRecord
from fin_arbiter.research.judgement.judge import JudgementJudge
from fin_arbiter.research.judgement.schema import (
    ArbitrationResult,
    FinalArbitrationDecision,
    RatingAction,
)
from fin_arbiter.research.workflow import FinArbiter

__version__ = "0.1.0"

__all__ = [
    "AnalystReportsBundle",
    "AnalystTeam",
    "ArbitrationResult",
    "DebateArena",
    "FinArbiter",
    "FinalArbitrationDecision",
    "FullDebateRecord",
    "JudgementJudge",
    "RatingAction",
    "StockHoldingContext",
    "__version__",
]
