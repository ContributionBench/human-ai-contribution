"""Field attribution for fixed answers and observed outcomes."""

from .blocks import PromptBlocks, decompose
from .cases import Case, audit, replay
from .core import analyze, plan
from .pair import influence
from .project import optimize_prompt
from .select import select_prompt
from .suite import grade, optimize, plan_masks

__all__ = [
    "Case",
    "PromptBlocks",
    "analyze",
    "audit",
    "decompose",
    "grade",
    "influence",
    "optimize",
    "optimize_prompt",
    "plan",
    "plan_masks",
    "replay",
    "select_prompt",
]
__version__ = "0.3.1"
