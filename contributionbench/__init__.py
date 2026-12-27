"""Field attribution for fixed answers and observed outcomes."""

from .blocks import PromptBlocks, decompose
from .cases import Case, audit, replay
from .contrast import contrast_from_losses, contrast_htr
from .core import analyze, plan
from .counterfactual import plan_decision, replay_decision, test_decision
from .evidence import evidence_htr, rescore_htr, review_htr
from .ideas import plan_ideas, trace_ideas
from .pair import influence
from .project import optimize_prompt
from .select import select_prompt
from .suite import grade, optimize, plan_masks
from .uptake import plan_uptake, trace_uptake

__all__ = [
    "Case",
    "PromptBlocks",
    "analyze",
    "audit",
    "contrast_from_losses",
    "contrast_htr",
    "decompose",
    "evidence_htr",
    "grade",
    "influence",
    "optimize",
    "optimize_prompt",
    "plan",
    "plan_decision",
    "plan_ideas",
    "plan_masks",
    "plan_uptake",
    "replay",
    "replay_decision",
    "rescore_htr",
    "review_htr",
    "select_prompt",
    "test_decision",
    "trace_ideas",
    "trace_uptake",
]
__version__ = "0.4.0"
