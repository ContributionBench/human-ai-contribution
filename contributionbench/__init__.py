"""Field attribution for fixed answers and observed outcomes."""

from .blocks import PromptBlocks, decompose
from .cases import Case, audit, replay
from .contrast import contrast_from_losses, contrast_htr
from .core import analyze, plan
from .counterfactual import plan_decision, replay_decision, test_decision
from .decision_htr import decision_htr, plan_probe, probe_decision, replay_probe
from .evidence import evidence_htr, rescore_htr, review_htr
from .history import plan_history, replay_history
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
    "decision_htr",
    "decompose",
    "evidence_htr",
    "grade",
    "influence",
    "optimize",
    "optimize_prompt",
    "plan",
    "plan_decision",
    "plan_history",
    "plan_ideas",
    "plan_masks",
    "plan_probe",
    "plan_uptake",
    "probe_decision",
    "replay",
    "replay_decision",
    "replay_history",
    "replay_probe",
    "rescore_htr",
    "review_htr",
    "select_prompt",
    "test_decision",
    "trace_ideas",
    "trace_uptake",
]
__version__ = "0.4.2"
