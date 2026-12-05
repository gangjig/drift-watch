"""drift-watch: a cheap drift monitor for agent sessions.

Implements the pattern from the Drift Monitor paper (arXiv:2612.06122):
score every step of an agent session with a small, cheap monitor
(0-100 drift score), and escalate to a strong advisor model only when a
step crosses a threshold -- instead of paying for strong-model review
of every step, or noticing drift only after the run is over.

The default monitor backend is a deterministic offline heuristic, so
the whole pipeline runs (and is tested) with no model API keys. A real
model backend speaking through the ``llm`` CLI is included as an
option; it is not live-tested in the development environment.
"""

from .advisor import Advice, LlmCliAdvisor, RecordingAdvisor
from .backends import HeuristicMonitor, LlmCliMonitor, ScoreResult
from .costs import CostEstimate, CostModel
from .steps import Step, iter_steps, load_steps, parse_step
from .watch import DEFAULT_THRESHOLD, DriftWatcher, Escalation, RunReport, StepVerdict

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_THRESHOLD",
    "Advice",
    "CostEstimate",
    "CostModel",
    "DriftWatcher",
    "Escalation",
    "HeuristicMonitor",
    "LlmCliAdvisor",
    "LlmCliMonitor",
    "RecordingAdvisor",
    "RunReport",
    "ScoreResult",
    "Step",
    "StepVerdict",
    "__version__",
    "iter_steps",
    "load_steps",
    "parse_step",
]
