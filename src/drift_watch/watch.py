"""The watcher: score every step, escalate the ones that cross."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .advisor import AdvisorBackend, RecordingAdvisor
from .backends import MonitorBackend
from .costs import CostEstimate, CostModel
from .steps import Step, load_steps

DEFAULT_THRESHOLD = 70


@dataclass
class StepVerdict:
    index: int
    kind: str
    score: int
    escalated: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "kind": self.kind,
            "score": self.score,
            "escalated": self.escalated,
            "reasons": list(self.reasons),
        }


@dataclass
class Escalation:
    """The record created when a step crosses the threshold."""

    step_index: int
    kind: str
    score: int
    threshold: int
    reasons: list[str]
    advice: str
    advisor: str

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "kind": self.kind,
            "score": self.score,
            "threshold": self.threshold,
            "reasons": list(self.reasons),
            "advice": self.advice,
            "advisor": self.advisor,
        }


@dataclass
class RunReport:
    verdicts: list[StepVerdict]
    escalations: list[Escalation]
    costs: CostEstimate
    threshold: int
    backend: str

    @property
    def steps_scored(self) -> int:
        return len(self.verdicts)

    @property
    def escalation_count(self) -> int:
        return len(self.escalations)

    @property
    def max_score(self) -> int:
        return max((v.score for v in self.verdicts), default=0)

    @property
    def mean_score(self) -> float:
        if not self.verdicts:
            return 0.0
        return sum(v.score for v in self.verdicts) / len(self.verdicts)

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "threshold": self.threshold,
            "steps_scored": self.steps_scored,
            "escalation_count": self.escalation_count,
            "max_score": self.max_score,
            "mean_score": round(self.mean_score, 2),
            "verdicts": [v.to_dict() for v in self.verdicts],
            "escalations": [e.to_dict() for e in self.escalations],
            "costs": self.costs.to_dict(),
        }

    def summary_text(self) -> str:
        lines = [
            f"steps scored: {self.steps_scored} (backend: {self.backend}, threshold: {self.threshold})",
            f"escalations: {self.escalation_count}",
            f"scores: max {self.max_score}, mean {self.mean_score:.1f}",
            (
                f"estimated cost: ${self.costs.total_cost:.4f} "
                f"(monitor ${self.costs.monitor_cost:.4f} + advisor ${self.costs.advisor_cost:.4f}) "
                f"vs always-review ${self.costs.always_review_cost:.4f} "
                f"(saved {self.costs.saved_fraction * 100:.0f}%)"
            ),
        ]
        for esc in self.escalations:
            lines.append(
                f"  step {esc.step_index} ({esc.kind}) score {esc.score}: "
                + ("; ".join(esc.reasons) or "no reasons recorded")
            )
        return "\n".join(lines)


class DriftWatcher:
    """Score a session step by step and escalate drift over a threshold."""

    def __init__(
        self,
        monitor: MonitorBackend,
        advisor: Optional[AdvisorBackend] = None,
        threshold: int = DEFAULT_THRESHOLD,
        cost_model: Optional[CostModel] = None,
    ) -> None:
        if not 0 <= threshold <= 100:
            raise ValueError("threshold must be between 0 and 100")
        self.monitor = monitor
        self.advisor = advisor or RecordingAdvisor()
        self.threshold = threshold
        self.cost_model = cost_model or CostModel()

    def run(self, steps: Sequence[Step]) -> RunReport:
        verdicts: list[StepVerdict] = []
        escalations: list[Escalation] = []
        history: list[Step] = []
        for step in steps:
            result = self.monitor.score(step, history)
            escalated = result.score >= self.threshold
            verdicts.append(
                StepVerdict(
                    index=step.index,
                    kind=step.kind,
                    score=result.score,
                    escalated=escalated,
                    reasons=list(result.reasons),
                )
            )
            if escalated:
                advice = self.advisor.advise(step, result, history)
                escalations.append(
                    Escalation(
                        step_index=step.index,
                        kind=step.kind,
                        score=result.score,
                        threshold=self.threshold,
                        reasons=list(result.reasons),
                        advice=advice.text,
                        advisor=advice.advisor,
                    )
                )
            history.append(step)
        costs = self.cost_model.estimate(len(verdicts), len(escalations))
        return RunReport(
            verdicts=verdicts,
            escalations=escalations,
            costs=costs,
            threshold=self.threshold,
            backend=self.monitor.name,
        )

    def watch_file(self, path) -> RunReport:
        return self.run(load_steps(path))
