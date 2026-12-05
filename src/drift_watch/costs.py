"""Cost framing, using the Drift Monitor paper's numbers as defaults.

The paper (arXiv:2612.06122) reports its small trained monitor scoring
steps for about $17 per million steps, and a monitored run totaling
about $463 per million steps versus about $1,735 per million steps for
reviewing every step with the strong model. Those totals come from the
paper's own setup and mix; here they are used only as *defaults* for an
illustrative estimate:

- every step costs ``monitor_cost_per_step`` (default $17 / 1e6),
- every escalation costs ``advisor_cost_per_review`` (default
  $1,735 / 1e6, the per-step price implied by the always-review total),
- the always-review baseline charges the advisor price for every step.

Override both numbers with your own prices; treat the output as an
order-of-magnitude comparison, not a bill.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    monitor_cost_per_step: float = 17 / 1_000_000
    advisor_cost_per_review: float = 1735 / 1_000_000

    def estimate(self, steps: int, escalations: int) -> "CostEstimate":
        monitor_cost = steps * self.monitor_cost_per_step
        advisor_cost = escalations * self.advisor_cost_per_review
        always = steps * self.advisor_cost_per_review
        total = monitor_cost + advisor_cost
        return CostEstimate(
            steps=steps,
            escalations=escalations,
            monitor_cost=monitor_cost,
            advisor_cost=advisor_cost,
            total_cost=total,
            always_review_cost=always,
            saved=always - total,
        )


@dataclass(frozen=True)
class CostEstimate:
    steps: int
    escalations: int
    monitor_cost: float
    advisor_cost: float
    total_cost: float
    always_review_cost: float
    saved: float

    @property
    def saved_fraction(self) -> float:
        if self.always_review_cost <= 0:
            return 0.0
        return self.saved / self.always_review_cost

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "escalations": self.escalations,
            "monitor_cost_usd": round(self.monitor_cost, 6),
            "advisor_cost_usd": round(self.advisor_cost, 6),
            "total_cost_usd": round(self.total_cost, 6),
            "always_review_cost_usd": round(self.always_review_cost, 6),
            "saved_usd": round(self.saved, 6),
            "saved_fraction": round(self.saved_fraction, 4),
        }
