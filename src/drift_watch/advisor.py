"""Advisor backends: what happens when a step crosses the threshold.

The paper's design escalates to a strong model only on flagged steps.
This package keeps the escalation *decision* and the escalation *record*
fully offline: the default advisor simply records the escalation with
the score and reasons, ready for a human or a stronger model to review.
:class:`LlmCliAdvisor` can ask a real model for corrective advice
through the ``llm`` CLI; like the llm monitor backend it is not
live-tested in the development environment (no API keys there).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

from .backends import ScoreResult
from .steps import Step


@dataclass
class Advice:
    advisor: str
    text: str


class AdvisorBackend(Protocol):
    name: str

    def advise(self, step: Step, result: ScoreResult, history: Sequence[Step]) -> Advice:
        ...


class RecordingAdvisor:
    """Default advisor: record the escalation, give no model advice."""

    name = "record"

    def advise(self, step: Step, result: ScoreResult, history: Sequence[Step]) -> Advice:
        reasons = "; ".join(result.reasons) or "no reasons recorded"
        return Advice(
            advisor=self.name,
            text=(
                f"Escalation recorded at step {step.index} "
                f"(drift score {result.score}). Reasons: {reasons}. "
                "No advisor model is configured; a human or a stronger "
                "model should review this step before the run continues."
            ),
        )


_ADVICE_TEMPLATE = """An agent step was flagged by a drift monitor (score {score}/100).
Reasons: {reasons}

The step ({kind}):
{step}

In two or three sentences: is this step actually off-task, and what
should the agent do instead? Be specific and brief.
"""


def _default_runner(prompt: str, model: Optional[str]) -> str:
    command = ["llm", "prompt"]
    if model:
        command += ["-m", model]
    command.append(prompt)
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if completed.returncode != 0:
        raise RuntimeError(f"llm CLI failed: {completed.stderr.strip()[:200]}")
    return completed.stdout


class LlmCliAdvisor:
    """Ask a strong model for advice via the ``llm`` CLI (optional)."""

    name = "llm"

    def __init__(
        self,
        model: Optional[str] = None,
        runner: Optional[Callable[[str, Optional[str]], str]] = None,
    ) -> None:
        self.model = model
        self._runner = runner or _default_runner

    def advise(self, step: Step, result: ScoreResult, history: Sequence[Step]) -> Advice:
        prompt = _ADVICE_TEMPLATE.format(
            score=result.score,
            reasons="; ".join(result.reasons) or "(none)",
            kind=step.kind,
            step=step.searchable[:2000],
        )
        return Advice(advisor=self.name, text=self._runner(prompt, self.model).strip())
