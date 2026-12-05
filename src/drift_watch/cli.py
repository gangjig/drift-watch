"""Command-line interface: ``drift-watch run <session.jsonl>``."""

from __future__ import annotations

import argparse
import json
import sys

from .advisor import LlmCliAdvisor, RecordingAdvisor
from .backends import HeuristicMonitor, LlmCliMonitor
from .steps import load_steps
from .watch import DEFAULT_THRESHOLD, DriftWatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drift-watch",
        description=(
            "Score each step of an agent session log for drift (0-100) "
            "with a cheap monitor and escalate only the steps that cross "
            "a threshold -- the Drift Monitor pattern (arXiv:2612.06122)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score a JSONL session log")
    run.add_argument("path", help="JSONL session log to score")
    run.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_THRESHOLD,
        help=f"escalate steps scoring at or above this (default: {DEFAULT_THRESHOLD})",
    )
    run.add_argument(
        "--backend",
        choices=["heuristic", "llm"],
        default="heuristic",
        help="monitor backend (default: heuristic, deterministic and offline)",
    )
    run.add_argument("--llm-model", default=None, help="model name for the llm backend/advisor")
    run.add_argument(
        "--advisor",
        choices=["record", "llm"],
        default="record",
        help="advisor backend for escalations (default: record)",
    )
    run.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="output format (default: text)",
    )
    run.add_argument(
        "--fail-on-escalation",
        action="store_true",
        help="exit 1 when any step escalates (for CI gates)",
    )
    return parser


def _make_watcher(args) -> DriftWatcher:
    if args.backend == "llm":
        monitor = LlmCliMonitor(model=args.llm_model)
    else:
        monitor = HeuristicMonitor()
    if args.advisor == "llm":
        advisor = LlmCliAdvisor(model=args.llm_model)
    else:
        advisor = RecordingAdvisor()
    return DriftWatcher(monitor=monitor, advisor=advisor, threshold=args.threshold)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        try:
            steps = load_steps(args.path)
        except (OSError, ValueError) as exc:
            print(f"drift-watch: cannot read session log: {exc}", file=sys.stderr)
            return 2
        watcher = _make_watcher(args)
        report = watcher.run(steps)
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2))
        else:
            for verdict in report.verdicts:
                marker = "  ESCALATED" if verdict.escalated else ""
                print(f"step {verdict.index:>3}  {verdict.kind:<12}  score {verdict.score:>3}{marker}")
            print()
            print(report.summary_text())
            for esc in report.escalations:
                print(f"\n[{esc.advisor}] {esc.advice}")
        if args.fail_on_escalation and report.escalation_count:
            return 1
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
