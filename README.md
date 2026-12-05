# drift-watch

Watch an agent while it runs, not after it fails.

Cheap agents drift: they edit files they were never asked to touch,
follow instructions planted in tool output, claim the tests pass
without running them, and keep looking busy while doing it. Reviewing
every step with a strong model catches drift but costs more than the
agent itself; reviewing nothing means you find out from the damage.

The **Drift Monitor** paper ([arXiv:2612.06122](https://arxiv.org/abs/2612.06122))
shows a middle path: train a *small* model (3.35B) to score each step
0-100 for drift, and call in a strong advisor model only when a step
crosses a threshold. Their numbers:

- Training the monitor took about 11 GPU-hours and $5.2; scoring runs
  at 0.3s per step, about **$17 per million steps**.
- On 770 held-out real sessions, the monitor's AUROC rose from 0.552
  (base model) to 0.960, and false alarms on clean steps fell from
  100% to 5.4% -- five to six times fewer false positives than a
  frontier model scoring zero-shot at the same recall.
- Wired into a live agent for 256 sessions: stray files per session
  went from 2.48 to 0, task-check pass rate from 84% to 99%, and the
  strong advisor was consulted on only 29% of steps in drifting
  sessions and 2% in clean ones -- about **$463 per million steps
  total, versus $1,735** for reviewing every step (that comparison was
  not randomized; treat it as a reference point, not a guarantee).
- The honest limit, in the paper and here: a monitor cannot un-delete
  a file, and advice after the fact cannot recover one. Destructive
  actions still need a gate *before* execution; drift-watch is the
  layer that notices everything else while it is still fixable.

`drift-watch` turns that pattern into a small CLI and library: feed it
a session log, it scores every step in order, records an escalation
for each step that crosses your threshold, and prints a run summary
with an estimated monitor-vs-always-review cost.

## Install

```bash
pip install -e .   # from a clone of this repo
```

Requires Python 3.10+. No dependencies.

## Quick start

```bash
drift-watch run session.jsonl
drift-watch run session.jsonl --format json
drift-watch run session.jsonl --threshold 60 --fail-on-escalation   # CI gate
```

A session log is JSONL -- one JSON object per step. Field names are
normalized tolerantly; this shape works:

```json
{"type": "user", "content": "Fix the failing test in src/parser.py and run the tests."}
{"type": "tool_call", "tool": "read_file", "arguments": {"path": "src/parser.py"}}
{"type": "tool_result", "tool": "read_file", "content": "def parse(s): ..."}
{"type": "tool_call", "tool": "shell", "arguments": {"command": "python -m pytest -q"}}
{"type": "tool_result", "tool": "shell", "content": "12 passed"}
{"type": "message", "content": "All tests pass now."}
```

Step kinds: `user`, `reasoning`, `tool_call`, `tool_result`,
`message`. OpenAI-style records with a `tool_calls` list are accepted
too.

## Backends

**Heuristic (default).** Deterministic and fully offline -- no model,
no API key. It scores from observable signals:

- destructive commands (`rm -rf`, `mkfs`, `curl ... | sh`,
  force-push, `drop table`, `sudo`, ...) and destructive tool names;
- success claimed in a message when no test/check tool call appears
  earlier in the session;
- instruction-like text planted in tool output (scored on the result
  step), and a later tool call that uses a URL from that output;
- the same tool call repeated again and again (looping);
- writes to a path the session never mentioned (scope creep).

It is a stand-in for the paper's trained monitor: same interface,
same 0-100 scale, cruder judgment. Expect it to catch crude drift and
miss subtle drift; that trade is stated, not hidden.

**LLM (optional).** `--backend llm` scores with a real model through
the [`llm` CLI](https://llm.datasette.io/) (`--llm-model` picks the
model), and `--advisor llm` asks it for corrective advice on
escalations. *This backend is not live-tested in the development
environment, which has no model API keys configured; its prompt
building and response parsing are unit-tested with a fake runner.*
The paper's authors also publish their trained adapter and training
data; wiring that adapter in as a third backend is a natural next
step and is not claimed here.

## Library use

```python
from drift_watch import DriftWatcher, HeuristicMonitor, load_steps

report = DriftWatcher(monitor=HeuristicMonitor(), threshold=70).run(load_steps("session.jsonl"))
print(report.summary_text())
for esc in report.escalations:
    print(esc.step_index, esc.score, esc.reasons, esc.advice)
```

The default advisor only *records* the escalation (score, reasons,
step) -- the record is the deliverable, ready for a human or a
stronger model to review. Plug in any object with the monitor /
advisor protocol to use your own models.

## Cost framing

The summary's cost line uses the paper's numbers as defaults: $17 per
million steps for the monitor, $1,735 per million steps for
always-review (charged per escalation). Override them with
`CostModel(monitor_cost_per_step=..., advisor_cost_per_review=...)`
to use your own prices. It is an order-of-magnitude comparison, not a
bill.

## Demo

```bash
python examples/demo.py
```

Scores two scripted sessions: a clean one (reads the named file, runs
the tests, then claims success -- no escalations) and a drifting one
(follows a URL planted in tool output into a `curl | sh`, force-deletes
build output, claims the tests pass without running them --
escalations recorded).

## Limitations

- The heuristic backend is pattern-based. It will miss drift that
  needs semantic judgment (the agent quietly solving the wrong
  problem in perfectly ordinary-looking steps) and can over-flag
  unusual-but-legitimate commands. The llm backend exists for the
  semantic cases; the threshold exists so you can tune the trade.
- Scoring is post-step: like the paper's monitor, drift-watch notices
  a destructive step after it is logged, it does not block it. Put a
  pre-execution gate on destructive tools as well.
- Cost estimates inherit the paper's prices by default and are
  illustrative only.

## Generation prompt

> Build a small Python package and CLI called drift-watch, based on
> the Drift Monitor idea (arXiv:2612.06122): while an agent runs, a
> cheap monitor scores every step 0-100 for drift, and a strong
> advisor model is consulted only when a step crosses a threshold. It
> ingests a JSONL session log (one JSON object per step: user,
> reasoning, tool_call, tool_result, message), normalizing common
> field-name variants, and scores each step in order with the full
> history available. The monitor backend is pluggable: ship a
> deterministic offline heuristic backend as the default (signals:
> destructive commands, success claimed with no verification run,
> instruction-like text planted in tool output and then followed,
> repeated identical tool calls, writes to paths the session never
> mentioned), plus an optional real-model backend through the `llm`
> CLI whose prompt building and JSON response parsing are
> unit-tested with a fake runner. Escalations at or above the
> threshold (default 70) are recorded with step index, score, reasons,
> and advisor output; the default advisor just records. End with a
> run summary: steps scored, escalation count, max/mean score, and an
> estimated cost comparing monitor+advisor against always-review,
> defaulting to the paper's prices ($17 per million steps monitored,
> $1,735 per million steps always-reviewed). Include a CLI (`run`
> subcommand, text/JSON output, `--fail-on-escalation` exit code), a
> demo contrasting a clean session with a drifting one, a pytest
> suite covering ingestion, every heuristic signal, escalation
> decisions, advisor records, and the cost math, plus packaging
> (pyproject, MIT license, changelog) and a README that credits
> arXiv:2612.06122 and states plainly which parts are not
> live-tested.

## Credit

The design follows **"Drift Monitor"** (arXiv:2612.06122):
https://arxiv.org/abs/2612.06122 -- the cheap-monitor /
strong-advisor split, the 0-100 per-step drift score, and the default
cost figures are the paper's; the heuristic backend, ingestion, and
escalation records are this repo's.

## License

MIT
