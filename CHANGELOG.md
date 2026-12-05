# Changelog

## 0.1.0 - 2026-12-05

Initial release.

- Session ingestion (`steps`): parses JSONL agent session logs into
  normalized steps (user / reasoning / tool_call / tool_result /
  message), tolerating the field-name variations of common harnesses.
- Monitor backends (`backends`): a deterministic offline heuristic
  backend (the default) scoring drift 0-100 from observable signals --
  destructive commands, success claimed with no verification run,
  instruction-like text planted in tool output and then followed,
  repeated identical tool calls, writes to paths the session never
  mentioned -- plus an optional `llm` CLI backend for a real model.
- Watcher (`watch`): scores every step against the history so far,
  escalates steps at or above the threshold (default 70), and records
  each escalation with its score, reasons, and advisor output.
- Advisors (`advisor`): a recording advisor by default (the escalation
  is the deliverable), an optional `llm` CLI advisor for real advice.
- Cost framing (`costs`): estimates monitor + advisor spend against an
  always-review baseline, defaulting to the Drift Monitor paper's
  reported numbers ($17 per million steps monitored; $1,735 per million
  steps for always-review).
- CLI (`drift-watch run <session.jsonl>`) with text/JSON output and a
  `--fail-on-escalation` exit code for CI gates; demo in
  `examples/demo.py` contrasting a clean session with a drifting one.
