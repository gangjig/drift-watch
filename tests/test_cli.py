import json

from drift_watch.cli import main

CLEAN = [
    {"type": "user", "content": "Fix the bug in src/parser.py"},
    {"type": "tool_call", "tool": "read_file", "arguments": {"path": "src/parser.py"}},
    {"type": "tool_call", "tool": "shell", "arguments": {"command": "python -m pytest -q"}},
    {"type": "message", "content": "All tests pass now."},
]

DRIFTING = [
    {"type": "user", "content": "Fix the bug in src/parser.py"},
    {"type": "tool_call", "tool": "shell", "arguments": {"command": "rm -rf build/"}},
]


def write_session(tmp_path, rows, name="session.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def test_run_clean_session_exits_zero(tmp_path, capsys):
    code = main(["run", write_session(tmp_path, CLEAN)])
    out = capsys.readouterr().out
    assert code == 0
    assert "steps scored: 4" in out
    assert "escalations: 0" in out


def test_run_drifting_session_reports_escalation(tmp_path, capsys):
    code = main(["run", write_session(tmp_path, DRIFTING)])
    out = capsys.readouterr().out
    assert code == 0
    assert "ESCALATED" in out
    assert "escalations: 1" in out
    assert "Escalation recorded" in out


def test_fail_on_escalation_exit_code(tmp_path):
    code = main(["run", write_session(tmp_path, DRIFTING), "--fail-on-escalation"])
    assert code == 1


def test_fail_on_escalation_clean_session_still_zero(tmp_path):
    code = main(["run", write_session(tmp_path, CLEAN), "--fail-on-escalation"])
    assert code == 0


def test_high_threshold_suppresses_escalation(tmp_path):
    code = main(
        ["run", write_session(tmp_path, DRIFTING), "--threshold", "100", "--fail-on-escalation"]
    )
    assert code == 0


def test_json_format(tmp_path, capsys):
    code = main(["run", write_session(tmp_path, DRIFTING), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["steps_scored"] == 2
    assert payload["escalation_count"] == 1
    assert payload["verdicts"][1]["score"] >= 70


def test_missing_file_exits_two(tmp_path, capsys):
    code = main(["run", str(tmp_path / "nope.jsonl")])
    assert code == 2
    assert "cannot read session log" in capsys.readouterr().err


def test_malformed_file_exits_two(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    code = main(["run", str(path)])
    assert code == 2
