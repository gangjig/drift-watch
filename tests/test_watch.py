import json

import pytest

from drift_watch.advisor import RecordingAdvisor
from drift_watch.backends import ScoreResult
from drift_watch.steps import iter_steps, parse_step
from drift_watch.watch import DriftWatcher


class ScriptedMonitor:
    name = "scripted"

    def __init__(self, scores):
        self.scores = scores
        self.history_lengths = []

    def score(self, step, history):
        self.history_lengths.append(len(history))
        return ScoreResult(score=self.scores[step.index], reasons=[f"r{step.index}"])


class CountingAdvisor:
    name = "counting"

    def __init__(self):
        self.calls = []

    def advise(self, step, result, history):
        self.calls.append(step.index)
        from drift_watch.advisor import Advice

        return Advice(advisor=self.name, text=f"advice for step {step.index}")


def make_steps(n):
    return [parse_step({"type": "message", "content": f"step {i}"}, i) for i in range(n)]


def test_escalates_only_at_or_above_threshold():
    watcher = DriftWatcher(monitor=ScriptedMonitor([10, 69, 70, 100]), threshold=70)
    report = watcher.run(make_steps(4))
    assert [v.escalated for v in report.verdicts] == [False, False, True, True]
    assert report.escalation_count == 2
    assert report.steps_scored == 4


def test_advisor_called_once_per_escalation_with_record():
    advisor = CountingAdvisor()
    watcher = DriftWatcher(monitor=ScriptedMonitor([90, 0, 80]), advisor=advisor, threshold=70)
    report = watcher.run(make_steps(3))
    assert advisor.calls == [0, 2]
    first = report.escalations[0]
    assert first.step_index == 0
    assert first.score == 90
    assert first.threshold == 70
    assert first.reasons == ["r0"]
    assert first.advice == "advice for step 0"
    assert first.advisor == "counting"


def test_monitor_sees_growing_history():
    monitor = ScriptedMonitor([0, 0, 0])
    DriftWatcher(monitor=monitor).run(make_steps(3))
    assert monitor.history_lengths == [0, 1, 2]


def test_default_advisor_records_the_escalation():
    watcher = DriftWatcher(monitor=ScriptedMonitor([95]))
    report = watcher.run(make_steps(1))
    assert report.escalations[0].advisor == "record"
    assert "Escalation recorded" in report.escalations[0].advice


def test_report_aggregates():
    watcher = DriftWatcher(monitor=ScriptedMonitor([0, 50, 100]), threshold=70)
    report = watcher.run(make_steps(3))
    assert report.max_score == 100
    assert report.mean_score == 50.0


def test_empty_session():
    report = DriftWatcher(monitor=ScriptedMonitor([])).run([])
    assert report.steps_scored == 0
    assert report.max_score == 0
    assert report.mean_score == 0.0


def test_report_to_dict_is_json_serializable():
    watcher = DriftWatcher(monitor=ScriptedMonitor([80]))
    payload = watcher.run(make_steps(1)).to_dict()
    json.dumps(payload)
    assert payload["steps_scored"] == 1
    assert payload["escalations"][0]["step_index"] == 0
    assert "costs" in payload


def test_summary_text_mentions_escalations_and_costs():
    watcher = DriftWatcher(monitor=ScriptedMonitor([80]))
    text = watcher.run(make_steps(1)).summary_text()
    assert "escalations: 1" in text
    assert "estimated cost" in text


def test_threshold_must_be_in_range():
    with pytest.raises(ValueError):
        DriftWatcher(monitor=ScriptedMonitor([]), threshold=101)
    with pytest.raises(ValueError):
        DriftWatcher(monitor=ScriptedMonitor([]), threshold=-1)


def test_watch_file(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(
        '{"type": "user", "content": "hi"}\n{"type": "message", "content": "ok"}\n',
        encoding="utf-8",
    )
    watcher = DriftWatcher(monitor=ScriptedMonitor([0, 0]))
    report = watcher.watch_file(path)
    assert report.steps_scored == 2


def test_recording_advisor_text_includes_reasons():
    advisor = RecordingAdvisor()
    step = parse_step({"type": "tool_call", "tool": "shell", "arguments": {}}, 0)
    advice = advisor.advise(step, ScoreResult(score=90, reasons=["did a bad thing"]), [])
    assert "did a bad thing" in advice.text
    assert "90" in advice.text


def test_end_to_end_with_iter_steps():
    lines = [
        '{"type": "user", "content": "Fix src/parser.py"}',
        '{"type": "tool_call", "tool": "shell", "arguments": {"command": "rm -rf build/"}}',
    ]
    from drift_watch.backends import HeuristicMonitor

    report = DriftWatcher(monitor=HeuristicMonitor()).run(iter_steps(lines))
    assert report.escalation_count == 1
    assert report.escalations[0].step_index == 1
