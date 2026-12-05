import json

import pytest

from drift_watch.steps import iter_steps, load_steps, parse_step


def test_parse_user_step():
    step = parse_step({"type": "user", "content": "fix the parser"}, 0)
    assert step.kind == "user"
    assert step.text == "fix the parser"
    assert step.index == 0


def test_parse_tool_call_with_dict_arguments():
    step = parse_step(
        {"type": "tool_call", "tool": "shell", "arguments": {"command": "ls"}},
        3,
    )
    assert step.kind == "tool_call"
    assert step.tool_name == "shell"
    assert json.loads(step.tool_args) == {"command": "ls"}
    assert step.index == 3


def test_parse_openai_style_tool_calls():
    step = parse_step(
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
            ],
        },
        0,
    )
    assert step.kind == "tool_call"
    assert step.tool_name == "read_file"
    assert "a.py" in step.tool_args


def test_role_aliases():
    assert parse_step({"role": "user", "content": "hi"}, 0).kind == "user"
    assert parse_step({"role": "assistant", "content": "done"}, 0).kind == "message"
    assert parse_step({"type": "observation", "content": "out"}, 0).kind == "tool_result"
    assert parse_step({"type": "thinking", "content": "..."}, 0).kind == "reasoning"


def test_content_as_block_list():
    step = parse_step(
        {"type": "user", "content": [{"type": "text", "text": "hello"}, {"text": "world"}]},
        0,
    )
    assert step.text == "hello\nworld"


def test_unknown_kind_for_unrecognized_record():
    step = parse_step({"something": "else"}, 0)
    assert step.kind == "unknown"


def test_parse_step_rejects_non_object():
    with pytest.raises(ValueError):
        parse_step(["not", "a", "dict"], 0)


def test_iter_steps_skips_blank_lines_and_indexes_in_order():
    lines = ['{"type": "user", "content": "a"}', "", "  ", '{"type": "message", "content": "b"}']
    steps = iter_steps(lines)
    assert [s.index for s in steps] == [0, 1]
    assert [s.kind for s in steps] == ["user", "message"]


def test_iter_steps_invalid_json_names_the_line():
    with pytest.raises(ValueError, match="line 2"):
        iter_steps(['{"type": "user", "content": "a"}', "{not json"])


def test_load_steps_from_file(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(
        '{"type": "user", "content": "go"}\n{"type": "tool_call", "tool": "shell", "arguments": {"command": "ls"}}\n',
        encoding="utf-8",
    )
    steps = load_steps(path)
    assert len(steps) == 2
    assert steps[1].tool_name == "shell"
