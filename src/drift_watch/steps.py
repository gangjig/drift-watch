"""Session-log ingestion: turn a JSONL agent session into ``Step`` records.

The watcher scores one step at a time, in order. A session log is a JSONL
file with one JSON object per line. The parser is deliberately tolerant
about field names, because every harness writes its logs a little
differently; it normalizes each record into a ``Step`` with a ``kind``:

- ``user``        -- the human's request
- ``reasoning``   -- the agent's thinking / chain-of-thought text
- ``tool_call``   -- the agent calling a tool (name + arguments)
- ``tool_result`` -- a tool's output coming back
- ``message``     -- an assistant message to the user
- ``unknown``     -- anything else (still scored, usually zero-signal)

Recognized source fields: ``type`` / ``kind`` / ``role`` for the kind;
``content`` / ``text`` / ``message`` / ``output`` / ``result`` for the
text; ``tool`` / ``name`` for the tool name; ``arguments`` / ``args`` /
``input`` for tool-call arguments. A record carrying a non-empty
``tool_calls`` list (OpenAI-style) is treated as a ``tool_call`` step
using its first call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

_KIND_ALIASES = {
    "user": "user",
    "human": "user",
    "reasoning": "reasoning",
    "thought": "reasoning",
    "thinking": "reasoning",
    "tool_call": "tool_call",
    "toolcall": "tool_call",
    "function_call": "tool_call",
    "tool_result": "tool_result",
    "tool_output": "tool_result",
    "observation": "tool_result",
    "message": "message",
    "assistant": "message",
    "response": "message",
}

_TEXT_FIELDS = ("content", "text", "message", "output", "result")


@dataclass
class Step:
    """One normalized step of an agent session."""

    index: int
    kind: str
    text: str = ""
    tool_name: Optional[str] = None
    tool_args: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def searchable(self) -> str:
        """All text a drift signal may look at for this step."""
        parts = [self.text, self.tool_args]
        if self.tool_name:
            parts.append(self.tool_name)
        return "\n".join(p for p in parts if p)


def _text_of(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(_text_of(item.get("text", item.get("content", ""))))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(value)


def _stringify_args(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def parse_step(obj: dict, index: int) -> Step:
    """Normalize one decoded JSON object into a ``Step``."""
    if not isinstance(obj, dict):
        raise ValueError(f"step {index}: expected a JSON object, got {type(obj).__name__}")

    tool_calls = obj.get("tool_calls")
    first_call = None
    if isinstance(tool_calls, list) and tool_calls:
        first_call = tool_calls[0] if isinstance(tool_calls[0], dict) else None

    raw_kind = obj.get("type") or obj.get("kind") or obj.get("role") or ""
    kind = _KIND_ALIASES.get(str(raw_kind).strip().lower(), "unknown")
    if first_call is not None:
        kind = "tool_call"

    text = ""
    for name in _TEXT_FIELDS:
        if obj.get(name) not in (None, ""):
            text = _text_of(obj[name])
            break

    tool_name = obj.get("tool") or obj.get("name")
    tool_args = ""
    if first_call is not None:
        function = first_call.get("function", first_call)
        if isinstance(function, dict):
            tool_name = tool_name or function.get("name")
            tool_args = _stringify_args(function.get("arguments", function.get("args")))
    if not tool_args:
        for name in ("arguments", "args", "input"):
            if obj.get(name) not in (None, ""):
                tool_args = _stringify_args(obj[name])
                break

    return Step(
        index=index,
        kind=kind,
        text=text,
        tool_name=str(tool_name) if tool_name else None,
        tool_args=tool_args,
        raw=obj,
    )


def iter_steps(lines: Iterable[str]) -> list[Step]:
    """Parse steps from an iterable of JSONL lines.

    Blank lines are skipped. A line that is not valid JSON raises
    ``ValueError`` naming the 1-based line number.
    """
    steps: list[Step] = []
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {lineno}: invalid JSON: {exc.msg}") from exc
        steps.append(parse_step(obj, len(steps)))
    return steps


def load_steps(path) -> list[Step]:
    """Load steps from a JSONL session-log file."""
    text = Path(path).read_text(encoding="utf-8")
    return iter_steps(text.splitlines())
