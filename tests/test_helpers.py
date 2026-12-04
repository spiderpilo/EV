"""The outside helpers (ChatGPT search, Claude snippets)."""
import json

import pytest

from ev.codex import CodexError
from ev.coding.runner import ProcessResult
from ev.coding.snippet import SnippetError, write_code
from ev.search.chatgpt import ask_chatgpt

class FakeRunner:
    def __init__(self, result):
        self.result = result

    def run(self, cmd, **kwargs):
        self.cmd, self.stdin = cmd, kwargs["stdin"]
        return self.result


def codex(*events):
    return FakeRunner(ProcessResult(0, "\n".join(map(json.dumps, events))))


def said(text):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


def test_search_returns_last_message_without_links_and_cannot_use_a_shell():
    runner = codex(said("Let me look."), said("Jensen Huang. ([NVIDIA](https://nvidia.com/x))"))
    assert ask_chatgpt("who is the CEO?", runner=runner) == "Jensen Huang."
    assert runner.stdin.endswith("who is the CEO?")
    assert 'web_search="live"' in runner.cmd
    assert runner.cmd[runner.cmd.index("shell_tool") - 1] == "--disable"


def test_search_survives_a_retry_but_reports_a_failed_turn():
    retry = {"type": "error", "message": "reconnecting"}
    assert ask_chatgpt("q", runner=codex(retry, said("Yes."))) == "Yes."
    with pytest.raises(CodexError, match="usage limit"):
        ask_chatgpt("q", runner=codex(said("Let me look."), {"type": "turn.failed", "error": {"message": "usage limit"}}))


def test_snippet_gives_claude_the_earlier_code_and_no_tools():
    runner = FakeRunner(ProcessResult(0, json.dumps({"type": "result", "result": "Here.\n```c\nx\n```"})))
    assert write_code("use pin 2", "int pin = 13;", runner=runner).startswith("Here.")
    assert "int pin = 13;" in runner.stdin and "use pin 2" in runner.stdin
    assert runner.cmd[runner.cmd.index("--tools") + 1] == ""


@pytest.mark.parametrize("result", [
    ProcessResult(None, cli_missing=True), ProcessResult(None, timed_out=True), ProcessResult(1, "", "boom"),
    ProcessResult(0, json.dumps({"type": "result", "is_error": True, "result": "limit"})),
])
def test_snippet_failures(result):
    with pytest.raises(SnippetError):
        write_code("x", runner=FakeRunner(result))
