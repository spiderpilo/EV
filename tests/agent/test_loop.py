import json

import pytest

from ev import config as cfg
from ev.agent.loop import Agent, PlainAgent, build_agent
from ev.agent.tools import Declined
from ev.agent.prompt import build_system_prompt


class Brain:
    """Plays back decisions (dicts); answers "done" when asked to talk."""
    def __init__(self, *decisions):
        self.decisions, self.seen = list(decisions), []

    def chat(self, messages, *, schema=None, on_text=None, **_):
        self.seen.append(messages)
        if schema is None:
            return "done"
        d = self.decisions.pop(0) if self.decisions else {"reasoning": "", "tool": "reply"}
        if isinstance(d, BaseException):
            raise d
        return d if isinstance(d, str) else json.dumps({"reasoning": "because", **d})


class Tools:
    def __init__(self, result="ok", worked=True):
        self.calls, self.notes, self.said, self.result, self.worked = [], [], [], result, worked

    def start_turn(self): pass
    def note(self, text): self.notes.append(text)
    def say(self, text): self.said.append(text)

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if isinstance(self.result, Exception):
            raise self.result
        return self.worked, self.result


def test_acts_sees_the_result_then_talks():
    brain, tools = Brain({"tool": "ask_chatgpt", "question": "q"}), Tools("42")
    assert Agent(brain, tools, "SYS").respond("what is it") == "done"
    assert tools.calls == [("ask_chatgpt", {"question": "q"})] and tools.said and "because" in tools.notes[0]
    assert "Result: 42" in brain.seen[-1][-1]["content"]


def test_a_no_ends_the_turn_and_is_recorded_as_not_done():
    brain, tools = Brain(*[{"tool": "run_command", "command": f"rm {i}"} for i in range(5)]), Tools(Declined("run `rm 0`"))
    Agent(brain, tools, "SYS").respond("delete it")
    assert len(tools.calls) == 1 and "NOT done" in brain.seen[-1][-1]["content"]


def test_failure_is_spelled_out_before_talking():
    brain = Brain({"tool": "run_command", "command": "ls"})
    Agent(brain, Tools("no such folder", worked=False), "SYS").respond("x")
    assert "FAILED: no such folder" in brain.seen[-1][-1]["content"] and "did NOT work" in brain.seen[-1][-1]["content"]


def test_actions_are_remembered_but_long_results_are_trimmed():
    brain, tools = Brain({"tool": "read_file", "path": "a"}), Tools("x" * 5000)
    agent = Agent(brain, tools, "SYS")
    agent.respond("one")
    agent.respond("two")
    earlier = brain.seen[-1][1]["content"]
    assert "read_file" in earlier and len(earlier) < 2500


def test_going_in_circles_stops():
    tools = Tools()
    Agent(Brain(*[{"tool": "run_command", "command": "ls"}] * 10), tools, "SYS").respond("x")
    assert len(tools.calls) == 1


def test_step_limit():
    tools = Tools()
    Agent(Brain(*[{"tool": "run_command", "command": f"ls {i}"} for i in range(99)]), tools, "SYS").respond("x")
    assert len(tools.calls) == cfg.AGENT_MAX_STEPS


def test_interruption_remembers_what_was_done():
    brain = Brain({"tool": "write_file", "path": "a", "content": "b"}, KeyboardInterrupt())
    agent = Agent(brain, Tools(), "SYS")
    with pytest.raises(KeyboardInterrupt):
        agent.respond("write it")
    agent.respond("undo that")
    assert "write_file" in brain.seen[-1][1]["content"] and "stopped" in brain.seen[-1][2]["content"]


def test_history_is_bounded_and_starts_with_a_user_message(monkeypatch):
    monkeypatch.setattr(cfg, "AGENT_HISTORY_CHARS", 300)
    brain = Brain()
    agent = Agent(brain, Tools(), "SYS")
    for i in range(20):
        agent.respond("hello " * 10)
    assert len(brain.seen[-1]) < 12 and brain.seen[-1][1]["role"] == "user"


def test_cut_off_decision_is_retried_then_becomes_a_reply():
    cut = '{"reasoning": "hm'
    tools = Tools()
    assert Agent(Brain(cut, {"tool": "run_command", "command": "ls"}), tools, "SYS").respond("x") == "done"
    assert tools.calls                          # the second try worked
    assert Agent(Brain(cut, cut), Tools(), "SYS").respond("x") == "done"


def test_brain_without_tools_still_talks():
    class Talker:
        def think(self, text, history=None):
            return f"heard {text} after {len(history)}"

    agent = build_agent(Talker(), Tools(), "SYS")
    assert isinstance(agent, PlainAgent)
    agent.respond("a")
    assert agent.respond("b") == "heard b after 2"


def test_prompt_describes_the_real_system(tmp_path):
    prompt = build_system_prompt(voice=False, cwd=tmp_path, remote=True)
    for fact in (cfg.LLM_DESCRIPTION, "ChatGPT", "Claude", "run_command", str(cfg.PROJECT_ROOT), "another computer"):
        assert fact in prompt
