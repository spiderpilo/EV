"""EV's reasoning loop.

Each step has two separate parts, because a small model that can talk and act in the same breath tends
to say "I'll do that" and then not do it:

1. Decide: write one line of reasoning and choose an action. The output is constrained to a JSON schema,
   so it is always a valid choice. If it's a tool, run it, show EV the result, and decide again.
2. Reply: only once she has chosen "reply" does she talk, as ordinary text.
"""
from __future__ import annotations

import json
from typing import Callable

from ev import config as cfg
from ev.agent.prompt import stamp
from ev.agent.tools import TOOLS, Declined, Toolbox

REPLY = "reply"

_DECIDE = "\n\n(Decide your next step, as JSON: your reasoning in one sentence, then the tool.)"
_TALK = "\n\n(Now talk to Piolo. Base it only on what is above. Plain words, no JSON and no code.)"
_DECLINED = "\n\n(Piolo just said no, so that was NOT done. Accept it in one short sentence. Plain words, no JSON.)"
_STUCK = "\n\n(You have to stop here. Tell Piolo honestly what worked, what didn't and what is left. Plain words, no JSON.)"

# Spoken before a slow tool
_BEFORE = {
    "ask_chatgpt": "Let me check with ChatGPT.",
    "draw_image": "I'll get ChatGPT to draw that. Give me half a minute.",
    "ask_claude_to_code": "I'll get Claude to write that.",
    "claude_work_on_project": "I'm handing this to Claude. It can take a few minutes.",
}


def _decision_schema() -> dict:
    def choice(tool: str, required: dict, optional: dict) -> dict:
        arguments = {k: {"type": "string"} for k in (*required, *optional)}
        return {"type": "object", "additionalProperties": False,
                "properties": {"reasoning": {"type": "string", "maxLength": 300}, "tool": {"const": tool}, **arguments},
                "required": ["reasoning", "tool", *required]}

    return {"anyOf": [choice(REPLY, {}, {}), *(choice(t.name, t.required, t.optional) for t in TOOLS)]}


class Agent:
    def __init__(self, brain, toolbox: Toolbox, system_prompt: str, *, on_text: Callable[[str], None] | None = None):
        """`on_text` receives the reply as it is being written."""
        self._brain = brain
        self._tools = toolbox
        self._system = {"role": "system", "content": system_prompt}
        self._schema = _decision_schema()
        self._on_text = on_text
        self._history: list[dict] = []

    def warm_up(self) -> None:
        """Have the model read the long system prompt now instead of during the first reply."""
        self._decide(stamp("Hi"))

    def reset(self) -> None:
        self._history = []

    def respond(self, text: str) -> str:
        self._tools.start_turn()
        message, done = stamp(text), []         # done: what EV did for this message, as (action, worked, result)
        try:
            reply = self._run(message, done)
        except BaseException:
            # Stopped halfway: remember what was already done, so "undo that" still makes sense.
            self._remember(message, done, "(I was stopped before I finished.)")
            raise
        self._remember(message, done, reply)
        return reply

    def _run(self, message: str, done: list[tuple[str, bool, str]]) -> str:
        for _ in range(cfg.AGENT_MAX_STEPS):
            decision = self._decide(message + _activity(done))
            reasoning, tool = decision.pop("reasoning", ""), decision.pop("tool", REPLY)
            self._tools.note(f"[{tool}] {reasoning}")
            if tool == REPLY:
                failed = "\n\n(Your last action did NOT work, so don't say it did.)" if done and not done[-1][1] else ""
                return self._talk(message + _activity(done) + failed + _TALK)
            action = f"{tool} {json.dumps(decision, ensure_ascii=False)}"
            if len(done) >= 2 and action == done[-1][0] == done[-2][0]:
                break                           # going in circles; talk about what there is
            if not done and tool in _BEFORE:
                self._tools.say(_BEFORE[tool])
            if done and action == done[-1][0]:
                done.append((action, done[-1][1], "Same as above, you just did exactly this. Reply, or do something else."))
                continue
            try:
                worked, result = self._tools.call(tool, decision)
            except Declined as e:
                done.append((action, False, f"Piolo said no when asked to {e}. It was not done."))
                return self._talk(message + _activity(done) + _DECLINED)
            done.append((action, worked, result))
        return self._talk(message + _activity(done) + _STUCK)

    def _decide(self, message: str) -> dict:
        messages = [self._system, *self._history, {"role": "user", "content": message + _DECIDE}]
        for temperature in (cfg.DECISION_TEMPERATURE, cfg.LLM_TEMPERATURE):
            answer = self._brain.chat(messages, schema=self._schema, temperature=temperature,
                                      max_new_tokens=cfg.DECISION_MAX_NEW_TOKENS)
            try:
                return json.loads(answer)
            except ValueError:                  # cut off by the token limit, usually because it got stuck repeating itself
                self._tools.note("(lost the thread, trying again)")
        return {"tool": REPLY, "reasoning": "I couldn't work out a next step, so I should say so."}

    def _talk(self, message: str) -> str:
        messages = [self._system, *self._history, {"role": "user", "content": message}]
        for _ in range(2):
            reply = self._brain.chat(messages, on_text=self._on_text, max_new_tokens=cfg.AGENT_MAX_NEW_TOKENS).strip()
            if reply:
                return reply
        return "Sorry, I lost my train of thought there. Could you say that again?"

    def _remember(self, message: str, done: list[tuple[str, bool, str]], reply: str) -> None:
        self._history += [{"role": "user", "content": message + _activity(done, cfg.AGENT_KEEP_RESULT_CHARS)},
                          {"role": "assistant", "content": reply}]
        while len(self._history) > 2 and sum(len(m["content"]) for m in self._history) > cfg.AGENT_HISTORY_CHARS:
            self._history = self._history[2:]


class PlainAgent:
    """For a brain that can only talk (LLM_BACKEND = "transformers"): same interface, no tools."""

    def __init__(self, brain, on_text: Callable[[str], None] | None = None):
        self._brain, self._on_text, self._history = brain, on_text, []

    def warm_up(self) -> None:
        pass

    def reset(self) -> None:
        self._history = []

    def respond(self, text: str) -> str:
        reply = self._brain.think(text, history=self._history)
        if self._on_text:
            self._on_text(reply)
        self._history = [*self._history, {"role": "user", "content": text}, {"role": "assistant", "content": reply}][-20:]
        return reply


def build_agent(brain, toolbox: Toolbox, system_prompt: str, on_text: Callable[[str], None] | None = None):
    if not hasattr(brain, "chat"):
        return PlainAgent(brain, on_text)
    return Agent(brain, toolbox, system_prompt, on_text=on_text)


def _activity(done: list[tuple[str, bool, str]], keep: int | None = None) -> str:
    if not done:
        return ""
    steps = []
    for number, (action, worked, result) in enumerate(done, 1):
        if keep and len(result) > keep:
            result = result[:keep] + "\n... (rest forgotten; look again if needed)"
        steps.append(f"{number}. {action[:keep * 2] if keep else action}\n{'Result' if worked else 'FAILED'}: {result}")
    return "\n\n(What you have done for this message so far:\n" + "\n".join(steps) + ")"
