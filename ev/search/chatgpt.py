"""Anything that needs the internet is answered by ChatGPT with live web search."""
from __future__ import annotations

import re

from ev.brain.messages import recent_conversation
from ev.codex import CodexError, ask_codex
from ev.config import CHATGPT_SEARCH_TIMEOUT_SEC

_INSTRUCTIONS = (
    "Search the web and answer the question below for Piolo. Your answer is relayed by his assistant, EV, "
    "so reply with only the answer: no preamble, no links, no citations and no markdown. {style}"
)
_SPOKEN = "It will be read aloud: use two or three natural spoken sentences."
_TYPED = "It will be read in a terminal: be concise, in plain text."

_LINK = re.compile(r"\s*\(?\[([^\]]+)\]\(https?://[^)\s]+\)\)?")


def ask_chatgpt(question: str, history: list[dict] | None = None, *, spoken: bool = False, runner=None) -> str:
    """Raises CodexError if ChatGPT can't be reached."""
    prompt = _INSTRUCTIONS.format(style=_SPOKEN if spoken else _TYPED)
    recent = recent_conversation(history)
    if recent:
        prompt += f"\n\nConversation so far, only to understand what the question refers to:\n{recent}"
    prompt += f"\n\nQuestion: {question}"
    answer = ask_codex(prompt, CHATGPT_SEARCH_TIMEOUT_SEC, web_search=True, runner=runner).text
    if spoken:
        answer = _LINK.sub("", answer)          # citations slip through now and then
    if not answer.strip():
        raise CodexError("ChatGPT didn't give an answer.")
    return answer.strip()
