"""Anything that needs the internet is answered by ChatGPT with live web search."""
from __future__ import annotations

import re

from ev.codex import CodexError, ask_codex
from ev.config import CHATGPT_SEARCH_TIMEOUT_SEC

_INSTRUCTIONS = (
    "Search the web and answer the question below for Piolo. Your answer is relayed by his assistant, EV, "
    "so reply with only the answer, in concise plain text: no preamble, no links, no citations and no markdown.\n\n"
    "Question: "
)

_LINK = re.compile(r"\s*\(?\[([^\]]+)\]\(https?://[^)\s]+\)\)?")


def ask_chatgpt(question: str, *, runner=None) -> str:
    """Raises CodexError if ChatGPT can't be reached."""
    answer = ask_codex(_INSTRUCTIONS + question, CHATGPT_SEARCH_TIMEOUT_SEC, web_search=True, runner=runner).text
    answer = _LINK.sub("", answer)              # citations slip through now and then
    if not answer.strip():
        raise CodexError("ChatGPT didn't give an answer.")
    return answer.strip()
