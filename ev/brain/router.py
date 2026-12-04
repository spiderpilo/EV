"""Decides who should answer a message: EV herself, ChatGPT (needs the internet) or Claude (needs code)."""
from __future__ import annotations

from ev.brain.messages import recent_conversation

CHAT, SEARCH, CODE, PROJECT = "CHAT", "SEARCH", "CODE", "PROJECT"

_SYSTEM = """\
You sort messages that Piolo sends to his assistant. Reply with exactly one word.

SEARCH - a good answer needs facts from the internet: news, people, companies, products, prices, weather, sports, \
releases, job markets, places, rankings, who someone is, who is ahead in a field, or anything that changes over time or that a small model could get wrong. \
Also when he asks to look something up.
CODE - he wants code, a script, a sketch or a config written, changed, fixed or explained, and has said what it should do. If he only \
says he wants to code or needs help with code, without saying what, that is CHAT.
PROJECT - he wants files changed in one of his own existing projects or repositories.
CHAT - everything else: small talk, feelings, opinions, advice, jokes, personal matters, philosophy, timeless \
common knowledge, questions about the assistant or about this conversation, thanks, asking to open an app or \
site, or asking to check or do something on this computer.

Use the conversation to understand short follow-ups. Messages may be speech transcripts with stutters and \
misheard names; sort them by what he most likely meant.

Examples:
how was your day -> CHAT
who is the CEO of Toyota -> SEARCH
who's who is Tailor Swif -> SEARCH
which country is ahead in batteries -> SEARCH
is it going to rain tomorrow -> SEARCH
are they hiring right now (after talking about a company) -> SEARCH
do you think free will exists -> CHAT
what do you think I should cook -> CHAT
why is the sky blue -> CHAT
can you search the web -> CHAT
do you know how to program -> CHAT
I want to do some programming today -> CHAT
write me a script that renames files -> CODE
use pin 7 instead (after code was written) -> CODE
add a dark mode to my portfolio project -> PROJECT
open spotify -> CHAT
how much disk space is left -> CHAT
thanks, that's perfect -> CHAT"""


def route(brain, text: str, history: list[dict] | None = None) -> str:
    recent = recent_conversation(history, turns=2, clip=300)
    message = f"Conversation so far:\n{recent}\n\nMessage to sort: {text}" if recent else f"Message to sort: {text}"
    answer = brain.think(message, system_prompt=_SYSTEM, max_new_tokens=4, temperature=0).upper()
    return next((label for label in (SEARCH, CODE, PROJECT) if answer.startswith(label)), CHAT)
