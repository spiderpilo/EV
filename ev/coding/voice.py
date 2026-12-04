"""Turning coding results into something EV can say, and spoken answers into a yes or no."""
from __future__ import annotations

import re

from ev.coding.models import TaskResult

_YES = {"yes", "yeah", "yep", "yup", "sure", "approve", "approved", "confirm", "confirmed", "proceed",
        "ok", "okay", "affirmative"}
_NO = {"no", "nope", "cancel", "stop", "don't", "dont", "negative", "deny", "denied", "abort"}


def is_affirmative(text: str) -> bool:
    """True only for a clear yes; any 'no'-ish word wins, and silence/noise is a no."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & _NO:
        return False
    return bool(words & _YES) or "go ahead" in text.lower() or "do it" in text.lower()


def _clip(text: str, limit: int = 350) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > limit * 0.4 else cut.rsplit(" ", 1)[0] + "..."


def spoken_failure(result: TaskResult) -> str:
    kind = result.error_kind
    if kind == "blocked":
        return "I can't do that. " + _clip("; ".join(result.violations) or result.error or "", 200)
    if kind == "timeout":
        return "Claude took too long, so I stopped it. Some files may be partly changed."
    if kind == "cli_missing":
        return "I can't find the Claude command line tool on this computer."
    if kind == "malformed":
        return "Claude's answer wasn't in the format I expected. I saved the raw output for debugging."
    if kind == "policy_violation":
        return "It finished, but something looks off: " + _clip(result.violations[0] if result.violations else "", 200) \
            + " Please review the changes."
    return "Claude ran into a problem. " + _clip(result.error or "", 200)
