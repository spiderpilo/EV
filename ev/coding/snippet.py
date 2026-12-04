"""Code that isn't for a particular project ("write me a blink sketch") — written by Claude.

Claude gets no tools here, so it can only reply with text. Changing files in a project goes
through CodingService instead, with its permissions and checks.
"""
from __future__ import annotations

import tempfile

from ev.brain.messages import recent_conversation
from ev.coding.claude_agent import _parse_envelope, build_env
from ev.coding.runner import SubprocessRunner
from ev.config import CODING_CLAUDE_BIN, CODING_CLAUDE_MODEL, CODING_SNIPPET_TIMEOUT_SEC

_SYSTEM = (
    "You write code for Piolo, a software and robotics engineer. Your reply is relayed by his voice assistant, EV. "
    "Reply with one short plain sentence saying what the code does, then a single fenced code block. "
    "Explain how it works only if he asks, in plain text. The request may be a speech transcript, "
    "so read past stutters and misheard words. Make sensible assumptions instead of asking questions, "
    "unless he hasn't said what the code should do at all; then just ask him that in one sentence."
)


class SnippetError(Exception):
    """Claude couldn't write it; the message is suitable for showing to the user."""


def write_code(request: str, history: list[dict] | None = None, *, runner=None) -> str:
    recent = recent_conversation(history, clip=6000)      # follow-ups need the previous code in full
    prompt = f"Conversation so far:\n{recent}\n\nRequest: {request}" if recent else request
    cmd = [CODING_CLAUDE_BIN, "-p", "--output-format", "json", "--no-session-persistence",
           "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--max-budget-usd", "1", "--system-prompt", _SYSTEM]
    if CODING_CLAUDE_MODEL:
        cmd += ["--model", CODING_CLAUDE_MODEL]
    with tempfile.TemporaryDirectory(prefix="ev-claude-") as workdir:
        result = (runner or SubprocessRunner()).run(
            cmd, cwd=workdir, env=build_env(), stdin=prompt, timeout=CODING_SNIPPET_TIMEOUT_SEC)
    if result.cli_missing:
        raise SnippetError("I can't find the Claude command line tool on this computer.")
    if result.timed_out:
        raise SnippetError("Claude took too long.")
    envelope = _parse_envelope(result.stdout) or {}
    text = str(envelope.get("result") or "").strip()
    if result.exit_code != 0 or envelope.get("is_error") or not text:
        raise SnippetError(text[-300:] or result.stderr.strip()[-300:] or "Claude didn't reply.")
    return text
