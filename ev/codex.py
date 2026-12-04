"""One-shot requests to ChatGPT through the Codex CLI (uses the ChatGPT login from `codex login`)."""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass

from ev.coding.claude_agent import build_env
from ev.coding.runner import SubprocessRunner
from ev.config import CODEX_BIN

# We want an answer or a picture, never actions on this computer. This matters most for web search,
# where a malicious page could try to talk the model into running something.
_DISABLED = ("shell_tool", "unified_exec", "apps", "plugins", "browser_use", "computer_use")


class CodexError(Exception):
    """The request failed; the message is suitable for showing to the user."""


@dataclass
class CodexReply:
    thread_id: str
    text: str


def ask_codex(prompt: str, timeout: float, *, web_search: bool = False, runner=None) -> CodexReply:
    # An empty directory and a read-only sandbox: Codex has no reason to see any project.
    with tempfile.TemporaryDirectory(prefix="ev-codex-") as workdir:
        cmd = [CODEX_BIN, "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
               "--sandbox", "read-only", "-c", 'approval_policy="never"',
               "-c", f'web_search="{"live" if web_search else "disabled"}"']
        for feature in _DISABLED:
            cmd += ["--disable", feature]
        result = (runner or SubprocessRunner()).run(
            [*cmd, "-C", workdir, "-"], cwd=workdir, env=_env(), stdin=prompt, timeout=timeout)
    if result.cli_missing:
        raise CodexError("The Codex command line tool isn't installed.")
    if result.timed_out:
        raise CodexError("ChatGPT took too long.")
    reply, error = _parse_events(result.stdout)
    if error or result.exit_code != 0:
        raise CodexError(error or result.stderr.strip()[-300:] or "Codex failed without saying why.")
    return reply


def _env() -> dict[str, str]:
    env = build_env(passthrough=("CODEX_HOME",))
    return {k: v for k, v in env.items() if not k.startswith(("ANTHROPIC_", "CLAUDE_"))}   # not Codex's business


def _parse_events(stdout: str) -> tuple[CodexReply, str]:
    """Return the reply (session id + last message) and the error that ended the turn, if any."""
    reply, error, last_error = CodexReply("", ""), "", ""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "thread.started" and re.fullmatch(r"[\w-]+", str(event.get("thread_id", ""))):
            reply.thread_id = event["thread_id"]
        elif kind == "item.completed" and event.get("item", {}).get("type") == "agent_message":
            reply.text = event["item"].get("text") or reply.text
        elif kind == "error":           # may be a retry that later succeeds
            last_error = event.get("message") or last_error
        elif kind == "turn.failed":
            error = (event.get("error") or {}).get("message") or last_error or "ChatGPT couldn't finish."
    return reply, error
