"""Which actions EV checks with Piolo before doing.

EV has the same access to this computer as Piolo's account. These checks exist because a misheard
word or a model mistake shouldn't be able to cause something that can't be undone. They catch
accidents by pattern; they are not a sandbox.
"""
from __future__ import annotations

import re
from pathlib import Path

# Start of a command: beginning of line, after ; & | ( ` or $( , or behind a wrapper like xargs/env.
_START = r"(?:^|[;&|(`\n{]|\$\(|\b(?:xargs|env|nohup|time|exec|then|do|else)\s(?:-\S+\s+)*)\s*(?:\w+=\S*\s+)*(?:/\S*/)?"

_RISKY: tuple[tuple[str, str], ...] = (
    (_START + r"(?:rm|rmdir|unlink|shred|trash|trash-put)\b|\bgio\s+trash\b", "it deletes files"),
    (r"\bfind\b.*\s-(?:delete|exec(?:dir)?\s+\S*(?:rm|mv|shred)\b)", "it deletes or moves many files"),
    (_START + r"(?:sudo|su|doas|pkexec)\b", "it uses administrator rights"),
    (_START + r"(?:dd|mkfs\S*|fdisk|parted|wipefs|truncate)\b|>\s*/dev/(?:sd|nvme|mapper)", "it can erase data"),
    (_START + r"(?:kill|killall|pkill)\b", "it force-closes programs"),
    (_START + r"(?:shutdown|reboot|poweroff|halt)\b|\bsystemctl\b.*\b(?:poweroff|reboot|suspend|stop|disable|mask)\b",
     "it stops the computer or a service"),
    (_START + r"(?:chown|chmod)\s+(?:-\w*R|.*777)", "it changes permissions broadly"),
    (r"\bgit\b.*\b(?:push|reset\s+--hard|clean\s+-|checkout\s+(?:--|\.)|restore|branch\s+-D|stash\s+(?:drop|clear))",
     "it publishes or discards git work"),
    (r"\b(?:apt|apt-get|snap|dnf|flatpak|pip3?|npm|ollama)\s+(?:\S+\s+)*?(?:remove|purge|uninstall|autoremove|rm)\b", "it uninstalls software"),
    (r"\b(?:curl|wget)\b.*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", "it runs a script from the internet"),
    (r"\b(?:curl|wget)\b.*(?:\s(?:-d|-F|-T|--data\S*|--form\S*|--upload-file|--post-\w+)\b|-X\s*(?:POST|PUT|DELETE))"
     r"|" + _START + r"(?:scp|rsync|ssh|sftp|nc|ncat|mail|sendmail)\b|\bgh\s+\w+\s+(?:create|delete|merge|comment|edit)\b",
     "it can send data off this computer"),
    (r"\bcrontab\s+(?!-l)", "it changes scheduled jobs"),
    (_START + r"(?:sed|perl)\s+(?:\S+\s+)*?-\w*i", "it rewrites files in place"),
    (r":\(\)\s*\{", "it's a fork bomb"),
)
_RISKY_RX = tuple((re.compile(p, re.I | re.S), why) for p, why in _RISKY)

_SECRET = re.compile(
    r"\.ssh\b|\.gnupg\b|\.aws\b|\.netrc\b|\.kube\b|\.codex/auth|\.claude/\.credentials|\.claude\.json|keyrings?/|\.env\b(?!\.example)"
    r"|\.pem\b|id_(?:rsa|ed25519)|/etc/shadow|(?:google-chrome|chromium|\.mozilla)/|Login Data|credentials\b", re.I)

# Only looks, never changes anything — provided there's no redirection or substitution.
_LOOKING = {"ls", "cat", "head", "tail", "grep", "rg", "wc", "file", "stat", "du", "df", "free", "ps", "pwd", "date",
            "whoami", "uname", "uptime", "which", "tree", "sort", "uniq", "cut", "nvidia-smi", "hostname", "echo"}


# So ordinary commands can't silently destroy a file: "> file" refuses to overwrite, and the mv and cp in
# SAFE_BIN, which goes first on PATH, keep a copy of whatever they replace.
SHELL_SAFETY = "set -o noclobber\n"
SAFE_BIN = Path(__file__).parent / "bin"


def why_confirm_command(command: str) -> str | None:
    """Why this command needs Piolo's OK, or None if it can just run."""
    for rx, why in _RISKY_RX:
        if rx.search(command):
            return why
    if _SECRET.search(command):
        return "it touches passwords or keys"
    return None


def why_confirm_read(path: Path) -> str | None:
    return "it holds passwords or keys" if _SECRET.search(str(path)) else None


def why_confirm_write(path: Path) -> str | None:
    """Ordinary files are fine (the old version is backed up); settings that run or unlock things are not."""
    if _SECRET.search(str(path)):
        return "it holds passwords or keys"
    home = Path.home()
    if not path.is_relative_to(home) and not path.is_relative_to("/tmp"):
        return "it's outside your home folder"
    if path.is_relative_to(home) and path.relative_to(home).parts[:1] and path.relative_to(home).parts[0].startswith("."):
        return "it's a settings file"
    return None


def only_looks(command: str) -> bool:
    if re.search(r"[<>`$(){}\n]|(?<!&)&(?!&)", command):
        return False
    parts = re.split(r"\|\||&&|[|;]", command)
    return all(p.split() and p.split()[0] in _LOOKING for p in parts)
