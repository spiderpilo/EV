"""Readable, redacted JSONL activity log for coding-agent runs.

Redaction is best-effort pattern matching applied to everything before it touches disk.
The subprocess environment is never logged at all.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from ev.coding.models import TaskResult

_REDACTED = "[REDACTED]"

_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
     "[REDACTED PRIVATE KEY]"),
    (re.compile(r"(?i)\b(authorization|proxy-authorization)\s*[:=]\s*(bearer |basic |token )?[^\s\"',;]+"),
     r"\1: [REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{10,}"), _REDACTED),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"), _REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), _REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), _REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"), _REDACTED),
    # NAME=value / NAME: value where NAME looks secret-ish
    (re.compile(
        r"(?i)\b([A-Z0-9_.-]*(?:api[_-]?key|token|secret|passwd|password|credential)[A-Z0-9_.-]*)"
        r"(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"),
     r"\1\2" + _REDACTED),
]


def redact(text: str) -> str:
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more chars]"


class ActivityLog:
    def __init__(self, directory: str | Path):
        self._dir = Path(directory)

    @property
    def path(self) -> Path:
        return self._dir / "coding_agent.jsonl"

    def log(self, event: dict[str, Any]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now().isoformat(timespec="seconds"), **event}
        with open(self.path, "a") as f:
            f.write(json.dumps(redact_obj(entry)) + "\n")

    def record(self, result: TaskResult, text: str, *, resumed: bool = False) -> None:
        report = result.report
        self.log({
            "kind": result.kind,
            "project": result.project,
            "request": _clip(text, 500),
            "ok": result.ok,
            "error_kind": result.error_kind,
            "error": _clip(result.error or "", 500) or None,
            "agent_status": report.status if report else None,
            "summary": _clip(report.summary, 300) if report else None,
            "exit_code": result.exit_code,
            "duration_s": round(result.duration_s, 2),
            "cost_usd": result.cost_usd,
            "session_id": result.session_id,
            "resumed_session": resumed,
            "files_reported": report.reported_changes if report else [],
            "files_observed": result.observed_changes,
            "tests": report.tests.status if report else None,
            "checks": [f"{c.name}:{c.status}" for c in report.checks] if report else [],
            "violations": result.violations,
            "permission_denials": result.permission_denials,
        })

    def save_raw(self, result: TaskResult) -> Path:
        """Keep (redacted) raw output for debugging malformed responses."""
        raw_dir = self._dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = raw_dir / f"{stamp}-{result.project}-{result.kind}.txt"
        body = (
            f"error_kind: {result.error_kind}\nerror: {result.error}\nexit_code: {result.exit_code}\n"
            f"\n--- stdout ---\n{result.raw_stdout}\n\n--- stderr ---\n{result.raw_stderr}\n"
        )
        path.write_text(_clip(redact(body), 200_000))
        return path
