"""Plain data types shared across the coding-agent subsystem."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Project:
    key: str
    name: str
    path: str
    type: str = "generic"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImplementationDetail:
    file: str
    description: str
    symbols: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class CommandRecord:
    command: str
    purpose: str = ""
    exit_code: int | None = None


@dataclass
class CheckRecord:
    """A lint / type-check / build check (tests live in Verification)."""
    name: str
    status: str
    details: str = ""


@dataclass
class Verification:
    """The `tests` section of an EV_RESPONSE."""
    status: str = "not_run"          # passed | failed | partial | not_run
    details: list[str] = field(default_factory=list)


@dataclass
class Decision:
    decision: str
    rationale: str = ""
    alternatives: list[str] = field(default_factory=list)


@dataclass
class EVReport:
    """Validated EV_RESPONSE returned by a coding agent after a task."""
    status: str                      # success | partial | failed
    summary: str
    files_created: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    implementation_details: list[ImplementationDetail] = field(default_factory=list)
    commands_run: list[CommandRecord] = field(default_factory=list)
    tests: Verification = field(default_factory=Verification)
    checks: list[CheckRecord] = field(default_factory=list)
    architectural_decisions: list[Decision] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    recommended_next_steps: list[str] = field(default_factory=list)

    @property
    def reported_changes(self) -> list[str]:
        return sorted({*self.files_created, *self.files_modified, *self.files_deleted})


@dataclass
class Answer:
    """Validated response to a read-only question."""
    answer: str
    relevant_files: list[str] = field(default_factory=list)
    relevant_symbols: list[str] = field(default_factory=list)
    reasoning: str = ""
    tradeoffs: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    """Everything EV learns from one coding-agent invocation."""
    kind: str                        # "task" | "question"
    project: str
    ok: bool
    # blocked | needs_approval | cli_missing | timeout | cli_error | agent_error
    # | malformed | policy_violation
    error_kind: str | None = None
    error: str | None = None
    report: EVReport | None = None
    answer: Answer | None = None
    exit_code: int | None = None
    duration_s: float = 0.0
    session_id: str | None = None
    cost_usd: float | None = None
    # What EV itself observed on disk (independent of what the agent claimed).
    observed_changes: dict[str, list[str]] = field(
        default_factory=lambda: {"created": [], "modified": [], "deleted": []}
    )
    violations: list[str] = field(default_factory=list)
    permission_denials: list[str] = field(default_factory=list)
    approvals_needed: list[str] = field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_raw:
            data.pop("raw_stdout", None)
            data.pop("raw_stderr", None)
        return data
