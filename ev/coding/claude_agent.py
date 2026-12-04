"""CodingAgent backed by the locally installed, already-authenticated `claude` CLI."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

from ev.coding.agent import CodingAgent
from ev.coding.models import EVReport, Project, TaskResult
from ev.coding.prompts import build_question_prompt, build_task_prompt
from ev.coding.runner import ProcessResult, SubprocessRunner
from ev.coding.safety import Policy, default_policy
from ev.coding.schema import (
    ANSWER_SCHEMA, REPORT_SCHEMA, ResponseValidationError, extract_payload, parse_answer, parse_report,
)
from ev.coding.snapshot import diff_snapshots, take_snapshot

# The agent subprocess (and every command it runs) only sees these variables. Notably
# absent: cloud keys, GitHub tokens, SSH agent sockets, EV's own secrets.
_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE",
})
_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE_", "LC_")

_ERROR_TAIL = 600


def build_env(base: dict[str, str] | None = None, passthrough: Iterable[str] = ()) -> dict[str, str]:
    """Allow-list environment for the agent subprocess."""
    base = dict(os.environ if base is None else base)
    extra = set(passthrough)
    env = {k: v for k, v in base.items()
           if k in _ENV_EXACT or k in extra or k.startswith(_ENV_PREFIXES)}
    # EV's own virtualenv must not shadow the target project's python/pytest.
    venv = base.get("VIRTUAL_ENV")
    if venv and "PATH" in env:
        drop = os.path.join(venv, "bin")
        env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if p != drop)
    return env


class ClaudeCodingAgent(CodingAgent):
    name = "claude"

    def __init__(
        self,
        *,
        binary: str = "claude",
        runner=None,
        policy: Policy | None = None,
        task_timeout: float = 900,
        question_timeout: float = 300,
        max_budget_usd: float | None = 5.0,
        model: str | None = None,
        env_passthrough: Iterable[str] = (),
    ):
        self._binary = binary
        self._runner = runner or SubprocessRunner()
        self.policy = policy or default_policy()
        self._task_timeout = task_timeout
        self._question_timeout = question_timeout
        self._max_budget = max_budget_usd
        self._model = model
        self._env_passthrough = tuple(env_passthrough)

    # ------------------------------------------------------------------ #
    #  Command construction                                                #
    # ------------------------------------------------------------------ #

    def build_command(
        self,
        mode: str,
        *,
        approved: frozenset[str] = frozenset(),
        resume_session: str | None = None,
    ) -> list[str]:
        """argv for one invocation. The prompt is sent on stdin, never on the command line."""
        read_only = mode == "question"
        schema = ANSWER_SCHEMA if read_only else REPORT_SCHEMA
        cmd = [
            self._binary, "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(schema, separators=(",", ":")),
            # dontAsk: anything not explicitly allowed below is denied, never prompted.
            "--permission-mode", "dontAsk",
            "--tools", ",".join(self.policy.tools(read_only)),
        ]
        if self._max_budget:
            cmd += ["--max-budget-usd", str(self._max_budget)]
        if self._model:
            cmd += ["--model", self._model]
        if resume_session:
            # Fork so read-only Q&A never alters the original task session.
            cmd += ["--resume", resume_session, "--fork-session"]
        # Variadic flags go last; each rule is its own argv entry.
        cmd += ["--allowedTools", *self.policy.allow_rules(read_only, approved)]
        cmd += ["--disallowedTools", *self.policy.deny_rules(approved)]
        return cmd

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def run_task(self, project: Project, task: str, *, approvals: Iterable[str] = ()) -> TaskResult:
        try:
            approved = self.policy.check_approvals(approvals)
        except ValueError as e:
            return TaskResult("task", project.key, False, "blocked", str(e))

        decision = self.policy.evaluate_text(task, approved)
        if decision.verdict == "block":
            return TaskResult("task", project.key, False, "blocked",
                              "Request blocked by policy: " + "; ".join(decision.reasons),
                              violations=list(decision.reasons))
        if decision.verdict == "needs_approval":
            return TaskResult("task", project.key, False, "needs_approval",
                              "Request needs approval: " + "; ".join(decision.reasons),
                              approvals_needed=list(decision.needs_approval))

        prompt = build_task_prompt(project, task, approved)
        cmd = self.build_command("task", approved=approved)
        return self._execute("task", project, prompt, cmd, self._task_timeout, approved)

    def ask_question(
        self,
        project: Project,
        question: str,
        *,
        prior: EVReport | None = None,
        resume_session: str | None = None,
    ) -> TaskResult:
        prompt = build_question_prompt(project, question, prior)
        cmd = self.build_command("question", resume_session=resume_session)
        result = self._execute("question", project, prompt, cmd, self._question_timeout, frozenset())
        if resume_session and result.error_kind in ("cli_error", "agent_error"):
            # The saved session may be gone/expired; retry once from a fresh context.
            cmd = self.build_command("question")
            result = self._execute("question", project, prompt, cmd, self._question_timeout, frozenset())
        return result

    # ------------------------------------------------------------------ #
    #  Execution                                                           #
    # ------------------------------------------------------------------ #

    def _execute(self, kind: str, project: Project, prompt: str, cmd: list[str],
                 timeout: float, approved: frozenset[str]) -> TaskResult:
        if shutil.which(self._binary) is None and os.sep not in self._binary:
            return TaskResult(kind, project.key, False, "cli_missing",
                              f"Claude CLI {self._binary!r} not found on PATH")

        before = take_snapshot(project.path)
        started = time.monotonic()
        proc = self._runner.run(cmd, cwd=project.path, env=build_env(passthrough=self._env_passthrough),
                                stdin=prompt, timeout=timeout)
        duration = time.monotonic() - started
        observed = diff_snapshots(before, take_snapshot(project.path))

        result = TaskResult(
            kind, project.key, False, exit_code=proc.exit_code, duration_s=duration,
            observed_changes=observed, raw_stdout=proc.stdout, raw_stderr=proc.stderr,
        )
        self._interpret(result, proc, project, approved, timeout)
        return result

    def _interpret(self, result: TaskResult, proc: ProcessResult, project: Project,
                   approved: frozenset[str], timeout: float) -> None:
        if proc.cli_missing:
            result.error_kind, result.error = "cli_missing", f"Claude CLI {self._binary!r} not found"
            return
        if proc.timed_out:
            result.error_kind = "timeout"
            result.error = f"Claude did not finish within {int(timeout)}s and was terminated"
            return

        envelope = _parse_envelope(proc.stdout)
        if proc.exit_code != 0 and envelope is None:
            result.error_kind = "cli_error"
            result.error = f"Claude CLI exited with status {proc.exit_code}: " + \
                (proc.stderr.strip() or proc.stdout.strip() or "no output")[-_ERROR_TAIL:]
            return
        if envelope is None:
            result.error_kind = "malformed"
            result.error = "Claude CLI output was not a JSON envelope"
            return

        result.session_id = envelope.get("session_id")
        cost = envelope.get("total_cost_usd")
        result.cost_usd = cost if isinstance(cost, (int, float)) else None
        result.permission_denials = _format_denials(envelope.get("permission_denials"))

        if envelope.get("is_error") or proc.exit_code != 0:
            result.error_kind = "agent_error"
            result.error = str(envelope.get("result") or envelope.get("subtype") or "agent reported an error")[-_ERROR_TAIL:]
            return

        try:
            payload = extract_payload(envelope)
            if result.kind == "question":
                result.answer = parse_answer(payload)
            else:
                result.report = parse_report(payload)
        except ResponseValidationError as e:
            result.error_kind, result.error = "malformed", f"Invalid response from Claude: {e}"
            return

        result.violations = self._audit(result, project, approved)
        if result.report is not None:
            self._cross_check(result, project)
        if result.violations:
            result.error_kind = "policy_violation"
            result.error = "; ".join(result.violations)
            return
        result.ok = True

    # ------------------------------------------------------------------ #
    #  Verification                                                        #
    # ------------------------------------------------------------------ #

    def _audit(self, result: TaskResult, project: Project, approved: frozenset[str]) -> list[str]:
        found: list[str] = []
        obs = result.observed_changes
        if result.kind == "question":
            changed = [*obs["created"], *obs["modified"], *obs["deleted"]]
            if changed:
                found.append("read-only question modified the project: " + ", ".join(changed[:10]))
            return found
        report = result.report
        if report is not None:
            found += self.policy.audit_commands([c.command for c in report.commands_run], approved)
            found += self.policy.audit_paths(project.path, report.reported_changes)
        return found

    @staticmethod
    def _cross_check(result: TaskResult, project: Project) -> None:
        """Compare what the agent claimed with what EV saw on disk; surface mismatches."""
        report = result.report
        obs = result.observed_changes
        observed = {*obs["created"], *obs["modified"], *obs["deleted"]}
        reported = {_relative_to(project.path, p) for p in report.reported_changes}
        unreported = sorted(observed - reported)
        phantom = sorted(reported - observed) if observed or not reported else []
        if unreported:
            report.warnings.append("EV saw changes the agent did not report: " + ", ".join(unreported[:10]))
        if phantom and any(obs.values()):
            report.warnings.append("Agent reported changes EV did not observe on disk: " + ", ".join(phantom[:10]))


def _relative_to(root: str, path: str) -> str:
    """Normalize a reported path to the project-relative form used by snapshots."""
    p = Path(path)
    if p.is_absolute():
        try:
            return str(p.relative_to(root))
        except ValueError:
            return path
    return os.path.normpath(path)


def _parse_envelope(stdout: str) -> dict | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _format_denials(denials) -> list[str]:
    out: list[str] = []
    for d in denials or []:
        if isinstance(d, dict):
            tool = d.get("tool_name", "?")
            arg = d.get("tool_input")
            detail = ""
            if isinstance(arg, dict):
                detail = str(arg.get("command") or arg.get("file_path") or arg.get("path") or "")
            out.append(f"{tool}: {detail[:120]}".rstrip(": "))
        else:
            out.append(str(d)[:120])
    return out
