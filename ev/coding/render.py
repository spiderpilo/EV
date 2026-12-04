"""Human-readable renderings of coding results (for the CLI, and as raw material for EV to speak from)."""
from __future__ import annotations

from ev.coding.models import Answer, EVReport, Project, TaskResult


def _bullets(title: str, items, indent: str = "") -> list[str]:
    items = list(items)
    if not items:
        return []
    return ["", f"{title}:"] + [f"{indent}- {i}" for i in items]


def render_projects(projects: list[Project], selected_key: str | None = None) -> str:
    if not projects:
        return "No projects registered. Use `register` or `discover`."
    lines = []
    for p in projects:
        mark = "*" if p.key == selected_key else " "
        desc = f" — {p.description}" if p.description else ""
        lines.append(f"{mark} {p.key:<24} [{p.type}] {p.path}{desc}")
    return "\n".join(lines)


def render_report(report: EVReport) -> str:
    lines = [f"Status: {report.status}", "", "Summary:", report.summary]

    changed = [f"created  {f}" for f in report.files_created] + \
              [f"modified {f}" for f in report.files_modified] + \
              [f"deleted  {f}" for f in report.files_deleted]
    lines += _bullets("Files changed", changed)

    if report.implementation_details:
        lines += ["", "Implementation:"]
        for d in report.implementation_details:
            sym = f" ({', '.join(d.symbols)})" if d.symbols else ""
            lines.append(f"- {d.file}{sym}: {d.description}")
            if d.rationale:
                lines.append(f"    why: {d.rationale}")

    tests = [f"status: {report.tests.status}", *report.tests.details]
    tests += [f"{c.name}: {c.status}" + (f" — {c.details}" if c.details else "") for c in report.checks]
    lines += _bullets("Tests / checks", tests)

    if report.architectural_decisions:
        lines += ["", "Architectural decisions:"]
        for d in report.architectural_decisions:
            lines.append(f"- {d.decision}" + (f" — {d.rationale}" if d.rationale else ""))
            if d.alternatives:
                lines.append(f"    alternatives: {'; '.join(d.alternatives)}")

    lines += _bullets("Commands run", [c.command + (f"  → exit {c.exit_code}" if c.exit_code is not None else "")
                                        for c in report.commands_run])
    lines += _bullets("Assumptions", report.assumptions)
    lines += _bullets("Risks", report.risks)
    lines += _bullets("Warnings", report.warnings)
    lines += _bullets("Errors", report.errors)
    lines += _bullets("Recommended next steps", report.recommended_next_steps)
    return "\n".join(lines)


def render_answer(answer: Answer) -> str:
    lines = ["Answer:", answer.answer]
    if answer.reasoning:
        lines += ["", "Reasoning:", answer.reasoning]
    lines += _bullets("Relevant files", answer.relevant_files)
    lines += _bullets("Relevant symbols", answer.relevant_symbols)
    lines += _bullets("Tradeoffs", answer.tradeoffs)
    lines += _bullets("Alternatives", answer.alternatives)
    lines += _bullets("Caveats", answer.caveats)
    return "\n".join(lines)


def render_result(result: TaskResult) -> str:
    if result.error_kind and result.report is None and result.answer is None:
        lines = [f"Status: {result.error_kind}", "", result.error or ""]
        if result.approvals_needed:
            lines += ["", "To proceed, approve: " + ", ".join(result.approvals_needed)]
        return "\n".join(lines).rstrip()

    body = render_report(result.report) if result.report else render_answer(result.answer)
    lines = [body]
    if result.violations:
        lines += _bullets("POLICY VIOLATIONS", result.violations)
    lines += _bullets("Permission denials (blocked by EV's rules)", result.permission_denials)

    observed = result.observed_changes
    if result.kind == "task" and any(observed.values()):
        lines += _bullets("Observed on disk by EV",
                          [f"{k} {f}" for k in ("created", "modified", "deleted") for f in observed[k]])
    meta = f"{result.duration_s:.1f}s"
    if result.cost_usd is not None:
        meta += f", ${result.cost_usd:.3f}"
    lines += ["", f"({meta})"]
    return "\n".join(lines)
