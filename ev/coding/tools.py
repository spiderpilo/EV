"""EV-facing `coding.*` actions.

EV has no formal tool framework yet (it routes on prefix triggers and [CMD:] markers),
so this is a small name -> handler table that a future intent router can call:

    result = dispatch(service, "coding.run_task", task="add object tracking")

Every handler returns JSON-serialisable data as {"ok": bool, ...}; failures come back as
{"ok": False, "error": ...} rather than exceptions, so the caller can just speak them.
"""
from __future__ import annotations

from typing import Any, Callable

from ev.coding.registry import RegistryError
from ev.coding.render import render_result
from ev.coding.service import CodingError, CodingService


def _list_projects(s: CodingService, **_) -> dict:
    sel = s.selected_project()
    return {"ok": True, "selected": sel.key if sel else None,
            "projects": [p.to_dict() for p in s.list_projects()]}


def _select_project(s: CodingService, project: str, **_) -> dict:
    return {"ok": True, "project": s.select_project(project).to_dict()}


def _create_project(s: CodingService, name: str, project_type: str = "generic",
                    description: str = "", bootstrap_task: str | None = None,
                    approvals=(), **_) -> dict:
    project, result = s.create_project(name, project_type=project_type, description=description,
                                       bootstrap_task=bootstrap_task, approvals=approvals)
    out: dict[str, Any] = {"ok": True, "project": project.to_dict()}
    if result is not None:
        out["bootstrap"] = _result_payload(result)
    return out


def _result_payload(result) -> dict:
    return {"ok": result.ok, "result": result.to_dict(), "text": render_result(result)}


def _run_task(s: CodingService, task: str, project: str | None = None, approvals=(), **_) -> dict:
    return _result_payload(s.run_task(task, project=project, approvals=approvals))


def _ask_question(s: CodingService, question: str, project: str | None = None, **_) -> dict:
    return _result_payload(s.ask_question(question, project=project))


def _status(s: CodingService, **_) -> dict:
    return {"ok": True, **s.status()}


TOOLS: dict[str, Callable[..., dict]] = {
    "coding.list_projects": _list_projects,
    "coding.select_project": _select_project,
    "coding.create_project": _create_project,
    "coding.run_task": _run_task,
    "coding.ask_question": _ask_question,
    "coding.status": _status,
}


def dispatch(service: CodingService, action: str, **params: Any) -> dict:
    handler = TOOLS.get(action)
    if handler is None:
        return {"ok": False, "error": f"Unknown coding action: {action}"}
    try:
        return handler(service, **params)
    except (CodingError, RegistryError, TypeError) as e:
        return {"ok": False, "error": str(e)}
