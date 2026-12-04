"""Test harness for the coding subsystem, independent of EV's voice interface.

    python -m ev coding projects
    python -m ev coding discover
    python -m ev coding register <key> <path> [--type T] [--description D]
    python -m ev coding unregister <key>
    python -m ev coding select <key>
    python -m ev coding create <name> [--type T] [--description D] [--task "scaffold ..."]
    python -m ev coding status
    python -m ev coding task "<request>" [--project K] [--approve CATEGORY ...] [--json]
    python -m ev coding ask "<question>" [--project K] [--json]
    python -m ev coding policy
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

from ev.coding.registry import RegistryError
from ev.coding.render import render_projects, render_result
from ev.coding.service import CodingError, CodingService


def build_service() -> CodingService:
    return CodingService.default()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ev coding", description="EV coding-agent harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("projects", help="list registered projects")
    d = sub.add_parser("discover", help="register project-looking folders under the projects root")
    d.add_argument("root", nargs="?")

    r = sub.add_parser("register", help="register an existing directory")
    r.add_argument("key")
    r.add_argument("path")
    r.add_argument("--type", dest="ptype")
    r.add_argument("--description", default="")
    r.add_argument("--name")

    u = sub.add_parser("unregister", help="forget a project (files are not touched)")
    u.add_argument("key")

    s = sub.add_parser("select", help="select the active project")
    s.add_argument("name")

    c = sub.add_parser("create", help="create + register + select a new project")
    c.add_argument("name")
    c.add_argument("--type", dest="ptype", default="generic")
    c.add_argument("--description", default="")
    c.add_argument("--task", help="optionally have the agent scaffold it")
    c.add_argument("--approve", nargs="*", default=[])

    sub.add_parser("status", help="selected project, agent availability, last task")

    t = sub.add_parser("task", help="send a coding task to the agent")
    t.add_argument("text")
    t.add_argument("--project")
    t.add_argument("--approve", nargs="*", default=[], metavar="CATEGORY")
    t.add_argument("--json", action="store_true")

    a = sub.add_parser("ask", help="read-only question about the project")
    a.add_argument("text")
    a.add_argument("--project")
    a.add_argument("--json", action="store_true")

    sub.add_parser("policy", help="show permission categories")
    return p


def main(argv: list[str] | None = None, *, service_factory: Callable[[], CodingService] | None = None,
         out=print) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args, (service_factory or build_service)(), out)
    except (CodingError, RegistryError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _run(args, service: CodingService, out) -> int:
    cmd = args.cmd

    if cmd == "projects":
        sel = service.selected_project()
        out(render_projects(service.list_projects(), sel.key if sel else None))
    elif cmd == "discover":
        added = service.discover_projects(args.root)
        out(f"Registered {len(added)} project(s)." + ("\n" + render_projects(added) if added else ""))
    elif cmd == "register":
        p = service.register_project(args.key, args.path, name=args.name,
                                     project_type=args.ptype, description=args.description)
        out(f"Registered {p.key} [{p.type}] {p.path}")
    elif cmd == "unregister":
        service.unregister_project(args.key)
        out(f"Unregistered {args.key}")
    elif cmd == "select":
        p = service.select_project(args.name)
        out(f"Selected {p.key} [{p.type}] {p.path}")
    elif cmd == "create":
        project, result = service.create_project(args.name, project_type=args.ptype,
                                                 description=args.description,
                                                 bootstrap_task=args.task, approvals=args.approve)
        out(f"Created and selected {project.key} at {project.path}")
        if result is not None:
            out(render_result(result))
            return 0 if result.ok else 1
    elif cmd == "status":
        out(json.dumps(service.status(), indent=2))
    elif cmd == "task":
        result = service.run_task(args.text, project=args.project, approvals=args.approve)
        out(json.dumps(result.to_dict(include_raw=True), indent=2) if args.json else render_result(result))
        return 0 if result.ok else 1
    elif cmd == "ask":
        result = service.ask_question(args.text, project=args.project)
        out(json.dumps(result.to_dict(include_raw=True), indent=2) if args.json else render_result(result))
        return 0 if result.ok else 1
    elif cmd == "policy":
        for c in service.agent.policy.categories:
            out(f"{c.id:<14} {c.verdict:<9} {c.description}")
    return 0
