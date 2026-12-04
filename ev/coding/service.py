"""CodingService — the single object EV talks to.

Orchestrates: project registry -> permission policy -> coding agent -> activity log.
EV keeps ownership of conversation, intent and permissions; the agent only does the work.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ev.coding.activity_log import ActivityLog
from ev.coding.agent import CodingAgent
from ev.coding.models import EVReport, Project, TaskResult
from ev.coding.registry import ProjectRegistry, RegistryError
from ev.coding.schema import ResponseValidationError, parse_report


class CodingError(Exception):
    """A request could not even be dispatched (e.g. no project selected)."""


class CodingService:
    def __init__(
        self,
        registry: ProjectRegistry,
        agent: CodingAgent,
        activity_log: ActivityLog,
        results_dir: str | Path,
    ):
        self.registry = registry
        self.agent = agent
        self.log = activity_log
        self._results_dir = Path(results_dir)

    @classmethod
    def default(cls) -> "CodingService":
        from ev import config
        from ev.coding.claude_agent import ClaudeCodingAgent

        data = config.CODING_DATA_DIR
        agent = ClaudeCodingAgent(
            binary=config.CODING_CLAUDE_BIN,
            model=config.CODING_CLAUDE_MODEL,
            task_timeout=config.CODING_TASK_TIMEOUT_SEC,
            question_timeout=config.CODING_QUESTION_TIMEOUT_SEC,
            max_budget_usd=config.CODING_MAX_BUDGET_USD,
        )
        return cls(
            ProjectRegistry(data / "projects.json", config.CODING_PROJECTS_ROOT),
            agent, ActivityLog(data / "logs"), data / "last_results",
        )

    # ------------------------------------------------------------------ #
    #  coding.list_projects / select_project / create_project              #
    # ------------------------------------------------------------------ #

    def list_projects(self) -> list[Project]:
        return self.registry.list_projects()

    def selected_project(self) -> Project | None:
        return self.registry.selected_project()

    def selected_project_or_none(self) -> Project | None:
        """Like selected_project, but a project whose folder has gone counts as none selected."""
        try:
            return self.registry.selected_project()
        except RegistryError:
            return None

    def select_project(self, name: str) -> Project:
        return self.registry.select_project(name)

    def register_project(self, key: str, path: str, **kwargs) -> Project:
        return self.registry.register_project(key, path, **kwargs)

    def unregister_project(self, key: str) -> None:
        self.registry.unregister_project(key)
        (self._results_dir / f"{key}.json").unlink(missing_ok=True)

    def discover_projects(self, root: str | None = None) -> list[Project]:
        return self.registry.discover(root)

    def create_project(
        self,
        name: str,
        *,
        project_type: str = "generic",
        description: str = "",
        bootstrap_task: str | None = None,
        approvals: Iterable[str] = (),
        root: str | Path | None = None,
    ) -> tuple[Project, TaskResult | None]:
        """Create + select a project; optionally have the agent scaffold it."""
        project = self.registry.create_project(name, project_type=project_type, description=description, root=root)
        result = self.run_task(bootstrap_task, project=project.key, approvals=approvals) if bootstrap_task else None
        return project, result

    # ------------------------------------------------------------------ #
    #  coding.run_task / ask_question                                      #
    # ------------------------------------------------------------------ #

    def run_task(self, task: str, *, project: str | None = None,
                 approvals: Iterable[str] = ()) -> TaskResult:
        if not task or not task.strip():
            raise CodingError("Task description is empty")
        proj = self._resolve(project)
        result = self.agent.run_task(proj, task, approvals=approvals)
        if result.ok and result.report is not None:
            self._save_last(proj.key, result)
            self.registry.set_session(proj.key, result.session_id)
        self.log.record(result, task)
        if result.error_kind == "malformed":
            self.log.save_raw(result)
        return result

    def ask_question(self, question: str, *, project: str | None = None) -> TaskResult:
        if not question or not question.strip():
            raise CodingError("Question is empty")
        proj = self._resolve(project)
        session = self.registry.get_session(proj.key)
        prior = self._load_last_report(proj.key)
        result = self.agent.ask_question(proj, question, prior=prior, resume_session=session)
        self.log.record(result, question, resumed=bool(session))
        if result.error_kind == "malformed":
            self.log.save_raw(result)
        return result

    # ------------------------------------------------------------------ #
    #  coding.status                                                       #
    # ------------------------------------------------------------------ #

    def status(self) -> dict:
        import shutil

        selected = self.registry.selected_project()
        last = self._load_last_result(selected.key) if selected else None
        binary = getattr(self.agent, "_binary", None)
        return {
            "agent": self.agent.name,
            "cli_found": bool(binary and shutil.which(binary)),
            "selected_project": selected.to_dict() if selected else None,
            "project_count": len(self.registry.list_projects()),
            "last_task": {
                "status": last["report"]["status"],
                "summary": last["report"]["summary"],
                "files_changed": sorted({*last["report"]["files_created"],
                                         *last["report"]["files_modified"],
                                         *last["report"]["files_deleted"]}),
            } if last and last.get("report") else None,
            "log_file": str(self.log.path),
        }

    def last_report(self, project: str | None = None) -> EVReport | None:
        return self._load_last_report(self._resolve(project).key)

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _resolve(self, project: str | None) -> Project:
        try:
            if project:
                return self.registry.get_project(project)
            selected = self.registry.selected_project()
        except RegistryError as e:
            raise CodingError(str(e)) from e
        if selected is None:
            raise CodingError("No project selected. Select one first (coding.select_project).")
        return selected

    def _save_last(self, key: str, result: TaskResult) -> None:
        self._results_dir.mkdir(parents=True, exist_ok=True)
        (self._results_dir / f"{key}.json").write_text(json.dumps(result.to_dict(), indent=2))

    def _load_last_result(self, key: str) -> dict | None:
        try:
            return json.loads((self._results_dir / f"{key}.json").read_text())
        except (OSError, ValueError):
            return None

    def _load_last_report(self, key: str) -> EVReport | None:
        data = self._load_last_result(key)
        if not data or not data.get("report"):
            return None
        try:
            return parse_report(data["report"])
        except ResponseValidationError:
            return None
