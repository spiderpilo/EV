"""The minimal interface EV needs from any coding agent."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from ev.coding.models import EVReport, Project, TaskResult


class CodingAgent(ABC):
    name: str = "agent"

    @abstractmethod
    def run_task(
        self, project: Project, task: str, *, approvals: Iterable[str] = ()
    ) -> TaskResult:
        """Carry out a change request inside `project` and return a validated report."""

    @abstractmethod
    def ask_question(
        self,
        project: Project,
        question: str,
        *,
        prior: EVReport | None = None,
        resume_session: str | None = None,
    ) -> TaskResult:
        """Answer a question about the project WITHOUT modifying anything."""
