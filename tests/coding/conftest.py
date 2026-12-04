import json
import sys

import pytest

from ev.coding.activity_log import ActivityLog
from ev.coding.claude_agent import ClaudeCodingAgent
from ev.coding.models import Project
from ev.coding.registry import ProjectRegistry
from ev.coding.runner import ProcessResult
from ev.coding.service import CodingService


def valid_report(**overrides) -> dict:
    data = {
        "status": "success",
        "summary": "Created the integration demo file.",
        "files_created": ["demo.py"],
        "files_modified": [],
        "files_deleted": [],
        "implementation_details": [{
            "file": "demo.py", "description": "Adds a demo function",
            "symbols": ["demo"], "rationale": "Shows the integration works",
        }],
        "commands_run": [{"command": "python demo.py", "purpose": "smoke test", "exit_code": 0}],
        "tests": {"status": "passed", "details": ["python demo.py exited 0"]},
        "checks": [{"name": "ruff", "status": "passed", "details": ""}],
        "architectural_decisions": [{
            "decision": "Single module", "rationale": "Tiny scope", "alternatives": ["a package"],
        }],
        "assumptions": [], "risks": [], "warnings": [], "errors": [],
        "recommended_next_steps": ["Add unit tests"],
    }
    data.update(overrides)
    return data


def valid_answer(**overrides) -> dict:
    data = {
        "answer": "FastAPI was chosen for async support.",
        "relevant_files": ["app/main.py"],
        "relevant_symbols": ["app.main.create_app"],
        "reasoning": "Async + typed request models.",
        "tradeoffs": ["heavier than Flask"],
        "alternatives": ["Flask"],
        "caveats": [],
    }
    data.update(overrides)
    return data


def envelope(payload=None, *, structured=True, result_text=None, **extra) -> str:
    env = {"type": "result", "is_error": False, "session_id": "sess-1",
           "total_cost_usd": 0.01, "permission_denials": []}
    if payload is not None and structured:
        env["structured_output"] = payload
    env["result"] = result_text if result_text is not None else (json.dumps(payload) if payload else "")
    env.update(extra)
    return json.dumps(env)


class FakeRunner:
    """Stands in for the real subprocess; records every invocation."""

    def __init__(self, response=None, side_effect=None):
        self.response = response
        self.side_effect = side_effect
        self.calls: list[dict] = []

    def run(self, cmd, *, cwd, env, stdin, timeout):
        self.calls.append({"cmd": cmd, "cwd": cwd, "env": env, "stdin": stdin, "timeout": timeout})
        if self.side_effect:
            self.side_effect(cwd)
        return self.response if self.response is not None else ProcessResult(0, "", "")


@pytest.fixture
def project_dir(tmp_path):
    d = tmp_path / "work" / "demo"
    d.mkdir(parents=True)
    (d / "README.md").write_text("# demo\n")
    return d


@pytest.fixture
def registry(tmp_path):
    return ProjectRegistry(tmp_path / "data" / "projects.json", projects_root=tmp_path / "projects")


@pytest.fixture
def project(project_dir):
    return Project(key="demo", name="Demo", path=str(project_dir), type="python", description="d")


def make_agent(runner, **kwargs) -> ClaudeCodingAgent:
    # An absolute binary path skips the PATH lookup, so tests never need a real CLI.
    return ClaudeCodingAgent(binary=kwargs.pop("binary", sys.executable), runner=runner, **kwargs)


@pytest.fixture
def make_service(tmp_path, registry):
    def _make(runner, **agent_kwargs) -> CodingService:
        return CodingService(
            registry, make_agent(runner, **agent_kwargs),
            ActivityLog(tmp_path / "data" / "logs"), tmp_path / "data" / "last_results",
        )
    return _make
