"""MANUAL integration test — drives the REAL locally installed `claude` CLI.

Skipped unless you opt in, because it spends real tokens (typically a few cents) and
takes a minute or two:

    EV_CODING_INTEGRATION=1 .venv/bin/python -m pytest tests/coding/test_integration_manual.py -s

It works in a throwaway git project under pytest's tmp dir (NOT in the EV repo), so it is
safe to run anywhere. What it proves end to end:

    EV service -> ClaudeCodingAgent -> real claude CLI -> files on disk
        -> schema-validated EV_RESPONSE -> read-only follow-up (resumed, forked session)

Requires `claude` on PATH and already authenticated (`claude` once, interactively).
"""
import os
import shutil
import subprocess

import pytest

from ev.coding.activity_log import ActivityLog
from ev.coding.claude_agent import ClaudeCodingAgent
from ev.coding.registry import ProjectRegistry
from ev.coding.render import render_result
from ev.coding.service import CodingService

pytestmark = pytest.mark.skipif(
    os.environ.get("EV_CODING_INTEGRATION") != "1" or shutil.which("claude") is None,
    reason="manual test: set EV_CODING_INTEGRATION=1 and have `claude` installed",
)


def test_real_claude_task_and_readonly_followup(tmp_path):
    data = tmp_path / "data"
    service = CodingService(
        ProjectRegistry(data / "projects.json", tmp_path / "projects"),
        ClaudeCodingAgent(max_budget_usd=2.0),
        ActivityLog(data / "logs"), data / "last_results",
    )
    project, _ = service.create_project("integration-demo", project_type="python",
                                        description="throwaway project for the EV coding-agent test")
    subprocess.run(["git", "-C", project.path, "add", "-A"], check=False)

    # 1. A real task.
    task = service.run_task(
        "Create a file named demo_integration.py containing a function add(a, b) that returns "
        "a + b, plus a __main__ block that asserts add(2, 3) == 5. Run it to verify."
    )
    print("\n" + render_result(task))
    assert task.ok, task.error
    assert task.report.status in ("success", "partial")
    assert "demo_integration.py" in task.observed_changes["created"]
    assert os.path.exists(os.path.join(project.path, "demo_integration.py"))
    assert task.report.commands_run, "expected the agent to report the commands it ran"

    # 2. A read-only follow-up must not touch the repo.
    before = sorted(os.listdir(project.path))
    answer = service.ask_question("Why did you implement it this way?")
    print("\n" + render_result(answer))
    assert answer.ok, answer.error
    assert answer.answer.answer.strip()
    assert sorted(os.listdir(project.path)) == before
    assert not any(answer.observed_changes.values())
