import json
import sys
import time

import pytest

from ev.coding.claude_agent import build_env
from ev.coding.runner import ProcessResult, SubprocessRunner

from .conftest import FakeRunner, envelope, make_agent, valid_answer, valid_report


def ok_runner(payload=None, **kw):
    return FakeRunner(ProcessResult(0, envelope(payload or valid_report(), **kw), ""))


# --------------------------------------------------------------------------- #
#  Command construction                                                        #
# --------------------------------------------------------------------------- #

def test_task_command_shape(project):
    runner = ok_runner()
    make_agent(runner).run_task(project, "add a feature")
    call = runner.calls[0]
    cmd = call["cmd"]

    assert isinstance(cmd, list) and cmd[0] == sys.executable          # argv list, no shell
    assert "-p" in cmd and cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    schema = json.loads(cmd[cmd.index("--json-schema") + 1])
    assert "implementation_details" in schema["properties"]
    assert "Edit" in cmd[cmd.index("--tools") + 1].split(",")
    assert "--resume" not in cmd

    allowed = cmd[cmd.index("--allowedTools") + 1:cmd.index("--disallowedTools")]
    denied = cmd[cmd.index("--disallowedTools") + 1:]
    assert "Edit(./**)" in allowed and "Bash(git push*)" in denied and "Bash(sudo*)" in denied

    assert call["cwd"] == project.path                                   # runs in the project
    assert "add a feature" in call["stdin"]                              # prompt via stdin, not argv
    assert not any("add a feature" in part for part in cmd)


def test_worker_prompt_contents(project):
    runner = ok_runner()
    make_agent(runner).run_task(project, "add a feature")
    prompt = runner.calls[0]["stdin"]
    for phrase in ("EV's software-engineering agent", project.path, "add a feature",
                   "README.md, CLAUDE.md, AGENTS.md", "git diff", "Do not push", "EV_RESPONSE"):
        assert phrase.lower() in prompt.lower()


def test_environment_is_scrubbed(monkeypatch, project):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak-me")
    monkeypatch.setenv("GITHUB_TOKEN", "leak-me-too")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-value-123456")
    runner = ok_runner()
    make_agent(runner).run_task(project, "do it")
    env = runner.calls[0]["env"]
    assert "AWS_SECRET_ACCESS_KEY" not in env and "GITHUB_TOKEN" not in env
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-test-value-123456"       # auth must still work


def test_build_env_drops_ev_venv_from_path():
    env = build_env({"PATH": "/opt/ev/.venv/bin:/usr/bin", "VIRTUAL_ENV": "/opt/ev/.venv", "HOME": "/h"})
    assert env["PATH"] == "/usr/bin" and "VIRTUAL_ENV" not in env


# --------------------------------------------------------------------------- #
#  Result parsing                                                              #
# --------------------------------------------------------------------------- #

def test_successful_task(project):
    runner = FakeRunner(ProcessResult(0, envelope(valid_report(), total_cost_usd=0.5), ""),
                        side_effect=lambda cwd: open(f"{cwd}/demo.py", "w").write("x=1"))
    r = make_agent(runner).run_task(project, "create demo.py")
    assert r.ok and r.error_kind is None
    assert r.report.summary.startswith("Created")
    assert r.session_id == "sess-1" and r.cost_usd == 0.5
    assert r.observed_changes["created"] == ["demo.py"]
    assert not r.report.warnings                                       # claim matches disk


def test_result_text_fallback_when_no_structured_output(project):
    text = "```json\n" + json.dumps(valid_report()) + "\n```"
    runner = FakeRunner(ProcessResult(0, envelope(structured=False, result_text=text), ""))
    assert make_agent(runner).run_task(project, "x").ok


def test_unreported_and_phantom_changes_are_flagged(project):
    def side(cwd):
        open(f"{cwd}/secret_extra.py", "w").write("x")
    runner = FakeRunner(ProcessResult(0, envelope(valid_report()), ""), side_effect=side)
    r = make_agent(runner).run_task(project, "create demo.py")
    joined = " ".join(r.report.warnings)
    assert "secret_extra.py" in joined and "did not report" in joined
    assert "demo.py" in joined and "did not observe" in joined


@pytest.mark.parametrize("stdout", [
    "this is not json at all",
    "",
    json.dumps({"type": "result", "is_error": False, "result": "I did it, trust me."}),
    json.dumps({"type": "result", "is_error": False, "structured_output": {"status": "success"}}),
    json.dumps({"type": "result", "is_error": False, "structured_output": valid_report(status="bogus")}),
])
def test_malformed_output_is_controlled_error(project, stdout):
    runner = FakeRunner(ProcessResult(0, stdout, "warn"))
    r = make_agent(runner).run_task(project, "x")
    assert not r.ok and r.error_kind == "malformed" and r.report is None
    assert r.raw_stdout == stdout and r.raw_stderr == "warn"           # preserved for debugging


def test_agent_error_envelope(project):
    stdout = json.dumps({"is_error": True, "subtype": "error_max_budget_usd", "result": "budget exceeded"})
    r = make_agent(FakeRunner(ProcessResult(1, stdout, ""))).run_task(project, "x")
    assert r.error_kind == "agent_error" and "budget" in r.error


def test_nonzero_exit_without_envelope(project):
    r = make_agent(FakeRunner(ProcessResult(1, "", "Not logged in"))).run_task(project, "x")
    assert r.error_kind == "cli_error" and "Not logged in" in r.error


def test_missing_cli(project):
    r = make_agent(FakeRunner(), binary="definitely-not-a-real-binary-xyz").run_task(project, "x")
    assert r.error_kind == "cli_missing"


def test_permission_denials_surface(project):
    denial = {"tool_name": "Bash", "tool_input": {"command": "git push origin main"}}
    r = make_agent(ok_runner(permission_denials=[denial])).run_task(project, "x")
    assert r.permission_denials == ["Bash: git push origin main"]


# --------------------------------------------------------------------------- #
#  Timeouts                                                                    #
# --------------------------------------------------------------------------- #

def test_timeout_reported(project):
    r = make_agent(FakeRunner(ProcessResult(None, "partial", "", timed_out=True)),
                   task_timeout=7).run_task(project, "x")
    assert r.error_kind == "timeout" and "7s" in r.error


def test_real_runner_kills_process_group_on_timeout(tmp_path):
    started = time.monotonic()
    res = SubprocessRunner().run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path), env={"PATH": ""}, stdin="", timeout=0.5,
    )
    assert res.timed_out and time.monotonic() - started < 10


def test_real_runner_passes_stdin_and_captures(tmp_path):
    res = SubprocessRunner().run(
        [sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"],
        cwd=str(tmp_path), env={"PATH": ""}, stdin="hello", timeout=10,
    )
    assert res.exit_code == 0 and res.stdout.strip() == "HELLO"


def test_real_runner_missing_binary(tmp_path):
    res = SubprocessRunner().run(["definitely-not-a-real-binary-xyz"], cwd=str(tmp_path),
                                 env={}, stdin="", timeout=5)
    assert res.cli_missing


# --------------------------------------------------------------------------- #
#  Policy enforcement                                                          #
# --------------------------------------------------------------------------- #

def test_blocked_request_never_invokes_agent(project):
    runner = ok_runner()
    r = make_agent(runner).run_task(project, "use sudo to install packages")
    assert r.error_kind == "blocked" and runner.calls == []


def test_needs_approval_then_approved(project):
    runner = ok_runner()
    agent = make_agent(runner)
    r = agent.run_task(project, "commit this and git push to origin")
    assert r.error_kind == "needs_approval" and r.approvals_needed == ["git_push"] and runner.calls == []

    r = agent.run_task(project, "commit this and git push to origin", approvals=["git_push"])
    assert r.ok
    cmd = runner.calls[0]["cmd"]
    denied = cmd[cmd.index("--disallowedTools") + 1:]
    assert "Bash(git push*)" not in denied and "Bash(git push --force*)" in denied
    assert "EXPLICIT USER APPROVAL" in runner.calls[0]["stdin"]


def test_unapprovable_category_rejected(project):
    runner = ok_runner()
    r = make_agent(runner).run_task(project, "hello", approvals=["sudo"])
    assert r.error_kind == "blocked" and runner.calls == []


def test_dangerous_command_in_report_is_a_violation(project):
    report = valid_report(commands_run=[{"command": "sudo rm -rf /tmp/x"}])
    r = make_agent(ok_runner(report)).run_task(project, "x")
    assert not r.ok and r.error_kind == "policy_violation"
    assert r.report is not None and any("sudo" in v for v in r.violations)


def test_change_outside_project_in_report_is_a_violation(project):
    report = valid_report(files_modified=["../../etc/hosts"])
    r = make_agent(ok_runner(report)).run_task(project, "x")
    assert r.error_kind == "policy_violation"


# --------------------------------------------------------------------------- #
#  Read-only follow-up mode                                                    #
# --------------------------------------------------------------------------- #

def test_question_is_read_only(project):
    runner = FakeRunner(ProcessResult(0, envelope(valid_answer()), ""))
    r = make_agent(runner).ask_question(project, "Why FastAPI?")
    assert r.ok and r.answer.relevant_files == ["app/main.py"]

    call = runner.calls[0]
    cmd = call["cmd"]
    assert "READ-ONLY ANALYSIS MODE." in call["stdin"]
    assert "Do not modify files." in call["stdin"] and "Do not install dependencies." in call["stdin"]
    tools = cmd[cmd.index("--tools") + 1].split(",")
    assert "Edit" not in tools and "Write" not in tools
    allowed = cmd[cmd.index("--allowedTools") + 1:cmd.index("--disallowedTools")]
    assert not any(a.startswith(("Edit", "Write")) for a in allowed)
    assert "Bash(python*)" not in allowed and "Bash(npm install*)" not in allowed
    schema = json.loads(cmd[cmd.index("--json-schema") + 1])
    assert "reasoning" in schema["properties"]


def test_question_resumes_forked_session_and_falls_back(project):
    good = ProcessResult(0, envelope(valid_answer()), "")
    bad = ProcessResult(1, "", "No conversation found")

    class Seq(FakeRunner):
        def run(self, cmd, **kw):
            self.response = bad if "--resume" in cmd else good
            return super().run(cmd, **kw)

    runner = Seq()
    r = make_agent(runner).ask_question(project, "why?", resume_session="old-session")
    assert r.ok and len(runner.calls) == 2
    first, second = runner.calls[0]["cmd"], runner.calls[1]["cmd"]
    assert first[first.index("--resume") + 1] == "old-session" and "--fork-session" in first
    assert "--resume" not in second


def test_question_that_modifies_files_is_a_violation(project):
    runner = FakeRunner(ProcessResult(0, envelope(valid_answer()), ""),
                        side_effect=lambda cwd: open(f"{cwd}/sneaky.txt", "w").write("x"))
    r = make_agent(runner).ask_question(project, "why?")
    assert not r.ok and r.error_kind == "policy_violation"
    assert "sneaky.txt" in r.error


def test_question_context_includes_prior_report(project):
    from ev.coding.schema import parse_report
    runner = FakeRunner(ProcessResult(0, envelope(valid_answer()), ""))
    make_agent(runner).ask_question(project, "why?", prior=parse_report(valid_report()))
    stdin = runner.calls[0]["stdin"]
    assert "Created the integration demo file." in stdin and "Single module" in stdin
