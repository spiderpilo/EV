import pytest

from ev.coding import cli
from ev.coding.runner import ProcessResult
from ev.coding.service import CodingError
from ev.coding.tools import dispatch

from .conftest import FakeRunner, envelope, valid_answer, valid_report


@pytest.fixture
def service(make_service, registry, project_dir):
    svc = make_service(FakeRunner(ProcessResult(0, envelope(valid_report()), "")))
    registry.register_project("demo", project_dir)
    return svc


def test_task_requires_selected_project(service):
    with pytest.raises(CodingError, match="No project selected"):
        service.run_task("do it")


def test_task_selection_and_explicit_project(service):
    assert service.run_task("do it", project="demo").ok
    service.select_project("demo")
    assert service.run_task("do it again").ok


def test_unknown_project_and_empty_task(service):
    with pytest.raises(CodingError, match="Unknown project"):
        service.run_task("x", project="nope")
    service.select_project("demo")
    with pytest.raises(CodingError):
        service.run_task("   ")


def test_followup_resumes_session_with_prior_context(make_service, registry, project_dir):
    runner = FakeRunner(ProcessResult(0, envelope(valid_report()), ""))
    svc = make_service(runner)
    registry.register_project("demo", project_dir)
    svc.select_project("demo")

    svc.run_task("create demo.py")
    runner.response = ProcessResult(0, envelope(valid_answer()), "")
    r = svc.ask_question("why did you do it this way?")

    assert r.ok
    cmd, stdin = runner.calls[-1]["cmd"], runner.calls[-1]["stdin"]
    assert cmd[cmd.index("--resume") + 1] == "sess-1" and "--fork-session" in cmd
    assert "Created the integration demo file." in stdin
    assert svc.status()["last_task"]["summary"].startswith("Created")


def test_failed_task_does_not_overwrite_last_result(service):
    service.select_project("demo")
    service.run_task("first")
    service.agent._runner.response = ProcessResult(0, "junk", "")
    assert service.run_task("second").error_kind == "malformed"
    assert service.status()["last_task"]["summary"].startswith("Created")


def test_create_project_with_bootstrap(service, tmp_path):
    service.registry._projects_root = tmp_path / "projects"
    project, result = service.create_project("telemetry-dashboard", project_type="react",
                                             bootstrap_task="scaffold a react app")
    assert project.type == "react" and result.ok
    assert service.selected_project().key == "telemetry-dashboard"


def test_dispatch_table(service):
    assert dispatch(service, "coding.nope")["ok"] is False
    assert dispatch(service, "coding.list_projects")["projects"][0]["key"] == "demo"
    assert dispatch(service, "coding.select_project", project="demo")["ok"]
    out = dispatch(service, "coding.run_task", task="make demo.py")
    assert out["ok"] and "Status: success" in out["text"]
    assert dispatch(service, "coding.status")["selected_project"]["key"] == "demo"
    assert dispatch(service, "coding.select_project", project="ghost")["ok"] is False
    assert dispatch(service, "coding.run_task")["ok"] is False   # missing param -> controlled error


def test_cli_flow(service, project_dir, capsys):
    factory = lambda: service  # noqa: E731
    assert cli.main(["projects"], service_factory=factory) == 0
    assert cli.main(["select", "demo"], service_factory=factory) == 0
    assert cli.main(["task", "make demo.py"], service_factory=factory) == 0
    out = capsys.readouterr().out
    assert "Status: success" in out and "Files changed" in out and "created  demo.py" in out


def test_cli_reports_errors_with_nonzero_exit(service, capsys):
    assert cli.main(["task", "x"], service_factory=lambda: service) == 1     # nothing selected
    assert "No project selected" in capsys.readouterr().err
    service.select_project("demo")
    assert cli.main(["task", "sudo make me a sandwich"], service_factory=lambda: service) == 1
    assert "blocked" in capsys.readouterr().out


def test_cli_needs_approval_hint(service, capsys):
    service.select_project("demo")
    assert cli.main(["task", "git push to origin"], service_factory=lambda: service) == 1
    assert "git_push" in capsys.readouterr().out
    assert cli.main(["task", "git push to origin", "--approve", "git_push"],
                    service_factory=lambda: service) == 0
