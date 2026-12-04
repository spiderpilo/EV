import json

import pytest

from ev.coding.activity_log import ActivityLog, redact, redact_obj
from ev.coding.runner import ProcessResult

from .conftest import FakeRunner, envelope, valid_answer, valid_report


@pytest.mark.parametrize("secret,text", [
    ("sk-ant-api03-abcdefghijklmnop", "key is sk-ant-api03-abcdefghijklmnop ok"),
    ("ghp_" + "a" * 30, "token ghp_" + "a" * 30),
    ("AKIAABCDEFGHIJKLMNOP", "aws AKIAABCDEFGHIJKLMNOP"),
    ("hunter2hunter2", "DB_PASSWORD=hunter2hunter2"),
    ("supersecretvalue", "export API_KEY='supersecretvalue'"),
    ("abc123tokenvalue", "Authorization: Bearer abc123tokenvalue"),
    ("abcdefghijklmnop", "curl -H 'Bearer abcdefghijklmnop'"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefghijk", "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefghijk"),
    ("MIIEvQIBADANBgkq", "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkq\n-----END PRIVATE KEY-----"),
])
def test_redact_secrets(secret, text):
    cleaned = redact(text)
    assert secret not in cleaned and "REDACTED" in cleaned


def test_redact_leaves_ordinary_text():
    text = "Added tokenizer module; ran pytest -q; 3 passed"
    assert redact(text) == text


def test_redact_obj_recurses():
    obj = {"a": ["TOKEN=abcdef123456"], "b": {"c": "sk-abcdefghijklmnop"}, "n": 5}
    out = json.dumps(redact_obj(obj))
    assert "abcdef123456" not in out and "sk-abcdefghijklmnop" not in out and out.count("5") >= 1


def test_run_is_logged_readably_and_redacted(make_service, registry, project_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-envvalue-1234567890")
    report = valid_report(summary="Set API_KEY=topsecretvalue1 in config")
    runner = FakeRunner(ProcessResult(0, envelope(report), ""))
    service = make_service(runner)
    registry.register_project("demo", project_dir)
    service.select_project("demo")

    service.run_task("create demo.py using token=abc123def456 for auth")

    raw = (tmp_path / "data" / "logs" / "coding_agent.jsonl").read_text()
    entry = json.loads(raw.splitlines()[0])
    assert entry["project"] == "demo" and entry["ok"] is True and entry["kind"] == "task"
    assert entry["files_reported"] == ["demo.py"] and entry["tests"] == "passed"
    assert entry["duration_s"] >= 0 and "timestamp" in entry
    for leaked in ("abc123def456", "topsecretvalue1", "sk-ant-envvalue-1234567890"):
        assert leaked not in raw


def test_malformed_output_saved_redacted_for_debugging(make_service, registry, project_dir, tmp_path):
    runner = FakeRunner(ProcessResult(0, "garbage with API_KEY=leakyvalue999", "err"))
    service = make_service(runner)
    registry.register_project("demo", project_dir)
    service.select_project("demo")
    result = service.run_task("do a thing")
    assert result.error_kind == "malformed"
    raw_files = list((tmp_path / "data" / "logs" / "raw").glob("*.txt"))
    assert len(raw_files) == 1
    text = raw_files[0].read_text()
    assert "garbage" in text and "leakyvalue999" not in text


def test_question_logged(make_service, registry, project_dir, tmp_path):
    service = make_service(FakeRunner(ProcessResult(0, envelope(valid_answer()), "")))
    registry.register_project("demo", project_dir)
    service.select_project("demo")
    service.ask_question("why?")
    entry = json.loads((tmp_path / "data" / "logs" / "coding_agent.jsonl").read_text().splitlines()[0])
    assert entry["kind"] == "question" and entry["ok"] is True


def test_log_appends(tmp_path):
    log = ActivityLog(tmp_path)
    log.log({"a": 1})
    log.log({"a": 2})
    assert len(log.path.read_text().splitlines()) == 2
