import json

import pytest

from ev.coding.schema import (
    ResponseValidationError, extract_payload, parse_answer, parse_report,
)

from .conftest import valid_answer, valid_report


def test_parse_valid_report():
    r = parse_report(valid_report())
    assert r.status == "success"
    assert r.reported_changes == ["demo.py"]
    assert r.implementation_details[0].symbols == ["demo"]
    assert r.commands_run[0].exit_code == 0
    assert r.tests.status == "passed"
    assert r.architectural_decisions[0].alternatives == ["a package"]


def test_optional_sections_default():
    data = valid_report()
    for k in ("checks", "assumptions", "risks"):
        data.pop(k)
    r = parse_report(data)
    assert r.checks == [] and r.assumptions == [] and r.risks == []


@pytest.mark.parametrize("mutate,fragment", [
    (lambda d: d.pop("summary"), "summary"),
    (lambda d: d.update(summary="  "), "must not be empty"),
    (lambda d: d.update(status="great"), "status"),
    (lambda d: d.pop("tests"), "tests"),
    (lambda d: d.update(tests={"status": "maybe"}), "tests.status"),
    (lambda d: d.update(files_created="demo.py"), "array"),
    (lambda d: d.update(files_created=[1, 2]), "strings"),
    (lambda d: d.update(implementation_details=["oops"]), "object"),
    (lambda d: d.update(implementation_details=[{"file": "a"}]), "description"),
    (lambda d: d.update(commands_run=[{"purpose": "x"}]), "command"),
])
def test_invalid_reports(mutate, fragment):
    data = valid_report()
    mutate(data)
    with pytest.raises(ResponseValidationError, match=fragment):
        parse_report(data)


def test_report_must_be_object():
    with pytest.raises(ResponseValidationError):
        parse_report(["not", "an", "object"])


def test_exit_code_tolerates_null():
    data = valid_report(commands_run=[{"command": "ls", "exit_code": None}])
    assert parse_report(data).commands_run[0].exit_code is None


def test_parse_answer():
    a = parse_answer(valid_answer())
    assert a.answer.startswith("FastAPI") and a.relevant_files == ["app/main.py"]
    with pytest.raises(ResponseValidationError):
        parse_answer({"reasoning": "no answer"})


def test_extract_prefers_structured_output():
    assert extract_payload({"structured_output": {"a": 1}, "result": "ignored"}) == {"a": 1}


def test_extract_from_fenced_result():
    payload = {"status": "success"}
    text = "```json\n" + json.dumps(payload) + "\n```"
    assert extract_payload({"result": text}) == payload


def test_extract_from_prose_wrapped_result():
    text = 'Here is my report: {"status": "success", "n": {"x": 1}} thanks!'
    assert extract_payload({"result": text}) == {"status": "success", "n": {"x": 1}}


@pytest.mark.parametrize("env", [
    {}, {"result": ""}, {"result": "just words"}, {"result": "{broken"}, {"result": "[1, 2]"},
])
def test_extract_failures(env):
    with pytest.raises(ResponseValidationError):
        extract_payload(env)
