"""EV_RESPONSE / answer schemas and validation.

The schemas are sent to the Claude CLI via --json-schema, and the same shapes are
re-validated here because the agent's output is untrusted input.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from ev.coding.models import (
    Answer, CheckRecord, CommandRecord, Decision, EVReport, ImplementationDetail, Verification,
)

REPORT_STATUSES = ("success", "partial", "failed")
TEST_STATUSES = ("passed", "failed", "partial", "not_run")

_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": _STR}

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(REPORT_STATUSES)},
        "summary": _STR,
        "files_created": _STR_LIST,
        "files_modified": _STR_LIST,
        "files_deleted": _STR_LIST,
        "implementation_details": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": _STR,
                    "description": _STR,
                    "symbols": _STR_LIST,
                    "rationale": _STR,
                },
                "required": ["file", "description"],
            },
        },
        "commands_run": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"command": _STR, "purpose": _STR, "exit_code": {"type": "integer"}},
                "required": ["command"],
            },
        },
        "tests": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": list(TEST_STATUSES)},
                "details": _STR_LIST,
            },
            "required": ["status"],
        },
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": _STR, "status": _STR, "details": _STR},
                "required": ["name", "status"],
            },
        },
        "architectural_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"decision": _STR, "rationale": _STR, "alternatives": _STR_LIST},
                "required": ["decision"],
            },
        },
        "assumptions": _STR_LIST,
        "risks": _STR_LIST,
        "warnings": _STR_LIST,
        "errors": _STR_LIST,
        "recommended_next_steps": _STR_LIST,
    },
    "required": [
        "status", "summary", "files_created", "files_modified", "files_deleted",
        "implementation_details", "commands_run", "tests", "architectural_decisions",
        "warnings", "errors", "recommended_next_steps",
    ],
}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": _STR,
        "relevant_files": _STR_LIST,
        "relevant_symbols": _STR_LIST,
        "reasoning": _STR,
        "tradeoffs": _STR_LIST,
        "alternatives": _STR_LIST,
        "caveats": _STR_LIST,
    },
    "required": ["answer", "relevant_files", "relevant_symbols", "reasoning"],
}


class ResponseValidationError(ValueError):
    """The agent's output could not be turned into a valid report/answer."""


# --------------------------------------------------------------------------- #
#  Field helpers                                                               #
# --------------------------------------------------------------------------- #

def _need_dict(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise ResponseValidationError(f"{where} must be an object")
    return value


def _str(d: dict, key: str, *, required: bool = False, where: str = "") -> str:
    value = d.get(key)
    label = f"{where}{key}"
    if value is None:
        if required:
            raise ResponseValidationError(f"missing required field '{label}'")
        return ""
    if not isinstance(value, str):
        raise ResponseValidationError(f"field '{label}' must be a string")
    if required and not value.strip():
        raise ResponseValidationError(f"field '{label}' must not be empty")
    return value


def _list(d: dict, key: str, where: str = "") -> list:
    value = d.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ResponseValidationError(f"field '{where}{key}' must be an array")
    return value


def _str_list(d: dict, key: str, where: str = "") -> list[str]:
    items = _list(d, key, where)
    for item in items:
        if not isinstance(item, str):
            raise ResponseValidationError(f"field '{where}{key}' must contain only strings")
    return list(items)


def _objs(d: dict, key: str, parse: Callable[[dict], Any]) -> list:
    return [parse(_need_dict(item, f"'{key}' entry")) for item in _list(d, key)]


def _exit_code(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


# --------------------------------------------------------------------------- #
#  Public API                                                                  #
# --------------------------------------------------------------------------- #

def parse_report(data: Any) -> EVReport:
    d = _need_dict(data, "EV_RESPONSE")

    status = _str(d, "status", required=True)
    if status not in REPORT_STATUSES:
        raise ResponseValidationError(
            f"field 'status' must be one of {list(REPORT_STATUSES)}, got {status!r}"
        )

    tests_raw = d.get("tests")
    if tests_raw is None:
        raise ResponseValidationError("missing required field 'tests'")
    tests_d = _need_dict(tests_raw, "'tests'")
    tests_status = _str(tests_d, "status", required=True, where="tests.")
    if tests_status not in TEST_STATUSES:
        raise ResponseValidationError(
            f"field 'tests.status' must be one of {list(TEST_STATUSES)}, got {tests_status!r}"
        )

    return EVReport(
        status=status,
        summary=_str(d, "summary", required=True),
        files_created=_str_list(d, "files_created"),
        files_modified=_str_list(d, "files_modified"),
        files_deleted=_str_list(d, "files_deleted"),
        implementation_details=_objs(d, "implementation_details", lambda x: ImplementationDetail(
            file=_str(x, "file", required=True, where="implementation_details[]."),
            description=_str(x, "description", required=True, where="implementation_details[]."),
            symbols=_str_list(x, "symbols", "implementation_details[]."),
            rationale=_str(x, "rationale"),
        )),
        commands_run=_objs(d, "commands_run", lambda x: CommandRecord(
            command=_str(x, "command", required=True, where="commands_run[]."),
            purpose=_str(x, "purpose"),
            exit_code=_exit_code(x.get("exit_code")),
        )),
        tests=Verification(status=tests_status, details=_str_list(tests_d, "details", "tests.")),
        checks=_objs(d, "checks", lambda x: CheckRecord(
            name=_str(x, "name", required=True, where="checks[]."),
            status=_str(x, "status", required=True, where="checks[]."),
            details=_str(x, "details"),
        )),
        architectural_decisions=_objs(d, "architectural_decisions", lambda x: Decision(
            decision=_str(x, "decision", required=True, where="architectural_decisions[]."),
            rationale=_str(x, "rationale"),
            alternatives=_str_list(x, "alternatives", "architectural_decisions[]."),
        )),
        assumptions=_str_list(d, "assumptions"),
        risks=_str_list(d, "risks"),
        warnings=_str_list(d, "warnings"),
        errors=_str_list(d, "errors"),
        recommended_next_steps=_str_list(d, "recommended_next_steps"),
    )


def parse_answer(data: Any) -> Answer:
    d = _need_dict(data, "answer payload")
    return Answer(
        answer=_str(d, "answer", required=True),
        relevant_files=_str_list(d, "relevant_files"),
        relevant_symbols=_str_list(d, "relevant_symbols"),
        reasoning=_str(d, "reasoning"),
        tradeoffs=_str_list(d, "tradeoffs"),
        alternatives=_str_list(d, "alternatives"),
        caveats=_str_list(d, "caveats"),
    )


def extract_payload(envelope: dict) -> dict:
    """Pull the agent's JSON payload out of a `claude -p --output-format json` envelope.

    Prefers the CLI's schema-validated `structured_output`; falls back to parsing the
    free-text `result` (which may be wrapped in a code fence or surrounded by prose).
    """
    structured = envelope.get("structured_output")
    if isinstance(structured, dict):
        return structured

    text = envelope.get("result")
    if isinstance(text, str) and text.strip():
        return _json_object_from_text(text)
    raise ResponseValidationError("agent returned neither structured output nor result text")


def _json_object_from_text(text: str) -> dict:
    stripped = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.S)
    if fence:
        stripped = fence.group(1)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start < 0:
            raise ResponseValidationError("agent output contains no JSON object") from None
        try:
            value, _ = json.JSONDecoder().raw_decode(stripped[start:])
        except json.JSONDecodeError as e:
            raise ResponseValidationError(f"agent output is not valid JSON: {e}") from None
    if not isinstance(value, dict):
        raise ResponseValidationError("agent output JSON is not an object")
    return value
