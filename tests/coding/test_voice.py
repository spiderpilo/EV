import pytest

from ev.coding.models import TaskResult
from ev.coding.voice import is_affirmative, spoken_failure


@pytest.mark.parametrize("text,expected", [
    ("yes", True), ("Yeah, go ahead.", True), ("do it", True), ("okay", True),
    ("no", False), ("yes, no, cancel that", False), ("don't do it", False), ("", False), ("what?", False),
])
def test_only_a_clear_yes_counts(text, expected):
    assert is_affirmative(text) is expected


@pytest.mark.parametrize("kind,words", [("blocked", "can't do that"), ("timeout", "too long"), ("cli_missing", "can't find")])
def test_failures_are_explained(kind, words):
    assert words in spoken_failure(TaskResult("task", "p", False, kind, "why"))
