import json

import pytest

from ev.coding.runner import ProcessResult
from ev.codex import CodexError
from ev.image.generator import ImageGenerator


class FakeCodex:
    def __init__(self, result, on_run=lambda: None):
        self.result, self.on_run, self.call = result, on_run, None

    def run(self, cmd, **kwargs):
        self.call = (cmd, kwargs)
        self.on_run()
        return self.result


def events(*items):
    return ProcessResult(0, "\n".join(["not json", *map(json.dumps, items)]))


STARTED = {"type": "thread.started", "thread_id": "abc-123"}


def test_copies_the_image_from_this_session(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")

    def save():
        for session, data in (("abc-123", b"mine"), ("other", b"not mine")):
            folder = tmp_path / "codex" / "generated_images" / session
            folder.mkdir(parents=True)
            (folder / "x.png").write_bytes(data)

    codex = FakeCodex(events(STARTED), save)
    path = ImageGenerator(codex, tmp_path / "codex", tmp_path / "out").generate("draw a cat; $(rm x)")
    assert open(path, "rb").read() == b"mine"
    cmd, kwargs = codex.call
    assert "cat" not in " ".join(cmd) and kwargs["stdin"].endswith("draw a cat; $(rm x)")
    assert "ANTHROPIC_API_KEY" not in kwargs["env"]


@pytest.mark.parametrize("result,message", [
    (ProcessResult(None, cli_missing=True), "isn't installed"),
    (ProcessResult(None, timed_out=True), "too long"),
    (events(STARTED, {"type": "turn.failed", "error": {"message": "usage limit reached"}}), "usage limit"),
    (events({"type": "thread.started", "thread_id": "../../etc"}), "didn't produce"),
])
def test_failures_are_explained(tmp_path, result, message):
    with pytest.raises(CodexError, match=message):
        ImageGenerator(FakeCodex(result), tmp_path, tmp_path / "out").generate("draw a cat")
