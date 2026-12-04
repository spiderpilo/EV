import pytest

from ev.terminal import TerminalChat, has_local_display


class Logger:
    def __init__(self): self.entries = []
    def log(self, user, assistant): self.entries.append((user, assistant))


class Agent:
    def __init__(self, chat, *replies): self.chat, self.replies, self.resets = chat, list(replies), 0
    def reset(self): self.resets += 1

    def respond(self, text):
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        self.chat._on_text(reply)
        return reply


def make(*replies, answers=()):
    answers, lines = iter(answers), []
    chat = TerminalChat(object(), None, Logger(), ask=lambda prompt: next(answers), out=lines.append, stream=lines.append)
    chat.agent = Agent(chat, *replies)
    return chat, lines


def test_reply_is_streamed_once_and_logged():
    chat, lines = make("hi there")
    chat.handle("hello")
    assert "".join(lines) == "EV: hi there\n" and chat._logger.entries == [("hello", "hi there")]


def test_commands():
    chat, lines = make()
    chat.handle("/clear")
    chat.handle("/wat")
    assert chat.agent.resets == 1 and "Unknown command" in lines[-1]
    assert chat.handle("exit") is False


def test_a_path_is_a_message_not_a_command():
    chat, _ = make("ok")
    chat.handle("/etc/hosts what is this")
    assert chat._logger.entries


def test_loop_survives_errors_and_ctrl_c():
    chat, lines = make(KeyboardInterrupt(), RuntimeError("boom"), "ok", answers=["one", "two", "three", "exit"])
    chat.run()
    assert any("stopped" in x for x in lines) and any("boom" in x for x in lines)
    assert chat._logger.entries == [("three", "ok")]


@pytest.mark.parametrize("answer,expected", [("y", True), ("yes", True), ("", False), ("n", False), ("no, yes", False)])
def test_confirm(answer, expected):
    chat, _ = make(answers=[answer])
    assert chat._confirm("Should I?") is expected


def test_ssh_is_never_a_local_display(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 1 5.6.7.8 22")
    assert not has_local_display()
