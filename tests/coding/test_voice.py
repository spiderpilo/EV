import pytest

from ev.coding.runner import ProcessResult
from ev.coding.voice import CodingIntent, CodingVoice, is_affirmative, parse_coding_intent

from .conftest import FakeRunner, envelope, valid_answer, valid_report


# --------------------------------------------------------------------------- #
#  Parsing                                                                     #
# --------------------------------------------------------------------------- #

def test_create_with_task():
    i = parse_coding_intent("Create a new Python project called telemetry dashboard and add a login page.")
    assert i == CodingIntent("create", text="add a login page", name="telemetry-dashboard", project_type="python")


def test_create_without_task_or_type():
    i = parse_coding_intent("make a new folder called my app")
    assert (i.kind, i.name, i.project_type, i.text) == ("create", "my-app", "generic", "")


def test_users_real_utterances():
    # Taken from the conversation log: these previously fell through to the LLM.
    a = parse_coding_intent("I'd like to get started on a new project.")
    assert (a.kind, a.name) == ("create", "")
    b = parse_coding_intent("to get started on a new project. Can you make a new project in my documents called my website?")
    assert (b.kind, b.name, b.location) == ("create", "my-website", "documents")
    c = parse_coding_intent("I'd like to create a personal website using React")
    assert (c.kind, c.project_type, c.name) == ("create", "react", "")
    assert "personal website using React" in c.text        # whole request becomes the task


@pytest.mark.parametrize("text", [
    "how do I start a new project in react", "let's start working on my project",
    "what is a good app to build", "should I build a website", "create a file",
])
def test_creation_phrases_not_overmatched(text):
    assert parse_coding_intent(text) is None


def test_create_react_type():
    assert parse_coding_intent("create a react project named dash").project_type == "react"


@pytest.mark.parametrize("text,name,edit", [
    ("open the robot project", "robot", True),
    ("Select the drone project.", "drone", False),
    ("switch to the ev project", "ev", False),
])
def test_select(text, name, edit):
    i = parse_coding_intent(text)
    assert (i.kind, i.name, i.open_editor) == ("select", name, edit)


@pytest.mark.parametrize("text,kind,body", [
    ("Have Claude add object tracking", "task", "add object tracking"),
    ("tell claude to fix the failing tests.", "task", "fix the failing tests"),
    ("ask cloud to write a README", "task", "write a README"),          # Whisper mishearing
    ("can you get Claude to refactor the parser", "task", "refactor the parser"),
    ("ask Claude why it used FastAPI", "question", "why it used FastAPI"),
    ("what exactly did Claude change?", "question", "what exactly did Claude change"),
    ("why did Claude pick that library", "question", "why did Claude pick that library"),
])
def test_task_and_question(text, kind, body):
    i = parse_coding_intent(text)
    assert (i.kind, i.text) == (kind, body)


def test_followup_only_with_context():
    text = "Why did you implement it this way?"
    assert parse_coding_intent(text) is None
    assert parse_coding_intent(text, followup=True).kind == "question"
    assert parse_coding_intent("what did you change", followup=True).kind == "question"


@pytest.mark.parametrize("text", [
    "what is the weather", "draw a cat", "open my project", "introduce yourself",
    "why is the cloud slow", "create a file", "",
])
def test_ordinary_speech_not_hijacked(text):
    assert parse_coding_intent(text, followup=False) is None


def test_questions_naming_claude_are_about_the_project():
    assert parse_coding_intent("why did claude use fastapi").kind == "question"


@pytest.mark.parametrize("text,expected", [
    ("yes", True), ("Yeah, go ahead", True), ("approved", True), ("do it", True),
    ("no", False), ("no don't", False), ("yes no wait cancel", False), ("", False), ("hmm maybe", False),
])
def test_is_affirmative(text, expected):
    assert is_affirmative(text) is expected


# --------------------------------------------------------------------------- #
#  Handler                                                                     #
# --------------------------------------------------------------------------- #

@pytest.fixture
def voice_env(make_service, registry, project_dir):
    said, shown, opened, prompts = [], [], [], []
    runner = FakeRunner(ProcessResult(0, envelope(valid_report()), ""))
    service = make_service(runner)
    registry.register_project("robot", project_dir, name="Robot")

    def build(confirm=True):
        def _confirm(prompt):
            prompts.append(prompt)
            return confirm
        return CodingVoice(service, said.append, _confirm, shown.append, opened.append)

    return build, service, runner, said, shown, opened, prompts


def test_task_without_selected_project(voice_env):
    build, _, runner, said, *_ = voice_env
    build().handle(CodingIntent("task", text="add tracking"))
    assert "No project is selected" in said[0] and runner.calls == []


def test_select_by_spoken_name_and_open_editor(voice_env, project_dir):
    build, service, _, said, _, opened, _ = voice_env
    build().handle(CodingIntent("select", name="robot", open_editor=True))
    assert service.selected_project().key == "robot"
    assert opened == [str(project_dir.resolve())]
    assert "Selected Robot" in said[-1]


def test_select_fuzzy_and_unknown(voice_env):
    build, service, _, said, *_ = voice_env
    build().handle(CodingIntent("select", name="robbot"))
    assert service.selected_project().key == "robot"
    build().handle(CodingIntent("select", name="zzzzzz"))
    assert "couldn't find" in said[-1] and "robot" in said[-1]


def test_select_discovers_projects_on_first_use(make_service, registry, tmp_path):
    (tmp_path / "projects" / "drone" / ".git").mkdir(parents=True)     # not yet registered
    said = []
    voice = CodingVoice(make_service(FakeRunner()), said.append, lambda p: True, lambda s: None)
    voice.handle(CodingIntent("select", name="drone"))
    assert "Selected drone" in said[-1]


def test_task_speaks_progress_then_grounded_summary(voice_env):
    build, service, runner, said, shown, *_ = voice_env
    service.select_project("robot")
    voice = build()
    assert not voice.followup_active
    reply = voice.handle(CodingIntent("task", text="create demo.py"))

    assert "handing this to Claude in Robot" in said[0]
    assert reply == said[-1] and reply.startswith("Done.")
    assert "Created the integration demo file." in reply           # from the validated report
    assert "1 file created" in reply and "Tests passed." in reply
    assert any("Status: success" in s for s in shown)              # full report to terminal
    assert voice.followup_active


def test_approval_granted_reruns_with_approval(voice_env):
    build, service, runner, said, _, _, prompts = voice_env
    service.select_project("robot")
    build(confirm=True).handle(CodingIntent("task", text="commit and git push to origin"))
    assert "pushing commits" in prompts[0].lower() and len(runner.calls) == 1
    cmd = runner.calls[0]["cmd"]
    assert "Bash(git push*)" not in cmd[cmd.index("--disallowedTools") + 1:]
    assert any("Approved" in s for s in said)


def test_approval_declined_never_calls_claude(voice_env):
    build, service, runner, said, *_ = voice_env
    service.select_project("robot")
    build(confirm=False).handle(CodingIntent("task", text="commit and git push to origin"))
    assert runner.calls == [] and said[-1] == "Okay, cancelled."


def test_blocked_request_is_spoken_not_run(voice_env):
    build, service, runner, said, *_ = voice_env
    service.select_project("robot")
    build().handle(CodingIntent("task", text="use sudo to install stuff"))
    assert said[-1].startswith("I can't do that") and runner.calls == []


def test_failure_messages(voice_env):
    build, service, runner, said, *_ = voice_env
    service.select_project("robot")
    runner.response = ProcessResult(None, "", "", timed_out=True)
    build().handle(CodingIntent("task", text="big job"))
    assert "took too long" in said[-1]
    runner.response = ProcessResult(0, "not json", "")
    build().handle(CodingIntent("task", text="another"))
    assert "wasn't in the format" in said[-1]


def test_question_flow_uses_read_only_mode(voice_env):
    build, service, runner, said, *_ = voice_env
    service.select_project("robot")
    voice = build()
    voice.handle(CodingIntent("task", text="create demo.py"))
    runner.response = ProcessResult(0, envelope(valid_answer()), "")
    voice.handle(CodingIntent("question", text="why did you do it this way"))
    assert "FastAPI was chosen for async support." in said[-1]
    assert "READ-ONLY ANALYSIS MODE." in runner.calls[-1]["stdin"]


def test_create_flow_with_bootstrap_task(voice_env, registry, tmp_path):
    build, service, runner, said, *_ = voice_env
    registry._projects_root = tmp_path / "projects"
    build().handle(CodingIntent("create", name="telemetry-dashboard", project_type="react",
                                text="scaffold a react app"))
    assert service.selected_project().key == "telemetry-dashboard"
    assert said[0].startswith("Created the project") and len(runner.calls) == 1


def test_create_existing_name_is_spoken_error(voice_env, registry, tmp_path):
    build, _, _, said, *_ = voice_env
    registry._projects_root = tmp_path / "projects"
    (tmp_path / "projects" / "taken").mkdir(parents=True)
    build().handle(CodingIntent("create", name="taken"))
    assert "already exists" in said[-1]


def test_followup_window_expires(voice_env):
    build, service, *_ = voice_env
    service.select_project("robot")
    now = [1000.0]
    voice = CodingVoice(service, lambda s: None, lambda p: True, lambda s: None, clock=lambda: now[0])
    voice.handle(CodingIntent("task", text="create demo.py"))
    assert voice.followup_active
    now[0] += 901
    assert not voice.followup_active


# --------------------------------------------------------------------------- #
#  Conversational creation                                                     #
# --------------------------------------------------------------------------- #

def _dialogue(voice_env, answers, registry, tmp_path):
    build, service, runner, said, shown, opened, prompts = voice_env
    registry._projects_root = tmp_path / "projects"
    asked = []
    replies = iter(answers)

    def listen(prompt):
        asked.append(prompt)
        return next(replies)

    voice = CodingVoice(service, said.append, lambda p: True, shown.append, listen=listen)
    return voice, service, runner, said, asked


def test_asks_for_name_then_task(voice_env, registry, tmp_path):
    voice, service, runner, said, asked = _dialogue(
        voice_env, ["call it my website", "a personal website using React"], registry, tmp_path)
    voice.handle(parse_coding_intent("I'd like to get started on a new project."))
    assert asked[0].startswith("Sure. What should I call") and "What would you like Claude to build" in asked[1]
    assert service.selected_project().key == "my-website"
    assert "personal website using React" in runner.calls[0]["stdin"]


def test_whole_request_only_asks_for_name(voice_env, registry, tmp_path):
    voice, service, runner, said, asked = _dialogue(voice_env, ["portfolio"], registry, tmp_path)
    voice.handle(parse_coding_intent("I'd like to create a personal website using React"))
    assert len(asked) == 1 and service.selected_project().key == "portfolio"
    assert "personal website using React" in runner.calls[0]["stdin"]


@pytest.mark.parametrize("answers", [[""], ["never mind"], ["cancel"]])
def test_cancelling_name_creates_nothing(voice_env, registry, tmp_path, answers):
    voice, service, runner, said, _ = _dialogue(voice_env, answers, registry, tmp_path)
    voice.handle(CodingIntent("create"))
    assert said[-1] == "Okay, never mind." and service.selected_project() is None and runner.calls == []


def test_declining_task_keeps_empty_project(voice_env, registry, tmp_path):
    voice, service, runner, said, _ = _dialogue(voice_env, ["notes", "nothing"], registry, tmp_path)
    voice.handle(CodingIntent("create"))
    assert service.selected_project().key == "notes" and runner.calls == []
    assert "ready whenever" in said[-1]


def test_documents_location(voice_env, registry, tmp_path, monkeypatch):
    from pathlib import Path
    fake_home = tmp_path / "home"
    (fake_home / "Documents").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    build, service, runner, said, *_ = voice_env
    build().handle(parse_coding_intent(
        "Can you make a new project in my documents called my website and add a homepage?"))
    project = service.selected_project()
    assert project.path == str((fake_home / "Documents" / "my-website").resolve())
    assert "add a homepage" in runner.calls[0]["stdin"]
