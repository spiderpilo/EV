import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ev.brain.messages import build_messages
from ev.brain.ollama import BrainError, OllamaBrain


@pytest.fixture
def server():
    """A stand-in Ollama. Set .status / .events; read .requests."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/chat":
                httpd.admin.append((self.path, body))
                missing = self.path == "/api/show" and body["model"] in httpd.missing
                self.send_response(404 if missing else 200)
                self.end_headers()
                return
            httpd.requests.append(body)
            if httpd.vram_full and "num_gpu" in body["options"]:
                self.send_error(500, "unable to load full model on GPU")
                return
            self.send_response(httpd.status)
            self.end_headers()
            for event in httpd.events:
                self.wfile.write(json.dumps(event).encode() + b"\n")

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.status, httpd.requests, httpd.vram_full = 200, [], False
    httpd.admin, httpd.missing = [], set()
    httpd.events = [{"message": {"content": "Hey "}}, {"message": {"content": "Piolo."}}, {"done": True}]
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def test_streams_and_returns_reply(server):
    brain, seen = OllamaBrain("m", server.url), []
    schema = {"type": "object"}
    assert brain.chat([{"role": "user", "content": "hi"}], schema=schema, on_text=seen.append, max_new_tokens=7) == "Hey Piolo."
    assert seen == ["Hey ", "Piolo."]
    sent = server.requests[-1]
    assert sent["format"] == schema and sent["options"]["num_predict"] == 7


def test_missing_model_says_how_to_get_it(server):
    server.missing = {"m", "base"}
    with pytest.raises(BrainError, match="ollama pull base"):
        OllamaBrain("m", server.url, "base")
    with pytest.raises(BrainError, match="ollama pull m"):
        OllamaBrain("m", server.url, None)


def test_model_is_created_from_its_base_once(server):
    server.missing = {"m"}
    OllamaBrain("m", server.url, "base")
    path, body = server.admin[-1]
    assert path == "/api/create" and (body["model"], body["from"], body["renderer"]) == ("m", "base", "gemma4")


def test_error_in_the_middle_of_a_reply(server):
    brain = OllamaBrain("m", server.url)
    server.events = [{"message": {"content": "He"}}, {"error": "out of memory"}]
    with pytest.raises(BrainError, match="out of memory"):
        brain.think("hi")


def test_ollama_not_running():
    with pytest.raises(BrainError, match="Can't reach Ollama"):
        OllamaBrain("m", "http://127.0.0.1:1")


def test_one_system_message_including_perception():
    messages = build_messages("hi", {"face_recognized": True, "voice_verified": False}, "SYS",
                              [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"].startswith("SYS") and "Piolo (owner); Speaker: not verified" in messages[0]["content"]


def test_falls_back_when_model_does_not_fit(server):
    server.vram_full = True
    brain = OllamaBrain("m", server.url)
    assert brain.think("hi") == "Hey Piolo."
    assert "num_gpu" not in server.requests[-1]["options"]
    assert len(server.requests) == 3            # only the first request had to be retried
