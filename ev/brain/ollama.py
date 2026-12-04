"""EV's conversational brain, served by the local Ollama daemon.

Ollama keeps one copy of the model on the GPU, so voice mode and EV-terminal can run together
without loading it twice.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable

from ev.brain.messages import build_messages
from ev.config import (
    LLM_MIN_P, LLM_TEMPERATURE, OLLAMA_BASE_MODEL, OLLAMA_BATCH, OLLAMA_CONTEXT, OLLAMA_FORMAT, OLLAMA_GPU_LAYERS, OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL, OLLAMA_URL,
)


class BrainError(RuntimeError):
    """The model can't be used; the message says how to fix it."""


class OllamaBrain:
    def __init__(self, model: str | None = None, url: str | None = None, base: str | None = OLLAMA_BASE_MODEL):
        self._model = model or OLLAMA_MODEL
        self._base = base
        self._url = (url or OLLAMA_URL).rstrip("/")
        self._gpu_layers = OLLAMA_GPU_LAYERS
        print(f"  Loading LLM: {self._model} (Ollama)")
        self._ensure_model()
        self.chat([{"role": "user", "content": "Hi"}], max_new_tokens=1)     # loads it
        print("  LLM loaded.")

    def think(self, user_message: str, context: dict | None = None, system_prompt: str | None = None,
              history: list[dict] | None = None) -> str:
        """One plain reply."""
        return self.chat(build_messages(user_message, context, system_prompt, history)).strip()

    def chat(self, messages: list[dict], *, schema: dict | None = None, temperature: float | None = None,
             on_text: Callable[[str], None] | None = None, max_new_tokens: int = 512) -> str:
        """Generate one message. With `schema` the result is JSON that matches it."""
        options = {"num_ctx": OLLAMA_CONTEXT, "num_batch": OLLAMA_BATCH, "num_predict": max_new_tokens,
                   "temperature": LLM_TEMPERATURE if temperature is None else temperature, "min_p": LLM_MIN_P}
        if self._gpu_layers is not None:
            options["num_gpu"] = self._gpu_layers
        body = {"model": self._model, "messages": messages, "stream": True, "think": False,
                "keep_alive": OLLAMA_KEEP_ALIVE, "options": options}
        if schema:
            body["format"] = schema
        content = []
        try:
            # Leaving this block (e.g. on Ctrl+C) closes the connection, which stops generation.
            with self._post("/api/chat", body) as response:
                for line in response:
                    event = json.loads(line)
                    if event.get("error"):
                        raise BrainError(f"Ollama: {event['error']}")
                    message = event.get("message") or {}
                    if message.get("content"):
                        content.append(message["content"])
                        if on_text:
                            on_text(message["content"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code < 500 or self._gpu_layers is None:
                raise BrainError(f"Ollama error {e.code}: {detail}") from e
            print("  Not enough free VRAM for the whole model; sharing it with the CPU (slower).")
            self._gpu_layers = None
            return self.chat(messages, schema=schema, temperature=temperature, on_text=on_text,
                             max_new_tokens=max_new_tokens)
        except OSError as e:
            raise self._unreachable(e) from e
        return "".join(content)

    def _ensure_model(self) -> None:
        try:
            if self._exists(self._model):
                return
            if self._base is None:
                raise BrainError(f"Model not downloaded. Run: ollama pull {self._model}")
            if not self._exists(self._base):
                raise BrainError(f"Model not downloaded. Run: ollama pull {self._base}")
            print(f"  Creating {self._model} from {self._base}")
            with self._post("/api/create", {
                "model": self._model, "from": self._base, "stream": False, "template": "{{ .Prompt }}",
                "renderer": OLLAMA_FORMAT, "parser": OLLAMA_FORMAT,
            }) as response:
                response.read()
        except urllib.error.HTTPError as e:
            raise BrainError(f"Ollama error {e.code}: {e.read().decode(errors='replace')[:300]}") from e
        except OSError as e:
            raise self._unreachable(e) from e

    def _exists(self, model: str) -> bool:
        try:
            with self._post("/api/show", {"model": model}):
                return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def _post(self, path: str, body: dict):
        return urllib.request.urlopen(urllib.request.Request(
            self._url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180)

    def _unreachable(self, e: OSError) -> BrainError:
        return BrainError(f"Can't reach Ollama at {self._url} ({e}). Run: sudo systemctl start ollama")
