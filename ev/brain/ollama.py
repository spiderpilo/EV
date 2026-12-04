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
    OLLAMA_BATCH, OLLAMA_CONTEXT, OLLAMA_GPU_LAYERS, OLLAMA_KEEP_ALIVE, OLLAMA_MODEL, OLLAMA_URL,
)


class BrainError(RuntimeError):
    """The model can't be used; the message says how to fix it."""


class OllamaBrain:
    def __init__(self, model: str | None = None, url: str | None = None):
        self._model = model or OLLAMA_MODEL
        self._url = (url or OLLAMA_URL).rstrip("/")
        self._gpu_layers = OLLAMA_GPU_LAYERS
        print(f"  Loading LLM: {self._model} (Ollama)")
        # A throwaway one-token reply: loads the model and warms it up, so the first real one is fast.
        self.think("Hi", max_new_tokens=1)
        print("  LLM loaded.")

    def think(
        self,
        user_message: str,
        context: dict | None = None,
        system_prompt: str | None = None,
        history: list[dict] | None = None,
        on_text: Callable[[str], None] | None = None,
        max_new_tokens: int = 512,
        temperature: float | None = None,
    ) -> str:
        messages = build_messages(user_message, context, system_prompt, history)
        parts = []
        options = {"num_predict": max_new_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        for text in self._chat(messages, options):
            parts.append(text)
            if on_text:
                on_text(text)
        return "".join(parts).strip()

    def _chat(self, messages: list[dict], options: dict):
        """Yield the reply as it is generated. Closing the connection stops generation."""
        options = {"num_ctx": OLLAMA_CONTEXT, "num_batch": OLLAMA_BATCH, **options}
        if self._gpu_layers is not None:
            options["num_gpu"] = self._gpu_layers
        body = {
            "model": self._model, "messages": messages, "stream": True,
            "think": False,                     # reasoning first would make every reply slow to start
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": options,
        }
        request = urllib.request.Request(
            f"{self._url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                for line in response:
                    event = json.loads(line)
                    if event.get("error"):
                        raise BrainError(f"Ollama: {event['error']}")
                    text = event.get("message", {}).get("content", "")
                    if text:
                        yield text
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise BrainError(f"Model not downloaded. Run: ollama pull {self._model}") from e
            detail = e.read().decode(errors="replace")[:300]
            if e.code < 500 or self._gpu_layers is None:
                raise BrainError(f"Ollama error {e.code}: {detail}") from e
            print("  Not enough free VRAM for the whole model; sharing it with the CPU (slower).")
            self._gpu_layers = None
            yield from self._chat(messages, options={k: v for k, v in options.items() if k != "num_gpu"})
        except OSError as e:
            raise BrainError(f"Can't reach Ollama at {self._url} ({e}). Run: sudo systemctl start ollama") from e
