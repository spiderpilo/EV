"""Image generation through the Codex CLI (the prompt is sent to OpenAI; nothing runs on our GPU)."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from ev.codex import CodexError, ask_codex
from ev.config import CODEX_IMAGE_TIMEOUT_SEC, GENERATED_IMAGES_DIR

# Explicit trigger phrases — must appear at the start
IMAGE_PREFIXES = (
    "draw",
    "paint",
    "sketch",
    "generate an image of",
    "generate a picture of",
    "generate an image",
    "generate a picture",
    "create an image of",
    "create a picture of",
    "make an image of",
    "make a picture of",
    "show me a picture of",
    "show me an image of",
    "picture of",
    "image of",
)

_INSTRUCTIONS = (
    "Use your built-in image generation tool to create exactly one image, then stop. "
    "Do not write code or run shell commands. Image request: "
)


def is_image_query(text: str) -> bool:
    normalized = text.strip().lower().rstrip("?.!")
    return any(normalized.startswith(p) for p in IMAGE_PREFIXES)


class ImageGenerator:
    def __init__(self, runner=None, codex_home: Path | None = None, output_dir: Path | None = None):
        self._runner = runner
        self._codex_home = codex_home or Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        self._output_dir = output_dir or GENERATED_IMAGES_DIR

    def generate(self, prompt: str) -> str:
        """Generate an image from prompt, save it to disk, return the file path. Raises CodexError."""
        reply = ask_codex(_INSTRUCTIONS + prompt, CODEX_IMAGE_TIMEOUT_SEC, runner=self._runner)
        # Codex saves images itself, under a folder named after the session.
        images = sorted((self._codex_home / "generated_images" / reply.thread_id).glob("*.png"),
                        key=lambda p: p.stat().st_mtime) if reply.thread_id else []
        if not images:
            raise CodexError(reply.text or "Codex didn't produce an image.")

        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / f"{time.time_ns() // 1_000_000}.png"
        shutil.copyfile(images[-1], path)
        return str(path)
