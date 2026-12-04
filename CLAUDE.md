# EV — Virtual Assistant

## Overview
EV is a fully local virtual assistant. It uses face recognition, voice recognition, wake word detection, and a local conversational LLM served by Ollama. Questions that need the internet and images go to ChatGPT (Codex CLI), and all code goes to Claude (Claude CLI); everything else stays local. Runs on Linux (CUDA GPU recommended) or macOS.

## Architecture
- `ev/main.py` — Main event loop and orchestrator
- `ev/terminal.py` — `EV-terminal`: typed chat with the same brain/search/coding agent, no audio, camera or GUI
- `ev/config.py` — Central configuration
- `ev/wake_word/` — Wake word detection ("EV")
- `ev/audio/` — Microphone capture, STT (faster-whisper), speaker verification
- `ev/vision/` — Face recognition via webcam
- `ev/brain/` — LLM inference. `LLM_BACKEND` in config picks Ollama (default, `OLLAMA_MODEL`) or transformers + torch (for adapters from `scripts/fine_tune.py`)
- `ev/brain/router.py` — Sorts each message: EV answers (CHAT), ChatGPT (SEARCH), or Claude (CODE / PROJECT)
- `ev/codex.py` — One-shot ChatGPT requests via the Codex CLI, with its shell disabled; used by `ev/search/chatgpt.py` and `ev/image/`
- `ev/image/` — Image generation through the Codex CLI (`codex login` required)
- `ev/tts/` — Text-to-speech output
- `ev/audio/` (turn.py, vad.py, barge_in.py, aec.py) + `ev/tts/player.py` — Silero-VAD turn detection with smart endpointing, PipeWire echo cancellation, and barge-in (see `docs/audio.md`)
- `ev/coding/` — Coding-agent subsystem: EV delegates software-engineering tasks to the local `claude` CLI and gets a validated structured report (see `docs/coding-agent.md`)
- `scripts/` — Enrollment (face/voice) and fine-tuning utilities

## Commands
- Run: `python -m ev.main`
- Typed chat, works over SSH: `EV-terminal` (or `python -m ev terminal`)
- Enroll face: `python -m scripts.enroll_face`
- Enroll voice: `python -m scripts.enroll_voice`
- Fine-tune: `python -m scripts.fine_tune`
- Coding agent harness: `python -m ev coding projects|select|task|ask|status` (see `docs/coding-agent.md`)
- Tune turn detection / barge-in: `python -m scripts.audio_check turn|selftest|barge` (see `docs/audio.md`)
- Tests: `pip install -e ".[dev]" && python -m pytest tests -q`
- Install deps: `pip install -e ".[fine-tune]"`
- Optional 4-bit quantization: `pip install -e ".[quantize]"`

## Tech Stack
- Python 3.10+
- Ollama for LLM inference; transformers + torch + bitsandbytes as the alternative backend
- peft + trl for LoRA fine-tuning
- faster-whisper for speech-to-text
- openwakeword for wake word detection
- face_recognition (dlib) for face recognition
- speechbrain for speaker verification
- sounddevice for audio capture
- pyttsx3 for text-to-speech
