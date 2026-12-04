# Turn detection and barge-in

Two features that make EV feel like a conversation instead of a walkie-talkie:

- **Turn detection** — knowing when you have *finished* talking (not just paused).
- **Barge-in** — you can talk over EV and she stops and listens.

All settings live in the audio section of [`ev/config.py`](../ev/config.py).

## How it works

```
mic ──▶ (PipeWire echo-cancel) ──▶ Silero VAD ──▶ TurnDetector ──▶ recording ──▶ Whisper
                  ▲                     │              │
   EV's own voice │                     │              └─ pause? transcribe + looks_complete()
   removed here   │                     └─ BargeInDetector (only while EV speaks)
                  │                              │
speaker ◀── InterruptiblePlayer ◀── stop within ~20 ms
```

| Piece | File | Role |
|---|---|---|
| Silero VAD | `ev/audio/vad.py` | Neural per-frame (32 ms) speech probability. Replaces the old volume threshold, which failed on quiet mics |
| Turn detector | `ev/audio/turn.py` | State machine: speech → pause → *is it finished?* → end. Pure logic, no audio I/O |
| Recorder | `ev/audio/listener.py` | Runs the detector, trims the recording, seeds it with interruption audio |
| Echo cancel | `ev/audio/aec.py` | Loads PipeWire's WebRTC echo-cancel module at startup, unloads on exit |
| Barge-in | `ev/audio/barge_in.py` | Watches the cancelled mic while EV speaks; fires on sustained speech |
| Player | `ev/tts/player.py` | Streams TTS as it is synthesized; can be cut mid-sentence with a short fade |

### Smart endpointing

A fixed silence timeout is a bad trade: short cuts you off mid-thought, long feels slow. Instead:

1. After a short pause (`TURN_END_SILENCE_MS`, 700 ms) EV transcribes what she has so far.
2. `looks_complete()` judges the text. "…called my website?" → finished, respond now.
   "…create a website **using**" / "…let's see" / "and" / "um" → not finished, keep waiting.
3. If it sounds unfinished she waits up to `TURN_MAX_SILENCE_MS` (1.8 s). Speech resuming restarts the process.

The transcription is cached, so the final transcription of a finished turn costs nothing extra.
Without a completeness checker (or with `TURN_SMART_ENDPOINTING = False`) the fixed 1.8 s timeout applies.
`looks_complete()` is deliberately biased toward "not finished": waiting a second is cheaper than cutting you off.
Its word lists are in `ev/audio/turn.py` if you want to tune them.

### Barge-in and echo

With speakers, EV's own voice reaches the mic. Measured here: **~0.03 RMS raw vs ~0.0001 after echo
cancellation**, and your normal speech is ~0.02–0.03. Without cancellation EV interrupted herself after
1.9 s of a 16 s reply. So barge-in is **only enabled when echo cancellation is active** (or when you
opt out for headphones, see below).

At startup, `AEC_MODE = "auto"` runs the equivalent of

```
pactl load-module module-echo-cancel aec_method=webrtc source_name=ev_echo_source sink_name=ev_echo_sink ...
```

and makes `sounddevice` use that virtual mic and speaker. It is runtime-only (no config files), and the
module is unloaded when EV exits. If EV is killed hard the module may linger; the next run adopts it, and
`pactl unload-module <id>` removes it (`pactl list short modules | grep ev_echo`).

When you interrupt: playback stops within ~one 20 ms block with a short fade, the rest of that reply is
skipped (EV won't resume talking over you), and the audio from ~600 ms *before* the trigger is handed to the
recorder so your first words aren't lost.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `AEC_MODE` | `"auto"` | `"auto"` = PipeWire echo cancellation; `"off"` = default devices untouched |
| `AEC_ARGS` | `""` | Extra WebRTC options, e.g. `"noise_suppression=0"` (in testing none changed latency) |
| `TURN_DETECTOR` | `"silero"` | `"rms"` = old volume-based recorder (fallback) |
| `VAD_SPEECH_THRESHOLD` / `VAD_SILENCE_THRESHOLD` | 0.5 / 0.35 | Speech / silence probability; the gap is hysteresis |
| `TURN_MIN_SPEECH_MS` | 250 | Speech needed to start a turn (ignores clicks, coughs) |
| `TURN_SMART_ENDPOINTING` | `True` | Use the "does it sound finished?" check |
| `TURN_END_SILENCE_MS` | 700 | Pause length that triggers the check |
| `TURN_MAX_SILENCE_MS` | 1800 | Hard limit if it still sounds unfinished |
| `TURN_NO_SPEECH_TIMEOUT_SEC` | 10 | Give up if nobody speaks after the wake word |
| `TURN_MAX_DURATION_SEC` | 30 | Cap on one utterance |
| `TURN_PREROLL_MS` / `TURN_TRAILING_MS` | 300 / 250 | Audio kept before / after the speech |
| `BARGE_IN_ENABLED` | `True` | Master switch |
| `BARGE_IN_REQUIRE_AEC` | `True` | Refuse to enable barge-in without echo cancellation. **Set `False` for headphones** (with `AEC_MODE = "off"`) |
| `BARGE_IN_THRESHOLD` | 0.65 | VAD probability needed while EV talks (stricter than for turns) |
| `BARGE_IN_MIN_SPEECH_MS` | 300 | Sustained speech needed to interrupt (ignores "mm-hm") |
| `BARGE_IN_GRACE_MS` | 400 | Ignore the first moments of playback while cancellation settles |
| `BARGE_IN_PREROLL_MS` | 600 | Audio kept from before the trigger |

**Headphones:** `AEC_MODE = "off"`, `BARGE_IN_REQUIRE_AEC = False`. No echo path, so barge-in is near-instant.

## Try it and tune it

```bash
python -m scripts.audio_check turn       # speak; pause mid-sentence after "using…"; see each decision
python -m scripts.audio_check selftest   # EV talks, you stay silent. PASS = she never interrupts herself
python -m scripts.audio_check barge      # EV talks, you interrupt; shows how fast she stopped + what she heard
```

Run `selftest` first after any change to the barge-in settings: a false interruption is worse than a slow one.

## Known limitations (measured, not guessed)

- **Barge-in latency with speakers depends on how loud you are relative to EV.** Echo cancellers
  suppress near-end speech while the far end is loud. In a worst-case simulation (an interrupter played
  through the same speakers at EV's own volume) EV stopped **~1.6 s** after the interrupter became audible;
  at 3× that level, **~0.5 s**. Real speech into the mic, lowering EV's speaker volume, or headphones all
  improve it. Lowering `BARGE_IN_THRESHOLD` did not help in testing, because during suppression the VAD sees
  almost nothing. Tested-and-rejected: WebRTC option variants and volume ducking made no measurable difference.
- **The 1.6 s figure comes from simulation, not a person.** Use `audio_check barge` to see your own number.
- **PulseAudio device quirk:** PortAudio never reports a finished stream on the echo-cancel sink, so the player
  detects the end of playback itself and aborts the stream. (Symptom if broken: EV hangs after speaking.)
- `looks_complete()` is a word-list heuristic; unusual trailing words can end a turn early or late.
- Linux + PipeWire (with the PulseAudio compatibility layer) only. Elsewhere `AEC_MODE = "auto"` prints why it
  is unavailable and barge-in stays off unless `BARGE_IN_REQUIRE_AEC = False`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Startup says `Barge-in: off (no echo cancellation ...)` | `pactl` missing or module failed to load — see the `[AEC]` line above it. Headphones: see above |
| EV interrupts herself | Run `selftest`. If echo cancellation is on, raise `BARGE_IN_THRESHOLD` / `BARGE_IN_MIN_SPEECH_MS` |
| EV won't stop when I talk | Speak closer/louder, lower EV's volume, then lower `BARGE_IN_MIN_SPEECH_MS` (try 200). Check with `barge` |
| EV cuts me off mid-sentence | Raise `TURN_MAX_SILENCE_MS`; add the trailing word to `_DANGLING` in `turn.py` |
| EV waits too long after I finish | Lower `TURN_MAX_SILENCE_MS`, or lower `TURN_END_SILENCE_MS` (earlier check) |
| "Silero VAD unavailable" | `pip install silero-vad`; EV falls back to the old recorder (`TURN_DETECTOR = "rms"`) |
| EV hangs after speaking | Player/PortAudio issue on the echo sink — report it; set `AEC_MODE = "off"` as a workaround |
