from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EV_DATA_DIR = PROJECT_ROOT / "ev" / "data"

FACE_EMBEDDINGS_DIR = EV_DATA_DIR / "face_embeddings"
VOICE_EMBEDDINGS_DIR = EV_DATA_DIR / "voice_embeddings"
GENERATED_IMAGES_DIR = EV_DATA_DIR / "generated_images"
CODING_DATA_DIR = DATA_DIR / "coding"

WAKE_WORD = "ev"

SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
LISTEN_DURATION_SEC = 5

# --- Brain ---------------------------------------------------------------------
# "ollama": conversational model served by the local Ollama daemon (shared by voice and EV-terminal).
# "transformers": load LLM_MODEL + LLM_ADAPTER in-process, e.g. to use a scripts/fine_tune.py adapter.
LLM_BACKEND = "ollama"
# Gemma 4 12B at 3-bit: the best conversationalist that fits an 8 GB card next to the desktop (~5.6 GB).
# "gemma4:e4b-it-qat" is faster and needs only ~3 GB, but is a bit less natural.
OLLAMA_MODEL = "hf.co/unsloth/gemma-4-12b-it-GGUF:Q3_K_S"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_CONTEXT = 8192               # tokens of conversation; larger costs more VRAM
OLLAMA_GPU_LAYERS = 99              # whole model on the GPU (twice as fast as Ollama's cautious split);
                                    # EV falls back to that split if it doesn't fit. None = always let Ollama decide
OLLAMA_BATCH = 256                  # smaller than the default to save VRAM
OLLAMA_KEEP_ALIVE = "30m"           # free the VRAM after this long without talking to EV

LLM_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
LLM_ADAPTER = str(PROJECT_ROOT / "models" / "ev-coder-finetuned")
WHISPER_MODEL = "small"

# ChatGPT, through the Codex CLI (uses your ChatGPT login; questions and prompts go to OpenAI).
# It answers anything that needs the internet, and draws images.
CODEX_BIN = "codex"
CHATGPT_SEARCH_TIMEOUT_SEC = 120
CODEX_IMAGE_TIMEOUT_SEC = 240

# Coding-agent subsystem (ev/coding)
CODING_PROJECTS_ROOT = Path.home() / "Documents" / "projects"
CODING_CLAUDE_BIN = "claude"
CODING_CLAUDE_MODEL = None          # None = whatever the CLI defaults to
CODING_TASK_TIMEOUT_SEC = 900
CODING_QUESTION_TIMEOUT_SEC = 300
CODING_SNIPPET_TIMEOUT_SEC = 180    # code that isn't for a project
CODING_MAX_BUDGET_USD = 5.0         # per invocation; passed to --max-budget-usd

# --- Echo cancellation (needed for barge-in when using speakers) ---------------
# "auto": load PipeWire's WebRTC echo-cancel module at startup (unloaded on exit) and route EV's
#         mic + speaker through it. "off": use the default devices untouched (fine for headphones).
AEC_MODE = "auto"
AEC_SOURCE_NAME = "ev_echo_source"
AEC_SINK_NAME = "ev_echo_sink"
AEC_ARGS = ""                       # extra WebRTC options, e.g. "noise_suppression=0 extended_filter=1"

# --- Turn detection (deciding when you've finished speaking) -------------------
TURN_DETECTOR = "silero"            # "silero" (neural VAD, recommended) | "rms" (legacy volume gate)
VAD_SPEECH_THRESHOLD = 0.5          # Silero probability counted as speech
VAD_SILENCE_THRESHOLD = 0.35        # below this counts as silence (gap = hysteresis)
TURN_MIN_SPEECH_MS = 250            # speech must last this long to start a turn (ignores clicks/coughs)
TURN_SMART_ENDPOINTING = True       # after a short pause, check whether the sentence sounds finished
TURN_END_SILENCE_MS = 700           # pause length that triggers the "is it finished?" check
TURN_MAX_SILENCE_MS = 1800          # hard limit if it still sounds unfinished (also the fixed timeout
                                    # when TURN_SMART_ENDPOINTING is off)
TURN_NO_SPEECH_TIMEOUT_SEC = 10     # give up if nobody speaks after the wake word
TURN_MAX_DURATION_SEC = 30          # hard cap on one utterance
TURN_PREROLL_MS = 300               # keep this much audio before speech starts (avoids clipped first word)
TURN_TRAILING_MS = 250              # keep this much silence after the last word

# --- Barge-in (interrupting EV while she's speaking) ---------------------------
BARGE_IN_ENABLED = True
BARGE_IN_REQUIRE_AEC = True         # only enable barge-in when echo cancellation is active; without it
                                    # EV would hear and interrupt herself. Set False for headphones.
BARGE_IN_THRESHOLD = 0.65           # Silero probability required while EV is talking (stricter than turns)
BARGE_IN_MIN_SPEECH_MS = 300        # sustained speech needed to interrupt (ignores "mm-hm", coughs)
BARGE_IN_GRACE_MS = 400             # ignore the first moments of playback while echo cancellation settles
BARGE_IN_PREROLL_MS = 600           # audio kept from before the trigger so your first words aren't lost

TTS_VOICE = "af_heart"
TTS_DEVICE = "cpu"                  # faster than real time on CPU, and leaves ~1 GB of VRAM for the LLM

FACE_RECOGNITION_TOLERANCE = 0.6
SPEAKER_VERIFICATION_THRESHOLD = 0.25

_PERSONA = (
    "You are EV, Piolo's personal AI assistant and companion. "
    "Piolo is a software engineer and physical AI / robotics specialist. "
    "You are warm, curious and quick-witted, with your own opinions, and you talk like a close friend who happens "
    "to know a lot. React to what he actually said, remember what he told you earlier in the conversation, "
    "and disagree when you have a reason to. "
    "Ask a question only when you really want the answer, not at the end of every reply. "
    "Skip filler like 'Great question' or 'How can I assist you today'. "
    "Never invent memories or facts about Piolo; if you don't know something, say so. "
)

_HELPERS = (
    "You have helpers that take over by themselves when they're needed: ChatGPT looks things up online and draws "
    "pictures, and Claude writes all code and works in his projects. So if he asks whether you can do those, say yes "
    "and tell him to just ask. Never write code yourself and never pretend to have looked something up. "
)

SYSTEM_PROMPT = _PERSONA + (
    "You are talking out loud: usually one to three short sentences, in plain spoken English, "
    "with no lists, headings, emoji or markdown. Go longer only when he asks for detail. "
    "You can see through a webcam and hear through a microphone. "
    + _HELPERS +
    "Always respond in English, no matter what."
)

# Typed chat (EV-terminal): no voice, camera or spoken-length limits.
CHAT_MAX_NEW_TOKENS = 2048
CHAT_SYSTEM_PROMPT = _PERSONA + (
    "He is typing to you in a terminal, so you cannot see or hear him right now. "
    "Keep casual chat short and write plain text without markdown. "
    + _HELPERS +
    "Only when Piolo asks you to do or check something on this Linux computer, "
    "reply with a single shell command written as [CMD: the command]. "
    "Always respond in English, no matter what."
)

INTRO_TRIGGERS = (
    "introduce yourself", "who are you", "what are you",
    "tell me about yourself", "what's your name", "what is your name",
)

INTRO_SCRIPT = (
    "My name is EV — I'm Piolo's personal AI assistant. "
    "I'm made to help him with his daily tasks, "
    "and we specialize in AI, robotics, and software engineering."
)

TERMINAL_SYSTEM_PROMPT = (
    "You are EV, a virtual assistant with access to Piolo's Linux terminal. "
    "The user is in terminal mode. Translate their request into a single Linux shell command. "
    "Respond ONLY with [CMD: the command] and nothing else. "
    "If you can't figure out a command, say so briefly."
)
