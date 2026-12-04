"""Turn detection: deciding when the user has finished speaking.

Pure logic with no audio I/O, so it can be unit-tested with synthetic probability sequences.
Feed it one VAD speech-probability per frame; it says what to do next.

Smart endpointing
-----------------
A fixed silence timeout is a bad trade: short cuts you off mid-thought, long makes EV feel slow.
So after a short pause (TURN_END_SILENCE_MS) the detector asks the caller to CHECK whether the
sentence sounds finished (transcribe what was said and run `looks_complete`). Finished -> end the
turn now. Unfinished ("...and", "um", "let's see") -> keep waiting, up to TURN_MAX_SILENCE_MS.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CONTINUE = "continue"
CHECK = "check"                  # caller should run the completeness check, then call resolve()
END_COMPLETE = "end_complete"    # pause + sentence sounds finished
END_SILENCE = "end_silence"      # hit the hard silence limit
END_NO_SPEECH = "end_no_speech"  # nobody spoke
END_MAX = "end_max"              # hit the maximum utterance length

ENDED = frozenset({END_COMPLETE, END_SILENCE, END_NO_SPEECH, END_MAX})


@dataclass
class TurnConfig:
    frame_ms: float = 32.0
    speech_threshold: float = 0.5
    silence_threshold: float = 0.35
    min_speech_ms: float = 250
    end_silence_ms: float = 700
    max_silence_ms: float = 1800
    no_speech_timeout_ms: float = 10_000
    max_duration_ms: float = 30_000
    smart_endpointing: bool = True

    @classmethod
    def from_config(cls, duration_cap_sec: float | None = None) -> "TurnConfig":
        from ev import config as c
        max_ms = c.TURN_MAX_DURATION_SEC * 1000
        no_speech = c.TURN_NO_SPEECH_TIMEOUT_SEC * 1000
        if duration_cap_sec is not None:      # e.g. a 5 s "yes/no" window
            max_ms = min(max_ms, duration_cap_sec * 1000)
            no_speech = min(no_speech, max_ms)
        return cls(
            speech_threshold=c.VAD_SPEECH_THRESHOLD, silence_threshold=c.VAD_SILENCE_THRESHOLD,
            min_speech_ms=c.TURN_MIN_SPEECH_MS, end_silence_ms=c.TURN_END_SILENCE_MS,
            max_silence_ms=c.TURN_MAX_SILENCE_MS, no_speech_timeout_ms=no_speech,
            max_duration_ms=max_ms, smart_endpointing=c.TURN_SMART_ENDPOINTING,
        )


class TurnDetector:
    def __init__(self, cfg: TurnConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._elapsed = 0.0
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._started = False
        self._checked = False

    @property
    def started(self) -> bool:
        return self._started

    def feed(self, prob: float) -> str:
        c = self.cfg
        self._elapsed += c.frame_ms

        if prob >= c.speech_threshold:
            self._speech_ms += c.frame_ms
            self._silence_ms = 0.0
            self._checked = False            # speech resumed: any later pause is a fresh pause
        elif prob < c.silence_threshold:
            if self._started:
                self._silence_ms += c.frame_ms
            else:
                self._speech_ms = max(0.0, self._speech_ms - 2 * c.frame_ms)  # blips must be sustained
        # between the two thresholds: neither speech nor silence (hysteresis)

        if not self._started and self._speech_ms >= c.min_speech_ms:
            self._started = True

        if self._elapsed >= c.max_duration_ms:
            return END_MAX
        if not self._started:
            return END_NO_SPEECH if self._elapsed >= c.no_speech_timeout_ms else CONTINUE

        hard_limit = c.max_silence_ms
        if self._silence_ms >= hard_limit:
            return END_SILENCE
        if c.smart_endpointing and self._silence_ms >= c.end_silence_ms and not self._checked:
            return CHECK
        return CONTINUE

    def resolve(self, complete: bool) -> str:
        """Report the result of the completeness check requested by CHECK."""
        self._checked = True
        return END_COMPLETE if complete else CONTINUE


# --------------------------------------------------------------------------- #
#  Does the transcript sound like a finished thought?                          #
# --------------------------------------------------------------------------- #

# Sentences that can't end here: conjunctions, articles, prepositions, auxiliaries, fillers.
_DANGLING = frozenset({
    "and", "but", "or", "so", "because", "cause", "if", "then", "than", "as", "while", "although",
    "the", "a", "an", "to", "of", "with", "for", "in", "on", "at", "by", "from", "into", "about",
    "using", "called", "named", "that", "which", "who", "when", "where", "what", "how", "why",
    "my", "your", "our", "their", "his", "her", "its", "this", "these", "those", "some", "any",
    "is", "are", "was", "were", "be", "been", "can", "could", "would", "should", "will", "do",
    "does", "did", "i", "i'd", "i'm", "i'll", "i've", "we", "you", "it", "also", "plus", "like",
    "um", "uh", "er", "erm", "hmm", "well", "actually", "basically", "maybe",
})
_FILLER_ENDINGS = ("let's see", "let me see", "let me think", "you know", "i mean", "or something",
                   "sort of", "kind of", "i guess", "hold on", "wait")


def looks_complete(text: str) -> bool:
    """Heuristic: does this transcript sound like the speaker is done?

    Deliberately conservative toward "not finished": waiting an extra second is cheaper than
    cutting someone off. Empty text (noise, no words) is treated as unfinished.
    """
    t = text.strip()
    if not t:
        return False
    if t.endswith(("...", "…", ",", ";", ":", "-", "—")):
        return False

    low = re.sub(r"[.?!\"')\]]+$", "", t.lower()).strip()
    if any(low.endswith(f) for f in _FILLER_ENDINGS):
        return False
    words = re.findall(r"[a-z']+", low)
    if not words:
        return False
    if words[-1] in _DANGLING and not t.rstrip().endswith("?"):
        return False
    return True
