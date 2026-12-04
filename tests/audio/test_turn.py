import pytest

from ev.audio.barge_in import BargeInDetector
from ev.audio.turn import (
    CHECK, CONTINUE, END_COMPLETE, END_MAX, END_NO_SPEECH, END_SILENCE, TurnConfig, TurnDetector,
    looks_complete,
)

F = 32.0  # frame ms


def frames(ms):
    return int(ms / F)


def drive(det, segments, complete=True):
    """segments: [(prob, ms)]. Returns list of every non-CONTINUE action, resolving CHECKs."""
    seen = []
    for prob, ms in segments:
        for _ in range(frames(ms)):
            a = det.feed(prob)
            if a == CHECK:
                seen.append(CHECK)
                a = det.resolve(complete)
            if a != CONTINUE:
                seen.append(a)
                if a.startswith("end"):
                    return seen
    return seen


def cfg(**kw):
    return TurnConfig(**kw)


def test_finished_sentence_ends_at_short_pause():
    det = TurnDetector(cfg())
    assert drive(det, [(0.9, 1000), (0.0, 2000)], complete=True) == [CHECK, END_COMPLETE]


def test_check_happens_after_end_silence_not_before():
    det = TurnDetector(cfg(end_silence_ms=700))
    for _ in range(frames(1000)):
        det.feed(0.9)
    acts = [det.feed(0.0) for _ in range(frames(640))]
    assert CHECK not in acts
    assert CHECK in [det.feed(0.0) for _ in range(frames(120))]


def test_unfinished_sentence_waits_for_hard_limit_with_single_check():
    det = TurnDetector(cfg())
    assert drive(det, [(0.9, 1000), (0.0, 3000)], complete=False) == [CHECK, END_SILENCE]


def test_speech_resuming_after_unfinished_check_rearms_the_check():
    det = TurnDetector(cfg())
    out = drive(det, [(0.9, 800), (0.0, 800), (0.9, 800), (0.0, 2000)], complete=False)
    assert out == [CHECK, CHECK, END_SILENCE]
    det2 = TurnDetector(cfg())
    assert drive(det2, [(0.9, 800), (0.0, 800), (0.9, 800), (0.0, 2000)], complete=True)[:1] == [CHECK] \
        and END_COMPLETE in drive(TurnDetector(cfg()), [(0.9, 800), (0.0, 2000)], complete=True)


def test_short_blips_do_not_start_a_turn():
    det = TurnDetector(cfg(no_speech_timeout_ms=3000))
    segs = []
    for _ in range(10):
        segs += [(0.9, 96), (0.0, 224)]      # 100 ms blips
    assert drive(det, segs + [(0.0, 3000)]) == [END_NO_SPEECH]
    assert not det.started


def test_no_speech_timeout():
    det = TurnDetector(cfg(no_speech_timeout_ms=2000))
    assert drive(det, [(0.0, 5000)]) == [END_NO_SPEECH]


def test_gray_zone_probabilities_are_not_silence():
    det = TurnDetector(cfg())
    drive(det, [(0.9, 1000)])
    assert drive(det, [(0.42, 5000)]) == []      # between silence (0.35) and speech (0.5) thresholds


def test_without_smart_endpointing_only_the_hard_limit_applies():
    det = TurnDetector(cfg(smart_endpointing=False))
    assert drive(det, [(0.9, 1000), (0.0, 3000)]) == [END_SILENCE]


def test_max_duration():
    det = TurnDetector(cfg(max_duration_ms=2000))
    assert drive(det, [(0.9, 5000)]) == [END_MAX]


def test_duration_cap_from_config():
    c = TurnConfig.from_config(duration_cap_sec=5)
    assert c.max_duration_ms == 5000 and c.no_speech_timeout_ms <= 5000
    assert TurnConfig.from_config().max_duration_ms >= 5000


@pytest.mark.parametrize("text,expected", [
    ("Can you make a new project in my documents called my website?", True),
    ("Yes.", True),
    ("What's the weather like today?", True),
    ("Add object tracking to the vision module.", True),
    ("Open the robot project", True),
    ("I'd like to create a personal website using, let's see.", False),   # from the real log
    ("I'd like to create a personal website using", False),
    ("Can you make a new project called", False),
    ("Create a project and", False),
    ("So...", False),
    ("Well, I was thinking,", False),
    ("Um", False),
    ("I want it to be, you know.", False),
    ("Tell me about the", False),
    ("", False),
    ("   ", False),
])
def test_looks_complete(text, expected):
    assert looks_complete(text) is expected


def test_dangling_word_still_complete_if_a_question():
    assert looks_complete("What is it?") is True


# ---- barge-in detector ---------------------------------------------------- #

def test_barge_in_needs_sustained_speech():
    d = BargeInDetector(threshold=0.65, min_speech_ms=300, grace_ms=0)
    assert not any(d.feed(0.9) for _ in range(frames(256)))
    assert d.feed(0.9) or d.feed(0.9)


def test_barge_in_ignores_short_noises():
    d = BargeInDetector(0.65, 300, 0)
    for _ in range(20):
        assert not any(d.feed(0.9) for _ in range(4))      # 128 ms bursts
        assert not any(d.feed(0.0) for _ in range(6))


def test_barge_in_grace_period_ignores_startup_leakage():
    d = BargeInDetector(0.65, 100, grace_ms=400)
    assert not any(d.feed(0.99) for _ in range(frames(380)))


def test_barge_in_threshold_stricter_than_turn_threshold():
    d = BargeInDetector(0.65, 100, 0)
    assert not any(d.feed(0.55) for _ in range(100))         # would count as speech for turns, not for barge-in


def test_barge_in_survives_brief_dips():
    d = BargeInDetector(0.65, 320, 0)
    hits = [d.feed(p) for p in [0.9] * 5 + [0.2] + [0.9] * 8]
    assert hits[-1]
