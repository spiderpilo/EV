import queue
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ev.audio import aec
from ev.audio import listener as listener_mod
from ev.audio.listener import AudioListener
from ev.audio.vad import FRAME_SAMPLES
from ev.tts import player
from ev.tts.synthesizer import TextToSpeech


# --------------------------------------------------------------------------- #
#  Player block filling                                                        #
# --------------------------------------------------------------------------- #

def _run_blocks(chunks, stop_after=None, frames=100):
    q, stop, st = queue.Queue(), threading.Event(), player._State()
    for c in chunks:
        q.put(np.asarray(c, dtype=np.float32))
    q.put(player._END)
    st.cur = q.get()
    out_all, n = [], 0
    while not st.done and n < 1000:
        out = np.zeros(frames, dtype=np.float32)
        if stop_after is not None and n == stop_after:
            stop.set()
        player.fill_block(st, q, stop, out, frames)
        out_all.append(out.copy())
        n += 1
    return np.concatenate(out_all), st


def test_fill_block_plays_everything_in_order_then_finishes():
    a, b = np.full(150, 0.5), np.full(120, -0.25)
    out, st = _run_blocks([a, b])
    assert st.done
    np.testing.assert_allclose(out[:150], 0.5)
    np.testing.assert_allclose(out[150:270], -0.25)
    assert np.all(out[270:] == 0)


def test_fill_block_underrun_is_silence_not_error():
    q, stop, st = queue.Queue(), threading.Event(), player._State()
    out = np.ones(50, dtype=np.float32)
    player.fill_block(st, q, stop, out, 50)
    assert np.all(out == 0) and not st.done


def test_fill_block_stop_fades_and_finishes():
    out, st = _run_blocks([np.full(5000, 0.8)], stop_after=2, frames=100)
    assert st.done and st.fading
    assert out[200] > 0.5 and out[:200].min() > 0.79           # normal playback until the stop
    assert out[200:].max() <= 0.8 and out[-1] == 0             # then a fade to silence, no click
    assert np.all(out[300:] == 0)


# --------------------------------------------------------------------------- #
#  TextToSpeech interruption semantics                                         #
# --------------------------------------------------------------------------- #

class FakePlayer:
    def __init__(self, fire_monitor=None):
        self.calls = 0
        self.fire = fire_monitor

    def play(self, chunks, should_stop=None):
        self.calls += 1
        list(chunks)
        if self.fire:
            self.fire.triggered.set()
        return bool(should_stop and should_stop())


class FakeMonitor:
    def __init__(self, fail=False):
        self.triggered = threading.Event()
        self.fail = fail
        self.audio = np.arange(10, dtype=np.float32)
        self.started = self.stopped = 0

    def start(self):
        if self.fail:
            raise RuntimeError("mic busy")
        self.started += 1
        self.triggered.clear()

    def stop(self):
        self.stopped += 1
        return self.audio if self.triggered.is_set() else None


def make_tts(monitor=None, fire=False):
    tts = TextToSpeech.__new__(TextToSpeech)
    tts._system = "Linux"
    spoken = []
    tts._pipeline = lambda text, voice=None, split_pattern=None: (spoken.append(text) or [(None, None, np.zeros(10))])
    tts._player = FakePlayer(monitor if fire else None)
    tts.barge_in = monitor
    tts._interrupted = False
    tts._interrupt_audio = None
    return tts, spoken


def test_uninterrupted_speech_leaves_no_state():
    m = FakeMonitor()
    tts, spoken = make_tts(m)
    tts.speak("hello there")
    assert spoken == ["hello there"] and not tts.interrupted
    assert (m.started, m.stopped) == (1, 1) and tts.take_interrupt_audio() is None


def test_interruption_mutes_rest_of_reply_until_next_listen():
    m = FakeMonitor()
    tts, spoken = make_tts(m, fire=True)
    tts.speak("first part")
    assert tts.interrupted
    tts.speak("second part")
    tts.speak("third part")
    assert spoken == ["first part"]                      # later speech in the same turn is skipped
    audio = tts.take_interrupt_audio()
    np.testing.assert_array_equal(audio, m.audio)        # what the user said is handed to the recorder
    assert not tts.interrupted and tts.take_interrupt_audio() is None
    m.triggered.clear()
    tts._player.fire = None
    tts.speak("next turn")
    assert spoken == ["first part", "next turn"]         # re-armed


def test_monitor_failure_does_not_break_speech():
    tts, spoken = make_tts(FakeMonitor(fail=True))
    tts.speak("still talks")
    assert spoken == ["still talks"] and not tts.interrupted


def test_no_monitor_means_no_barge_in():
    tts, spoken = make_tts(None)
    tts.speak("plain")
    assert spoken == ["plain"] and not tts.interrupted


# --------------------------------------------------------------------------- #
#  Listener: VAD recording, endpointing, preroll                               #
# --------------------------------------------------------------------------- #

class ScriptedVAD:
    """prob() returns scripted values; frame index is derived from call order."""
    def __init__(self, probs):
        self.probs = list(probs)
        self.i = 0

    def reset(self):
        pass

    def prob(self, frame):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p


def fake_stream(frames):
    class FakeInputStream:
        def __init__(self, samplerate, channels, dtype, blocksize, callback, **kw):
            self.cb = callback

        def __enter__(self):
            for f in frames:
                self.cb(f.reshape(-1, 1), len(f), None, None)
            return self

        def __exit__(self, *a):
            return False
    return FakeInputStream


def mk_frames(probs):
    """One 512-sample frame per prob; amplitude encodes the index so trimming is checkable."""
    return [np.full(FRAME_SAMPLES, (i + 1) / 1000.0, dtype=np.float32) for i, _ in enumerate(probs)]


def record(monkeypatch, probs, check=None, preroll=None, duration=None, extra_silence=200):
    probs = list(probs) + [0.0] * extra_silence
    frames = mk_frames(probs)
    monkeypatch.setattr(listener_mod.sd, "InputStream", fake_stream(frames))
    lst = AudioListener(vad=ScriptedVAD(probs))
    if check is not None:
        lst.set_completion_check(check)
    return lst.record(duration=duration, preroll=preroll)


def n_frames(audio):
    return len(audio) // FRAME_SAMPLES


def test_recording_trims_to_speech_with_preroll_and_trailing(monkeypatch):
    probs = [0.0] * 30 + [0.9] * 40 + [0.0]                   # 30 silent frames, 40 speech
    audio = record(monkeypatch, probs, check=lambda a: True)
    # ~300 ms preroll (9 frames) + 40 speech + ~250 ms trailing (7 frames) + the boundary frame
    assert 50 <= n_frames(audio) <= 60
    assert audio[0] == pytest.approx((30 - 9 + 1) / 1000.0)    # started 9 frames before the first speech frame


def test_smart_endpointing_ends_early_when_sentence_is_complete(monkeypatch):
    checked = []
    audio = record(monkeypatch, [0.9] * 40, check=lambda a: checked.append(len(a)) or True)
    assert len(checked) == 1
    # ended right after the 700 ms pause (~22 frames) rather than the full 1.8 s: far fewer frames than 40+56
    assert n_frames(audio) <= 40 + 8


def test_smart_endpointing_waits_when_unfinished_then_uses_hard_limit(monkeypatch):
    checks = []
    audio = record(monkeypatch, [0.9] * 40, check=lambda a: checks.append(1) or False)
    assert len(checks) == 1                                    # asked once per pause, not every frame
    assert n_frames(audio) <= 40 + 8                            # trailing silence trimmed from what's returned


def test_user_resuming_after_unfinished_check_is_captured(monkeypatch):
    probs = [0.9] * 30 + [0.0] * 25 + [0.9] * 30               # 25 silent frames = 800 ms: triggers a check
    results = iter([False, True])
    audio = record(monkeypatch, probs, check=lambda a: next(results))
    assert n_frames(audio) >= 30 + 25 + 30                      # both halves of the sentence, gap included


def test_no_speech_returns_something_harmless(monkeypatch):
    audio = record(monkeypatch, [0.0] * 5, duration=1.0, extra_silence=100)
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and len(audio) > 0


def test_no_speech_returns_only_a_short_tail(monkeypatch):
    audio = record(monkeypatch, [0.0] * 400, extra_silence=0)      # ~12 s of nothing
    assert n_frames(audio) <= 32                                    # ~1 s, not the whole wait


def test_without_a_completion_check_a_short_pause_does_not_end_the_turn(monkeypatch):
    # 40 speech frames, ~0.9 s pause (past the 0.7 s smart threshold), speech resumes: must be one utterance.
    probs = [0.9] * 40 + [0.0] * 28 + [0.9] * 40
    audio = record(monkeypatch, probs, check=None)
    assert n_frames(audio) >= 40 + 28 + 40


def test_preroll_audio_is_treated_as_start_of_utterance(monkeypatch):
    pre = np.full(FRAME_SAMPLES * 12, 0.5, dtype=np.float32)       # words that interrupted EV
    probs = [0.9] * 12 + [0.9] * 20                              # preroll speech, then user continues
    audio = record(monkeypatch, probs, check=lambda a: True, preroll=pre)
    assert audio[0] == pytest.approx(0.5)                        # interruption audio is at the start
    assert n_frames(audio) >= 12 + 20


def test_completion_check_errors_do_not_break_listening(monkeypatch):
    def boom(a):
        raise RuntimeError("stt exploded")
    audio = record(monkeypatch, [0.9] * 40, check=boom)
    assert n_frames(audio) >= 40


def test_without_vad_falls_back_to_legacy_recorder(monkeypatch):
    frames = [np.full(1600, 0.05, dtype=np.float32)] * 3 + [np.zeros(1600, dtype=np.float32)] * 40

    class Legacy:
        def __init__(self, samplerate, channels, dtype, blocksize, callback, **kw):
            self.cb = callback

        def __enter__(self):
            def deliver():                      # arrives after the recorder's own queue flush, like a real mic
                time.sleep(0.05)
                for f in frames:
                    self.cb(f.reshape(-1, 1), len(f), None, None)
            threading.Thread(target=deliver, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(listener_mod.sd, "InputStream", Legacy)
    audio = AudioListener().record()
    assert len(audio) >= 3 * 1600


# --------------------------------------------------------------------------- #
#  Echo cancellation setup                                                     #
# --------------------------------------------------------------------------- #

class FakePactl:
    def __init__(self, modules="", load_ok=True, default_source="alsa_input.usb-cam", default_sink="alsa_output.hdmi"):
        self.calls = []
        self.modules, self.load_ok = modules, load_ok
        self.default_source, self.default_sink = default_source, default_sink

    def __call__(self, *args):
        self.calls.append(args)
        out, code = "", 0
        if args[:3] == ("list", "short", "modules"):
            out = self.modules
        elif args[0] == "get-default-source":
            out = self.default_source + "\n"
        elif args[0] == "get-default-sink":
            out = self.default_sink + "\n"
        elif args[0] == "load-module":
            out, code = ("42\n", 0) if self.load_ok else ("", 1)
        return subprocess.CompletedProcess(args, code, out, "" if code == 0 else "Failure: nope")


@pytest.fixture
def pactl(monkeypatch):
    fake = FakePactl()
    monkeypatch.setattr(aec, "_pactl", fake)
    monkeypatch.setattr(aec.shutil, "which", lambda name: "/usr/bin/pactl")
    monkeypatch.setattr(aec.atexit, "register", lambda fn: None)
    return fake


def test_loads_module_with_webrtc_and_default_devices(pactl):
    ec = aec.setup_echo_cancel("ev_src", "ev_sink")
    assert ec.module_id == "42" and ec.owned
    load = next(c for c in pactl.calls if c[0] == "load-module")
    assert "aec_method=webrtc" in load and "source_name=ev_src" in load and "sink_name=ev_sink" in load
    assert "source_master=alsa_input.usb-cam" in load and "sink_master=alsa_output.hdmi" in load


def test_adopts_existing_module_and_never_unloads_it(pactl):
    pactl.modules = "77\tmodule-echo-cancel\taec_method=webrtc source_name=ev_src sink_name=ev_sink\n"
    ec = aec.setup_echo_cancel("ev_src", "ev_sink")
    assert ec.module_id == "77" and not ec.owned
    ec.unload()
    assert not any(c[0] == "unload-module" for c in pactl.calls)
    assert not any(c[0] == "load-module" for c in pactl.calls)


def test_unloads_only_what_it_loaded_and_only_once(pactl):
    ec = aec.setup_echo_cancel("ev_src", "ev_sink")
    ec.unload()
    ec.unload()
    assert [c for c in pactl.calls if c[0] == "unload-module"] == [("unload-module", "42")]


def test_failure_modes_return_none(pactl, capsys):
    pactl.load_ok = False
    assert aec.setup_echo_cancel("a", "b") is None
    pactl.load_ok, pactl.default_source = True, "alsa_output.hdmi.monitor"
    assert aec.setup_echo_cancel("a", "b") is None
    assert "not a microphone" in capsys.readouterr().out


def test_missing_pactl(monkeypatch):
    monkeypatch.setattr(aec.shutil, "which", lambda n: None)
    assert aec.setup_echo_cancel("a", "b") is None


def test_mode_off_touches_nothing(pactl):
    assert aec.configure("off", "a", "b") is None and pactl.calls == []


def test_routing_failure_unloads_module(pactl, monkeypatch):
    monkeypatch.setattr(aec, "route_audio", lambda ec: False)
    assert aec.configure("auto", "ev_src", "ev_sink") is None
    assert any(c[0] == "unload-module" for c in pactl.calls)


# --------------------------------------------------------------------------- #
#  STT transcript cache                                                        #
# --------------------------------------------------------------------------- #

def test_stt_reuses_transcript_for_identical_audio():
    from ev.audio.stt import SpeechToText
    stt = SpeechToText.__new__(SpeechToText)
    stt._last = None
    calls = []
    stt._transcribe = lambda a: calls.append(1) or f"text{len(calls)}"
    a = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    assert stt.transcribe(a) == "text1" and stt.transcribe(a.copy()) == "text1" and len(calls) == 1
    assert stt.transcribe(a[:900]) == "text2"


def test_aec_args_are_passed_quoted_as_one_module_argument(pactl):
    aec.setup_echo_cancel("ev_src", "ev_sink", "noise_suppression=0 extended_filter=1")
    load = next(c for c in pactl.calls if c[0] == "load-module")
    assert 'aec_args="noise_suppression=0 extended_filter=1"' in load
    pactl.calls.clear()
    aec.setup_echo_cancel("ev_src2", "ev_sink2")
    assert not any(a.startswith("aec_args") for c in pactl.calls if c[0] == "load-module" for a in c)
