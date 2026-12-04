"""Echo cancellation via PipeWire's WebRTC echo-cancel module.

With speakers, EV's own voice reaches the mic about as loudly as the user's (measured ~0.03 RMS on
this setup vs ~0.0001 after cancellation). Barge-in only works once that echo is removed, so at
startup EV loads `module-echo-cancel` (a virtual mic + speaker pair) and routes its audio through
it. The module is unloaded on exit, so system audio is left as found. Runtime-only: no config files.
"""
from __future__ import annotations

import atexit
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class EchoCancel:
    source: str
    sink: str
    module_id: str | None
    owned: bool            # True if we loaded it (and so should unload it)

    def unload(self) -> None:
        if self.owned and self.module_id:
            _pactl("unload-module", self.module_id)
            self.owned = False


def _pactl(*args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None


def setup_echo_cancel(source_name: str, sink_name: str, aec_args: str = "") -> EchoCancel | None:
    """Ensure the echo-cancel pair exists. Returns None (with the reason printed) if unavailable."""
    if shutil.which("pactl") is None:
        print("  [AEC] pactl not found — echo cancellation unavailable.")
        return None

    listing = _pactl("list", "short", "modules")
    if listing and listing.returncode == 0:
        for line in listing.stdout.splitlines():
            if "module-echo-cancel" in line and f"source_name={source_name}" in line:
                return EchoCancel(source_name, sink_name, line.split()[0], owned=False)

    src = _pactl("get-default-source")
    sink = _pactl("get-default-sink")
    if not (src and sink and src.returncode == 0 and sink.returncode == 0):
        print("  [AEC] Could not read the default audio devices.")
        return None
    master_src, master_sink = src.stdout.strip(), sink.stdout.strip()
    if not master_src or master_src.endswith(".monitor"):
        print(f"  [AEC] Default source {master_src!r} is not a microphone.")
        return None

    extra = [f'aec_args="{aec_args}"'] if aec_args else []
    loaded = _pactl(
        "load-module", "module-echo-cancel", "aec_method=webrtc",
        f"source_name={source_name}", f"sink_name={sink_name}",
        f"source_master={master_src}", f"sink_master={master_sink}", "use_master_format=1", *extra,
    )
    if not loaded or loaded.returncode != 0 or not loaded.stdout.strip():
        detail = (loaded.stderr.strip() if loaded else "pactl failed")
        print(f"  [AEC] Could not load echo-cancel module: {detail}")
        return None

    ec = EchoCancel(source_name, sink_name, loaded.stdout.strip(), owned=True)
    atexit.register(ec.unload)
    return ec


def _find_devices(ec: EchoCancel):
    import sounddevice as sd

    devices = sd.query_devices()
    in_idx = next((i for i, d in enumerate(devices) if d["name"] == ec.source and d["max_input_channels"] > 0), None)
    out_idx = next((i for i, d in enumerate(devices) if d["name"] == ec.sink and d["max_output_channels"] > 0), None)
    return in_idx, out_idx


def route_audio(ec: EchoCancel, attempts: int = 5) -> bool:
    """Make sounddevice use the cancelled mic and its paired speaker by default.

    PortAudio enumerates devices once at import, so devices created afterwards (our virtual pair)
    are invisible until it is re-initialized. That is safe here because this runs at startup,
    before any stream is open.
    """
    import time
    import sounddevice as sd

    for attempt in range(attempts):
        try:
            sd._terminate()
            sd._initialize()
        except Exception as e:
            print(f"  [AEC] Could not refresh audio devices: {e}")
            return False
        in_idx, out_idx = _find_devices(ec)
        if in_idx is not None and out_idx is not None:
            sd.default.device = (in_idx, out_idx)
            return True
        time.sleep(0.3)                      # PipeWire may still be creating the nodes
    print("  [AEC] Echo-cancel devices are not visible to sounddevice.")
    return False


def configure(mode: str, source_name: str, sink_name: str, aec_args: str = "") -> EchoCancel | None:
    """Startup entry point. Returns the active EchoCancel, or None if not in use."""
    if mode == "off":
        return None
    ec = setup_echo_cancel(source_name, sink_name, aec_args)
    if ec is None:
        return None
    if not route_audio(ec):
        ec.unload()
        return None
    return ec
