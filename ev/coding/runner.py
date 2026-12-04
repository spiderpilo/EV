"""Subprocess execution — argv lists only, never a shell."""
from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass


@dataclass
class ProcessResult:
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    cli_missing: bool = False


class SubprocessRunner:
    def run(self, cmd: list[str], *, cwd: str, env: dict[str, str],
            stdin: str, timeout: float) -> ProcessResult:
        try:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,  # own process group so timeouts can kill children
            )
        except FileNotFoundError:
            return ProcessResult(None, cli_missing=True)

        try:
            out, err = proc.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            return ProcessResult(None, out or "", err or "", timed_out=True)
        except BaseException:   # Ctrl+C / hangup: its own session means it wouldn't get the signal
            _kill_group(proc)
            raise
        return ProcessResult(proc.returncode, out, err)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError):
        proc.kill()
