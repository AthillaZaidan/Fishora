"""Manage a lazily spawned CV worker subprocess that exits when idle.

Keeping PyTorch/timm/model weights inside a child process ensures that when the
worker exits after inactivity, the OS kernel immediately reclaims 100% of its
RSS without requiring container restarts or Docker socket access.
"""

from __future__ import annotations

import json
import logging
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def _read_json_line(
    proc: subprocess.Popen[bytes],
    buf: bytearray,
    deadline: float,
    timeout_label: float,
) -> dict[str, object]:
    """Read one JSON line using raw os.read() + select() under a hard deadline.

    Avoids mixing select() with Python's buffered TextIOWrapper.readline(),
    which can either block past the deadline on partial lines or stall when
    multiple lines arrive in a single OS read.
    """
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    while True:
        newline = buf.find(b"\n")
        if newline != -1:
            raw = bytes(buf[:newline]).strip()
            del buf[: newline + 1]
            if not raw:
                continue
            return json.loads(raw.decode("utf-8"))

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CV worker timed out after {timeout_label:.1f}s")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise TimeoutError(f"CV worker timed out after {timeout_label:.1f}s")

        chunk = os.read(fd, 65536)
        if not chunk:
            code = proc.poll()
            raise RuntimeError(f"CV worker exited unexpectedly (code={code})")
        buf.extend(chunk)


class IdleWorkerClassifier:
    """ClassifierProtocol proxy backed by an idle-exiting child process."""

    def __init__(
        self,
        export_dir: Path | str,
        device: str | None = None,
        idle_seconds: float = 180.0,
        request_timeout: float = 25.0,
        worker_cmd: Sequence[str] | None = None,
    ):
        if idle_seconds <= 0:
            raise ValueError("idle_seconds must be > 0")
        if request_timeout <= 0:
            raise ValueError("request_timeout must be > 0")
        self._export_dir = Path(export_dir)
        self._device = device
        self._idle_seconds = float(idle_seconds)
        self._request_timeout = float(request_timeout)
        self._custom_worker_cmd = worker_cmd is not None
        self._worker_cmd = list(worker_cmd) if worker_cmd is not None else self._default_cmd()

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._last_used = 0.0
        self._idle_timer: threading.Timer | None = None

    def _default_cmd(self) -> list[str]:
        cmd = [sys.executable, "-m", "apps.cv_service.worker", "--export-dir", str(self._export_dir)]
        if self._device:
            cmd.extend(["--device", self._device])
        return cmd

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def _stop_proc_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        proc = self._proc
        self._proc = None
        self._stdout_buf.clear()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            else:
                proc.wait(timeout=1.0)
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        logger.info("CV worker stopped (pid=%s)", proc.pid)

    def _schedule_idle_locked(self, delay: float | None = None) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        wait = self._idle_seconds if delay is None else max(0.05, float(delay))
        timer = threading.Timer(wait, self._maybe_stop_if_idle)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _maybe_stop_if_idle(self) -> None:
        with self._lock:
            # Ignore stale timers superseded by a newer request or close().
            if self._idle_timer is not threading.current_thread():
                return
            if self._proc is None or self._proc.poll() is not None:
                self._stop_proc_locked()
                return
            idle_for = time.monotonic() - self._last_used
            if idle_for >= self._idle_seconds:
                logger.info("CV worker idle for %.1fs; exiting to reclaim RAM", idle_for)
                self._stop_proc_locked()
            else:
                self._schedule_idle_locked(delay=self._idle_seconds - idle_for)

    def _ensure_worker_locked(self, deadline: float) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._stop_proc_locked()
        proc = subprocess.Popen(
            self._worker_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self._proc = proc
        self._stdout_buf.clear()
        try:
            msg = _read_json_line(proc, self._stdout_buf, deadline, self._request_timeout)
            if msg.get("event") != "ready":
                raise RuntimeError(f"CV worker failed to become ready: {msg.get('error', msg)}")
        except Exception:
            self._stop_proc_locked()
            raise
        logger.info("CV worker started (pid=%s)", proc.pid)
        return proc

    def predict(self, image: Image.Image | str | Path, top_k: int = 3) -> dict[str, object]:
        temp_path: str | None = None
        if isinstance(image, (str, Path)):
            image_path = str(image)
        else:
            # Apply EXIF orientation before writing lossless PNG; PIL's PNG writer
            # otherwise strips JPEG Orientation tags (e.g. portrait phone photos).
            oriented = ImageOps.exif_transpose(image)
            fd, temp_path = tempfile.mkstemp(prefix="fishora_cv_", suffix=".png")
            os.close(fd)
            oriented.save(temp_path, format="PNG", compress_level=1)
            image_path = temp_path

        try:
            # Single end-to-end deadline covering both cold worker spawn and prediction.
            deadline = time.monotonic() + self._request_timeout
            with self._lock:
                proc = self._ensure_worker_locked(deadline)
                assert proc.stdin is not None
                try:
                    payload = (json.dumps({"image_path": image_path, "top_k": int(top_k)}) + "\n").encode("utf-8")
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    reply = _read_json_line(proc, self._stdout_buf, deadline, self._request_timeout)
                except Exception:
                    self._stop_proc_locked()
                    raise
                if reply.get("device") == "cpu" and self._device != "cpu" and not self._custom_worker_cmd:
                    self._device = "cpu"
                    self._worker_cmd = self._default_cmd()
                self._last_used = time.monotonic()
                self._schedule_idle_locked()
                if not reply.get("ok"):
                    raise RuntimeError(f"CV worker error: {reply.get('error', 'unknown error')}")
                return reply["result"]  # type: ignore[return-value]
        finally:
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    def close(self) -> None:
        with self._lock:
            self._stop_proc_locked()
