"""Unit and local-model tests for the idle-exiting CV worker subprocess."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from apps.cv_service.config import CVSettings
from apps.cv_service.main import create_cv_app
from apps.cv_service.worker_client import IdleWorkerClassifier

REAL_EXPORT_DIR = Path("ai/results/fishora_vit_b_gated/export")


def _write_fake_worker(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "fake_worker.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(script)]


def _blue_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 90, 160)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
def test_cv_settings_defaults_and_worker_env_aliases(monkeypatch):
    monkeypatch.setenv("FISHORA_CV_EXPORT_DIR", "ai/export")
    monkeypatch.setenv("FISHORA_CV_MODEL_VERSION", "v1")
    for key in (
        "FISHORA_CV_WARMUP",
        "FISHORA_CV_IDLE_WORKER_SECONDS",
        "FISHORA_CV_WORKER_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = CVSettings()
    assert defaults.warmup is True
    assert defaults.idle_worker_seconds == 0.0
    assert defaults.worker_timeout_seconds == 25.0

    monkeypatch.setenv("FISHORA_CV_WARMUP", "0")
    monkeypatch.setenv("FISHORA_CV_IDLE_WORKER_SECONDS", "180")
    monkeypatch.setenv("FISHORA_CV_WORKER_TIMEOUT_SECONDS", "45")

    configured = CVSettings()
    assert configured.warmup is False
    assert configured.idle_worker_seconds == 180.0
    assert configured.worker_timeout_seconds == 45.0


@pytest.mark.unit
def test_idle_worker_validates_positive_timeouts():
    with pytest.raises(ValueError, match="idle_seconds"):
        IdleWorkerClassifier("unused", idle_seconds=0)
    with pytest.raises(ValueError, match="request_timeout"):
        IdleWorkerClassifier("unused", request_timeout=0)


@pytest.mark.unit
def test_cv_app_skips_warmup_when_disabled():
    settings = CVSettings(
        export_dir="unused",
        model_version="lazy-test",
        warmup=False,
        idle_worker_seconds=10.0,
    )
    app = create_cv_app(settings=settings)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "model_version": "lazy-test",
            "worker_running": False,
        }


@pytest.mark.unit
def test_worker_spawns_lazily_reuses_pid_resets_timer_exits_and_respawns(tmp_path):
    cmd = _write_fake_worker(
        tmp_path,
        """
        import json, os, sys
        print(json.dumps({"event": "ready", "pid": os.getpid()}), flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            assert os.path.isfile(req["image_path"])
            print(json.dumps({
                "ok": True,
                "result": {
                    "status": "confident_prediction",
                    "prediction": {"label": "nila", "confidence": 0.95},
                    "top_candidates": [{"label": "nila", "confidence": 0.95}],
                    "threshold": 0.5,
                    "worker_pid": os.getpid(),
                },
            }), flush=True)
        """,
    )
    proxy = IdleWorkerClassifier("unused", idle_seconds=0.25, request_timeout=5.0, worker_cmd=cmd)
    try:
        assert proxy.is_running is False

        r1 = proxy.predict(Image.new("RGB", (16, 16), (0, 0, 0)))
        pid1 = r1["worker_pid"]
        assert proxy.is_running is True
        assert proxy.pid == pid1

        # Activity before timeout resets the idle timer and reuses the same worker.
        time.sleep(0.14)
        r2 = proxy.predict(Image.new("RGB", (16, 16), (255, 0, 0)))
        assert r2["worker_pid"] == pid1

        # After idle_seconds elapse, worker exits cleanly.
        time.sleep(0.4)
        assert proxy.is_running is False
        assert proxy.pid is None

        # Next request spawns a fresh worker PID.
        r3 = proxy.predict(Image.new("RGB", (16, 16), (0, 255, 0)))
        assert r3["worker_pid"] != pid1
        assert proxy.is_running is True
    finally:
        proxy.close()
        assert proxy.is_running is False


@pytest.mark.unit
def test_worker_crash_and_timeout_cleanup(tmp_path):
    crash_cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys
        print(json.dumps({"event": "ready"}), flush=True)
        sys.stdin.readline()
        sys.exit(3)
        """,
    )
    crash_proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=3.0, worker_cmd=crash_cmd)
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        crash_proxy.predict(Image.new("RGB", (8, 8)))
    assert crash_proxy.is_running is False

    hang_cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys, time
        print(json.dumps({"event": "ready"}), flush=True)
        sys.stdin.readline()
        time.sleep(10)
        """,
    )
    hang_proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=0.3, worker_cmd=hang_cmd)
    with pytest.raises(TimeoutError, match="timed out"):
        hang_proxy.predict(Image.new("RGB", (8, 8)))
    assert hang_proxy.is_running is False


@pytest.mark.unit
def test_worker_preserves_exif_orientation_on_jpeg_images(tmp_path):
    cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys
        from PIL import Image
        print(json.dumps({"event": "ready"}), flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            with Image.open(req["image_path"]) as im:
                size = list(im.size)
            print(json.dumps({
                "ok": True,
                "result": {
                    "status": "confident_prediction",
                    "prediction": {"label": "nila", "confidence": 0.9},
                    "top_candidates": [{"label": "nila", "confidence": 0.9}],
                    "threshold": 0.5,
                    "size": size,
                },
            }), flush=True)
        """,
    )
    # 20x10 JPEG with EXIF Orientation=6 (90 deg CW -> visual 10x20).
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.new("RGB", (20, 10), (10, 20, 30)).save(buf, format="JPEG", exif=exif)
    jpeg = Image.open(io.BytesIO(buf.getvalue()))

    proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=5.0, worker_cmd=cmd)
    try:
        res = proxy.predict(jpeg)
        assert res["size"] == [10, 20]
    finally:
        proxy.close()


@pytest.mark.unit
def test_worker_timeout_on_partial_line_and_combined_startup_plus_predict(tmp_path):
    # Partial line without newline must still time out rather than blocking readline().
    partial_cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys, time
        print(json.dumps({"event": "ready"}), flush=True)
        sys.stdin.readline()
        sys.stdout.write('{"ok": true')
        sys.stdout.flush()
        time.sleep(10)
        """,
    )
    partial_proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=0.3, worker_cmd=partial_cmd)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        partial_proxy.predict(Image.new("RGB", (8, 8)))
    assert time.monotonic() - t0 < 2.0
    assert partial_proxy.is_running is False

    # Startup (0.2s) + predict (0.25s) must share one request_timeout (0.3s) budget.
    slow_both_cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys, time
        time.sleep(0.2)
        print(json.dumps({"event": "ready"}), flush=True)
        sys.stdin.readline()
        time.sleep(0.25)
        print(json.dumps({"ok": True, "result": {}}), flush=True)
        """,
    )
    slow_proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=0.3, worker_cmd=slow_both_cmd)
    with pytest.raises(TimeoutError, match="timed out"):
        slow_proxy.predict(Image.new("RGB", (8, 8)))
    assert slow_proxy.is_running is False


@pytest.mark.unit
def test_worker_handles_coalesced_lines_without_false_timeout(tmp_path):
    # Emit ready + blank lines coalesced in one write so raw os.read() buffers them together.
    coalesced_cmd = _write_fake_worker(
        tmp_path,
        """
        import json, os, sys
        os.write(1, b'\\n{"event": "ready"}\\n\\n')
        for line in sys.stdin:
            os.write(1, b'\\n' + json.dumps({
                "ok": True,
                "result": {
                    "status": "confident_prediction",
                    "prediction": {"label": "nila", "confidence": 0.9},
                    "top_candidates": [{"label": "nila", "confidence": 0.9}],
                    "threshold": 0.5,
                },
            }).encode("utf-8") + b'\\n')
        """,
    )
    proxy = IdleWorkerClassifier("unused", idle_seconds=5.0, request_timeout=2.0, worker_cmd=coalesced_cmd)
    try:
        r1 = proxy.predict(Image.new("RGB", (8, 8)))
        r2 = proxy.predict(Image.new("RGB", (8, 8)))
        assert r1["status"] == "confident_prediction"
        assert r2["status"] == "confident_prediction"
    finally:
        proxy.close()


@pytest.mark.unit
def test_stale_idle_timer_does_not_overwrite_newer_timer(tmp_path):
    cmd = _write_fake_worker(
        tmp_path,
        """
        import json, sys, time
        print(json.dumps({"event": "ready"}), flush=True)
        for line in sys.stdin:
            time.sleep(0.15)
            print(json.dumps({"ok": True, "result": {"status": "ok"}}), flush=True)
        """,
    )
    proxy = IdleWorkerClassifier("unused", idle_seconds=0.1, request_timeout=5.0, worker_cmd=cmd)
    try:
        proxy.predict(Image.new("RGB", (8, 8)))
        # Start a second slow request right before the 0.1s timer fires so the
        # old timer wakes up while predict() holds self._lock.
        time.sleep(0.05)
        proxy.predict(Image.new("RGB", (8, 8)))
        active_timer = proxy._idle_timer
        assert active_timer is not None
        # Give any stale timer thread a brief moment to run and confirm it did not
        # replace the newer timer scheduled by the second predict().
        time.sleep(0.02)
        assert proxy._idle_timer is active_timer
        assert proxy.is_running is True
    finally:
        proxy.close()


@pytest.mark.skipif(
    not (REAL_EXPORT_DIR / "model_state_dict.pt").is_file(),
    reason="local fishora_vit_b_gated export not present",
)
def test_real_cv_worker_keeps_parent_free_of_torch_and_exits_on_idle():
    def rss_mb() -> float:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return int(out) / 1024.0

    rss_before = rss_mb()
    proxy = IdleWorkerClassifier(
        export_dir=REAL_EXPORT_DIR,
        device="cpu",
        idle_seconds=0.4,
        request_timeout=25.0,
    )
    try:
        assert proxy.is_running is False
        result = proxy.predict(Image.open(io.BytesIO(_blue_png_bytes())), top_k=3)
        assert result["status"] == "rejected_not_fish"
        assert proxy.is_running is True

        time.sleep(0.7)
        assert proxy.is_running is False
        rss_after = rss_mb()
        # Parent should never have loaded torch/timm/ViT-B weights (~333 MB).
        assert rss_after - rss_before < 40.0
    finally:
        proxy.close()
