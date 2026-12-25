"""Isolated CV inference worker communicating over JSON lines.

Run via ``python -m apps.cv_service.worker --export-dir ... --device ...``.
Redirects ``sys.stdout`` to ``sys.stderr`` so third-party library prints never
corrupt the dedicated protocol stream on the original stdout fd.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from apps.cv_service.runtime import load_classifier

logger = logging.getLogger(__name__)


def _emit(proto, payload: dict[str, object]) -> None:
    proto.write(json.dumps(payload) + "\n")
    proto.flush()


def run_worker(export_dir: Path, device: str | None, proto) -> int:
    current_device = device
    classifier = load_classifier(export_dir, current_device)
    _emit(proto, {"event": "ready", "pid": os.getpid()})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "shutdown":
                _emit(proto, {"ok": True, "event": "bye"})
                return 0
            image_path = req["image_path"]
            top_k = int(req.get("top_k", 3))
            try:
                result = classifier.predict(image_path, top_k=top_k)
            except RuntimeError as exc:
                # Mirror in-process CUDA -> CPU fallback on long-running laptops.
                if "cuda" not in str(exc).lower() or current_device == "cpu":
                    raise
                logger.exception("GPU inference failed in worker; reloading on CPU")
                current_device = "cpu"
                classifier = load_classifier(export_dir, current_device)
                result = classifier.predict(image_path, top_k=top_k)
            _emit(proto, {"ok": True, "result": result})
        except Exception as exc:
            logger.exception("worker prediction failed")
            _emit(proto, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True, type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    # Reserve fd 1 for structured JSON messages; send accidental prints to stderr.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    try:
        return run_worker(args.export_dir, args.device, proto)
    except Exception as exc:
        logger.exception("worker failed to start")
        _emit(proto, {"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        proto.close()


if __name__ == "__main__":
    raise SystemExit(main())
