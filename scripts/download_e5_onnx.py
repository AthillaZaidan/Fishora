#!/usr/bin/env python3
"""Download pre-quantized INT8 multilingual-e5-base ONNX files for Fishora."""

from __future__ import annotations

import argparse
import pathlib
import urllib.request

FILES = [
    (
        "model_int8.onnx",
        "https://huggingface.co/Xenova/multilingual-e5-base/resolve/main/onnx/model_int8.onnx",
    ),
    (
        "tokenizer.json",
        "https://huggingface.co/intfloat/multilingual-e5-base/resolve/main/onnx/tokenizer.json",
    ),
]


def download(url: str, dest: pathlib.Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "fishora-onnx-fetcher"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            read += len(chunk)
            if total and read % (20 * 1024 * 1024) < 1024 * 1024:
                print(f"  {read / 1e6:6.1f} / {total / 1e6:6.1f} MB ({read * 100 / total:5.1f}%)", flush=True)
    tmp.replace(dest)
    print(f"[done] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("ai/results/e5-base-onnx-int8"),
        help="Target directory for model_int8.onnx and tokenizer.json",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES:
        download(url, args.out_dir / name)


if __name__ == "__main__":
    main()
