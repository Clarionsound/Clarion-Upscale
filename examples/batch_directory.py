#!/usr/bin/env python3
"""Example: Batch-restore a directory of audio files with progress reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import clarion


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-upscale audio files with Clarion Upscale 1.")
    parser.add_argument("input_dir", type=Path, help="Directory of audio files")
    parser.add_argument("output_dir", type=Path, help="Output directory")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    model = clarion.load("upscale-1", weights=args.weights, device=args.device)

    def on_done(idx: int, total: int, item: clarion.BatchItemResult) -> None:
        status = "OK" if item.ok else f"ERR ({item.error})"
        print(f"[{idx}/{total}] {item.input_path.name}: {status}")

    report = model.enhance_batch(
        args.input_dir,
        args.output_dir,
        recursive=args.recursive,
        suffix="_upscaled",
        overwrite=args.overwrite,
        on_file_complete=on_done,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
