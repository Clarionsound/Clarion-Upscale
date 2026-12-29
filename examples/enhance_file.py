#!/usr/bin/env python3
"""Example: Restore a single audio file with Clarion Upscale 1."""

from __future__ import annotations

import argparse
from pathlib import Path

import clarion


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a single audio file using Clarion Upscale 1.")
    parser.add_argument("input", type=Path, help="Input audio file (WAV, FLAC, MP3, M4A, Opus, ...)")
    parser.add_argument("output", type=Path, help="Output audio file (e.g. output.wav)")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to local Upscale 1 weights (.bin or .safetensors)",
    )
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, cuda")
    parser.add_argument("--steps", type=int, default=2, help="Spectral Bridge ODE steps (default: 2)")
    args = parser.parse_args()

    model = clarion.load("upscale-1", weights=args.weights, device=args.device)
    result = model.enhance_file(args.input, args.output, steps=args.steps)
    print(
        f"Restored {result.duration_sec:.2f}s ({result.input_sample_rate}->{result.output_sample_rate} Hz, "
        f"{result.channels}ch) to {result.output_path} in {result.elapsed_sec:.2f}s "
        f"({result.realtime_factor:.2f}x RT on {result.device})"
    )


if __name__ == "__main__":
    main()
