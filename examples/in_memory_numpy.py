#!/usr/bin/env python3
"""Example: In-memory NumPy restoration with RMS matching and peak limiting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

import clarion


def band_db(wav: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    mono = wav.mean(axis=1) if wav.ndim == 2 else wav
    spec = np.fft.rfft(mono.astype(np.float64))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    return float(10.0 * np.log10(np.mean(np.abs(spec[mask]) ** 2) + 1e-18))


def main() -> None:
    parser = argparse.ArgumentParser(description="In-memory NumPy Upscale 1 example.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input WAV file to load into memory",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional output WAV path")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=2.0, help="Clip duration to process")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    wav, sr = sf.read(str(args.input), dtype="float32")
    wav = wav[: int(args.seconds * sr)]

    model = clarion.load("upscale-1", weights=args.weights, device=args.device)
    res = model.enhance(
        wav,
        sr,
        steps=2,
        seed=0,
        level_mode="match_rms",
        peak_limit=0.99,
    )

    in_hf = band_db(wav, sr, 8500.0, 18000.0)
    out_hf = band_db(res.audio, res.sample_rate, 8500.0, 18000.0)
    print(f"Input shape:  {wav.shape} @ {sr} Hz | 8.5-18 kHz power: {in_hf:.2f} dB")
    print(f"Output shape: {res.audio.shape} @ {res.sample_rate} Hz | 8.5-18 kHz power: {out_hf:.2f} dB (delta: {out_hf - in_hf:+.2f} dB)")
    print(f"Elapsed: {res.elapsed_sec:.2f}s ({res.realtime_factor:.2f}x RT on {res.device})")

    if args.output is not None:
        res.save(args.output)
        print(f"Saved restored audio to {args.output}")


if __name__ == "__main__":
    main()
