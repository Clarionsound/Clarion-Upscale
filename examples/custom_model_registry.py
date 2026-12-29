#!/usr/bin/env python3
"""Example: Registering a custom model in an isolated Clarion ModelRegistry."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from clarion import BaseAudioModel, ModelRegistry, ModelSpec


class PassthroughRuntime(BaseAudioModel):
    """Minimal example runtime demonstrating how new model families plug into ModelRegistry."""

    def __init__(self, device: torch.device, dtype: torch.dtype):
        self._device = device
        self._dtype = dtype
        self.sample_rate = 44100
        self.channels = 2
        self.hop_length = 441

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_parameters(self) -> int:
        return 0

    def enhance_stereo_44k(
        self,
        wav_stereo: np.ndarray,
        *,
        steps: int,
        noise_scale: float,
        chunk_sec: float,
        context_sec: float,
        fade_ms: float,
        seed: int,
        on_progress=None,
    ) -> np.ndarray:
        if on_progress is not None:
            on_progress(1, 1)
        return np.clip(wav_stereo, -1.0, 1.0).astype(np.float32)


def main() -> None:
    registry = ModelRegistry()
    registry.register(
        ModelSpec(
            id="passthrough-demo",
            aliases=("demo-v1",),
            display_name="Passthrough Demo",
            family="demo",
            description="Minimal reference adapter showing custom ModelRegistry integration.",
            loader=lambda weights_path, device, dtype: PassthroughRuntime(device, dtype),
            default_filenames=("demo.bin",),
            env_vars=("CLARION_DEMO_WEIGHTS",),
        )
    )

    with tempfile.TemporaryDirectory() as td:
        weights_file = Path(td) / "demo.bin"
        weights_file.write_bytes(b"demo")
        model = registry.load("demo-v1", weights=weights_file, device="cpu")
        tone = np.zeros((4410, 2), dtype=np.float32)
        res = model.enhance(tone, sample_rate=44100)
        print(f"Loaded custom model '{model.model_id}' -> output shape {res.audio.shape} @ {res.sample_rate} Hz")


if __name__ == "__main__":
    main()
