"""Base protocol/interface for Clarion audio restoration models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import torch


class BaseAudioModel(ABC):
    """Abstract runtime adapter implemented by every registered Clarion architecture."""

    sample_rate: int
    channels: int
    hop_length: int

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Compute device hosting the model weights."""

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype:
        """Inference compute dtype."""

    @property
    @abstractmethod
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""

    @abstractmethod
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
        on_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Enhance native-rate stereo ``(N, 2)`` float32 audio in ``[-1, 1]``."""
