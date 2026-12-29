"""Clarion developer inference SDK for stereo audio restoration.

Quickstart::

    import clarion

    model = clarion.load("upscale-1", weights="/path/to/model.safetensors")
    model.enhance_file("input.mp3", "output.wav")
"""

from __future__ import annotations

from pathlib import Path

import torch

from clarion.audio import read_audio, resample_audio, write_audio
from clarion.enhancer import AudioResult, BatchItemResult, BatchResult, Enhancer, FileResult
from clarion.exceptions import (
    AudioDecodeError,
    AudioValidationError,
    CheckpointFormatError,
    ClarionError,
    DeviceError,
    ModelNotFoundError,
    WeightsNotFoundError,
)
from clarion.models.base import BaseAudioModel
from clarion.models.clarion31 import Clarion31Stereo
from clarion.registry import MODEL_REGISTRY, ModelRegistry, ModelSpec, create_default_registry
from clarion.weights import (
    UPSCALE1_BIN_SHA256,
    CheckpointInfo,
    export_safetensors_bundle,
    inspect_checkpoint,
)

__version__ = "0.1.0"


def load(
    model_id: str = "upscale-1",
    *,
    weights: str | Path | None = None,
    weights_dir: str | Path | None = None,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype | None = "float32",
    verify_sha256: bool = False,
) -> Enhancer:
    """Load a registered Clarion model by ID (default ``"upscale-1"``).

    Local weights must be supplied via ``weights``, ``weights_dir``, or environment
    variables (``CLARION_UPSCALE_1_WEIGHTS`` / ``CLARION_WEIGHTS`` / ``CLARION_WEIGHTS_DIR``)
    until a verified public distribution source is configured.
    """
    return MODEL_REGISTRY.load(
        model_id,
        weights=weights,
        weights_dir=weights_dir,
        device=device,
        dtype=dtype,
        verify_sha256=verify_sha256,
    )


def list_models() -> list[ModelSpec]:
    """Return all model specifications registered in the default registry."""
    return MODEL_REGISTRY.list()


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a registered ``ModelSpec`` by canonical ID or alias."""
    return MODEL_REGISTRY.get(model_id)


def register_model(spec: ModelSpec, *, overwrite: bool = False) -> None:
    """Register a custom or future model in the global ``MODEL_REGISTRY``."""
    MODEL_REGISTRY.register(spec, overwrite=overwrite)


__all__ = [
    "__version__",
    "load",
    "list_models",
    "get_model_spec",
    "register_model",
    "MODEL_REGISTRY",
    "ModelRegistry",
    "ModelSpec",
    "create_default_registry",
    "Enhancer",
    "AudioResult",
    "FileResult",
    "BatchItemResult",
    "BatchResult",
    "BaseAudioModel",
    "Clarion31Stereo",
    "CheckpointInfo",
    "UPSCALE1_BIN_SHA256",
    "inspect_checkpoint",
    "export_safetensors_bundle",
    "read_audio",
    "write_audio",
    "resample_audio",
    "ClarionError",
    "ModelNotFoundError",
    "WeightsNotFoundError",
    "CheckpointFormatError",
    "AudioDecodeError",
    "AudioValidationError",
    "DeviceError",
]
