"""Exception hierarchy for the Clarion inference SDK."""

from __future__ import annotations


class ClarionError(Exception):
    """Base exception for all Clarion SDK errors."""


class ModelNotFoundError(ClarionError):
    """Raised when a requested model ID is not present in the registry."""


class WeightsNotFoundError(ClarionError):
    """Raised when local weights for a model cannot be located."""


class CheckpointFormatError(ClarionError):
    """Raised when a checkpoint file is corrupted, unreadable, or incompatible with the model."""


class AudioDecodeError(ClarionError):
    """Raised when an input audio file cannot be decoded or an output file cannot be encoded."""


class AudioValidationError(ClarionError):
    """Raised when in-memory audio arrays, sample rates, or inference options are invalid."""


class DeviceError(ClarionError):
    """Raised when the requested compute device or dtype is unavailable or unsupported."""
