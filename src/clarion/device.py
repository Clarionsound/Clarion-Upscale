"""Compute device and dtype resolution helpers."""

from __future__ import annotations

import torch

from clarion.exceptions import DeviceError

_VALID_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a user-supplied device selector to a validated ``torch.device``.

    ``"auto"`` selects CUDA if available, otherwise Apple Silicon MPS if available,
    otherwise CPU. Explicit unavailable backends raise ``DeviceError``.
    """
    if isinstance(device, torch.device):
        resolved = device
    else:
        raw = str(device).strip().lower()
        if not raw or raw == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        try:
            resolved = torch.device(raw)
        except (RuntimeError, ValueError) as exc:
            raise DeviceError(
                f"Invalid device specifier {device!r}. Expected 'auto', 'cpu', 'mps', 'cuda', or 'cuda:<index>'."
            ) from exc

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise DeviceError(
                f"Requested device '{resolved}', but CUDA is not available in this PyTorch environment. "
                "Use device='auto', 'mps' (Apple Silicon), or 'cpu'."
            )
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise DeviceError(
                f"Requested CUDA device index {resolved.index}, but only {torch.cuda.device_count()} CUDA device(s) exist."
            )
    elif resolved.type == "mps":
        mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if not mps_ok:
            raise DeviceError(
                "Requested device 'mps', but Apple Silicon MPS is not available on this host. "
                "Use device='auto' or device='cpu'."
            )
    elif resolved.type != "cpu":
        raise DeviceError(
            f"Unsupported device type {resolved.type!r}. Supported devices are 'cpu', 'mps', and 'cuda'."
        )
    return resolved


def resolve_dtype(dtype: str | torch.dtype | None, device: torch.device) -> torch.dtype:
    """Resolve and validate inference dtype for the target device.

    Clarion Upscale 1 uses float32 by default across CPU, MPS, and CUDA to preserve
    complex STFT accuracy and bit-exact parity with the reference model. On CUDA,
    ``bfloat16`` and ``float16`` are additionally supported for backbone autocast.
    """
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        resolved = dtype
    else:
        key = str(dtype).strip().lower()
        if key not in _VALID_DTYPES:
            raise DeviceError(
                f"Unsupported dtype {dtype!r}. Choose one of: 'float32', 'bfloat16', 'float16'."
            )
        resolved = _VALID_DTYPES[key]

    if resolved == torch.float32:
        return resolved

    if device.type == "cpu" and resolved == torch.float16:
        raise DeviceError(
            "dtype='float16' is not supported for Clarion inference on CPU. Use dtype='float32'."
        )
    if device.type == "mps" and resolved != torch.float32:
        raise DeviceError(
            f"dtype={str(resolved).replace('torch.', '')!r} is not supported for PyTorch MPS Clarion inference "
            "(STFT/iSTFT and complex layers require float32 on PyTorch MPS). "
            "Use dtype='float32', or use native Clarion Core MPSGraph for FP16 Apple Silicon execution."
        )
    return resolved
