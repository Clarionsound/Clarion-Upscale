"""Reusable model registry for Clarion audio models."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from clarion.device import resolve_device, resolve_dtype
from clarion.enhancer import Enhancer
from clarion.exceptions import CheckpointFormatError, ModelNotFoundError, WeightsNotFoundError
from clarion.models.base import BaseAudioModel
from clarion.weights import UPSCALE1_BIN_SHA256, load_clarion31_runtime, sha256_file

ModelLoaderFn = Callable[[Path, torch.device, torch.dtype], BaseAudioModel]


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for a model registered in ``ModelRegistry``."""

    id: str
    display_name: str
    family: str
    description: str
    loader: ModelLoaderFn
    aliases: tuple[str, ...] = ()
    sample_rate: int = 44100
    channels: int = 2
    hop_length: int = 441
    parameters: int = 24_879_115
    default_steps: int = 2
    default_noise_scale: float = 0.30
    default_chunk_sec: float = 3.0
    default_context_sec: float = 0.25
    default_fade_ms: float = 20.0
    default_filenames: tuple[str, ...] = ()
    env_vars: tuple[str, ...] = ()
    known_sha256: dict[str, str] = field(default_factory=dict)
    distribution_url: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "family": self.family,
            "description": self.description,
            "aliases": list(self.aliases),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "hop_length": self.hop_length,
            "parameters": self.parameters,
            "defaults": {
                "steps": self.default_steps,
                "noise_scale": self.default_noise_scale,
                "chunk_sec": self.default_chunk_sec,
                "context_sec": self.default_context_sec,
                "fade_ms": self.default_fade_ms,
            },
            "default_filenames": list(self.default_filenames),
            "env_vars": list(self.env_vars),
            "distribution_url": self.distribution_url,
        }


class ModelRegistry:
    """Registry mapping model IDs and aliases to specifications and loaders."""

    def __init__(self) -> None:
        self._specs: dict[str, ModelSpec] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def _norm(key: str) -> str:
        return key.strip().lower()

    def register(self, spec: ModelSpec, *, overwrite: bool = False) -> None:
        canonical = self._norm(spec.id)
        if not canonical:
            raise ValueError("ModelSpec.id must be a non-empty string.")
        if canonical in self._specs and not overwrite:
            raise ValueError(f"Model '{spec.id}' is already registered. Pass overwrite=True to replace it.")

        # Remove stale aliases if overwriting
        if overwrite and canonical in self._specs:
            old = self._specs[canonical]
            for old_alias in old.aliases:
                self._aliases.pop(self._norm(old_alias), None)
            self._aliases.pop(canonical, None)

        all_keys = [canonical, *(self._norm(a) for a in spec.aliases)]
        for k in all_keys:
            existing = self._aliases.get(k)
            if existing is not None and existing != canonical and not overwrite:
                raise ValueError(f"Alias '{k}' is already claimed by model '{existing}'.")

        self._specs[canonical] = spec
        for k in all_keys:
            self._aliases[k] = canonical

    def get(self, model_id: str) -> ModelSpec:
        key = self._norm(model_id)
        canonical = self._aliases.get(key)
        if canonical is None or canonical not in self._specs:
            available = ", ".join(sorted(s.id for s in self._specs.values())) or "(none)"
            raise ModelNotFoundError(
                f"Unknown Clarion model {model_id!r}. Registered models: {available}."
            )
        return self._specs[canonical]

    def list(self) -> list[ModelSpec]:
        return [self._specs[k] for k in sorted(self._specs)]

    def resolve_weights(
        self,
        spec: ModelSpec,
        *,
        weights: str | Path | None = None,
        weights_dir: str | Path | None = None,
    ) -> Path:
        """Resolve an explicit local weights file or directory for ``spec``.

        Resolution order:
          1. Explicit ``weights`` argument.
          2. Model-specific / generic environment variables (e.g. ``CLARION_UPSCALE_1_WEIGHTS``, ``CLARION_WEIGHTS``).
          3. Explicit ``weights_dir`` argument or ``CLARION_WEIGHTS_DIR`` environment variable,
             searching ``spec.default_filenames``.

        Until a verified public distribution source is configured on ``spec.distribution_url``,
        local weights must be supplied explicitly.
        """
        if weights is not None:
            p = Path(weights).expanduser()
            if not p.exists():
                raise WeightsNotFoundError(
                    f"Explicit weights path for '{spec.id}' does not exist: {p}"
                )
            return p

        for env_name in spec.env_vars:
            val = os.environ.get(env_name, "").strip()
            if val:
                p = Path(val).expanduser()
                if not p.exists():
                    raise WeightsNotFoundError(
                        f"Environment variable {env_name} points to a missing path: {p}"
                    )
                return p

        search_dirs: list[Path] = []
        if weights_dir is not None:
            search_dirs.append(Path(weights_dir).expanduser())
        env_dir = os.environ.get("CLARION_WEIGHTS_DIR", "").strip()
        if env_dir:
            search_dirs.append(Path(env_dir).expanduser())

        for directory in search_dirs:
            for filename in spec.default_filenames:
                candidate = directory / filename
                if candidate.is_file():
                    return candidate

        env_hint = spec.env_vars[0] if spec.env_vars else "CLARION_WEIGHTS"
        file_hint = spec.default_filenames[-1] if spec.default_filenames else "model.safetensors"
        dist_note = (
            f"Verified distribution source: {spec.distribution_url}"
            if spec.distribution_url
            else (
                "No verified public download source is configured yet for this model; "
                "automatic remote downloads are intentionally disabled."
            )
        )
        raise WeightsNotFoundError(
            f"Local weights for model '{spec.id}' were not found. {dist_note} "
            f"Pass weights='/path/to/{file_hint}' to clarion.load('{spec.id}', weights=...), "
            f"pass --weights on the CLI, or set {env_hint} or CLARION_WEIGHTS_DIR."
        )

    def load(
        self,
        model_id: str = "upscale-1",
        *,
        weights: str | Path | None = None,
        weights_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        dtype: str | torch.dtype | None = "float32",
        verify_sha256: bool = False,
    ) -> Enhancer:
        """Load a registered model onto ``device`` and return an ``Enhancer``."""
        spec = self.get(model_id)
        resolved_weights = self.resolve_weights(spec, weights=weights, weights_dir=weights_dir)
        resolved_device = resolve_device(device)
        resolved_dtype = resolve_dtype(dtype, resolved_device)

        if verify_sha256:
            target_file = resolved_weights
            if target_file.is_dir():
                for fname in spec.default_filenames:
                    cand = target_file / fname
                    if cand.is_file():
                        target_file = cand
                        break
            expected = spec.known_sha256.get(target_file.name)
            if expected is None:
                raise CheckpointFormatError(
                    f"Cannot verify SHA-256 for '{target_file.name}': no known reference digest "
                    f"is registered for that filename on '{spec.id}' "
                    f"(known files: {', '.join(sorted(spec.known_sha256)) or 'none'})."
                )
            actual = sha256_file(target_file)
            if actual.lower() != expected.lower():
                raise CheckpointFormatError(
                    f"SHA-256 verification failed for '{target_file}': expected {expected}, got {actual}."
                )

        runtime = spec.loader(resolved_weights, resolved_device, resolved_dtype)
        return Enhancer(spec=spec, runtime=runtime, weights_path=resolved_weights)


def create_default_registry() -> ModelRegistry:
    """Create a fresh ``ModelRegistry`` pre-populated with official Clarion models."""
    reg = ModelRegistry()
    reg.register(
        ModelSpec(
            id="upscale-1",
            aliases=("clarion-upscale-1", "clarion-3.1", "clarion31", "clarion31_stereo"),
            display_name="Clarion Upscale 1",
            family="clarion31_stereo",
            description=(
                "24.88M-parameter true-stereo spectral bridge flow-matching transformer "
                "(internal Clarion 3.1, 8 Dual-Axis BSNet layers, 44.1 kHz stereo)."
            ),
            loader=load_clarion31_runtime,
            sample_rate=44100,
            channels=2,
            hop_length=441,
            parameters=24_879_115,
            default_steps=2,
            default_noise_scale=0.30,
            default_chunk_sec=3.0,
            default_context_sec=0.25,
            default_fade_ms=20.0,
            default_filenames=(
                "model.safetensors",
                "clarion_upscale_1.safetensors",
                "clarion_3.1.bin",
            ),
            env_vars=("CLARION_UPSCALE_1_WEIGHTS", "CLARION_WEIGHTS"),
            known_sha256={
                "clarion_3.1.bin": UPSCALE1_BIN_SHA256,
            },
            distribution_url=None,
        )
    )
    return reg


MODEL_REGISTRY = create_default_registry()
