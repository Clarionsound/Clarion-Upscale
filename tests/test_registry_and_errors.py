"""Tests for the Clarion model registry, local weights resolution, and error diagnostics."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import clarion
from clarion.exceptions import (
    CheckpointFormatError,
    DeviceError,
    ModelNotFoundError,
    WeightsNotFoundError,
)
from clarion.models.base import BaseAudioModel
from clarion.registry import ModelRegistry, ModelSpec, create_default_registry

CKPT_31 = Path(os.environ.get("CLARION_TEST_BIN", "")).expanduser()


class _DummyRuntime(BaseAudioModel):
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
        return 1234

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
        return np.clip(wav_stereo * 0.5, -1.0, 1.0).astype(np.float32)


class TestRegistryAndErrors(unittest.TestCase):
    def test_default_registry_contains_upscale_1_and_aliases(self) -> None:
        models = clarion.list_models()
        ids = [m.id for m in models]
        self.assertIn("upscale-1", ids)

        spec = clarion.get_model_spec("upscale-1")
        self.assertEqual(spec.family, "clarion31_stereo")
        self.assertEqual(spec.sample_rate, 44100)
        self.assertEqual(spec.channels, 2)
        self.assertIsNone(spec.distribution_url)

        for alias in ("UPSCALE-1", "clarion-upscale-1", "clarion-3.1", "clarion31"):
            self.assertEqual(clarion.get_model_spec(alias).id, "upscale-1")

    def test_unknown_model_raises_helpful_error(self) -> None:
        with self.assertRaises(ModelNotFoundError) as ctx:
            clarion.get_model_spec("nonexistent-model-99")
        self.assertIn("upscale-1", str(ctx.exception))

    def test_isolated_registry_custom_model_registration(self) -> None:
        reg = ModelRegistry()
        spec = ModelSpec(
            id="demo-model",
            aliases=("demo",),
            display_name="Demo Model",
            family="dummy",
            description="Test dummy model",
            loader=lambda p, dev, dt: _DummyRuntime(dev, dt),
            default_filenames=("demo.bin",),
            env_vars=("CLARION_DEMO_WEIGHTS",),
        )
        reg.register(spec)
        self.assertEqual(reg.get("demo").id, "demo-model")

        with self.assertRaises(ValueError):
            reg.register(spec)

        reg.register(spec, overwrite=True)

        with tempfile.TemporaryDirectory() as td:
            fake_w = Path(td) / "demo.bin"
            fake_w.write_bytes(b"placeholder")
            enhancer = reg.load("demo", weights=fake_w, device="cpu")
            audio = np.ones((4410, 2), dtype=np.float32) * 0.4
            res = enhancer.enhance(audio, 44100)
            self.assertEqual(res.sample_rate, 44100)
            self.assertEqual(res.audio.shape, (4410, 2))
            self.assertTrue(np.allclose(res.audio, 0.2, atol=1e-6))

    def test_weights_resolution_precedence_and_no_implicit_download(self) -> None:
        reg = create_default_registry()
        spec = reg.get("upscale-1")

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CLARION_UPSCALE_1_WEIGHTS", "CLARION_WEIGHTS", "CLARION_WEIGHTS_DIR")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(WeightsNotFoundError) as ctx:
                reg.resolve_weights(spec)
            msg = str(ctx.exception)
            self.assertIn("No verified public download source", msg)
            self.assertIn("CLARION_UPSCALE_1_WEIGHTS", msg)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f_explicit = d / "explicit.bin"
            f_env_specific = d / "specific.bin"
            f_env_generic = d / "generic.bin"
            f_dir = d / "clarion_3.1.bin"
            for f in (f_explicit, f_env_specific, f_env_generic, f_dir):
                f.write_bytes(b"x")

            env_all = {
                **clean_env,
                "CLARION_UPSCALE_1_WEIGHTS": str(f_env_specific),
                "CLARION_WEIGHTS": str(f_env_generic),
                "CLARION_WEIGHTS_DIR": str(d),
            }
            with mock.patch.dict(os.environ, env_all, clear=True):
                self.assertEqual(reg.resolve_weights(spec, weights=f_explicit), f_explicit)
                self.assertEqual(reg.resolve_weights(spec), f_env_specific)

            env_generic = {**clean_env, "CLARION_WEIGHTS": str(f_env_generic), "CLARION_WEIGHTS_DIR": str(d)}
            with mock.patch.dict(os.environ, env_generic, clear=True):
                self.assertEqual(reg.resolve_weights(spec), f_env_generic)

            env_dir_only = {**clean_env, "CLARION_WEIGHTS_DIR": str(d)}
            with mock.patch.dict(os.environ, env_dir_only, clear=True):
                self.assertEqual(reg.resolve_weights(spec), f_dir)

            with mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(reg.resolve_weights(spec, weights_dir=d), f_dir)

    def test_device_and_dtype_errors(self) -> None:
        from clarion.device import resolve_device, resolve_dtype

        with self.assertRaises(DeviceError):
            resolve_device("not_a_real_device")
        if not torch.cuda.is_available():
            with self.assertRaises(DeviceError):
                resolve_device("cuda")
        with self.assertRaises(DeviceError):
            resolve_dtype("float16", torch.device("cpu"))
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            with self.assertRaises(DeviceError):
                resolve_dtype("float16", torch.device("mps"))

    def test_legacy_and_corrupt_checkpoints_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for name in ("ClarionStereoFlow", "ClarionFlow"):
                legacy = Path(td) / "legacy.bin"
                torch.save({"model_name": name, "state_dict": {"x": torch.zeros(1)}}, legacy)
                with self.assertRaisesRegex(CheckpointFormatError, "legacy"):
                    clarion.load(weights=legacy, device="cpu")

            bad = Path(td) / "corrupt.bin"
            bad.write_bytes(b"this is not a torch checkpoint")
            with self.assertRaises(CheckpointFormatError):
                clarion.load("upscale-1", weights=bad, device="cpu")

    def test_verify_sha256_check(self) -> None:
        if not CKPT_31.is_file():
            self.skipTest("Set CLARION_TEST_BIN to a local clarion_3.1.bin")

        info = clarion.inspect_checkpoint(CKPT_31)
        self.assertEqual(info.arch, "clarion31_stereo")
        self.assertEqual(info.compatible_models, ("upscale-1",))
        self.assertEqual(info.sha256, clarion.UPSCALE1_BIN_SHA256)

    def test_tampered_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "clarion_3.1.bin"
            tampered.write_bytes(b"tampered")
            with self.assertRaises(CheckpointFormatError) as ctx:
                clarion.load("upscale-1", weights=tampered, device="cpu", verify_sha256=True)
            self.assertIn("SHA-256 verification failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
