"""Real inference smoke tests, structural invariants, and safetensors roundtrip."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import clarion

CKPT_31 = Path(os.environ.get("CLARION_TEST_BIN", "")).expanduser()


def _snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = (test - ref).astype(np.float64)
    return float(10.0 * np.log10((np.sum(ref64 ** 2) + 1e-12) / (np.sum(err64 ** 2) + 1e-12)))


@unittest.skipUnless(CKPT_31.is_file(), "Set CLARION_TEST_BIN to a local clarion_3.1.bin")
class TestUpscale1ParityAndSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        cls.fast_dev = "mps" if cls.has_mps else "cpu"
        cls.enhancer_cpu = clarion.load("upscale-1", weights=CKPT_31, device="cpu", verify_sha256=True)
        cls.enhancer_fast = (
            clarion.load("upscale-1", weights=CKPT_31, device="mps") if cls.has_mps else cls.enhancer_cpu
        )

    def test_structural_safety_invariants_and_short_clips(self) -> None:
        sr = 44100
        t = np.arange(sr // 2, dtype=np.float32) / float(sr)
        sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.12 * np.sin(2.0 * np.pi * 1760.0 * t)).astype(np.float32)

        # 1. Exact digital silence -> exact 0.0
        sil = np.zeros((sr // 4, 2), dtype=np.float32)
        out_sil = self.enhancer_fast.enhance(sil, sr).audio
        self.assertEqual(float(np.max(np.abs(out_sil))), 0.0)

        # 2. Exact mono stereo input (L == R) -> exact zero Side leak
        mono_st = np.stack([sig, sig], axis=1)
        out_mono_st = self.enhancer_fast.enhance(mono_st, sr).audio
        self.assertEqual(float(np.max(np.abs(out_mono_st[:, 0] - out_mono_st[:, 1]))), 0.0)

        # 3. 1D mono input preserves 1D shape
        out_mono_1d = self.enhancer_fast.enhance(sig, sr).audio
        self.assertEqual(out_mono_1d.shape, sig.shape)
        self.assertLess(float(np.max(np.abs(out_mono_1d - out_mono_st[:, 0]))), 1e-6)

        # 4. Hard-pan left-only and right-only -> exact 0.0 bleed into silent channel
        pan_l = np.stack([sig, np.zeros_like(sig)], axis=1)
        out_pan_l = self.enhancer_fast.enhance(pan_l, sr).audio
        self.assertEqual(float(np.max(np.abs(out_pan_l[:, 1]))), 0.0)
        self.assertGreater(float(np.max(np.abs(out_pan_l[:, 0]))), 0.05)

        pan_r = np.stack([np.zeros_like(sig), sig], axis=1)
        out_pan_r = self.enhancer_fast.enhance(pan_r, sr).audio
        self.assertEqual(float(np.max(np.abs(out_pan_r[:, 0]))), 0.0)
        self.assertGreater(float(np.max(np.abs(out_pan_r[:, 1]))), 0.05)

        # 5. Ultra-short clips (32, 441, 882 samples) succeed without reflect-pad errors
        for n in (32, 441, 882):
            short = np.stack([sig[:n], sig[:n] * 0.5], axis=1)
            out_short = self.enhancer_fast.enhance(short, sr).audio
            self.assertEqual(out_short.shape, (n, 2))
            self.assertTrue(np.all(np.isfinite(out_short)))

        # 6. Determinism with fixed seed
        a = self.enhancer_fast.enhance(pan_l, sr, seed=42).audio
        b = self.enhancer_fast.enhance(pan_l, sr, seed=42).audio
        self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

    def test_mps_parity_vs_cpu_when_available(self) -> None:
        if not self.has_mps:
            self.skipTest("MPS not available")
        sr = 44100
        seg = np.random.default_rng(7).normal(0, 0.1, (sr // 4, 2)).astype(np.float32)
        y_cpu = self.enhancer_cpu.enhance(seg, sr, seed=0).audio
        y_mps = self.enhancer_fast.enhance(seg, sr, seed=0).audio
        snr = _snr_db(y_cpu, y_mps)
        self.assertGreater(snr, 60.0, f"Expected CPU vs MPS parity > 60 dB SNR, got {snr:.2f} dB")

    def test_safetensors_export_and_exact_reload_parity(self) -> None:
        try:
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("safetensors not installed")

        sr = 44100
        seg = np.random.default_rng(7).normal(0, 0.1, (sr // 4, 2)).astype(np.float32)
        y_bin = self.enhancer_fast.enhance(seg, sr, seed=3).audio

        with tempfile.TemporaryDirectory() as td:
            report = clarion.export_safetensors_bundle(
                CKPT_31,
                td,
                verify_source_sha256=clarion.UPSCALE1_BIN_SHA256,
            )
            st_path = Path(report["safetensors_path"])
            self.assertTrue(st_path.is_file())
            self.assertTrue(Path(report["config_path"]).is_file())
            self.assertTrue(Path(report["checksums_path"]).is_file())

            info = clarion.inspect_checkpoint(st_path)
            self.assertEqual(info.format, "safetensors")
            self.assertEqual(info.arch, "clarion31_stereo")
            self.assertEqual(info.compatible_models, ("upscale-1",))

            # Load both by file path and by directory path
            enh_st = clarion.load("upscale-1", weights=st_path, device=self.fast_dev)
            y_st = enh_st.enhance(seg, sr, seed=3).audio
            self.assertEqual(float(np.max(np.abs(y_st - y_bin))), 0.0)

            enh_dir = clarion.load("upscale-1", weights=td, device=self.fast_dev)
            y_dir = enh_dir.enhance(seg, sr, seed=3).audio
            self.assertEqual(float(np.max(np.abs(y_dir - y_bin))), 0.0)


if __name__ == "__main__":
    unittest.main()
