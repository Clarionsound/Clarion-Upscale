"""End-to-end CLI tests for `clarion upscale`, `clarion batch`, `clarion models` and `clarion info`."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from clarion.cli import main as cli_main

CKPT_31 = Path(os.environ.get("CLARION_TEST_BIN", "")).expanduser()


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = cli_main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestClarionCLI(unittest.TestCase):
    def test_models_command(self) -> None:
        rc, out, err = _run_cli("models", "--json")
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(any(m["id"] == "upscale-1" for m in data))

    def test_info_command_on_upscale1(self) -> None:
        if not CKPT_31.is_file():
            self.skipTest("Set CLARION_TEST_BIN to a local clarion_3.1.bin")
        rc, out, err = _run_cli("info", str(CKPT_31), "--json")
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["arch"], "clarion31_stereo")
        self.assertEqual(data["compatible_models"], ["upscale-1"])

    @unittest.skipUnless(find_spec("safetensors"), "safetensors not installed")
    def test_export_rejects_checksum_mismatch_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "tampered.bin"
            source.write_bytes(b"invalid")
            with mock.patch("clarion.weights.torch.load") as load:
                rc, _, err = _run_cli("export-weights", str(source), td, "--verify-release-sha256")
            load.assert_not_called()
            self.assertEqual(rc, 2)
            self.assertIn("SHA-256 mismatch", err)
            self.assertFalse((Path(td) / "model.safetensors").exists())

    def test_missing_weights_returns_nonzero_and_helpful_error(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CLARION_UPSCALE_1_WEIGHTS", "CLARION_WEIGHTS", "CLARION_WEIGHTS_DIR")
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, clean_env, clear=True):
            rc, _out, err = _run_cli("upscale", str(Path(td) / "input.wav"), "-o", str(Path(td) / "out.wav"))
            self.assertNotEqual(rc, 0)
            self.assertIn("weights", err.lower())

    @unittest.skipUnless(CKPT_31.is_file(), "Missing checkpoint")
    def test_upscale_mp3_and_batch_directory_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sr = 44100
            t = np.arange(sr // 2) / sr
            clip = 0.2 * np.column_stack([np.sin(2 * np.pi * hz * t) for hz in (440, 660)])
            d = Path(td)
            in_wav = d / "clip.wav"
            sf.write(str(in_wav), clip, sr)

            # Encode a real MP3 if ffmpeg is available; otherwise test WAV directly
            if shutil.which("ffmpeg"):
                in_file = d / "input.mp3"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_wav), "-b:a", "48k", str(in_file)],
                    check=True,
                )
            else:
                in_file = in_wav

            out_wav = d / "output.wav"
            rc, out, err = _run_cli(
                "upscale",
                str(in_file),
                "-o",
                str(out_wav),
                "--weights",
                str(CKPT_31),
                "--device",
                "auto",
                "--json",
            )
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertTrue(out_wav.is_file())
            self.assertEqual(res["output_sample_rate"], 44100)
            self.assertEqual(res["channels"], 2)

            # Batch test with nested folder + one corrupt file
            batch_in = d / "batch_in"
            nested = batch_in / "album"
            nested.mkdir(parents=True)
            sf.write(str(batch_in / "a.wav"), clip, sr)
            sf.write(str(nested / "b.wav"), clip[:, 0], sr)  # mono file
            (nested / "corrupt.wav").write_bytes(b"corrupt audio")

            batch_out = d / "batch_out"
            rc_b, out_b, _err_b = _run_cli(
                "batch",
                str(batch_in),
                "--output-dir",
                str(batch_out),
                "--recursive",
                "--suffix",
                "_up",
                "--weights",
                str(CKPT_31),
                "--device",
                "auto",
                "--json",
            )
            # Non-zero exit code because corrupt.wav failed, while good files still completed!
            self.assertEqual(rc_b, 1)
            report = json.loads(out_b)
            self.assertEqual(report["succeeded"], 2)
            self.assertEqual(report["failed"], 1)
            self.assertTrue((batch_out / "a_up.wav").is_file())
            self.assertTrue((batch_out / "album" / "b_up.wav").is_file())
            self.assertEqual(sf.info(str(batch_out / "album" / "b_up.wav")).channels, 1)


if __name__ == "__main__":
    unittest.main()
