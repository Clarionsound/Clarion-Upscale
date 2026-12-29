"""Audio decoding, resampling, channel preservation, level controls, and edge-case tests."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from clarion.audio import read_audio, resample_audio, write_audio
from clarion.enhancer import Enhancer
from clarion.exceptions import AudioDecodeError, AudioValidationError
from clarion.models.base import BaseAudioModel
from clarion.registry import ModelSpec


class _IdentityBoostRuntime(BaseAudioModel):
    """Deterministic lightweight runtime that preserves silence/mono and adds a tiny HF tone."""

    def __init__(self, gain: float = 1.0):
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self.sample_rate = 44100
        self.channels = 2
        self.hop_length = 441
        self.gain = gain

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_parameters(self) -> int:
        return 1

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
        out = np.clip(wav_stereo * self.gain, -1.0, 1.0).astype(np.float32)
        if np.max(np.abs(wav_stereo[:, 0])) == 0.0:
            out[:, 0] = 0.0
        if np.max(np.abs(wav_stereo[:, 1])) == 0.0:
            out[:, 1] = 0.0
        if np.max(np.abs(wav_stereo[:, 0] - wav_stereo[:, 1])) == 0.0:
            m = 0.5 * (out[:, 0] + out[:, 1])
            out[:, 0], out[:, 1] = m, m
        return out


def _make_dummy_enhancer(gain: float = 1.0) -> Enhancer:
    spec = ModelSpec(
        id="dummy-upscale",
        display_name="Dummy Upscale",
        family="dummy",
        description="Test runtime",
        loader=lambda p, d, dt: _IdentityBoostRuntime(gain=gain),
    )
    return Enhancer(spec=spec, runtime=_IdentityBoostRuntime(gain=gain), weights_path=Path("dummy.bin"))


def _sine_wave(sr: int, sec: float, freqs: tuple[float, ...]) -> np.ndarray:
    t = np.arange(int(round(sr * sec)), dtype=np.float64) / float(sr)
    cols = [0.3 * np.sin(2.0 * np.pi * f * t) for f in freqs]
    return np.stack(cols, axis=1).astype(np.float32)


class TestAudioEdgeCases(unittest.TestCase):
    def test_decoding_and_encoding_formats(self) -> None:
        wav = _sine_wave(44100, 0.5, (440.0, 660.0))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_wav = write_audio(d / "test.wav", wav, 44100)
            p_flac = write_audio(d / "test.flac", wav, 44100)
            p_ogg = write_audio(d / "test.ogg", wav, 44100)

            for p in (p_wav, p_flac, p_ogg):
                dec, sr = read_audio(p)
                self.assertEqual(sr, 44100)
                self.assertEqual(dec.shape[1], 2)
                self.assertEqual(dec.dtype, np.float32)

            if shutil.which("ffmpeg"):
                p_mp3 = d / "test.mp3"
                p_m4a = d / "test.m4a"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(p_wav), "-b:a", "64k", str(p_mp3)],
                    check=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(p_wav), "-c:a", "aac", "-b:a", "96k", str(p_m4a)],
                    check=True,
                )
                for p in (p_mp3, p_m4a):
                    dec, sr = read_audio(p)
                    self.assertEqual(sr, 44100)
                    self.assertEqual(dec.shape[1], 2)
                    self.assertGreater(len(dec), 10000)

                # Test writing mp3 through write_audio
                p_out_mp3 = write_audio(d / "out.mp3", wav, 44100)
                self.assertTrue(p_out_mp3.is_file())

    def test_resampling_various_sample_rates_and_48k_residual(self) -> None:
        enh = _make_dummy_enhancer(gain=1.0)
        for in_sr in (8000, 16000, 22050, 44100, 48000, 96000):
            x = _sine_wave(in_sr, 0.25, (330.0, 550.0))
            res_native = enh.enhance(x, in_sr, target_sample_rate="native")
            self.assertEqual(res_native.sample_rate, 44100)
            self.assertEqual(res_native.audio.shape[1], 2)
            self.assertAlmostEqual(res_native.duration_sec, 0.25, delta=0.01)

            res_input = enh.enhance(x, in_sr, target_sample_rate="input")
            self.assertEqual(res_input.sample_rate, in_sr)
            self.assertEqual(res_input.audio.shape, x.shape)

        # 48 kHz residual preservation: an identity model at 44.1 kHz leaves 48 kHz bit-close
        x48 = _sine_wave(48000, 0.3, (440.0, 880.0))
        res48 = enh.enhance(x48, 48000, target_sample_rate="input")
        self.assertEqual(res48.audio.shape, x48.shape)
        self.assertLess(float(np.max(np.abs(res48.audio - x48))), 1e-6)

    def test_channel_and_layout_preservation(self) -> None:
        enh = _make_dummy_enhancer(gain=1.0)

        # 1D mono
        mono_1d = _sine_wave(44100, 0.2, (440.0,))[:, 0]
        r1 = enh.enhance(mono_1d, 44100)
        self.assertEqual(r1.audio.ndim, 1)
        self.assertEqual(r1.channels, 1)
        self.assertEqual(r1.audio.shape, mono_1d.shape)

        # 2D mono (N, 1)
        mono_2d = mono_1d[:, None]
        r2 = enh.enhance(mono_2d, 44100)
        self.assertEqual(r2.audio.shape, mono_2d.shape)
        self.assertEqual(r2.channels, 1)

        # Channels-first stereo (2, N)
        st_cf = _sine_wave(44100, 0.2, (440.0, 660.0)).T.copy()
        r3 = enh.enhance(st_cf, 44100, channels_first=True)
        self.assertEqual(r3.audio.shape, st_cf.shape)
        self.assertEqual(r3.channels, 2)

        # Multichannel 5.1 (N, 6) and 3ch (N, 3)
        mc6 = _sine_wave(44100, 0.1, (200.0, 300.0, 400.0, 80.0, 500.0, 600.0))
        r6 = enh.enhance(mc6, 44100)
        self.assertEqual(r6.audio.shape, mc6.shape)
        self.assertEqual(r6.channels, 6)

        mc3 = _sine_wave(44100, 0.1, (200.0, 300.0, 400.0))
        r3ch = enh.enhance(mc3, 44100)
        self.assertEqual(r3ch.audio.shape, mc3.shape)
        self.assertEqual(r3ch.channels, 3)

        # File mono stays mono on disk
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sf.write(str(d / "mono.wav"), mono_1d, 44100)
            fres = enh.enhance_file(d / "mono.wav", d / "mono_out.wav")
            self.assertEqual(fres.channels, 1)
            info = sf.info(str(d / "mono_out.wav"))
            self.assertEqual(info.channels, 1)

    def test_tensor_api_shapes_and_dtypes(self) -> None:
        enh = _make_dummy_enhancer(gain=1.0)
        t1 = torch.randn(4410, dtype=torch.float32) * 0.2
        y1, sr1 = enh.enhance_tensor(t1, 44100)
        self.assertEqual(y1.shape, t1.shape)
        self.assertEqual(sr1, 44100)

        t2 = torch.randn(2, 4410, dtype=torch.float32) * 0.2
        y2, sr2 = enh.enhance_tensor(t2, 44100)
        self.assertEqual(y2.shape, t2.shape)
        self.assertEqual(sr2, 44100)

        t3 = torch.randn(3, 2, 4410, dtype=torch.float32) * 0.2
        y3, sr3 = enh.enhance_tensor(t3, 44100)
        self.assertEqual(y3.shape, t3.shape)
        self.assertEqual(sr3, 44100)

    def test_levels_pcm_integers_over0db_rms_and_peak_limit(self) -> None:
        # RMS match test with gain=1.5 runtime
        enh_loud = _make_dummy_enhancer(gain=1.5)
        x = _sine_wave(44100, 0.2, (440.0, 550.0)) * 0.5  # peak ~0.15
        res_rms = enh_loud.enhance(x, 44100, level_mode="match_rms")
        in_rms = float(np.sqrt(np.mean(x ** 2)))
        out_rms = float(np.sqrt(np.mean(res_rms.audio ** 2)))
        self.assertAlmostEqual(in_rms, out_rms, places=4)

        # Peak limit test
        x_loud = _sine_wave(44100, 0.2, (440.0, 550.0)) * 2.5  # peak ~0.75 * 1.5 -> > 1.0
        res_lim = enh_loud.enhance(x_loud, 44100, peak_limit=0.85)
        self.assertLessEqual(float(np.max(np.abs(res_lim.audio))), 0.8501)

        # Over-0 dBFS float input should not flat-top clip
        enh = _make_dummy_enhancer(gain=1.0)
        x_hot = _sine_wave(44100, 0.2, (440.0, 550.0)) * 6.0  # peak ~1.8
        res_hot = enh.enhance(x_hot, 44100)
        self.assertLessEqual(float(np.max(np.abs(res_hot.audio))), 0.99)
        corr = float(np.corrcoef(x_hot[:, 0], res_hot.audio[:, 0])[0, 1])
        self.assertGreater(corr, 0.9999)

        # int16 input array
        x_i16 = (x * 32767.0).astype(np.int16)
        res_i16 = enh.enhance(x_i16, 44100)
        self.assertEqual(res_i16.audio.dtype, np.float32)
        self.assertLess(float(np.max(np.abs(res_i16.audio - x))), 1e-3)

        # Exact digital silence
        silence = np.zeros((4410, 2), dtype=np.float32)
        res_sil = enh.enhance(silence, 44100, level_mode="match_rms")
        self.assertEqual(float(np.max(np.abs(res_sil.audio))), 0.0)

    def test_validation_and_decode_errors(self) -> None:
        enh = _make_dummy_enhancer()
        x = np.zeros((441, 2), dtype=np.float32)

        with self.assertRaises(AudioValidationError):
            enh.enhance(np.array([], dtype=np.float32), 44100)
        with self.assertRaises(AudioValidationError):
            enh.enhance(np.zeros((1, 2, 100), dtype=np.float32), 44100)
        bad_nan = x.copy()
        bad_nan[10, 0] = np.nan
        with self.assertRaises(AudioValidationError):
            enh.enhance(bad_nan, 44100)
        with self.assertRaises(AudioValidationError):
            enh.enhance(x, 0)
        with self.assertRaises(AudioValidationError):
            enh.enhance(x, 44100, steps=0)
        with self.assertRaises(AudioValidationError):
            enh.enhance(x, 44100, chunk_sec=-1.0)
        with self.assertRaises(AudioValidationError):
            enh.enhance(x, 44100, peak_limit=1.5)

        with tempfile.TemporaryDirectory() as td:
            bad_file = Path(td) / "bad.wav"
            bad_file.write_bytes(b"not valid audio data")
            with self.assertRaises(AudioDecodeError):
                read_audio(bad_file)


if __name__ == "__main__":
    unittest.main()
