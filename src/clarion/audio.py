"""Audio decoding, encoding, resampling, channel validation, and level helpers."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import soundfile as sf
from scipy import signal

from clarion.exceptions import AudioDecodeError, AudioValidationError

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".flac",
        ".ogg",
        ".oga",
        ".aiff",
        ".aif",
        ".aifc",
        ".caf",
        ".mp3",
        ".m4a",
        ".aac",
        ".opus",
        ".webm",
        ".wma",
        ".mp4",
        ".mkv",
        ".mov",
    }
)

_SOUNDFILE_WRITE_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".ogg", ".oga", ".aiff", ".aif", ".aifc", ".caf"}
)

_FFMPEG_WRITE_CODECS: dict[str, list[str]] = {
    ".mp3": ["-c:a", "libmp3lame", "-q:a", "0"],
    ".m4a": ["-c:a", "aac", "-b:a", "256k"],
    ".aac": ["-c:a", "aac", "-b:a", "256k"],
    ".opus": ["-c:a", "libopus", "-b:a", "192k"],
    ".webm": ["-c:a", "libopus", "-b:a", "192k"],
}


def find_ffmpeg() -> str | None:
    """Return the path to the ``ffmpeg`` binary if available on ``PATH``."""
    return shutil.which("ffmpeg")


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file as contiguous ``float32`` with shape ``(samples, channels)``.

    Uses ``soundfile`` directly for WAV/FLAC/OGG/AIFF/CAF (and MP3 when supported by
    the installed libsndfile), and falls back to ``ffmpeg`` decoding to 32-bit float WAV
    for MP3, M4A, AAC, Opus, WebM, and container formats.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Input audio file not found: {src}")
    if not src.is_file():
        raise AudioDecodeError(f"Input path is not a file: {src}")

    sf_err: Exception | None = None
    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            raise AudioDecodeError(f"Decoded audio file is empty: {src}")
        return np.ascontiguousarray(data, dtype=np.float32), int(sr)
    except AudioDecodeError:
        raise
    except Exception as exc:
        sf_err = exc

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise AudioDecodeError(
            f"Could not decode '{src}' with soundfile ({sf_err}), and 'ffmpeg' was not found on PATH. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' or 'apt install ffmpeg') to decode MP3/AAC/M4A/Opus files, "
            "or convert the input to WAV/FLAC."
        ) from sf_err

    with tempfile.TemporaryDirectory(prefix="clarion_dec_") as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded.wav"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vn",
            "-c:a",
            "pcm_f32le",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_wav.is_file():
            stderr = (proc.stderr or "").strip()
            raise AudioDecodeError(
                f"Failed to decode '{src}' via soundfile ({sf_err}) and ffmpeg "
                f"(exit {proc.returncode}: {stderr or 'unknown error'})."
            ) from sf_err
        try:
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        except Exception as exc:
            raise AudioDecodeError(f"Failed reading ffmpeg-decoded audio for '{src}': {exc}") from exc

    if data.size == 0 or sr <= 0:
        raise AudioDecodeError(f"Decoded audio file is empty: {src}")
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def write_audio(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    *,
    subtype: str | None = None,
    overwrite: bool = True,
) -> Path:
    """Write ``float32`` audio ``(samples,)`` or ``(samples, channels)`` to disk.

    Supports WAV, FLAC, OGG, AIFF, and CAF natively via ``soundfile``, and MP3,
    M4A, AAC, Opus, and WebM via ``ffmpeg`` when available.
    """
    dst = Path(path)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists (pass overwrite=True to replace): {dst}")
    if sample_rate <= 0:
        raise AudioValidationError(f"Invalid output sample rate: {sample_rate}")

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise AudioValidationError("Cannot write an empty audio buffer.")
    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Output audio contains NaN or Inf values.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower() or ".wav"

    if ext in _SOUNDFILE_WRITE_EXTENSIONS:
        resolved_subtype = subtype
        if resolved_subtype is None and ext == ".wav":
            resolved_subtype = "PCM_16"
        try:
            sf.write(str(dst), arr, int(sample_rate), subtype=resolved_subtype)
        except Exception as exc:
            raise AudioDecodeError(f"Failed writing audio to '{dst}': {exc}") from exc
        return dst

    if ext in _FFMPEG_WRITE_CODECS:
        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            raise AudioDecodeError(
                f"Writing '{ext}' files requires 'ffmpeg' on PATH. "
                "Install ffmpeg or write to a lossless format such as .wav or .flac."
            )
        with tempfile.TemporaryDirectory(prefix="clarion_enc_") as tmpdir:
            tmp_wav = Path(tmpdir) / "source.wav"
            sf.write(str(tmp_wav), arr, int(sample_rate), subtype="FLOAT")
            cmd = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_wav),
                *_FFMPEG_WRITE_CODECS[ext],
                str(dst),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not dst.is_file():
                stderr = (proc.stderr or "").strip()
                raise AudioDecodeError(
                    f"Failed encoding '{dst}' with ffmpeg (exit {proc.returncode}: {stderr or 'unknown error'})."
                )
        return dst

    raise AudioDecodeError(
        f"Unsupported output audio extension '{ext}'. "
        "Supported extensions: .wav, .flac, .ogg, .aiff, .caf, .mp3, .m4a, .aac, .opus."
    )


def normalize_input_array(
    audio: np.ndarray,
    *,
    channels_first: bool = False,
) -> tuple[np.ndarray, int, bool]:
    """Convert an in-memory NumPy array to float32 ``(samples, channels)``.

    Returns ``(arr_2d, orig_ndim, was_channels_first)``. Accepts floating-point and
    standard PCM integer arrays (``int16``, ``int32``, ``uint8``).
    """
    raw = np.asarray(audio)
    if raw.ndim not in (1, 2):
        raise AudioValidationError(
            f"Expected 1D mono (samples,) or 2D (samples, channels) audio array, got shape {raw.shape}."
        )
    if raw.size == 0:
        raise AudioValidationError("Input audio array is empty.")

    if np.issubdtype(raw.dtype, np.floating):
        arr = raw.astype(np.float32, copy=False)
    elif raw.dtype == np.int16:
        arr = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        arr = raw.astype(np.float32) / 2147483648.0
    elif raw.dtype == np.uint8:
        arr = (raw.astype(np.float32) - 128.0) / 128.0
    else:
        raise AudioValidationError(
            f"Unsupported audio dtype {raw.dtype}. Expected float32, float64, float16, int16, int32, or uint8."
        )

    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Input audio contains NaN or Inf values.")

    orig_ndim = arr.ndim
    if orig_ndim == 1:
        arr_2d = arr[:, None]
    else:
        arr_2d = arr.T if channels_first else arr
        if arr_2d.shape[0] == 0 or arr_2d.shape[1] == 0:
            raise AudioValidationError(f"Input audio has a zero-length dimension: shape={raw.shape}.")

    return np.ascontiguousarray(arr_2d, dtype=np.float32), orig_ndim, bool(channels_first and orig_ndim == 2)


def restore_output_layout(
    arr_2d: np.ndarray,
    orig_ndim: int,
    was_channels_first: bool,
) -> np.ndarray:
    """Restore the caller's original 1D / channels-first / channels-last array shape."""
    if orig_ndim == 1:
        return np.ascontiguousarray(arr_2d[:, 0], dtype=np.float32)
    if was_channels_first:
        return np.ascontiguousarray(arr_2d.T, dtype=np.float32)
    return np.ascontiguousarray(arr_2d, dtype=np.float32)


def resample_audio(
    audio_2d: np.ndarray,
    src_sr: int,
    dst_sr: int,
    *,
    expected_length: int | None = None,
) -> np.ndarray:
    """High-precision polyphase resampling for ``(samples, channels)`` float32 audio."""
    if src_sr <= 0 or dst_sr <= 0:
        raise AudioValidationError(f"Sample rates must be positive (got src={src_sr}, dst={dst_sr}).")
    if src_sr == dst_sr:
        out = np.ascontiguousarray(audio_2d, dtype=np.float32)
        if expected_length is not None and len(out) != expected_length:
            out = _match_length(out, expected_length)
        return out

    g = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    channels = [
        signal.resample_poly(
            audio_2d[:, ch].astype(np.float64),
            up=up,
            down=down,
            padtype="edge",
        )
        for ch in range(audio_2d.shape[1])
    ]
    out = np.stack(channels, axis=1).astype(np.float32)
    if expected_length is not None:
        out = _match_length(out, expected_length)
    return np.ascontiguousarray(out, dtype=np.float32)


def _match_length(arr_2d: np.ndarray, target_len: int) -> np.ndarray:
    n = len(arr_2d)
    if n == target_len:
        return arr_2d
    if n > target_len:
        return arr_2d[:target_len]
    pad = np.zeros((target_len - n, arr_2d.shape[1]), dtype=arr_2d.dtype)
    return np.concatenate([arr_2d, pad], axis=0)


def apply_level_controls(
    enhanced_2d: np.ndarray,
    reference_2d: np.ndarray,
    *,
    level_mode: Literal["preserve", "match_rms"] = "preserve",
    peak_limit: float | None = None,
) -> np.ndarray:
    """Apply optional RMS level matching and transparent peak ceiling protection."""
    if level_mode not in ("preserve", "match_rms"):
        raise AudioValidationError(
            f"Unsupported level_mode {level_mode!r}. Choose 'preserve' or 'match_rms'."
        )
    if peak_limit is not None and not (0.0 < peak_limit <= 1.0):
        raise AudioValidationError(f"peak_limit must be in (0.0, 1.0], got {peak_limit!r}.")

    out = enhanced_2d.astype(np.float32, copy=True)

    if level_mode == "match_rms":
        ref_rms = float(np.sqrt(np.mean(reference_2d.astype(np.float64) ** 2)))
        out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        if ref_rms > 1e-6 and out_rms > 1e-6:
            gain = float(np.clip(ref_rms / out_rms, 0.5, 2.0))
            out *= gain

    if peak_limit is not None:
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > peak_limit:
            out *= float(peak_limit) / peak

    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def process_channels_preserving_layout(
    audio_2d: np.ndarray,
    enhance_stereo_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Run a 2-channel stereo enhancer over 1ch, 2ch, or multichannel ``(N, C)`` audio.

    - ``C == 1`` (mono): duplicates to ``(N, 2)``, runs stereo enhancer (which enforces
      exact mono parity), and returns ``(N, 1)``.
    - ``C == 2`` (stereo): runs directly on ``(N, 2)``.
    - ``C > 2`` (multichannel): processes stereo pairs ``(0,1), (2,3), ...`` and any
      trailing odd channel as mono so exact channel count and ordering are preserved.
    """
    n_samples, n_ch = audio_2d.shape
    if n_ch == 1:
        st_in = np.repeat(audio_2d, 2, axis=1)
        st_out = enhance_stereo_fn(st_in)
        mono = 0.5 * (st_out[:, 0:1] + st_out[:, 1:2])
        if np.max(np.abs(audio_2d[:, 0])) == 0.0:
            mono.fill(0.0)
        return np.ascontiguousarray(mono, dtype=np.float32)

    if n_ch == 2:
        return np.ascontiguousarray(enhance_stereo_fn(audio_2d), dtype=np.float32)

    out = np.empty((n_samples, n_ch), dtype=np.float32)
    ch = 0
    while ch < n_ch:
        if ch + 1 < n_ch:
            out[:, ch : ch + 2] = enhance_stereo_fn(audio_2d[:, ch : ch + 2])
            ch += 2
        else:
            mono_in = np.repeat(audio_2d[:, ch : ch + 1], 2, axis=1)
            mono_out = enhance_stereo_fn(mono_in)
            out[:, ch] = 0.5 * (mono_out[:, 0] + mono_out[:, 1])
            if np.max(np.abs(audio_2d[:, ch])) == 0.0:
                out[:, ch] = 0.0
            ch += 1
    return out
