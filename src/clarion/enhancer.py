"""High-level developer inference API: file, in-memory NumPy/PyTorch, and batch processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Literal

import numpy as np
import torch

from clarion.audio import (
    AUDIO_EXTENSIONS,
    apply_level_controls,
    normalize_input_array,
    process_channels_preserving_layout,
    read_audio,
    resample_audio,
    restore_output_layout,
    write_audio,
)
from clarion.exceptions import AudioValidationError
from clarion.models.base import BaseAudioModel

if TYPE_CHECKING:
    from clarion.registry import ModelSpec

SampleRateMode = int | Literal["native", "input"]
LevelMode = Literal["preserve", "match_rms"]


@dataclass
class AudioResult:
    """In-memory restoration output with timing and audio metadata."""

    audio: np.ndarray
    sample_rate: int
    input_sample_rate: int
    channels: int
    duration_sec: float
    elapsed_sec: float
    model_id: str
    device: str
    steps: int
    seed: int

    @property
    def rtf(self) -> float:
        """Real-Time Factor (``elapsed_sec / duration_sec``; lower is faster)."""
        return self.elapsed_sec / max(self.duration_sec, 1e-9)

    @property
    def realtime_factor(self) -> float:
        """Throughput multiple of real time (``duration_sec / elapsed_sec``; higher is faster)."""
        return self.duration_sec / max(self.elapsed_sec, 1e-9)

    def save(
        self,
        path: str | Path,
        *,
        subtype: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        """Write the restored audio buffer to disk."""
        return write_audio(path, self.audio, self.sample_rate, subtype=subtype, overwrite=overwrite)


@dataclass
class FileResult:
    """Summary returned by ``Enhancer.enhance_file``."""

    input_path: Path
    output_path: Path
    input_sample_rate: int
    output_sample_rate: int
    channels: int
    duration_sec: float
    elapsed_sec: float
    model_id: str
    device: str
    steps: int
    seed: int

    @property
    def rtf(self) -> float:
        return self.elapsed_sec / max(self.duration_sec, 1e-9)

    @property
    def realtime_factor(self) -> float:
        return self.duration_sec / max(self.elapsed_sec, 1e-9)

    def to_dict(self) -> dict[str, object]:
        return {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "input_sample_rate": self.input_sample_rate,
            "output_sample_rate": self.output_sample_rate,
            "channels": self.channels,
            "duration_sec": round(self.duration_sec, 4),
            "elapsed_sec": round(self.elapsed_sec, 4),
            "rtf": round(self.rtf, 4),
            "realtime_factor": round(self.realtime_factor, 4),
            "model_id": self.model_id,
            "device": self.device,
            "steps": self.steps,
            "seed": self.seed,
        }


@dataclass
class BatchItemResult:
    """Per-file outcome inside ``BatchResult``."""

    input_path: Path
    output_path: Path | None
    ok: bool
    result: FileResult | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "ok": self.ok,
        }
        if self.result is not None:
            payload["result"] = self.result.to_dict()
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass
class BatchResult:
    """Aggregate report returned by ``Enhancer.enhance_batch``."""

    items: list[BatchItemResult] = field(default_factory=list)
    total_elapsed_sec: float = 0.0

    @property
    def succeeded(self) -> list[BatchItemResult]:
        return [item for item in self.items if item.ok]

    @property
    def failed(self) -> list[BatchItemResult]:
        return [item for item in self.items if not item.ok]

    @property
    def total_audio_sec(self) -> float:
        return sum(item.result.duration_sec for item in self.items if item.ok and item.result is not None)

    def to_dict(self) -> dict[str, object]:
        return {
            "total": len(self.items),
            "succeeded": len(self.succeeded),
            "failed": len(self.failed),
            "total_audio_sec": round(self.total_audio_sec, 4),
            "total_elapsed_sec": round(self.total_elapsed_sec, 4),
            "items": [item.to_dict() for item in self.items],
        }


def _discover_batch_inputs(
    inputs: Iterable[str | Path],
    *,
    recursive: bool = False,
) -> list[tuple[Path, Path | None]]:
    """Expand files and directories into ``(file_path, base_dir_or_none)`` pairs."""
    discovered: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Batch input path not found: {p}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                discovered.append((p, None))
        elif p.is_dir():
            iterator = sorted(p.rglob("*") if recursive else p.iterdir())
            for child in iterator:
                if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS:
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        discovered.append((child, p))
        else:
            raise AudioValidationError(f"Unsupported batch input path: {p}")
    return discovered


class Enhancer:
    """Loaded Clarion audio restoration model with file, in-memory, and batch APIs."""

    def __init__(
        self,
        *,
        spec: ModelSpec,
        runtime: BaseAudioModel,
        weights_path: Path,
    ):
        self.spec = spec
        self.runtime = runtime
        self.weights_path = weights_path

    @property
    def model_id(self) -> str:
        return self.spec.id

    @property
    def sample_rate(self) -> int:
        return self.runtime.sample_rate

    @property
    def device(self) -> torch.device:
        return self.runtime.device

    @property
    def dtype(self) -> torch.dtype:
        return self.runtime.dtype

    @property
    def num_parameters(self) -> int:
        return self.runtime.num_parameters

    def _validate_options(
        self,
        *,
        sample_rate: int,
        target_sample_rate: SampleRateMode,
        steps: int,
        noise_scale: float,
        chunk_sec: float,
        context_sec: float,
        fade_ms: float,
        level_mode: LevelMode,
        peak_limit: float | None,
    ) -> int:
        if not isinstance(sample_rate, (int, np.integer)) or int(sample_rate) <= 0:
            raise AudioValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}.")
        if steps < 1 or steps > 32:
            raise AudioValidationError(f"steps must be an integer between 1 and 32, got {steps!r}.")
        if noise_scale < 0.0:
            raise AudioValidationError(f"noise_scale must be >= 0.0, got {noise_scale!r}.")
        if chunk_sec <= 0.0:
            raise AudioValidationError(f"chunk_sec must be > 0.0, got {chunk_sec!r}.")
        if context_sec < 0.0:
            raise AudioValidationError(f"context_sec must be >= 0.0, got {context_sec!r}.")
        if fade_ms < 0.0:
            raise AudioValidationError(f"fade_ms must be >= 0.0, got {fade_ms!r}.")
        if level_mode not in ("preserve", "match_rms"):
            raise AudioValidationError(f"level_mode must be 'preserve' or 'match_rms', got {level_mode!r}.")
        if peak_limit is not None and not (0.0 < peak_limit <= 1.0):
            raise AudioValidationError(f"peak_limit must be in (0.0, 1.0], got {peak_limit!r}.")

        if target_sample_rate == "native":
            return self.sample_rate
        if target_sample_rate == "input":
            return int(sample_rate)
        if isinstance(target_sample_rate, (int, np.integer)) and int(target_sample_rate) > 0:
            return int(target_sample_rate)
        raise AudioValidationError(
            f"Invalid target_sample_rate {target_sample_rate!r}. "
            "Expected 'native', 'input', or a positive integer Hz value."
        )

    def enhance(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        target_sample_rate: SampleRateMode = "native",
        steps: int | None = None,
        noise_scale: float | None = None,
        seed: int = 0,
        chunk_sec: float | None = None,
        context_sec: float | None = None,
        fade_ms: float | None = None,
        level_mode: LevelMode = "preserve",
        peak_limit: float | None = None,
        channels_first: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> AudioResult:
        """Enhance an in-memory NumPy audio buffer and return an ``AudioResult``.

        Handles mono ``(N,)`` / ``(N, 1)``, stereo ``(N, 2)``, multichannel ``(N, C)``,
        channels-first ``(C, N)`` (when ``channels_first=True``), integer PCM arrays,
        automatic resampling to native 44.1 kHz, over-0 dBFS float headroom protection,
        optional RMS matching, and streaming-exact overlap-add chunking.
        """
        eff_steps = self.spec.default_steps if steps is None else int(steps)
        eff_noise = self.spec.default_noise_scale if noise_scale is None else float(noise_scale)
        eff_chunk = self.spec.default_chunk_sec if chunk_sec is None else float(chunk_sec)
        eff_ctx = self.spec.default_context_sec if context_sec is None else float(context_sec)
        eff_fade = self.spec.default_fade_ms if fade_ms is None else float(fade_ms)

        out_sr = self._validate_options(
            sample_rate=sample_rate,
            target_sample_rate=target_sample_rate,
            steps=eff_steps,
            noise_scale=eff_noise,
            chunk_sec=eff_chunk,
            context_sec=eff_ctx,
            fade_ms=eff_fade,
            level_mode=level_mode,
            peak_limit=peak_limit,
        )
        in_sr = int(sample_rate)

        arr_2d, orig_ndim, was_cf = normalize_input_array(audio, channels_first=channels_first)
        n_ch = arr_2d.shape[1]
        t0 = time.perf_counter()

        # Protect over-0 dBFS floating-point inputs from hard-clipping inside the model.
        # Inputs already within [-1.0, 1.0] undergo zero pre-scaling for bit-exact parity.
        input_peak = float(np.max(np.abs(arr_2d))) if arr_2d.size else 0.0
        pre_scale = 1.0
        work_in = arr_2d
        if input_peak > 1.0:
            pre_scale = 0.98 / input_peak
            work_in = arr_2d * pre_scale

        # Resample to model's native sample rate (44.1 kHz)
        in_native = resample_audio(work_in, in_sr, self.sample_rate)

        def _enhance_pair(st_in: np.ndarray) -> np.ndarray:
            return self.runtime.enhance_stereo_44k(
                st_in,
                steps=eff_steps,
                noise_scale=eff_noise,
                chunk_sec=eff_chunk,
                context_sec=eff_ctx,
                fade_ms=eff_fade,
                seed=int(seed),
                on_progress=on_progress,
            )

        out_native = process_channels_preserving_layout(in_native, _enhance_pair)

        # Apply optional RMS matching / peak limiting at native rate
        if level_mode != "preserve" or peak_limit is not None:
            out_native = apply_level_controls(
                out_native,
                in_native,
                level_mode=level_mode,
                peak_limit=peak_limit,
            )

        # Reconstruct output at requested sample rate.
        # For high-rate inputs preserved at their original rate (e.g. 48 kHz -> 48 kHz),
        # use exact residual upsampling (`x_in + resample(y_44k - x_44k)`) so untouched
        # low-band phase and ultrasonic content remain intact.
        if out_sr == self.sample_rate:
            out_2d = out_native
        elif out_sr == in_sr and in_sr > self.sample_rate and level_mode == "preserve":
            delta_native = out_native - in_native
            delta_out = resample_audio(
                delta_native,
                self.sample_rate,
                out_sr,
                expected_length=len(work_in),
            )
            out_2d = np.clip(work_in + delta_out, -1.0, 1.0).astype(np.float32)
            # Re-enforce exact channel silence and mono invariants after residual recombination
            for c in range(n_ch):
                if np.max(np.abs(work_in[:, c])) == 0.0:
                    out_2d[:, c] = 0.0
            if n_ch == 2 and np.max(np.abs(work_in[:, 0] - work_in[:, 1])) == 0.0:
                m = 0.5 * (out_2d[:, 0] + out_2d[:, 1])
                out_2d[:, 0], out_2d[:, 1] = m, m
            if peak_limit is not None:
                out_2d = apply_level_controls(out_2d, work_in, level_mode="preserve", peak_limit=peak_limit)
        else:
            expected_len = len(work_in) if out_sr == in_sr else None
            out_2d = resample_audio(out_native, self.sample_rate, out_sr, expected_length=expected_len)
            out_2d = np.clip(out_2d, -1.0, 1.0).astype(np.float32)
            if peak_limit is not None:
                out_2d = apply_level_controls(out_2d, work_in if out_sr == in_sr else out_2d, level_mode="preserve", peak_limit=peak_limit)

        # If caller explicitly passed float audio > 0 dBFS without peak_limit, keep safe [-1, 1]
        # (pre_scale prevented flat-top clipping inside the model while delivering clean [-1, 1] output).
        elapsed = time.perf_counter() - t0
        out_arr = restore_output_layout(out_2d, orig_ndim, was_cf)
        duration_sec = float(len(out_2d)) / float(out_sr)

        return AudioResult(
            audio=out_arr,
            sample_rate=out_sr,
            input_sample_rate=in_sr,
            channels=n_ch,
            duration_sec=duration_sec,
            elapsed_sec=elapsed,
            model_id=self.model_id,
            device=str(self.device),
            steps=eff_steps,
            seed=int(seed),
        )

    def enhance_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        **kwargs,
    ) -> tuple[np.ndarray, int]:
        """Convenience wrapper around ``enhance`` returning ``(audio_array, output_sample_rate)``."""
        res = self.enhance(audio, sample_rate, **kwargs)
        return res.audio, res.sample_rate

    def enhance_tensor(
        self,
        tensor: torch.Tensor,
        sample_rate: int,
        *,
        target_sample_rate: SampleRateMode = "native",
        steps: int | None = None,
        noise_scale: float | None = None,
        seed: int = 0,
        chunk_sec: float | None = None,
        context_sec: float | None = None,
        fade_ms: float | None = None,
        level_mode: LevelMode = "preserve",
        peak_limit: float | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Enhance a PyTorch tensor in ``(T,)``, ``(C, T)``, or ``(B, C, T)`` layout.

        Returns ``(enhanced_tensor, output_sample_rate)`` on the same device and float dtype
        as the input tensor (or ``float32`` if the input was integer).
        """
        if not isinstance(tensor, torch.Tensor):
            raise AudioValidationError(f"enhance_tensor expected a torch.Tensor, got {type(tensor).__name__}.")
        if tensor.ndim not in (1, 2, 3):
            raise AudioValidationError(
                f"Expected 1D (T,), 2D (C, T), or 3D (B, C, T) tensor, got shape {tuple(tensor.shape)}."
            )

        src_device = tensor.device
        out_dtype = tensor.dtype if tensor.is_floating_point() else torch.float32
        common = dict(
            target_sample_rate=target_sample_rate,
            steps=steps,
            noise_scale=noise_scale,
            seed=seed,
            chunk_sec=chunk_sec,
            context_sec=context_sec,
            fade_ms=fade_ms,
            level_mode=level_mode,
            peak_limit=peak_limit,
        )

        if tensor.ndim == 1:
            res = self.enhance(tensor.detach().cpu().numpy(), sample_rate, channels_first=False, **common)
            return torch.from_numpy(res.audio).to(device=src_device, dtype=out_dtype), res.sample_rate

        if tensor.ndim == 2:
            res = self.enhance(tensor.detach().cpu().numpy(), sample_rate, channels_first=True, **common)
            return torch.from_numpy(res.audio).to(device=src_device, dtype=out_dtype), res.sample_rate

        # 3D (B, C, T)
        if tensor.shape[0] == 0:
            raise AudioValidationError("Input batch tensor has batch size 0.")
        items: list[torch.Tensor] = []
        out_sr = self.sample_rate
        for idx in range(tensor.shape[0]):
            res = self.enhance(tensor[idx].detach().cpu().numpy(), sample_rate, channels_first=True, **common)
            out_sr = res.sample_rate
            items.append(torch.from_numpy(res.audio))
        stacked = torch.stack(items, dim=0).to(device=src_device, dtype=out_dtype)
        return stacked, out_sr

    def enhance_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        target_sample_rate: SampleRateMode = "native",
        steps: int | None = None,
        noise_scale: float | None = None,
        seed: int = 0,
        chunk_sec: float | None = None,
        context_sec: float | None = None,
        fade_ms: float | None = None,
        level_mode: LevelMode = "preserve",
        peak_limit: float | None = None,
        subtype: str | None = None,
        overwrite: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> FileResult:
        """Decode ``input_path``, restore it with Clarion, and write ``output_path``."""
        src = Path(input_path).expanduser()
        dst = Path(output_path).expanduser()
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists (pass overwrite=True to replace): {dst}")

        wav_2d, in_sr = read_audio(src)
        res = self.enhance(
            wav_2d,
            in_sr,
            target_sample_rate=target_sample_rate,
            steps=steps,
            noise_scale=noise_scale,
            seed=seed,
            chunk_sec=chunk_sec,
            context_sec=context_sec,
            fade_ms=fade_ms,
            level_mode=level_mode,
            peak_limit=peak_limit,
            channels_first=False,
            on_progress=on_progress,
        )
        # Write 1D for mono or 2D for stereo/multichannel cleanly
        out_to_write = res.audio[:, 0] if res.audio.ndim == 2 and res.audio.shape[1] == 1 else res.audio
        write_audio(dst, out_to_write, res.sample_rate, subtype=subtype, overwrite=overwrite)
        return FileResult(
            input_path=src,
            output_path=dst,
            input_sample_rate=in_sr,
            output_sample_rate=res.sample_rate,
            channels=res.channels,
            duration_sec=res.duration_sec,
            elapsed_sec=res.elapsed_sec,
            model_id=res.model_id,
            device=res.device,
            steps=res.steps,
            seed=res.seed,
        )

    def enhance_batch(
        self,
        inputs: str | Path | Iterable[str | Path],
        output_dir: str | Path,
        *,
        recursive: bool = False,
        suffix: str = "",
        output_format: str = "wav",
        target_sample_rate: SampleRateMode = "native",
        steps: int | None = None,
        noise_scale: float | None = None,
        seed: int = 0,
        chunk_sec: float | None = None,
        context_sec: float | None = None,
        fade_ms: float | None = None,
        level_mode: LevelMode = "preserve",
        peak_limit: float | None = None,
        subtype: str | None = None,
        overwrite: bool = False,
        continue_on_error: bool = True,
        on_file_complete: Callable[[int, int, BatchItemResult], None] | None = None,
    ) -> BatchResult:
        """Enhance a list of audio files and/or directories into ``output_dir``."""
        in_list = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
        if not in_list:
            raise AudioValidationError("Batch inputs list is empty.")

        ext = output_format.strip().lower()
        if not ext.startswith("."):
            ext = "." + ext

        pairs = _discover_batch_inputs(in_list, recursive=recursive)
        if not pairs:
            raise AudioValidationError("No supported audio files were found in the supplied batch inputs.")

        out_root = Path(output_dir).expanduser()
        out_root.mkdir(parents=True, exist_ok=True)

        t_start = time.perf_counter()
        results: list[BatchItemResult] = []
        total = len(pairs)

        for idx, (src_path, base_dir) in enumerate(pairs, start=1):
            if base_dir is not None:
                rel_parent = src_path.parent.relative_to(base_dir)
                dst_dir = out_root / rel_parent
            else:
                dst_dir = out_root
            dst_path = dst_dir / f"{src_path.stem}{suffix}{ext}"

            try:
                file_res = self.enhance_file(
                    src_path,
                    dst_path,
                    target_sample_rate=target_sample_rate,
                    steps=steps,
                    noise_scale=noise_scale,
                    seed=seed,
                    chunk_sec=chunk_sec,
                    context_sec=context_sec,
                    fade_ms=fade_ms,
                    level_mode=level_mode,
                    peak_limit=peak_limit,
                    subtype=subtype,
                    overwrite=overwrite,
                )
                item = BatchItemResult(input_path=src_path, output_path=dst_path, ok=True, result=file_res)
            except Exception as exc:
                item = BatchItemResult(input_path=src_path, output_path=dst_path, ok=False, error=str(exc))
                results.append(item)
                if on_file_complete is not None:
                    on_file_complete(idx, total, item)
                if not continue_on_error:
                    raise
                continue

            results.append(item)
            if on_file_complete is not None:
                on_file_complete(idx, total, item)

        return BatchResult(items=results, total_elapsed_sec=time.perf_counter() - t_start)
