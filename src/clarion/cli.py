"""Command-line interface for the Clarion audio restoration SDK (`clarion`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from clarion import __version__, list_models, load
from clarion.exceptions import ClarionError
from clarion.weights import UPSCALE1_BIN_SHA256, export_safetensors_bundle, inspect_checkpoint


def _parse_sample_rate(raw: str) -> int | str:
    val = raw.strip().lower()
    if val in ("native", "input"):
        return val
    try:
        sr = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --sample-rate {raw!r}. Use 'native', 'input', or a positive integer Hz value."
        ) from exc
    if sr <= 0:
        raise argparse.ArgumentTypeError("--sample-rate must be positive.")
    return sr


def _add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-m", "--model", default="upscale-1", help="Registered model ID (default: upscale-1)")
    parser.add_argument(
        "-w",
        "--weights",
        type=Path,
        default=None,
        help="Path to local weights file (.bin or .safetensors) or directory (or set CLARION_WEIGHTS)",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Directory to search for model weights (or set CLARION_WEIGHTS_DIR)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, cuda, or cuda:<index> (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Inference dtype (default: float32; bf16/fp16 supported on CUDA)",
    )
    parser.add_argument("--steps", type=int, default=None, help="ODE inference steps (default: model default, 2 for upscale-1)")
    parser.add_argument("--noise-scale", type=float, default=None, help="Spectral bridge noise scale (default: 0.30)")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic bridge noise seed (default: 0)")
    parser.add_argument("--chunk-sec", type=float, default=None, help="Interior chunk duration in seconds (default: 3.0)")
    parser.add_argument("--context-sec", type=float, default=None, help="Left/right context margin in seconds (default: 0.25)")
    parser.add_argument("--fade-ms", type=float, default=None, help="Chunk boundary crossfade in milliseconds (default: 20.0)")
    parser.add_argument(
        "--sample-rate",
        type=_parse_sample_rate,
        default="native",
        help="Output sample rate: 'native' (44100 Hz), 'input', or integer Hz (default: native)",
    )
    parser.add_argument(
        "--level-mode",
        choices=["preserve", "match-rms"],
        default="preserve",
        help="Level handling: 'preserve' (default) or 'match-rms'",
    )
    parser.add_argument(
        "--peak-limit",
        type=float,
        default=None,
        help="Optional transparent output peak ceiling in (0.0, 1.0], e.g. 0.99",
    )
    parser.add_argument(
        "--subtype",
        default=None,
        help="Soundfile output subtype for WAV/FLAC (e.g. PCM_16, PCM_24, FLOAT)",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify local checkpoint SHA-256 against the model registry before loading",
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON summary to stdout")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress human-readable status messages")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clarion",
        description="Clarion developer CLI for stereo audio restoration.",
    )
    parser.add_argument("--version", action="version", version=f"clarion-audio {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # clarion upscale <input...> -o <output> | --output-dir <dir>
    p_up = sub.add_parser(
        "upscale",
        help="Upscale one audio file (-o output.wav) or batch inputs (--output-dir out/).",
    )
    p_up.add_argument("inputs", nargs="+", type=Path, help="Input audio file(s) or directory")
    p_up.add_argument("-o", "--output", type=Path, default=None, help="Output file path (single-file mode)")
    p_up.add_argument("-O", "--output-dir", type=Path, default=None, help="Output directory (batch mode)")
    p_up.add_argument("--format", dest="output_format", default="wav", help="Output extension in batch mode (default: wav)")
    p_up.add_argument("--suffix", default="", help="Filename suffix in batch mode (default: none)")
    p_up.add_argument("--recursive", action="store_true", help="Recurse into input directories")
    p_up.add_argument("--overwrite", action="store_true", help="Overwrite existing output files in batch mode")
    p_up.add_argument("--fail-fast", action="store_true", help="Abort batch on the first failed file")
    _add_inference_args(p_up)

    # clarion batch <inputs...> --output-dir <dir>
    p_batch = sub.add_parser("batch", help="Batch-upscale multiple audio files or directories.")
    p_batch.add_argument("inputs", nargs="+", type=Path, help="Input audio file(s) and/or directories")
    p_batch.add_argument("-O", "--output-dir", type=Path, required=True, help="Output directory")
    p_batch.add_argument("--format", dest="output_format", default="wav", help="Output extension (default: wav)")
    p_batch.add_argument("--suffix", default="", help="Filename suffix (default: none)")
    p_batch.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    p_batch.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    p_batch.add_argument("--fail-fast", action="store_true", help="Abort batch on the first failed file")
    _add_inference_args(p_batch)

    # clarion models
    p_models = sub.add_parser("models", help="List registered Clarion models.")
    p_models.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    # clarion info <weights>
    p_info = sub.add_parser("info", help="Inspect a local .bin or .safetensors checkpoint.")
    p_info.add_argument("weights", type=Path, help="Path to local checkpoint file or directory")
    p_info.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    # clarion export-weights <source.bin> <output_dir>
    p_exp = sub.add_parser(
        "export-weights",
        help="Convert a local Upscale 1 .bin checkpoint into a local safetensors bundle.",
    )
    p_exp.add_argument("source", type=Path, help="Source Upscale 1 checkpoint (e.g. clarion_3.1.bin)")
    p_exp.add_argument("output_dir", type=Path, help="Destination directory for model.safetensors and config.json")
    p_exp.add_argument("--filename", default="model.safetensors", help="Output safetensors filename (default: model.safetensors)")
    p_exp.add_argument(
        "--verify-release-sha256",
        action="store_true",
        help="Verify that the source .bin matches the locked Upscale 1 SHA-256 digest",
    )
    p_exp.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    return parser


def _run_upscale_or_batch(args: argparse.Namespace) -> int:
    is_batch = args.command == "batch" or args.output_dir is not None or len(args.inputs) > 1 or args.inputs[0].is_dir()
    level_mode = "match_rms" if args.level_mode == "match-rms" else "preserve"

    if is_batch:
        if args.output_dir is None:
            raise ClarionError("Batch mode requires --output-dir / -O <directory>.")
        if getattr(args, "output", None) is not None:
            raise ClarionError("Specify either -o/--output (single file) or -O/--output-dir (batch), not both.")
    else:
        if args.output is None:
            raise ClarionError("Single-file upscale requires -o/--output <file> (or use --output-dir for batch mode).")

    enhancer = load(
        args.model,
        weights=args.weights,
        weights_dir=args.weights_dir,
        device=args.device,
        dtype=args.dtype,
        verify_sha256=args.verify_sha256,
    )

    if not is_batch:
        src = args.inputs[0]
        dst = args.output
        if not args.quiet and not args.as_json:
            print(
                f"Clarion {enhancer.spec.display_name} ({enhancer.device}, weights={enhancer.weights_path.name})",
                file=sys.stderr,
                flush=True,
            )
        res = enhancer.enhance_file(
            src,
            dst,
            target_sample_rate=args.sample_rate,
            steps=args.steps,
            noise_scale=args.noise_scale,
            seed=args.seed,
            chunk_sec=args.chunk_sec,
            context_sec=args.context_sec,
            fade_ms=args.fade_ms,
            level_mode=level_mode,
            peak_limit=args.peak_limit,
            subtype=args.subtype,
            overwrite=True,
        )
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        elif not args.quiet:
            print(
                f"Upscaled {res.duration_sec:.2f}s ({res.input_sample_rate}->{res.output_sample_rate} Hz, {res.channels}ch) "
                f"-> {res.output_path} in {res.elapsed_sec:.2f}s ({res.realtime_factor:.2f}x RT, RTF={res.rtf:.2f})",
                flush=True,
            )
        return 0

    def _on_done(idx: int, total: int, item) -> None:
        if args.quiet or args.as_json:
            return
        if item.ok and item.result is not None:
            r = item.result
            print(
                f"[{idx}/{total}] {item.input_path.name} -> {r.output_path} "
                f"({r.duration_sec:.2f}s in {r.elapsed_sec:.2f}s, {r.realtime_factor:.2f}x RT)",
                flush=True,
            )
        else:
            print(f"[{idx}/{total}] FAILED {item.input_path}: {item.error}", file=sys.stderr, flush=True)

    batch_res = enhancer.enhance_batch(
        args.inputs,
        args.output_dir,
        recursive=args.recursive,
        suffix=args.suffix,
        output_format=args.output_format,
        target_sample_rate=args.sample_rate,
        steps=args.steps,
        noise_scale=args.noise_scale,
        seed=args.seed,
        chunk_sec=args.chunk_sec,
        context_sec=args.context_sec,
        fade_ms=args.fade_ms,
        level_mode=level_mode,
        peak_limit=args.peak_limit,
        subtype=args.subtype,
        overwrite=args.overwrite,
        continue_on_error=not args.fail_fast,
        on_file_complete=_on_done,
    )
    if args.as_json:
        print(json.dumps(batch_res.to_dict(), indent=2))
    elif not args.quiet:
        print(
            f"Batch complete: {len(batch_res.succeeded)}/{len(batch_res.items)} succeeded "
            f"({batch_res.total_audio_sec:.2f}s audio in {batch_res.total_elapsed_sec:.2f}s).",
            flush=True,
        )
    return 0 if not batch_res.failed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in ("upscale", "batch"):
            return _run_upscale_or_batch(args)

        if args.command == "models":
            specs = list_models()
            if args.as_json:
                print(json.dumps([s.to_dict() for s in specs], indent=2))
            else:
                for s in specs:
                    dist = s.distribution_url or "explicit local weights"
                    print(
                        f"{s.id:14s} | {s.display_name} ({s.parameters / 1e6:.2f}M, {s.sample_rate} Hz, "
                        f"{s.channels}ch, default {s.default_steps}-step) | source: {dist}"
                    )
                    if s.aliases:
                        print(f"{'':14s}   aliases: {', '.join(s.aliases)}")
            return 0

        if args.command == "info":
            info = inspect_checkpoint(args.weights)
            payload = {
                "path": str(info.path),
                "format": info.format,
                "arch": info.arch,
                "compatible_models": list(info.compatible_models),
                "num_tensors": info.num_tensors,
                "total_elements": info.total_elements,
                "size_bytes": info.size_bytes,
                "sha256": info.sha256,
                "config": info.config,
                "infos": info.infos,
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Path:              {info.path}")
                print(f"Format:            {info.format}")
                print(f"Architecture:      {info.arch}")
                print(f"Compatible models: {', '.join(info.compatible_models) or 'none (legacy or unsupported)'}")
                print(f"Tensors:           {info.num_tensors} ({info.total_elements:,} elements)")
                print(f"File size:         {info.size_bytes / (1024 * 1024):.2f} MiB")
                print(f"SHA-256:           {info.sha256}")
                if info.config:
                    print(f"Config:            {json.dumps(info.config, sort_keys=True)}")
                if info.infos:
                    print(f"Infos:             {json.dumps(info.infos, sort_keys=True)}")
            return 0

        if args.command == "export-weights":
            verify_digest = UPSCALE1_BIN_SHA256 if args.verify_release_sha256 else None
            report = export_safetensors_bundle(
                args.source,
                args.output_dir,
                filename=args.filename,
                verify_source_sha256=verify_digest,
            )
            if args.as_json:
                print(json.dumps(report, indent=2))
            else:
                print(f"Exported {report['safetensors_path']} ({report['safetensors_bytes'] / (1024 * 1024):.2f} MiB)")
                print(f"  safetensors SHA-256: {report['safetensors_sha256']}")
                print(f"  config.json:         {report['config_path']}")
                print(f"  checksums.sha256:    {report['checksums_path']}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ClarionError, FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"clarion error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
