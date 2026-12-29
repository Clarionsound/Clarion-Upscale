"""Checkpoint loading, inspection, SHA-256 verification, and safetensors export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from clarion.exceptions import CheckpointFormatError, WeightsNotFoundError
from clarion.models.clarion31 import SR, Clarion31RuntimeAdapter, Clarion31Stereo

UPSCALE1_BIN_SHA256 = "ef10fd9510f44133ac3407ff036aef3ae8f4b168be0bdc1e358466843e5f3898"


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata summary for a local Clarion checkpoint file or directory."""

    path: Path
    format: str
    arch: str
    compatible_models: tuple[str, ...]
    config: dict[str, Any]
    infos: dict[str, Any]
    num_tensors: int
    total_elements: int
    size_bytes: int
    sha256: str


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _detect_arch_from_state_dict(sd: dict[str, Any], declared_arch: str = "", model_name: str = "") -> str:
    if declared_arch:
        return str(declared_arch)
    if "gate_proj.weight" in sd and "output_mid_res.0.0.weight" in sd:
        return "clarion31_stereo"
    if model_name == "ClarionStereoFlow" or ("BN_mid.0.0.weight" in sd and "gate_proj.weight" not in sd):
        return "clarion_stereo_flow_legacy"
    if model_name == "ClarionFlow" or "BN_zt.0.0.weight" in sd:
        return "clarion_flow_legacy"
    if model_name == "Apollo" or "BN.0.0.weight" in sd:
        return "apollo_legacy"
    return "unknown"


def _resolve_checkpoint_file(path: str | Path) -> tuple[Path, Path | None]:
    """Resolve a file or model directory to ``(weights_file, optional_config_json)``."""
    p = Path(path).expanduser()
    if not p.exists():
        raise WeightsNotFoundError(f"Weights path does not exist: {p}")
    if p.is_dir():
        candidates = (
            "model.safetensors",
            "clarion_upscale_1.safetensors",
            "clarion_3.1.bin",
            "pytorch_model.bin",
        )
        for name in candidates:
            cand = p / name
            if cand.is_file():
                cfg = p / "config.json"
                return cand, cfg if cfg.is_file() else None
        raise WeightsNotFoundError(
            f"Directory '{p}' does not contain a recognized Clarion weights file "
            f"(expected one of: {', '.join(candidates)})."
        )
    if not p.is_file():
        raise WeightsNotFoundError(f"Weights path is not a regular file: {p}")
    sibling_cfg = p.parent / "config.json"
    return p, sibling_cfg if sibling_cfg.is_file() else None


def _load_safetensors_raw(weights_file: Path, config_file: Path | None) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file
    except ImportError as exc:
        raise CheckpointFormatError(
            f"Loading '{weights_file.name}' requires the optional 'safetensors' package. "
            "Install it with: pip install safetensors  (or pip install '.[safetensors]')."
        ) from exc

    try:
        with safe_open(str(weights_file), framework="pt", device="cpu") as fh:
            meta = fh.metadata() or {}
        sd = load_file(str(weights_file), device="cpu")
    except Exception as exc:
        raise CheckpointFormatError(f"Failed to read safetensors checkpoint '{weights_file}': {exc}") from exc

    cfg: dict[str, Any] = {}
    infos: dict[str, Any] = {}
    arch = str(meta.get("arch", ""))
    if "config" in meta:
        try:
            cfg = json.loads(meta["config"])
        except json.JSONDecodeError as exc:
            raise CheckpointFormatError(f"Invalid JSON in safetensors metadata 'config': {exc}") from exc
    if "infos" in meta:
        try:
            infos = json.loads(meta["infos"])
        except json.JSONDecodeError:
            infos = {}

    if config_file is not None and config_file.is_file():
        try:
            disk_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointFormatError(f"Failed reading sibling config.json '{config_file}': {exc}") from exc
        if isinstance(disk_cfg, dict):
            arch = str(disk_cfg.get("arch") or arch)
            if isinstance(disk_cfg.get("config"), dict):
                cfg = {**cfg, **disk_cfg["config"]}
            else:
                for k in ("sr", "win", "feature_dim", "layer", "nband", "use_equiv_side_branch", "equiv_side_hidden", "use_tonal_side_guard"):
                    if k in disk_cfg and k not in cfg:
                        cfg[k] = disk_cfg[k]

    arch = _detect_arch_from_state_dict(sd, declared_arch=arch)
    return arch, cfg, infos, sd


def _load_torch_bin_raw(weights_file: Path) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
    try:
        raw = torch.load(str(weights_file), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointFormatError(f"Failed to read PyTorch checkpoint '{weights_file}': {exc}") from exc

    if not isinstance(raw, dict):
        raise CheckpointFormatError(
            f"Unsupported checkpoint payload type '{type(raw).__name__}' in '{weights_file}'. Expected a dict."
        )

    sd = raw.get("state_dict") if isinstance(raw.get("state_dict"), dict) else raw
    if not isinstance(sd, dict) or not sd:
        raise CheckpointFormatError(f"Checkpoint '{weights_file}' contains an empty or invalid state_dict.")

    declared_arch = str(raw.get("arch", ""))
    model_name = str(raw.get("model_name", ""))
    cfg = dict(raw.get("config", {})) if isinstance(raw.get("config"), dict) else {}
    if not cfg and isinstance(raw.get("model_args"), dict):
        cfg = dict(raw["model_args"])
    infos = dict(raw.get("infos", {})) if isinstance(raw.get("infos"), dict) else {}
    arch = _detect_arch_from_state_dict(sd, declared_arch=declared_arch, model_name=model_name)
    return arch, cfg, infos, sd


def read_raw_checkpoint(path: str | Path) -> tuple[Path, str, str, dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
    """Read any supported ``.bin`` or ``.safetensors`` checkpoint on CPU."""
    weights_file, config_file = _resolve_checkpoint_file(path)
    ext = weights_file.suffix.lower()
    if ext == ".safetensors":
        arch, cfg, infos, sd = _load_safetensors_raw(weights_file, config_file)
        fmt = "safetensors"
    else:
        arch, cfg, infos, sd = _load_torch_bin_raw(weights_file)
        fmt = "pytorch"
    return weights_file, fmt, arch, cfg, infos, sd


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    """Inspect a local checkpoint file or weights directory without moving it to GPU."""
    weights_file, fmt, arch, cfg, infos, sd = read_raw_checkpoint(path)
    compatible = ("upscale-1",) if arch == "clarion31_stereo" else ()
    total_elements = sum(int(v.numel()) for v in sd.values() if isinstance(v, torch.Tensor))
    return CheckpointInfo(
        path=weights_file,
        format=fmt,
        arch=arch,
        compatible_models=compatible,
        config=cfg,
        infos=infos,
        num_tensors=len(sd),
        total_elements=total_elements,
        size_bytes=weights_file.stat().st_size,
        sha256=sha256_file(weights_file),
    )


def load_clarion31_runtime(
    weights_path: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> Clarion31RuntimeAdapter:
    """Load a verified Clarion Upscale 1 (``clarion31_stereo``) checkpoint into a runtime adapter."""
    weights_file, _fmt, arch, cfg, _infos, sd = read_raw_checkpoint(weights_path)
    if arch != "clarion31_stereo":
        legacy_hint = ""
        if arch in ("clarion_stereo_flow_legacy", "clarion_flow_legacy", "apollo_legacy"):
            legacy_hint = (
                f" Detected legacy architecture '{arch}' (from Clarion 1.0 / Apollo). "
                "Clarion Upscale 1 requires the Clarion 3.1 weights (e.g. 'checkpoints/clarion_3.1.bin' "
                "or an exported Upscale 1 'model.safetensors'). Legacy weights are unsupported."
            )
        raise CheckpointFormatError(
            f"Checkpoint '{weights_file}' has architecture '{arch}', which is incompatible with "
            f"'upscale-1' (expected 'clarion31_stereo').{legacy_hint}"
        )

    has_equiv = bool(cfg.get("use_equiv_side_branch", "equiv_side_branch.ws.weight" in sd))
    equiv_hidden = int(cfg.get("equiv_side_hidden", 64))
    if "equiv_side_branch.ws.weight" in sd and "equiv_side_hidden" not in cfg:
        equiv_hidden = int(sd["equiv_side_branch.ws.weight"].shape[0])

    inferred_layers = 0
    while f"net.{inferred_layers}.band_net.input_norm.weight" in sd:
        inferred_layers += 1

    model = Clarion31Stereo(
        sr=int(cfg.get("sr", SR)),
        win=int(cfg.get("win", 20)),
        feature_dim=int(cfg.get("feature_dim", 256)),
        layer=int(cfg.get("layer", inferred_layers or 8)),
        nband=int(cfg.get("nband", 80)),
        use_equiv_side_branch=has_equiv,
        equiv_side_hidden=equiv_hidden,
        use_tonal_side_guard=bool(cfg.get("use_tonal_side_guard", has_equiv)),
    )
    try:
        model.load_state_dict(sd, strict=True)
    except Exception as exc:
        raise CheckpointFormatError(
            f"State dictionary in '{weights_file}' did not match Clarion Upscale 1 (Clarion31Stereo): {exc}"
        ) from exc

    model = model.to(device=device).eval()
    return Clarion31RuntimeAdapter(model, device=device, dtype=dtype)


def export_safetensors_bundle(
    source_checkpoint: str | Path,
    output_dir: str | Path,
    *,
    filename: str = "model.safetensors",
    verify_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Export a Clarion Upscale 1 ``.bin`` checkpoint to a Hugging Face-ready safetensors bundle.

    Writes:
      - ``<output_dir>/<filename>`` (FP32 tensors + JSON metadata header)
      - ``<output_dir>/config.json`` (architecture, sample rate, default ODE/chunk settings)
      - ``<output_dir>/checksums.sha256`` (SHA-256 digests of exported files)
    """
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise CheckpointFormatError(
            "Exporting safetensors requires the 'safetensors' package. "
            "Install it with: pip install safetensors  (or pip install '.[safetensors]')."
        ) from exc

    weights_file, _ = _resolve_checkpoint_file(source_checkpoint)
    src_sha = sha256_file(weights_file)
    if verify_source_sha256 is not None and src_sha.lower() != verify_source_sha256.lower():
        raise CheckpointFormatError(
            f"Source checkpoint SHA-256 mismatch for '{weights_file}': "
            f"expected {verify_source_sha256}, got {src_sha}."
        )

    weights_file, _fmt, arch, cfg, infos, sd = read_raw_checkpoint(weights_file)
    if arch != "clarion31_stereo":
        raise CheckpointFormatError(
            f"Refusing to export '{weights_file}': expected architecture 'clarion31_stereo', got '{arch}'."
        )

    normalized_cfg = {
        "sr": int(cfg.get("sr", SR)),
        "win": int(cfg.get("win", 20)),
        "feature_dim": int(cfg.get("feature_dim", 256)),
        "layer": int(cfg.get("layer", 8)),
        "nband": int(cfg.get("nband", 80)),
        "use_equiv_side_branch": bool(cfg.get("use_equiv_side_branch", "equiv_side_branch.ws.weight" in sd)),
        "equiv_side_hidden": int(cfg.get("equiv_side_hidden", 64)),
        "use_tonal_side_guard": bool(cfg.get("use_tonal_side_guard", True)),
    }

    tensors_cpu: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            raise CheckpointFormatError(f"Non-tensor entry '{k}' found in state_dict.")
        tensors_cpu[k] = v.detach().cpu().contiguous()

    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / filename
    cfg_path = out_dir / "config.json"
    sha_path = out_dir / "checksums.sha256"

    metadata = {
        "format": "pt",
        "model_id": "upscale-1",
        "display_name": "Clarion Upscale 1",
        "arch": "clarion31_stereo",
        "config": json.dumps(normalized_cfg, sort_keys=True),
        "infos": json.dumps(infos, sort_keys=True),
        "source_filename": weights_file.name,
        "source_sha256": src_sha,
    }
    save_file(tensors_cpu, str(st_path), metadata=metadata)

    config_doc = {
        "model_id": "upscale-1",
        "display_name": "Clarion Upscale 1",
        "arch": "clarion31_stereo",
        "weights_file": filename,
        "sample_rate": normalized_cfg["sr"],
        "channels": 2,
        "hop_length": int(normalized_cfg["sr"] * normalized_cfg["win"] // 1000) // 2,
        "defaults": {
            "steps": 2,
            "noise_scale": 0.30,
            "chunk_sec": 3.0,
            "context_sec": 0.25,
            "fade_ms": 20.0,
            "seed": 0,
        },
        "config": normalized_cfg,
        "infos": infos,
        "source_sha256": src_sha,
    }
    cfg_path.write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")

    st_sha = sha256_file(st_path)
    cfg_sha = sha256_file(cfg_path)
    sha_path.write_text(
        f"{st_sha}  {st_path.name}\n{cfg_sha}  {cfg_path.name}\n",
        encoding="utf-8",
    )

    return {
        "output_dir": str(out_dir),
        "safetensors_path": str(st_path),
        "safetensors_sha256": st_sha,
        "safetensors_bytes": st_path.stat().st_size,
        "config_path": str(cfg_path),
        "config_sha256": cfg_sha,
        "checksums_path": str(sha_path),
        "source_sha256": src_sha,
        "num_tensors": len(tensors_cpu),
    }
