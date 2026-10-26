"""Run feature-attention / confidence analysis on a Lightning-trained ViA-RCSNN.

From the repository root:
    python run_temporal_attention.py
or:
    python run_temporal_attention.py --config config/parameters_confidence_analysis.yaml

Requires the chosen backbone to implement forward(images, return_trace=True).
Uses confidence_analysis.py (or analyze_temporal_attention.py) for metrics.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

try:
    from confidence_analysis import analyze_loader, delta_correlations, plot_temporal_metrics
except ImportError:
    from analyze_temporal_attention import analyze_loader, delta_correlations, plot_temporal_metrics

#ROOT = Path(__file__).resolve().parent
#DEFAULT_CONFIG = ROOT / "config" / "parameters_confidence_analysis.yaml"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "config/tasks/analysis/parameters_confidence_analysis.yaml"

def import_symbol(spec: str):
    module, separator, symbol = spec.partition(":")
    if not separator:
        raise ValueError(f"Expected 'package.module:ClassName', got {spec!r}")
    return getattr(importlib.import_module(module), symbol)


def load_settings() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    path = args.config
    if not path.is_absolute():
        path = ROOT / path  # Relative YAML path is always relative to this script.
    if not path.is_file():
        parser.error(f"YAML not found: {path}")
    with path.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    if not isinstance(settings, dict):
        parser.error("YAML must contain a mapping/dictionary")
    return settings


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable; change device: cpu")
    return torch.device(name)


def load_checkpoint(path: Path, trusted: bool) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=not trusted)
    except Exception as exc:
        raise RuntimeError(
            "Could not read checkpoint. For a checkpoint you created/trust, "
            "set trusted_checkpoint: true."
        ) from exc
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Expected a Lightning checkpoint containing 'state_dict'")
    if "model_config" not in checkpoint.get("hyper_parameters", {}):
        raise ValueError("Checkpoint is missing hyper_parameters.model_config")
    return checkpoint


def restore_backbone(model: torch.nn.Module, state: Mapping, prefix: str | None) -> str:
    """Load all backbone tensors, detecting a wrapper prefix without silently skipping keys."""
    target = model.state_dict()
    if not target:
        raise ValueError("Backbone state_dict is empty")

    if prefix is None:
        # Generate candidate prefixes based on shared full tensor suffixes.
        candidates = {""}
        for key in state:
            for expected in target:
                if key == expected:
                    candidates.add("")
                elif key.endswith("." + expected):
                    candidates.add(key[:-len(expected)])
        def matched(candidate):
            return sum(
                candidate + key in state and state[candidate + key].shape == tensor.shape
                for key, tensor in target.items()
            )
        prefix = max(sorted(candidates), key=matched)

    selected = {key: state[prefix + key] for key in target if prefix + key in state}
    missing = [key for key in target if key not in selected]
    mismatched = [key for key in selected if selected[key].shape != target[key].shape]
    if missing or mismatched:
        raise RuntimeError(
            f"Checkpoint/backbone mismatch (prefix={prefix!r}): "
            f"matched {len(selected)}/{len(target)}, "
            f"missing={missing[:8]}, shape mismatches={mismatched[:8]}. "
            "Check your backbone class and model_args_json."
        )
    model.load_state_dict(selected, strict=True)
    return prefix


def main():
    cfg = load_settings()
    for key in ("ckpt", "datamodule_class", "backbone_class", "dataset"):
        if not cfg.get(key):
            raise ValueError(f"YAML is missing required field: {key}")

    device = choose_device(str(cfg.get("device", "auto")))
    checkpoint = load_checkpoint(project_path(cfg["ckpt"]), bool(cfg.get("trusted_checkpoint", False)))

    # IMPORTANT: use saved ModelConfig rather than reconstructing input_shape/enums.
    from src.models.config import ModelConfig
    saved_cfg = checkpoint["hyper_parameters"]["model_config"]

    # Normalize checkpoint readout value
    saved_cfg["snn_config"]["readout"] = (
        saved_cfg["snn_config"]["readout"].lower()
    )

    model_config = ModelConfig(**saved_cfg)
    if model_config.architecture != cfg.get("checkpoint_architecture", model_config.architecture):
        raise ValueError("YAML checkpoint_architecture differs from checkpoint architecture")

    DMClass = import_symbol(cfg["datamodule_class"])
    dm = DMClass(
        flag=cfg["dataset"],
        size=int(cfg.get("size", 224)),
        data_path=str(project_path(cfg.get("data_path", "data/medmnist"))),
        batch_size=int(cfg.get("batch_size", 16)),
        num_workers=int(cfg.get("num_workers", 0)),
        as_rgb=bool(cfg.get("as_rgb", False)),
        mmap_mode="r" if cfg.get("mmap", False) else None,
        download=not bool(cfg.get("no_download", False)),
    )
    dm.prepare_data()
    dm.setup("test")

    if (dm.input_channels != model_config.in_channels or
            dm.num_classes != model_config.out_channels or
            tuple(dm.image_shape) != tuple(model_config.input_shape[-len(dm.image_shape):])):
        raise ValueError(
            "Test dataset does not match checkpoint: "
            f"data channels/classes/shape=({dm.input_channels}, {dm.num_classes}, {dm.image_shape}), "
            f"checkpoint=({model_config.in_channels}, {model_config.out_channels}, "
            f"{model_config.input_shape}). Check dataset/size/as_rgb."
        )

    kwargs = cfg.get("model_args_json") or {}
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs)
    if not isinstance(kwargs, dict):
        raise TypeError("model_args_json must be a YAML mapping")
    kwargs = dict(kwargs)
    if cfg.get("n_steps") is not None:
        if "n_steps" in kwargs and int(kwargs["n_steps"]) != int(cfg["n_steps"]):
            raise ValueError("n_steps conflicts with model_args_json.n_steps")
        kwargs["n_steps"] = int(cfg["n_steps"])

    ModelClass = import_symbol(cfg["backbone_class"])
    model = ModelClass(config=model_config, **kwargs)
    prefix = restore_backbone(model, checkpoint["state_dict"], cfg.get("checkpoint_prefix"))
    model.to(device).eval()
    print(f"Loaded {cfg['ckpt']} | prefix={prefix!r} | device={device}")
    print(f"Dataset={dm.flag} | test n={len(dm.test_set)} | model n_steps={getattr(model, 'n_steps', '?')}")
    print("Checkpoint SNNConfig n_steps:", model_config.snn_config.n_steps,
          "(may differ from backbone's n_steps)")

    # analyze_loader performs batch-by-batch forward(model(images, return_trace=True)).
    results = analyze_loader(
        model, dm.test_dataloader(), device=device,
        temperature=float(cfg.get("temperature", 1.0)),
        max_batches=cfg.get("max_batches"),
    )
    if results.empty:
        raise RuntimeError("No samples were evaluated")

    output_dir = project_path(cfg.get("output_dir", "temporal_attention_results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "per_sample_per_timestep.csv", index=False)
    plot_temporal_metrics(results, output_dir / "mean_temporal_metrics.png")
    correlations = delta_correlations(results)
    correlations.to_csv(output_dir / "delta_correlations.csv", index=False)
    print("\nMean per timestep:\n", results.groupby("step")[[
        "attention_entropy_instant", "attention_entropy_cumulative",
        "prediction_entropy", "confidence", "correct", "silent_output"
    ]].mean().round(4).to_string())
    print("\nCorrelations:\n", correlations.to_string(index=False))
    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()
