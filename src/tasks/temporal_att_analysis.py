"""Temporal attention, confidence and accuracy analysis for ViA-RCSNN.

Run from repository root:
    python -m src.tasks.temporal_att_analysis

Or:
    python -m src.tasks.temporal_att_analysis \
        --config config/tasks/analysis/parameters_confidence_analysis.yaml

Class predictions use direct argmax on cumulative mean output firing rates.
The output-neuron dimension must equal the number of dataset classes.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.config import ModelConfig
from src.tasks.confidence_analysis import (
    metrics_from_trace,
    delta_correlations,
    plot_temporal_metrics,
)

DEFAULT_CONFIG = (
    "config/tasks/analysis/parameters_confidence_analysis.yaml"
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

def import_symbol(spec: str):
    module, separator, symbol = spec.partition(":")
    if not separator:
        raise ValueError(
            f"Expected 'package.module:ClassName', got {spec!r}"
        )
    return getattr(importlib.import_module(module), symbol)

def population_metrics(output_spikes: torch.Tensor):
    """
    Calculate temporal output population entropy and concentration.

    output_spikes: [T, B, N]

    Returns metrics with shape [T, B].
    """
    import math

    spikes = output_spikes.float()

    # Accumulated activity up to each timestep
    cumulative = spikes.cumsum(dim=0)

    # Total output activity per sample
    total_activity = cumulative.sum(dim=-1, keepdim=True)

    # Normalized activity distribution across output neurons
    p = cumulative / total_activity.clamp_min(1e-12)

    # Normalized Shannon entropy
    entropy = -(
        p * p.clamp_min(1e-12).log()
    ).sum(dim=-1) / math.log(spikes.shape[-1])

    # Population concentration
    concentration = p.max(dim=-1).values

    # Samples without any output activity
    silent = total_activity.squeeze(-1) == 0

    # Zero activity carries no meaningful distribution
    entropy = entropy.masked_fill(silent, float("nan"))
    concentration = concentration.masked_fill(silent, float("nan"))

    return {
        "population_entropy": entropy,
        "population_concentration": concentration,
        "silent_output": silent,
    }

def load_settings() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG
    )
    args = parser.parse_args()

    path = args.config
    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        parser.error(f"YAML not found: {path}")

    with path.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)

    if not isinstance(settings, dict):
        parser.error("YAML must contain a dictionary")

    return settings


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")

    return torch.device(name)


# ------------------------------------------------------------
# Checkpoint
# ------------------------------------------------------------

def load_checkpoint(path: Path, trusted: bool) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=not trusted,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not read checkpoint. Set trusted_checkpoint: true "
            "only for checkpoints you trust."
        ) from exc

    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            "Expected Lightning checkpoint containing state_dict"
        )

    if "model_config" not in checkpoint.get("hyper_parameters", {}):
        raise ValueError(
            "Checkpoint missing hyper_parameters.model_config"
        )

    return checkpoint


def restore_backbone(
    model: torch.nn.Module,
    state: Mapping,
    prefix: str | None,
) -> str:

    target = model.state_dict()

    if not target:
        raise ValueError("Backbone state_dict is empty")

    if prefix is None:
        candidates = {""}

        for key in state:
            for expected in target:
                if key == expected:
                    candidates.add("")
                elif key.endswith("." + expected):
                    candidates.add(key[:-len(expected)])

        def matched(candidate):
            return sum(
                candidate + key in state
                and state[candidate + key].shape == tensor.shape
                for key, tensor in target.items()
            )

        prefix = max(sorted(candidates), key=matched)

    selected = {
        key: state[prefix + key]
        for key in target
        if prefix + key in state
    }

    missing = [
        key for key in target
        if key not in selected
    ]

    mismatched = [
        key for key in selected
        if selected[key].shape != target[key].shape
    ]

    if missing or mismatched:
        raise RuntimeError(
            f"Checkpoint/backbone mismatch (prefix={prefix!r}): "
            f"matched={len(selected)}/{len(target)}, "
            f"missing={missing[:8]}, "
            f"mismatched={mismatched[:8]}"
        )

    model.load_state_dict(selected, strict=True)
    return prefix


# ------------------------------------------------------------
# Temporal class scores (direct output, no class voting)
# ------------------------------------------------------------

def temporal_class_scores(output_spikes: torch.Tensor) -> torch.Tensor:
    """Running mean firing rates, shape [T, batch, classes]."""
    if output_spikes.ndim != 3:
        raise ValueError("Expected output_spikes [T, B, classes]")
    steps = torch.arange(
        1, output_spikes.shape[0] + 1,
        device=output_spikes.device,
        dtype=output_spikes.dtype,
    ).view(-1, 1, 1)
    return output_spikes.cumsum(dim=0) / steps


def labels_to_index(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim == 2 and labels.shape[1] == 1:
        return labels[:, 0].long()

    if labels.ndim == 2 and labels.shape[1] > 1:
        return labels.argmax(dim=1).long()

    return labels.reshape(-1).long()


# ------------------------------------------------------------
# Temporal analysis
# ------------------------------------------------------------

def analyze_loader(
    model: torch.nn.Module,
    loader,
    *,
    num_classes: int,
    device: torch.device,
    temperature: float = 1.0,
    max_batches: int | None = None,
) -> pd.DataFrame:
    """Compute temporal metrics; show detailed diagnostics for batch 0 only."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    model.to(device).eval()
    records = []
    sample_id = 0
    total_samples = 0
    total_normal_correct = 0
    total_temporal_correct = 0
    total_agreement = 0
    total_silent = 0
    total_silent_correct = 0
    total_active_correct = 0

    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images, raw_labels = batch[:2]
            images = images.to(device)
            labels = labels_to_index(raw_labels).to(device)

            A, _, _, trace = model(images, return_trace=True, disable_horn=True)

            print("-"*50)
            print("A dimension:::",A.shape)  # [B, 2]
            print("trace dimension:::", trace["output_spikes"].shape)  # [4, B, 2]

            model.eval()

            with torch.inference_mode():
                normal, _, _, trace_normal = model(
                    images,
                    return_trace=True,
                    disable_horn=False,
                )

                ablated, _, _, trace_ablated = model(
                    images,
                    return_trace=True,
                    disable_horn=True,
                )

            print(
                "Attention difference:",
                (trace_normal["attention"] - trace_ablated["attention"])
                .abs().mean().item()
            )

            print(
                "Output difference:",
                (normal - ablated).abs().mean().item()
            )

            print(
                "Prediction agreement:",
                (normal.argmax(1) == ablated.argmax(1))
                .float().mean().item()
            )

            normal_correct = normal.argmax(1) == labels
            ablated_correct = ablated.argmax(1) == labels

            print("Correct only with HORN:",
                  (normal_correct & ~ablated_correct).sum().item())

            print("Correct only without HORN:",
                  (~normal_correct & ablated_correct).sum().item())


            spikes = trace["output_spikes"]  # [T, B, N]
            pop_metrics = population_metrics(spikes)
            T, B, N = spikes.shape
            if A.shape != (B, N) or labels.numel() != B:
                raise ValueError("Model output, spikes and labels shapes disagree")
            if (labels < 0).any() or (labels >= num_classes).any():
                raise ValueError("Label outside class range")

            if N != num_classes:
                raise ValueError(
                    f"Direct argmax requires {num_classes} output neurons, got {N}. "
                    "Check the checkpoint and architecture configuration."
                )

            # Same decision rule as ClassificationTask(prediction_strategy="argmax").
            normal_pred = A.argmax(dim=-1)

            # At each step classify from the mean firing rate observed so far.
            class_scores = temporal_class_scores(spikes)
            predicted_class = class_scores.argmax(dim=-1)  # [T, B]
            probabilities = torch.softmax(
                class_scores.float() / temperature, dim=-1
            )
            confidence = probabilities.max(dim=-1).values
            eps = torch.finfo(probabilities.dtype).tiny
            prediction_entropy = -(
                probabilities * probabilities.clamp_min(eps).log()
            ).sum(dim=-1) / torch.log(
                probabilities.new_tensor(float(num_classes))
            )
            true_probabilities = probabilities.gather(
                -1, labels[None, :, None].expand(T, -1, 1)
            ).squeeze(-1)

            # Retain the original attention entropy calculations.
            attn_metrics = metrics_from_trace(trace, temperature=temperature)
            attention_instant = attn_metrics["attention_entropy_instant"]
            attention_cumulative = attn_metrics["attention_entropy_cumulative"]
            if attention_instant.shape != (T, B) or attention_cumulative.shape != (T, B):
                raise ValueError("Unexpected attention entropy dimensions")

            silent_instant = spikes.sum(dim=-1) == 0
            cumulative_spikes = spikes.cumsum(dim=0)
            silent_cumulative = cumulative_spikes.sum(dim=-1) == 0
            silent = A.sum(dim=-1) == 0
            active = ~silent
            final_pred = predicted_class[-1]

            # Useful diagnostics for the FIRST batch only.
            if batch_idx == 0:
                def counts(x):
                    return torch.bincount(x, minlength=num_classes).cpu().tolist()

                def subset_accuracy(mask):
                    if not mask.any().item():
                        return "N/A (no samples)"
                    return f"{(normal_pred[mask] == labels[mask]).float().mean().item():.6f}"

                print("\n========== FIRST BATCH DIAGNOSTICS ==========")
                print(f"Samples={B}, steps={T}, output neurons={N}, classes={num_classes}")
                print("A equals mean output spikes:", torch.allclose(A, spikes.mean(0)))
                print(f"Mean output firing rate: {A.mean().item():.6f}")
                print(f"Maximum output firing rate: {A.max().item():.6f}")
                print("True class counts:     ", counts(labels))
                print("Predicted class counts:", counts(normal_pred))
                print(f"Silent samples: {silent.sum().item()}/{B} ({silent.float().mean().item():.2%})")
                print("True classes, silent:    ", counts(labels[silent]))
                print("True classes, non-silent:", counts(labels[active]))
                print("Predictions, silent:     ", counts(normal_pred[silent]))
                print("Predictions, non-silent: ", counts(normal_pred[active]))
                print("Accuracy, all:        ", subset_accuracy(torch.ones_like(silent, dtype=torch.bool)))
                print("Accuracy, silent:     ", subset_accuracy(silent))
                print("Accuracy, non-silent: ", subset_accuracy(active))
                print("Final temporal agreement with A:",
                      f"{(normal_pred == final_pred).float().mean().item():.6f}")
                print("Final-step confidence range:",
                      f"[{confidence[-1].min().item():.6f}, {confidence[-1].max().item():.6f}]")
                print("================================================\n")


            # Full-dataset counters: no per-batch printing.
            total_samples += B
            total_normal_correct += (normal_pred == labels).sum().item()
            total_temporal_correct += (final_pred == labels).sum().item()
            total_agreement += (normal_pred == final_pred).sum().item()
            total_silent += silent.sum().item()
            total_silent_correct += (normal_pred[silent] == labels[silent]).sum().item()
            total_active_correct += (normal_pred[active] == labels[active]).sum().item()

            # Preserve existing CSV column names for plotting/correlation code.
            for t in range(T):
                for i in range(B):
                    records.append({
                        "sample_id": sample_id + i,
                        "step": t + 1,
                        "label": int(labels[i].item()),
                        "predicted_class": int(predicted_class[t, i].item()),
                        "correct": int((predicted_class[t, i] == labels[i]).item()),
                        "attention_entropy_instant": float(attention_instant[t, i].item()),
                        "attention_entropy_cumulative": float(attention_cumulative[t, i].item()),
                        "prediction_entropy": float(prediction_entropy[t, i].item()),
                        "confidence": float(confidence[t, i].item()),
                        "population_entropy": float(
                            pop_metrics["population_entropy"][t, i].item()
                        ),
                        "population_concentration": float(
                            pop_metrics["population_concentration"][t, i].item()
                        ),
                        "true_class_probability": float(true_probabilities[t, i].item()),
                        "total_output_spikes": float(cumulative_spikes[t, i].sum().item()),
                        "silent_output": bool(silent_cumulative[t, i].item()),
                        "silent_instant": bool(silent_instant[t, i].item()),

                    })
            sample_id += B

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        last_step = int(df["step"].max())
        final_correct = df.loc[df["step"] == last_step, ["sample_id", "correct"]]
        df = df.merge(
            final_correct.rename(columns={"correct": "final_correct"}),
            on="sample_id", how="left", validate="many_to_one",
        )

    if total_samples:
        total_active = total_samples - total_silent
        print("\n========== FULL DATASET SUMMARY ==========")
        print(f"Samples evaluated: {total_samples}")
        print(f"Normal-output argmax accuracy: {total_normal_correct / total_samples:.6f}")
        print(f"Final temporal argmax accuracy: {total_temporal_correct / total_samples:.6f}")
        print(f"Normal/temporal argmax agreement: {total_agreement / total_samples:.6f}")
        print(f"Silent samples: {total_silent}/{total_samples} ({total_silent / total_samples:.2%})")
        print("Silent accuracy:",
              f"{total_silent_correct / total_silent:.6f}" if total_silent else "N/A")
        print("Non-silent accuracy:",
              f"{total_active_correct / total_active:.6f}" if total_active else "N/A")
        print("==========================================\n")
        if total_agreement != total_samples:
            print("WARNING: Temporal predictions differ from normal readout predictions.")

    return df


import math
import torch

from src.tasks.confidence_analysis import metrics_from_trace


def compare_horn_ablation(
    model,
    test_loader,
    device,
    temperature=1.0,
):
    """
    Compare original HORN-driven cross-attention with zeroed HORN queries.

    Uses all test samples and reports temporal metrics at each timestep.
    Delta = With HORN - Without HORN.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    model.to(device).eval()

    metrics = [
        "attention_entropy_instant",
        "attention_entropy_cumulative",
        "prediction_entropy",
        "confidence",
        "accuracy",
    ]

    conditions = ["with_horn", "without_horn"]

    metric_sums = {
        condition: {metric: None for metric in metrics}
        for condition in conditions
    }

    total = 0
    same_predictions = 0
    correct_with_horn = 0
    correct_without_horn = 0
    horn_only_correct = 0
    no_horn_only_correct = 0

    attention_diff = 0.0
    output_diff = 0.0

    with torch.inference_mode():
        for batch in test_loader:
            images, labels = batch[:2]

            images = images.to(device)
            labels = labels.reshape(-1).long().to(device)
            B = labels.numel()

            # Run both conditions on exactly the same images.
            normal, _, _, trace_normal = model(
                images,
                return_trace=True,
                disable_horn=False,
            )

            ablated, _, _, trace_ablated = model(
                images,
                return_trace=True,
                disable_horn=True,
            )

            # Evaluate temporal metrics for both conditions.
            for condition, trace in [
                ("with_horn", trace_normal),
                ("without_horn", trace_ablated),
            ]:
                attn_metrics = metrics_from_trace(trace)

                spikes = trace["output_spikes"].float()  # [T, B, C]
                T, batch_size, num_classes = spikes.shape

                if batch_size != B:
                    raise ValueError("Batch size mismatch")

                if normal.shape[1] != num_classes:
                    raise ValueError("Output neuron count mismatch")

                steps = torch.arange(
                    1, T + 1,
                    device=spikes.device,
                    dtype=spikes.dtype,
                ).view(T, 1, 1)

                # Cumulative firing rate at each timestep.
                firing_rates = spikes.cumsum(dim=0) / steps

                # Same class-level prediction rule as direct argmax.
                predicted = firing_rates.argmax(dim=-1)  # [T, B]

                # Confidence proxy from softmax of firing rates.
                probabilities = torch.softmax(
                    firing_rates / temperature,
                    dim=-1,
                )

                confidence = probabilities.max(dim=-1).values

                prediction_entropy = -(
                    probabilities
                    * probabilities.clamp_min(1e-12).log()
                ).sum(dim=-1) / math.log(num_classes)

                accuracy = (
                    predicted == labels.unsqueeze(0)
                ).float()

                values = {
                    "attention_entropy_instant":
                        attn_metrics["attention_entropy_instant"],
                    "attention_entropy_cumulative":
                        attn_metrics["attention_entropy_cumulative"],
                    "prediction_entropy": prediction_entropy,
                    "confidence": confidence,
                    "accuracy": accuracy,
                }

                for name, tensor in values.items():
                    batch_sum = tensor.sum(dim=1).detach().cpu()

                    if metric_sums[condition][name] is None:
                        metric_sums[condition][name] = batch_sum
                    else:
                        metric_sums[condition][name] += batch_sum

            # Final predictions from the normal model readout.
            pred_normal = normal.argmax(dim=1)
            pred_ablated = ablated.argmax(dim=1)

            normal_correct = pred_normal == labels
            ablated_correct = pred_ablated == labels

            total += B
            same_predictions += (
                pred_normal == pred_ablated
            ).sum().item()

            correct_with_horn += normal_correct.sum().item()
            correct_without_horn += ablated_correct.sum().item()

            horn_only_correct += (
                normal_correct & ~ablated_correct
            ).sum().item()

            no_horn_only_correct += (
                ~normal_correct & ablated_correct
            ).sum().item()

            attention_diff += (
                (trace_normal["attention"] -
                 trace_ablated["attention"])
                .abs().mean().item() * B
            )

            output_diff += (
                (normal - ablated)
                .abs().mean().item() * B
            )

    if total == 0:
        raise ValueError("The test dataloader is empty")

    # -------------------------------------------------------
    # Final accuracy comparison
    # -------------------------------------------------------
    print("\n========== HORN ABLATION ==========")
    print(f"Total samples: {total}")

    print(f"ACC with HORN:    {correct_with_horn / total:.4f}")
    print(f"ACC without HORN: {correct_without_horn / total:.4f}")
    print(
        f"ACC difference:   "
        f"{(correct_with_horn - correct_without_horn) / total:+.4f}"
    )

    print(
        f"Prediction agreement: "
        f"{same_predictions / total:.4f}"
    )

    print(f"Correct only WITH HORN:    {horn_only_correct}")
    print(f"Correct only WITHOUT HORN: {no_horn_only_correct}")

    print(f"Mean attention difference: {attention_diff / total:.8f}")
    print(f"Mean output difference:    {output_diff / total:.8f}")

    # -------------------------------------------------------
    # Temporal comparisons
    # -------------------------------------------------------
    print("\n========== TEMPORAL HORN COMPARISON ==========")
    print("Difference = WITH HORN - WITHOUT HORN")

    for metric in metrics:
        with_horn = metric_sums["with_horn"][metric] / total
        without_horn = metric_sums["without_horn"][metric] / total

        print(f"\n{metric}:")
        print(
            f"{'Step':<8}"
            f"{'With HORN':>15}"
            f"{'Without HORN':>17}"
            f"{'Difference':>15}"
        )

        for t in range(len(with_horn)):
            difference = with_horn[t] - without_horn[t]

            print(
                f"{t + 1:<8}"
                f"{with_horn[t].item():>15.6f}"
                f"{without_horn[t].item():>17.6f}"
                f"{difference.item():>+15.6f}"
            )

    print("\n============================================\n")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    cfg = load_settings()

    for key in (
        "ckpt",
        "datamodule_class",
        "backbone_class",
        "dataset",
    ):
        if not cfg.get(key):
            raise ValueError(f"Missing YAML field: {key}")

    device = choose_device(str(cfg.get("device", "auto")))

    checkpoint = load_checkpoint(
        project_path(cfg["ckpt"]),
        bool(cfg.get("trusted_checkpoint", False)),
    )
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print(
        "Checkpoint prediction strategy:",
        checkpoint["hyper_parameters"].get("prediction_strategy")
    )

    saved_cfg = copy.deepcopy(
        checkpoint["hyper_parameters"]["model_config"]
    )

    if isinstance(saved_cfg, dict):
        snn_cfg = saved_cfg.get("snn_config")
        if isinstance(snn_cfg, dict):
            readout = snn_cfg.get("readout")
            if isinstance(readout, str):
                snn_cfg["readout"] = readout.lower()

    model_config = ModelConfig(**saved_cfg)

    if model_config.architecture != cfg.get(
        "checkpoint_architecture", model_config.architecture
    ):
        raise ValueError(
            "YAML checkpoint_architecture differs from checkpoint"
        )
    print("\n--- MODEL CONFIGURATION ---")
    print("Checkpoint model_params:")
    print(model_config.model_params)

    """print("\nTemporal analysis kwargs:")
    print(kwargs)"""

    print("\nNetwork type:")
    print(model_config.network_type)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    DMClass = import_symbol(cfg["datamodule_class"])

    dm = DMClass(
        flag=cfg["dataset"],
        size=int(cfg.get("size", 224)),
        data_path=str(
            project_path(cfg.get("data_path", "data/medmnist"))
        ),
        batch_size=int(cfg.get("batch_size", 64)),
        num_workers=int(cfg.get("num_workers", 0)),
        as_rgb=bool(cfg.get("as_rgb", False)),
        mmap_mode="r" if cfg.get("mmap", False) else None,
        download=not bool(cfg.get("no_download", False)),
    )

    dm.prepare_data()
    dm.setup("test")



    if (
        dm.input_channels != model_config.in_channels
        or dm.num_classes != model_config.out_channels
        or tuple(dm.image_shape) != tuple(
            model_config.input_shape[-len(dm.image_shape):]
        )
    ):
        raise ValueError(
            "Test dataset does not match checkpoint configuration"
        )

    # --------------------------------------------------------
    # Backbone
    # --------------------------------------------------------

    kwargs = cfg.get("model_args_json") or {}

    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs)

    if not isinstance(kwargs, dict):
        raise TypeError("model_args_json must be a mapping")

    kwargs = dict(kwargs)

    if cfg.get("n_steps") is not None:
        n_steps = int(cfg["n_steps"])

        if (
            "n_steps" in kwargs
            and int(kwargs["n_steps"]) != n_steps
        ):
            raise ValueError("Conflicting n_steps values")

        kwargs["n_steps"] = n_steps

    ModelClass = import_symbol(cfg["backbone_class"])
    model = ModelClass(config=model_config, **kwargs)


    prefix = restore_backbone(
        model,
        checkpoint["state_dict"],
        cfg.get("checkpoint_prefix"),
    )

    model.to(device).eval()

    print(f"Loaded: {cfg['ckpt']}")
    print(f"Prefix: {prefix!r}")
    print(f"Device: {device}")
    print(f"Dataset: {dm.flag}")
    print(f"Test samples: {len(dm.test_set)}")
    print(f"Classes: {dm.num_classes}")
    print(f"Model n_steps: {getattr(model, 'n_steps', '?')}")

    # --------------------------------------------------------
    # Analysis
    # --------------------------------------------------------

    compare_horn_ablation(
        model=model,
        test_loader=dm.test_dataloader(),
        device=device,
    )

    results = analyze_loader(
        model,
        dm.test_dataloader(),
        num_classes=dm.num_classes,
        device=device,
        temperature=float(cfg.get("temperature", 1.0)),
        max_batches=cfg.get("max_batches"),
    )

    if results.empty:
        raise RuntimeError("No samples evaluated")

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    output_dir = project_path(
        cfg.get(
            "output_dir",
            "logs/temporal_attention_results",
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "per_sample_per_timestep.csv",
        index=False,
        float_format="%.10f",
    )

    plot_temporal_metrics(
        results,
        output_dir / "mean_temporal_metrics.png",
    )

    correlations = delta_correlations(results)

    correlations.to_csv(
        output_dir / "delta_correlations.csv",
        index=False,
        float_format="%.10f",
    )

    summary_cols = [
        "attention_entropy_instant",
        "attention_entropy_cumulative",
        "prediction_entropy",
        "confidence",
        "correct",
        "silent_output",
    ]

    print("\nMean per timestep:\n")
    print(
        results.groupby("step")[summary_cols]
        .mean()
        .to_string(float_format="%.10f")
    )

    print("\nCorrelations:\n")
    print(
        correlations.to_string(
            index=False,
            float_format="%.10f",
        )
    )

    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()

