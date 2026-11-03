"""ViA-RCSNN temporal feature-attention vs classification confidence study.

Integrate with your existing project, after loading your trained backbone and
PneumoniaMNIST test dataloader:

    from analyze_temporal_attention import analyze_loader, plot_temporal_metrics, delta_correlations

    results = analyze_loader(trained_backbone, test_loader, temperature=1.0)
    results.to_csv('temporal_attention_pneumonia.csv', index=False)
    plot_temporal_metrics(results, 'temporal_attention_pneumonia.png')
    print(delta_correlations(results))

The model must accept ``return_trace=True``, and return a fourth element:
{
  'attention': [T, B, D, D]  # softmax probabilities before dropout
  'output_spikes': [T, B, C]
}

Nothing is cached across dataloader batches except scalar per-example metrics.
Requires: torch, pandas, matplotlib.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch
import pandas as pd

pd.set_option("display.float_format", "{:.10f}".format)

def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy along the last axis, normalized to [0, 1]."""
    k = probs.shape[-1]
    if k < 2:
        raise ValueError("Entropy needs at least two outcomes.")
    p = probs.float()
    return -(p * p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(k)

"""
def metrics_from_trace(
    trace: dict[str, torch.Tensor],
    *,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:

    if temperature <= 0:
        raise ValueError("temperature must be strictly positive")

    attn = trace["attention"].float()  # [T, B, D, D]
    spikes = trace["output_spikes"].float()  # [T, B, C]
    if attn.ndim != 4 or spikes.ndim != 3:
        raise ValueError("Expected attention [T,B,D,D] and output_spikes [T,B,C].")
    t_steps, batch_size, dim, dim2 = attn.shape
    if dim != dim2 or spikes.shape[:2] != (t_steps, batch_size):
        raise ValueError("Incompatible attention/output dimensions")
    if spikes.shape[-1] < 2:
        raise ValueError("Expect at least two output neurons/classes; for C=1 use sigmoid.")

    times_attn = torch.arange(1, t_steps + 1, device=attn.device, dtype=attn.dtype)
    times_spike = times_attn.to(device=spikes.device, dtype=spikes.dtype)

    mean_attn = attn.cumsum(0) / times_attn[:, None, None, None]
    h_attn_instant = _normalized_entropy(attn).mean(dim=-1)  # [T, B]
    h_attn_cumulative = _normalized_entropy(mean_attn).mean(dim=-1)  # [T, B]

    prefix_rate = spikes.cumsum(dim=0) / times_spike[:, None, None]
    # This uses EXACTLY the same per-class rate as the model's final readout.
    probabilities = torch.softmax(prefix_rate / temperature, dim=-1)
    h_prediction = _normalized_entropy(probabilities)  # [T, B]
    confidence, predicted_class = probabilities.max(dim=-1)  # [T, B]

    # A uniform distribution with no output spikes is not evidence of uncertainty;
    # flag it for optional separate analysis.
    total_spikes = spikes.cumsum(dim=0).sum(dim=-1)
    is_silent = total_spikes == 0

    return {
        "attention_entropy_instant": h_attn_instant,
        "attention_entropy_cumulative": h_attn_cumulative,
        "prediction_entropy": h_prediction,
        "confidence": confidence,
        "predicted_class": predicted_class,
        "total_output_spikes": total_spikes,
        "silent_output": is_silent,
        "probabilities": probabilities,
    }
"""


def metrics_from_trace(
    trace: dict[str, torch.Tensor],
    *,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute instantaneous and cumulative attention entropy [T, B]."""

    attn = trace["attention"].float()  # [T, B, D, D]

    if attn.ndim != 4:
        raise ValueError("Expected attention [T, B, D, D]")

    T = attn.shape[0]

    times = torch.arange(
        1, T + 1,
        device=attn.device,
        dtype=attn.dtype,
    )

    mean_attn = attn.cumsum(dim=0) / times[:, None, None, None]

    return {
        "attention_entropy_instant": (
            _normalized_entropy(attn).mean(dim=-1)
        ),
        "attention_entropy_cumulative": (
            _normalized_entropy(mean_attn).mean(dim=-1)
        ),
    }


def _labels_to_index(labels: torch.Tensor) -> torch.Tensor:
    """PneumoniaMNIST labels are typically [B,1] integers."""
    if labels.ndim == 2 and labels.size(-1) > 1:
        labels = labels.argmax(dim=-1)  # one-hot, if applicable
    return labels.reshape(-1).long()


def analyze_loader(
    model: torch.nn.Module,
    loader: Iterable,
    *,
    device: torch.device | str | None = None,
    temperature: float = 1.0,
    max_batches: int | None = None,
    disable_horn=False,
) -> pd.DataFrame:
    """Run trained model on a held-out dataset; return scalar time-series metrics.

    Each loader item must provide (images, class_labels, ...).
    Set model to evaluation mode and disable gradients. It stays in eval mode.
    """
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)


    model.to(device)
    model.eval()

    records = []
    sample_id = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images, labels = batch[:2]
            images = images.to(device)
            labels = _labels_to_index(labels).to(device)

            A, B, C, trace = model(images, return_trace=True, disable_horn=True)
            #print(A.shape, B.shape, C.shape)
            #print(trace["attention"].shape, trace["output_spikes"].shape)






            spikes = trace["output_spikes"]

            print("------------------------------")
            print("A equals mean spikes:",
                  torch.allclose(A, spikes.mean(dim=0)))

            print("Fraction silent:",
                  (A.sum(dim=-1) == 0).float().mean().item())

            print("Mean firing rate:",
                  A.mean().item())

            print("Maximum firing rate:",
                  A.max().item())
            print("------------------------------")

            metrics = metrics_from_trace(trace, temperature=temperature)
            true_label = labels.cpu().tolist()
            probs = metrics["probabilities"]
            if labels.numel() != probs.shape[1]:
                raise ValueError("Mismatch: labels must have one index per image")
            if labels.max().item() >= probs.shape[-1] or labels.min().item() < 0:
                raise ValueError("Class labels out of range for network output")

            true_probs = probs.gather(
                dim=-1,
                index=labels[None, :, None].expand(probs.shape[0], -1, 1),
            ).squeeze(dim=-1)

            for t in range(probs.shape[0]):
                # Only O(T * B) values go to CPU, NOT the attention matrices.
                scalar = {
                    name: metrics[name][t].cpu().tolist()
                    for name in (
                        "attention_entropy_instant",
                        "attention_entropy_cumulative",
                        "prediction_entropy",
                        "confidence",
                        "predicted_class",
                        "total_output_spikes",
                        "silent_output",
                    )
                }
                p_true = true_probs[t].cpu().tolist()
                for i in range(len(true_label)):
                    records.append({
                        "sample_id": sample_id + i,
                        "step": t + 1,
                        "label": int(true_label[i]),
                        "predicted_class": int(scalar["predicted_class"][i]),
                        "correct": int(scalar["predicted_class"][i] == true_label[i]),
                        "attention_entropy_instant": scalar["attention_entropy_instant"][i],
                        "attention_entropy_cumulative": scalar["attention_entropy_cumulative"][i],
                        "prediction_entropy": scalar["prediction_entropy"][i],
                        "confidence": scalar["confidence"][i],
                        "true_class_probability": p_true[i],
                        "total_output_spikes": scalar["total_output_spikes"][i],
                        "silent_output": bool(scalar["silent_output"][i]),
                    })
            sample_id += len(true_label)

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        last_step = int(df["step"].max())
        final_correct = df.loc[df["step"] == last_step, ["sample_id", "correct"]]
        df = df.merge(
            final_correct.rename(columns={"correct": "final_correct"}),
            on="sample_id",
            how="left",
            validate="many_to_one",
        )
    return df


def delta_correlations(df: pd.DataFrame, *, exclude_silent: bool = True) -> pd.DataFrame:
    """Within-sample changes, compared separately for each time transition.

    A Spearman correlation does not establish causality. Use a paired bootstrap
    or permutation method for uncertainty estimates in a formal analysis.
    """
    df = df.sort_values(["sample_id", "step"]).copy()
    cols = ["attention_entropy_cumulative", "prediction_entropy", "confidence"]
    d = df.groupby("sample_id")[cols].diff()
    for col in cols:
        df["delta_" + col] = d[col]
    df = df[df["step"] > df["step"].min()]
    if exclude_silent:
        df = df[~df["silent_output"]]

    out = []
    for t, sub in df.groupby("step"):
        out.append({
            "transition": f"{int(t)-1} -> {int(t)}",
            "n": len(sub),
            "spearman_dHatt_dHpred": sub["delta_attention_entropy_cumulative"].corr(
                sub["delta_prediction_entropy"], method="spearman"
            ),
            "spearman_dHatt_dConfidence": sub["delta_attention_entropy_cumulative"].corr(
                sub["delta_confidence"], method="spearman"
            ),
        })
    return pd.DataFrame(out)


def plot_temporal_metrics(df: pd.DataFrame, path: str | Path) -> None:
    """Plot mean ± normal-approx. 95% CI across test examples at each step."""
    import matplotlib.pyplot as plt

    names = {
        "attention_entropy_instant": "Attention entropy (instantaneous)",
        "attention_entropy_cumulative": "Attention entropy (cumulative)",
        "prediction_entropy": "Prediction entropy",
        "confidence": "Prediction confidence",
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    for column, label in names.items():
        stats = df.groupby("step")[column].agg(["mean", "std", "count"])
        x = stats.index.to_numpy()
        y = stats["mean"].to_numpy()
        ci = (1.96 * stats["std"] / stats["count"].pow(0.5)).fillna(0).to_numpy()
        ax.plot(x, y, marker="o", label=label)
        ax.fill_between(x, y - ci, y + ci, alpha=0.12)

    ax.set_xlabel("Simulation step t")
    ax.set_ylabel("Normalized entropy / confidence")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(sorted(df["step"].unique()))
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    print("Import this module after loading your trained model and test_loader. See the docstring.")
