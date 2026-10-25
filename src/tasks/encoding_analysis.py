"""Causal HORN-query transplantation for trained ViARCSNN_pos on PneumoniaMNIST.

Use this from your existing evaluation code after constructing/loading the trained
model and the *deterministic* test_loader:

    from horn_swap_eval import evaluate_horn_swap
    summary, details = evaluate_horn_swap(
        model, test_loader, batch_size=8, repeats=10,
        seed=42, csv_prefix="results/pneumonia_horn_swap"
    )

Important: Does NOT load a checkpoint or create an image preprocessing pipeline:
reuse the exact model constructor, checkpoint, and test transforms used in training.
Assumes a two-neuron output and target labels 0/1 as in a 2-class setup.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warnings
from sklearn.metrics import roc_auc_score


def collect_dataset(test_loader):
    """Freeze the test-loader output on CPU for repeated paired interventions."""
    images, labels = [], []
    for batch in test_loader:
        x, y = batch[:2]
        x = torch.as_tensor(x).detach().cpu()
        y = torch.as_tensor(y).reshape(-1).detach().cpu()
        if x.shape[0] != y.shape[0]:
            raise ValueError("Expected exactly one binary label per image.")
        images.append(x)
        labels.append(y)
    if not images:
        raise ValueError("The test_loader is empty.")
    x = torch.cat(images, dim=0)
    y = torch.cat(labels, dim=0).numpy().astype(np.int64)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("This experiment expects BreasMNIST labels 0 and 1.")
    if min(np.bincount(y, minlength=2)) < 2:
        raise ValueError("Need at least two test examples per class for same-class swaps.")
    return x, y


def choose_donors(labels: np.ndarray, mode: str, rng: np.random.Generator):
    """Draw one other donor per target, using the same matching rule for all samples."""
    if mode not in {"within_class", "across_class"}:
        raise ValueError(mode)
    by_class = {c: np.flatnonzero(labels == c) for c in (0, 1)}
    indices = np.empty(len(labels), dtype=np.int64)
    for i, cls in enumerate(labels):
        if mode == "within_class":
            options = by_class[int(cls)]
            options = options[options != i]  # exclude the target itself
        else:
            options = by_class[1 - int(cls)]
        indices[i] = rng.choice(options)
    return indices


@contextmanager
def replace_target_horn_queries(model: torch.nn.Module, n_targets: int):
    """Patch HORN spikes only on the target half of [target; donor] batches.

    The recurrent HORN computes its own state for every sample and step. Only
    the spike tensor *sent to CrossAttention* is substituted, not the hidden
    recurrent state or the target Core-SNN key/value features.
    """
    def hook(_module, _args, output):
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise TypeError("Rleaky_1 was expected to return (spikes, membrane).")
        spikes = output[0]
        if spikes.shape[0] != 2 * n_targets:
            raise RuntimeError("Expected [targets; donors] along the batch dimension.")
        patched_spikes = torch.cat(
            (spikes[n_targets:], spikes[n_targets:]), dim=0
        )
        return (patched_spikes, *output[1:])

    handle = model.Rleaky_1.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def predict_rates(
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    donor_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Output firing rates [N, 2], with an optional HORN transplantation."""
    all_rates = []
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        targets = images[start:stop].to(device)
        if donor_indices is None:
            rates = model(targets)[0]
        else:
            donors = images[donor_indices[start:stop]].to(device)
            paired = torch.cat([targets, donors], dim=0)
            with replace_target_horn_queries(model, len(targets)):
                rates = model(paired)[0][:len(targets)]

        if rates.ndim != 2 or rates.shape[1] != 2:
            raise ValueError(
                "Expected firing_rate.shape == [batch, 2]. "
                f"Got {tuple(rates.shape)}; adapt binary scoring if using one output."
            )
        all_rates.append(rates.detach().float().cpu().numpy())
    return np.concatenate(all_rates, axis=0)


def unpack_scores(rates: np.ndarray, y: np.ndarray):
    """Rate differences are decision scores, not calibrated probabilities."""
    positive_score = rates[:, 1] - rates[:, 0]
    true_class_margin = np.where(y == 1, positive_score, -positive_score)
    predicted = np.argmax(rates, axis=1)
    return positive_score, true_class_margin, predicted


def one_summary(
    *,
    condition: str,
    repetition: int,
    rates: np.ndarray,
    y: np.ndarray,
    baseline_rates: np.ndarray,
) -> dict:
    score, margin, pred = unpack_scores(rates, y)
    base_score, base_margin, base_pred = unpack_scores(baseline_rates, y)
    accuracy = float(np.mean(pred == y))
    auc = float(roc_auc_score(y, score))
    return {
        "condition": condition,
        "repetition": repetition,
        "accuracy": accuracy,
        "accuracy_drop_pp": 100.0 * (np.mean(base_pred == y) - accuracy),
        "AUROC": auc,
        "AUROC_drop": float(roc_auc_score(y, base_score) - auc),
        "mean_true_margin": float(np.mean(margin)),
        "mean_margin_drop": float(np.mean(base_margin - margin)),
        "prediction_flip_rate": float(np.mean(pred != base_pred)),
        "correct_to_wrong_rate": float(np.mean((base_pred == y) & (pred != y))),
        "wrong_to_correct_rate": float(np.mean((base_pred != y) & (pred == y))),
    }


@torch.inference_mode()
def evaluate_horn_swap(
    model: torch.nn.Module,
    test_loader,
    *,
    batch_size: int = 8,
    repeats: int = 10,
    seed: int = 42,
    device: str | torch.device | None = None,
    csv_prefix: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare baseline, same-class HORN query donor, and different-class donor.

    Returns:
      summary: metrics for each condition x donor repetition.
      details: per-target outcomes to support paired analyses/bootstrapping.

    During each forward, donors and targets are evaluated simultaneously.
    The fixed target-donor pairing is applied at *every* HORN time step.
    """
    if repeats < 1 or batch_size < 1:
        raise ValueError("repeats and batch_size must be >=1")

    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    original_training_mode = model.training
    model.to(device)
    model.eval()  # critical: dropout off, BatchNorm frozen
    try:
        images, y = collect_dataset(test_loader)
        rng = np.random.default_rng(seed)
        clean_rates = predict_rates(
            model, images, batch_size=batch_size, device=device
        )
        # Use an identity transplant as the reference: it has the same doubled
        # batch shape and forward hook as actual donor interventions.
        baseline_rates = predict_rates(
            model, images, batch_size=batch_size, device=device,
            donor_indices=np.arange(len(y)),
        )
        max_identity_error = float(np.max(np.abs(clean_rates - baseline_rates)))
        clean_pred = np.argmax(clean_rates, axis=1)
        identity_pred = np.argmax(baseline_rates, axis=1)
        n_identity_flips = int(np.count_nonzero(clean_pred != identity_pred))
        print(
            f"Identity-swap check: max firing-rate discrepancy "
            f"{max_identity_error:.3g}; prediction mismatches {n_identity_flips}/{len(y)}"
        )
        if n_identity_flips:
            warnings.warn(
                "Identity transplant changed predictions relative to a clean forward. "
                "Batch-size-dependent numerical differences may confound the experiment."
            )
        _, baseline_margin, baseline_pred = unpack_scores(baseline_rates, y)

        summary = [one_summary(
            condition="baseline_identity", repetition=-1,
            rates=baseline_rates, y=y, baseline_rates=baseline_rates
        )]
        summary.append(one_summary(
            condition="baseline_clean", repetition=-1,
            rates=clean_rates, y=y, baseline_rates=baseline_rates
        ))
        details = []

        for rep in range(repeats):
            for condition in ("within_class", "across_class"):
                donor_idx = choose_donors(y, condition, rng)
                rates = predict_rates(
                    model,
                    images,
                    batch_size=batch_size,
                    device=device,
                    donor_indices=donor_idx,
                )
                summary.append(one_summary(
                    condition=condition, repetition=rep,
                    rates=rates, y=y, baseline_rates=baseline_rates
                ))
                _, margin, pred = unpack_scores(rates, y)
                details.append(pd.DataFrame({
                    "target_index": np.arange(len(y)),
                    "target_class": y,
                    "donor_index": donor_idx,
                    "donor_class": y[donor_idx],
                    "condition": condition,
                    "repetition": rep,
                    "baseline_correct": baseline_pred == y,
                    "correct_after_swap": pred == y,
                    "prediction_flipped": pred != baseline_pred,
                    "baseline_true_margin": baseline_margin,
                    "true_margin": margin,
                    "margin_drop": baseline_margin - margin,
                }))
        summary_df = pd.DataFrame(summary)
        details_df = pd.concat(details, ignore_index=True)
    finally:
        model.train(original_training_mode)

    if csv_prefix is not None:
        prefix = Path(csv_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(f"{prefix}_summary.csv", index=False)
        details_df.to_csv(f"{prefix}_per_sample.csv", index=False)

    cols = ["accuracy", "AUROC", "accuracy_drop_pp", "mean_margin_drop", "prediction_flip_rate"]
    print("\nBaselines and condition means across donor resamplings:")
    print(summary_df.groupby("condition", sort=False)[cols].mean().round(4).to_string())
    paired = details_df.pivot(
        index=["repetition", "target_index"],
        columns="condition", values="margin_drop"
    )
    paired_by_sample = (
        paired["across_class"] - paired["within_class"]
    ).groupby(level="target_index").mean()
    contrast = float(paired_by_sample.mean())
    # Paired bootstrap by target image (not by highly correlated donor repeats).
    values = paired_by_sample.to_numpy()
    boot_rng = np.random.default_rng(seed + 100_000)
    boot_means = np.array([
        boot_rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(2000)
    ])
    low, high = np.quantile(boot_means, [0.025, 0.975])
    print(
        f"\nExtra margin loss, across vs within: {contrast:.5f} "
        f"(95% image-bootstrap CI: {low:.5f}, {high:.5f})"
    )
    print(
        "Caution: if a patient has multiple images, bootstrap at the PATIENT level instead."
    )
    return summary_df, details_df
