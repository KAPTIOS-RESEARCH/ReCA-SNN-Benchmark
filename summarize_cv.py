"""Cross-validation summary of a pipeline's runs, logged into their MLflow parent run.

    python summarize_cv.py --run-group resnet18_20261002_141500 [--run-group ...]

Every run of a `run_group` is nested under one parent run (see
`main._group_parent_run`). For each (model, dataset) pair among its children
-- one child per repeat: a cross-validation fold or a training seed -- this
logs to the parent:

* `<pair>/<metric>_mean` and `<pair>/<metric>_std` per epoch (MLflow step =
  epoch) for the train/val loss and metric curves, so MLflow's own charts can
  plot and compare them;
* `<pair>/test_<metric>_mean` / `_std` over the runs' test scores, and
  `<pair>/n_runs`. A run that scored the test split every epoch
  (`test_every_epoch`) contributes its scores at its lowest-val_loss epoch;
  its test curves are added to the curve figure;
* an image `<pair>_cv_curves`: mean +/- 1 std bands per curve, dashed where
  fewer than all runs contribute;
* an image `cv_test_summary`: test mean +/- 1 std per pair, one panel per metric;
* both figures again as PDFs, `figures/<pair>_cv_curves.pdf` and
  `figures/cv_test_summary.pdf`;
* `cv_summary.json` with every number above.

Runs are aligned on epoch. With early stopping, runs end at different
epochs: later epochs are averaged over the runs that reached them, and are
drawn dashed.
"""
import argparse
import io
import json
import logging
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mlflow import MlflowClient
from mlflow.entities import Metric
from PIL import Image

log = logging.getLogger("summarize_cv")

#: Panels of the curve figure: (y-axis label, [(metric key, series label)]).
#: Test series only appear for runs that scored the test split every epoch
#: (`test_every_epoch`); otherwise test is a single end-of-training value.
CURVE_PANELS = [
    ("Loss", [("train_loss_epoch", "train"), ("val_loss", "val"), ("test_loss", "test")]),
    ("Accuracy", [("train_acc", "train"), ("val_acc", "val"), ("test_acc", "test")]),
    ("F1, macro", [("val_f1", "val"), ("test_f1", "test")]),
    ("Precision, macro", [("val_precision", "val"), ("test_precision", "test")]),
    ("Recall, macro", [("val_recall", "val"), ("test_recall", "test")]),
    ("AUROC, macro", [("val_auroc", "val"), ("test_auroc", "test")]),
    ("Average precision", [("val_average_precision", "val"), ("test_average_precision", "test")]),
]
#: Epoch whose test scores a per-epoch run reports: the one the checkpoint
#: callback would keep (lowest val_loss), not the last.
SELECTION_METRIC = "val_loss"
TEST_METRICS = [
    "acc", "precision", "recall", "f1", "auroc", "average_precision", "loss",
]
#: Panels of the test summary figure.
TEST_PANELS = ["acc", "f1", "auroc", "average_precision", "precision", "recall"]

# Reference palette (dataviz skill): categorical slots 1-3, neutral inks, surface.
# Validated train/val/test: CVD and normal-vision separation pass; test (aqua)
# is under 3:1 contrast, so every multi-series panel carries direct labels.
SERIES = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# --------------------------------------------------------------------------- data

def find_parent(client: MlflowClient, group: str):
    for experiment in client.search_experiments():
        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.run_group = '{group}' AND tags.group_parent = 'true'",
            max_results=1,
        )
        if runs:
            return runs[0]
    return None


def child_runs(client: MlflowClient, parent) -> list:
    runs, token = [], None
    while True:
        page = client.search_runs(
            [parent.info.experiment_id],
            filter_string=f"tags.`mlflow.parentRunId` = '{parent.info.run_id}'",
            max_results=1000,
            page_token=token,
        )
        runs.extend(page)
        token = page.token
        if not token:
            return runs


def pair_name(run) -> str:
    """`<architecture>_<dataset>`, plus the network type when it is not ann."""
    tags = run.data.tags
    name = f"{tags.get('architecture', 'model')}_{tags.get('dataset', 'data')}"
    network = tags.get("network_type", "ann")
    return name if network == "ann" else f"{name}_{network}"


def epoch_curve(client: MlflowClient, run_id: str, key: str, step_to_epoch: dict) -> dict:
    """{epoch: value} for `key`. Lightning logs `epoch` at the same step as
    every epoch-level metric, which is what maps steps back to epochs."""
    return {
        int(step_to_epoch.get(m.step, i)): m.value
        for i, m in enumerate(sorted(client.get_metric_history(run_id, key), key=lambda m: m.step))
    }


def aggregate(curves: list[dict]) -> dict:
    """Mean/std per epoch over the runs that reached that epoch."""
    epochs = sorted(set().union(*curves)) if curves else []
    values = [[c[e] for c in curves if e in c] for e in epochs]
    return {
        "epoch": epochs,
        "mean": [float(np.mean(v)) for v in values],
        "std": [float(np.std(v)) for v in values],
        "n": [len(v) for v in values],
    }


def summarize_pair(client: MlflowClient, runs: list) -> dict:
    histories = []
    for run in runs:
        epochs = client.get_metric_history(run.info.run_id, "epoch")
        histories.append({m.step: m.value for m in epochs})
    # every run's epoch curve per key; a test "curve" needs more than one point
    run_curves = [
        {
            key: curve
            for _, series in CURVE_PANELS for key, _ in series
            if len(curve := epoch_curve(client, run.info.run_id, key, history)) > (1 if key.startswith("test_") else 0)
        }
        for run, history in zip(runs, histories)
    ]
    curves = {}
    for _, series in CURVE_PANELS:
        for key, _ in series:
            per_run = [c[key] for c in run_curves if key in c]
            if per_run:
                curves[key] = aggregate(per_run)

    test = {}
    for metric in TEST_METRICS:
        values = [v for run, c in zip(runs, run_curves) if (v := test_score(run, c, metric)) is not None]
        if values:
            test[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "n": len(values)}

    return {"n_runs": len(runs), "runs": sorted(run_label(r) for r in runs), "curves": curves, "test": test}


def test_score(run, curves: dict, metric: str):
    """A run's test score: from its lowest-val_loss epoch when the test split
    was scored every epoch, else the single end-of-training value (already
    computed on the best checkpoint)."""
    test_curve = curves.get(f"test_{metric}")
    selection = curves.get(SELECTION_METRIC)
    if test_curve and selection:
        best = min(selection, key=selection.get)
        return test_curve.get(best, test_curve[max(test_curve)])
    return run.data.metrics.get(f"test_{metric}")


def run_label(run) -> str:
    """What tells a pair's runs apart: `fold <k>`, `seed <s>`, or both."""
    tags = run.data.tags
    parts = [f"{key} {tags[key]}" for key in ("fold", "seed") if key in tags]
    return ", ".join(parts) or run.info.run_name


# ---------------------------------------------------------------------- figures

def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    # no "1e-8+1"-style offsets: metric values read as plain numbers
    ax.ticklabel_format(useOffset=False, style="plain")


def _min_span(lo: float, hi: float, span: float = 0.02) -> tuple[float, float]:
    """Pad a near-flat range so float noise is not magnified into a slope."""
    if hi - lo >= span:
        return lo, hi
    mid = (lo + hi) / 2
    return mid - span / 2, mid + span / 2


def _label_ends(ax, ends: list[tuple[float, float, str]], min_gap: float = 11) -> None:
    """Direct labels at the series' last points, pushed apart vertically
    (in points) when the series end close together."""
    to_pts = ax.transData.transform
    placed = sorted(((to_pts((x, y))[1], x, y, text) for x, y, text in ends))
    offsets, last = [], None
    for pos, *_ in placed:
        shifted = pos if last is None else max(pos, last + min_gap)
        offsets.append(shifted - pos)
        last = shifted
    dpi_scale = 72 / ax.figure.dpi  # display pixels -> points
    for (pos, x, y, text), dy in zip(placed, offsets):
        ax.annotate(
            text, (x, y), xytext=(4, dy * dpi_scale), textcoords="offset points",
            color=INK_MUTED, fontsize=8, va="center",
        )


def curves_figure(pair: str, summary: dict):
    panels = [(t, [(k, lbl) for k, lbl in s if k in summary["curves"]]) for t, s in CURVE_PANELS]
    panels = [(t, s) for t, s in panels if s]
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False, facecolor=SURFACE)
    k = summary["n_runs"]

    for ax, (ylabel, series) in zip(axes.flat, panels):
        _style(ax)
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
        ends, lo, hi = [], np.inf, -np.inf
        for key, label in series:
            c = summary["curves"][key]
            epochs, mean, std, n = (np.asarray(c[f]) for f in ("epoch", "mean", "std", "n"))
            color = SERIES[label]
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
            full = n == k
            # solid where every run contributes, dashed where early stopping left fewer
            ax.plot(epochs, np.where(full, mean, np.nan), color=color, linewidth=2)
            if not full.all():
                start = max(int(np.argmin(full)) - 1, 0)
                ax.plot(epochs[start:], mean[start:], color=color, linewidth=1.5, linestyle="--")
            ends.append((epochs[-1], mean[-1], label))
            lo, hi = min(lo, (mean - std).min()), max(hi, (mean + std).max())
        pad = 0.08 * max(hi - lo, 1e-12)
        ax.set_ylim(*_min_span(lo - pad, hi + pad))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("epoch", color=INK_MUTED, fontsize=8)
        if len(series) > 1:
            ax.legend(
                handles=[Line2D([], [], color=SERIES[lbl], linewidth=2, label=lbl) for _, lbl in series],
                frameon=False, fontsize=8, labelcolor=INK_MUTED,
            )
            fig.canvas.draw()  # final limits before placing labels in points
            _label_ends(ax, ends)

    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def test_figure(summaries: dict):
    pairs = sorted(summaries)
    metrics = [m for m in TEST_PANELS if any(m in summaries[p]["test"] for p in pairs)]
    cols = 3
    rows = int(np.ceil(len(metrics) / cols))
    height = max(2.2, 0.45 * len(pairs) + 1.2)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, height * rows), squeeze=False, facecolor=SURFACE)

    for ax, metric in zip(axes.flat, metrics):
        _style(ax)
        ax.set_xlabel(f"test {metric}", color=INK, fontsize=9)
        for y, pair in enumerate(pairs):
            stats = summaries[pair]["test"].get(metric)
            if not stats:
                continue
            ax.errorbar(
                stats["mean"], y, xerr=stats["std"], fmt="o", color=SERIES["train"],
                markersize=6, elinewidth=2, capsize=0,
            )
            ax.annotate(
                f"{stats['mean']:.3f} ± {stats['std']:.3f}", (stats["mean"] + stats["std"], y),
                xytext=(6, 0), textcoords="offset points", color=INK_MUTED, fontsize=8, va="center",
            )
        ax.set_yticks(range(len(pairs)), pairs, color=INK, fontsize=8)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.invert_yaxis()
        lo, hi = _min_span(*ax.get_xlim())
        ax.set_xlim(lo, hi + 0.35 * (hi - lo))  # room for the value labels

    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def _log_figure(client: MlflowClient, run_id: str, fig, key: str) -> None:
    """Log as an MLflow image (shown in the run's image view) and as a vector
    PDF artifact under `figures/` (for papers and reports)."""
    client.log_figure(run_id, fig, f"figures/{key}.pdf", save_kwargs={"bbox_inches": "tight", "facecolor": SURFACE})
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120, facecolor=SURFACE)
    buf.seek(0)
    client.log_image(run_id, image=Image.open(buf), key=key, step=0)
    buf.close()
    plt.close(fig)


# ------------------------------------------------------------------------- main

def summarize_group(client: MlflowClient, group: str) -> dict | None:
    parent = find_parent(client, group)
    if parent is None:
        log.warning("No parent run for run_group %r; nothing to summarize", group)
        return None
    runs = child_runs(client, parent)
    if not runs:
        log.warning("Parent run of %r has no child runs", group)
        return None

    by_pair = defaultdict(list)
    for run in runs:
        by_pair[pair_name(run)].append(run)

    summaries = {}
    now = int(time.time() * 1000)
    for pair, pair_runs in sorted(by_pair.items()):
        summary = summarize_pair(client, pair_runs)
        summaries[pair] = summary
        log.info("%s: %d runs", pair, summary["n_runs"])

        metrics = [Metric(f"{pair}/n_runs", summary["n_runs"], now, 0)]
        for key, c in summary["curves"].items():
            for epoch, mean, std in zip(c["epoch"], c["mean"], c["std"]):
                metrics.append(Metric(f"{pair}/{key}_mean", mean, now, epoch))
                metrics.append(Metric(f"{pair}/{key}_std", std, now, epoch))
        for metric, stats in summary["test"].items():
            metrics.append(Metric(f"{pair}/test_{metric}_mean", stats["mean"], now, 0))
            metrics.append(Metric(f"{pair}/test_{metric}_std", stats["std"], now, 0))
        for i in range(0, len(metrics), 1000):  # MLflow's log_batch limit
            client.log_batch(parent.info.run_id, metrics=metrics[i:i + 1000])

        if summary["curves"]:
            _log_figure(client, parent.info.run_id, curves_figure(pair, summary), f"{pair}_cv_curves")

    if any(s["test"] for s in summaries.values()):
        _log_figure(client, parent.info.run_id, test_figure(summaries), "cv_test_summary")
    client.log_dict(parent.info.run_id, summaries, "cv_summary.json")
    return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-group", action="append", required=True, help="repeatable")
    parser.add_argument("--tracking-uri", default=None, help="defaults to $MLFLOW_TRACKING_URI")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - summarize_cv - %(message)s")
    client = MlflowClient(args.tracking_uri)
    for group in args.run_group:
        summarize_group(client, group)


if __name__ == "__main__":
    main()
