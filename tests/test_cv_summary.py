"""Cross-validation runs end to end: real folds through the CLI, then
`summarize_cv` aggregating them into their MLflow parent run."""
import json
import os

import numpy as np
import pytest

import summarize_cv as cv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = "simple_cnn_20260101_120000"


@pytest.mark.unit
def test_aggregate_over_folds_that_reached_each_epoch():
    summary = cv.aggregate([{0: 1.0, 1: 0.5}, {0: 3.0, 1: 1.5, 2: 1.0}])
    assert summary["epoch"] == [0, 1, 2]
    assert summary["mean"] == [2.0, 1.0, 1.0]
    assert summary["std"] == [1.0, 0.5, 0.0]
    assert summary["n"] == [2, 2, 1]


@pytest.fixture
def folds(tmp_path, monkeypatch):
    """Train two folds of a 2-fold run group; the second runs one epoch longer,
    as if early stopping had ended the first sooner."""
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in {"train": 64, "val": 16, "test": 24}.items():
        y = np.repeat([0, 1], n // 2)[:, None]
        arrays[f"{split}_images"] = (rng.normal(100, 20, (n, 28, 28)) + 80 * y[:, :, None]).clip(0, 255).astype(np.uint8)
        arrays[f"{split}_labels"] = y
    np.savez(tmp_path / "breastmnist.npz", **arrays)

    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    from main import CustomLightningCLI

    for fold, epochs in [(0, 2), (1, 3)]:
        CustomLightningCLI(
            args=[
                "fit",
                "--config", os.path.join(ROOT, "config/tasks/classification/train.yaml"),
                "--data.init_args.flag", "breastmnist",
                "--data.init_args.size", "28",
                "--data.init_args.data_path", str(tmp_path),
                "--data.init_args.num_workers", "0",
                "--data.init_args.batch_size", "16",
                "--data.init_args.fold", str(fold),
                "--data.init_args.num_folds", "2",
                "--model.model_config.architecture", "simple_cnn",
                "--model.model_config.model_params", '{"channels": [4, 8], "hidden_features": 16}',
                "--trainer.max_epochs", str(epochs),
                "--trainer.accelerator", "cpu",
                "--trainer.logger.init_args.tags", json.dumps({"run_group": GROUP}),
            ],
            save_config_callback=None,
            parser_kwargs={"parser_mode": "omegaconf"},
        )

    from mlflow import MlflowClient
    return MlflowClient(uri)


@pytest.mark.integration
def test_folds_are_tagged_tested_and_summarized(folds):
    client = folds
    parent = cv.find_parent(client, GROUP)
    children = cv.child_runs(client, parent)
    assert len(children) == 2

    # each fold: tagged, tested on the held-out split after fit, epoch curves logged
    for run in children:
        assert run.data.tags["dataset"] == "breastmnist"
        assert run.data.tags["fold"] in {"0", "1"}
        for key in ("test_acc", "test_auroc", "train_loss_epoch", "train_acc", "val_loss"):
            assert key in run.data.metrics

    summaries = cv.summarize_group(client, GROUP)
    pair = "simple_cnn_breastmnist"
    assert set(summaries) == {pair}
    summary = summaries[pair]
    assert summary["n_folds"] == 2 and summary["folds"] == ["0", "1"]

    # folds aligned on epoch; the last epoch only had the longer fold
    val_loss = summary["curves"]["val_loss"]
    assert val_loss["epoch"] == [0, 1, 2] and val_loss["n"] == [2, 2, 1]
    test_acc = [r.data.metrics["test_acc"] for r in children]
    assert summary["test"]["acc"]["mean"] == pytest.approx(np.mean(test_acc))
    assert summary["test"]["acc"]["std"] == pytest.approx(np.std(test_acc))

    # logged into the parent: per-epoch mean/std curves, test scalars, figures, json
    run_id = parent.info.run_id
    history = client.get_metric_history(run_id, f"{pair}/val_loss_mean")
    assert sorted(m.step for m in history) == [0, 1, 2]
    assert [m.value for m in sorted(history, key=lambda m: m.step)] == pytest.approx(val_loss["mean"])
    metrics = client.get_run(run_id).data.metrics
    assert metrics[f"{pair}/test_acc_mean"] == pytest.approx(np.mean(test_acc))
    assert metrics[f"{pair}/n_folds"] == 2

    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert "cv_summary.json" in artifacts
    images = [a.path for a in client.list_artifacts(run_id, "images")]
    assert any(f"{pair}_cv_curves" in p for p in images)
    assert any("cv_test_summary" in p for p in images)
    figures = {a.path for a in client.list_artifacts(run_id, "figures")}
    assert figures == {f"figures/{pair}_cv_curves.pdf", "figures/cv_test_summary.pdf"}


@pytest.mark.unit
def test_unknown_group_is_skipped(tmp_path):
    from mlflow import MlflowClient

    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    assert cv.summarize_group(client, "nobody_20260101_000000") is None
