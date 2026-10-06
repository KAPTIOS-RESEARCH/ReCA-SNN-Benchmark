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
def folds(tmp_path, monkeypatch, request):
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

    extra = getattr(request, "param", [])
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
                *extra,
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
        assert run.data.tags["seed"] == "62"
        for key in ("test_acc", "test_auroc", "train_loss_epoch", "train_acc", "val_loss"):
            assert key in run.data.metrics
        # energy: training and validation per epoch, testing once (final test)
        rid = run.info.run_id
        epochs = len(client.get_metric_history(rid, "val_loss"))
        for phase in ("training", "validation"):
            for kind in ("energy", "emissions"):
                history = client.get_metric_history(rid, f"{phase}_{kind}")
                assert len(history) == epochs and all(m.value >= 0 for m in history), (phase, kind)
        assert len(client.get_metric_history(rid, "testing_energy")) == 1

    summaries = cv.summarize_group(client, GROUP)
    pair = "simple_cnn_breastmnist"
    assert set(summaries) == {pair}
    summary = summaries[pair]
    # train.yaml's seed_everything (62) also tags every run
    assert summary["n_runs"] == 2 and summary["runs"] == ["fold 0, seed 62", "fold 1, seed 62"]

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
    assert metrics[f"{pair}/n_runs"] == 2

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


def _artifacts(client, run_id, path=None):
    for f in client.list_artifacts(run_id, path):
        yield from (_artifacts(client, run_id, f.path) if f.is_dir else [f.path])


@pytest.fixture
def upload_order(monkeypatch):
    """Record, at each checkpoint upload, whether the test metrics existed yet."""
    from src.callbacks.checkpoint import MLflowModelCheckpoint

    seen = []
    original = MLflowModelCheckpoint.upload_best_checkpoint

    def recording(self, trainer):
        seen.append("test_acc" in trainer.callback_metrics)
        return original(self, trainer)

    monkeypatch.setattr(MLflowModelCheckpoint, "upload_best_checkpoint", recording)
    return seen


@pytest.mark.integration
def test_models_are_uploaded_after_testing(upload_order, folds):
    """Default: checkpoint and ONNX reach MLflow, uploaded only once the test
    split has been scored, so a slow upload never delays the test metrics."""
    client = folds
    assert upload_order == [True, True]
    for run in cv.child_runs(client, cv.find_parent(client, GROUP)):
        artifacts = set(_artifacts(client, run.info.run_id))
        assert {"checkpoints/model.ckpt", "checkpoints/model.onnx"} <= artifacts


@pytest.mark.integration
@pytest.mark.parametrize(
    "folds", [["--upload_models", "false", "--model.plot_every_n_epochs", "2"]], indirect=True
)
def test_cv_settings_skip_model_uploads_and_thin_images(folds):
    client = folds
    for run in cv.child_runs(client, cv.find_parent(client, GROUP)):
        artifacts = set(_artifacts(client, run.info.run_id))
        assert not any(a.startswith("checkpoints/") for a in artifacts)
        assert "test_acc" in run.data.metrics  # results still logged
        val_epochs = sorted(
            int(a.split("+step+")[1].split("+")[0])
            for a in artifacts if a.startswith("images/val_confusion_matrix") and a.endswith(".png")
        )
        # every 2nd epoch, plus the last one
        last = 1 if run.data.tags["fold"] == "0" else 2
        assert val_epochs == sorted({e for e in range(last + 1) if e % 2 == 0} | {last})


@pytest.mark.integration
@pytest.mark.parametrize("folds", [["--model.test_every_epoch", "true"]], indirect=True)
def test_test_every_epoch_logs_curves_and_skips_final_test(folds):
    client = folds
    runs = cv.child_runs(client, cv.find_parent(client, GROUP))
    for run in runs:
        rid = run.info.run_id
        test_steps = sorted(m.step for m in client.get_metric_history(rid, "test_acc"))
        val_steps = sorted(m.step for m in client.get_metric_history(rid, "val_acc"))
        # one test point per epoch, logged with the val metrics
        assert test_steps == val_steps and len(test_steps) == (2 if run.data.tags["fold"] == "0" else 3)
        # energy per phase per epoch, test pass measured apart from validation;
        # no extra point from a separate test run after fit
        for phase in ("training", "validation", "testing"):
            steps = sorted(m.step for m in client.get_metric_history(rid, f"{phase}_energy"))
            assert steps == val_steps, phase

    pair = "simple_cnn_breastmnist"
    summary = cv.summarize_group(client, GROUP)[pair]
    assert summary["curves"]["test_acc"]["epoch"] == [0, 1, 2]
    assert summary["curves"]["test_auroc"]["n"] == [2, 2, 1]
    assert "test_loss" not in summary["curves"]

    # reported test score: each run's value at its lowest-val_loss epoch
    expected = []
    for run in runs:
        history = {m.step: m.value for m in client.get_metric_history(run.info.run_id, "epoch")}
        val = cv.epoch_curve(client, run.info.run_id, "val_loss", history)
        test = cv.epoch_curve(client, run.info.run_id, "test_acc", history)
        expected.append(test[min(val, key=val.get)])
    assert summary["test"]["acc"]["mean"] == pytest.approx(np.mean(expected))


@pytest.mark.integration
def test_without_test_every_epoch_there_is_no_test_curve(folds):
    summary = cv.summarize_group(folds, GROUP)["simple_cnn_breastmnist"]
    assert not any(key.startswith("test_") for key in summary["curves"])
    assert "acc" in summary["test"]


@pytest.mark.integration
def test_mlflow_steps_are_epochs(folds):
    """Epoch-level metrics are stepped by epoch, and each step has a single
    `epoch` value, so plotting against `epoch` in MLflow cannot zigzag."""
    client = folds
    for run in cv.child_runs(client, cv.find_parent(client, GROUP)):
        rid = run.info.run_id
        epochs = 2 if run.data.tags["fold"] == "0" else 3
        for key in ("train_loss_epoch", "train_acc", "val_loss", "val_acc", "training_energy"):
            assert sorted(m.step for m in client.get_metric_history(rid, key)) == list(range(epochs)), key
        epoch_at = {}
        for m in client.get_metric_history(rid, "epoch"):
            assert epoch_at.setdefault(m.step, m.value) == m.value
            assert m.step == m.value or m.step == epochs  # the final test logs after the last epoch
        assert "train_loss" not in run.data.metrics  # per-batch loss stays on the progress bar
