"""The composed YAML configs and the CI job matrix built from them."""
import os
import pytest

from generate_pipeline import build_script, load_experiments
from src.models.wrapper import SpikingWrapper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_CONFIGS = ["config/tasks/classification/train.yaml", "config/tasks/classification/debug.yaml"]


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Instantiate the project's LightningCLI on a config without running it."""
    # callbacks create their ./logs output dirs on construction
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    from main import CustomLightningCLI

    def _cli(config, *overrides):
        return CustomLightningCLI(
            run=False,
            args=["--config", os.path.join(ROOT, config), "--data.init_args.data_path", str(tmp_path), *overrides],
            save_config_callback=None,
            parser_kwargs={"parser_mode": "omegaconf"},
        )
    return _cli


@pytest.mark.integration
@pytest.mark.parametrize("config", TASK_CONFIGS)
def test_task_config_builds(cli, config):
    built = cli(config)
    model_config = built.model.hparams.model_config

    # linked from the default MedMNIST datamodule (OCTMNIST, 28x28) rather than written in the YAML
    assert model_config["architecture"] == "resnet18"
    assert model_config["in_channels"] == built.datamodule.input_channels == 1
    assert model_config["out_channels"] == built.datamodule.num_classes == 4
    assert tuple(model_config["input_shape"]) == (1, 1, 28, 28)
    # eval: ResNet-18 pools 28x28 down to 1x1, where BatchNorm cannot train on a batch of one
    assert built.model.eval()(built.model.example_input_array).shape == (1, 4)


@pytest.mark.integration
def test_snn_override(cli):
    built = cli(TASK_CONFIGS[0], "--model.init_args.model_config.network_type", "snn")
    assert isinstance(built.model.model, SpikingWrapper)
    assert built.trainer.logger._run_name.startswith("resnet18_2d_snn_")


@pytest.mark.unit
def test_jobs_expand_to_one_run_per_model_and_medmnist_dataset():
    import yaml

    with open(os.path.join(ROOT, "jobs/base.yaml")) as f:
        matrix = yaml.safe_load(f)["experiments"][0]["matrix"]
    experiments = load_experiments(os.path.join(ROOT, "jobs/base.yaml"), timestamp="20260101_120000")
    by_name = {exp["name"]: exp for exp in experiments}

    assert set(by_name) == {
        f"{model}_{flag}_224_{network}_f{fold}"
        for model in matrix["model"] for flag in matrix["dataset"]
        for network in matrix["network"] for fold in matrix["fold"]
    }
    model, flag = matrix["model"][0], matrix["dataset"][0]
    overrides = by_name[f"{model}_{flag}_224_ann_f0"]["overrides"]
    assert overrides["data.init_args.flag"] == flag
    # every fold of 0..num_folds-1, kept as ints for the CLI
    assert sorted(matrix["fold"]) == list(range(overrides["data.init_args.num_folds"]))
    assert overrides["data.init_args.fold"] == 0
    assert overrides["data.init_args.size"] == 224
    assert overrides["model.model_config.architecture"] == model
    assert overrides["model.model_config.network_type"] == "ann"
    # every job of one pipeline shares the group of its model
    assert {e["overrides"]["trainer.logger.init_args.tags"]["run_group"] for e in experiments} == {
        f"{m}_20260101_120000" for m in matrix["model"]
    }
    # the datamodule swap must precede the flags that override its fields
    keys = list(overrides)
    assert all(keys.index("data") < keys.index(k) for k in keys if k.startswith("data."))

    script = build_script(by_name[f"{model}_{flag}_224_ann_f0"])[-1]
    assert script.startswith("python main.py fit --config ./config/tasks/classification/train.yaml")


@pytest.mark.integration
def test_job_command_builds_resnet18_on_medmnist_224(cli, tmp_path):
    """Feed one generated job's flags to the real CLI, on a fake 224 file."""
    import shlex
    import numpy as np

    # enough samples per class for 5 stratified folds
    images = np.zeros((10, 224, 224), dtype=np.uint8)
    labels = np.repeat([0, 1], 5)[:, None]
    np.savez(tmp_path / "pneumoniamnist_224.npz", **{
        f"{split}_{key}": value
        for split in ("train", "val", "test")
        for key, value in (("images", images), ("labels", labels))
    })

    experiments = load_experiments(os.path.join(ROOT, "jobs/base.yaml"))
    exp = next(e for e in experiments if e["name"] == "resnet18_pneumoniamnist_224_ann_f1")
    # "python main.py fit --config <config> <overrides...>"
    _, _, _, _, config, *overrides = shlex.split(build_script(exp)[-1])
    # job paths are relative to the repo root; the fixture runs in tmp_path
    overrides = [os.path.join(ROOT, a) if a.startswith("./config") else a for a in overrides]
    # the job's own data_path (the runner's mount) now points at the fake file
    data_path = overrides.index("--data.data_path") + 1
    overrides[data_path] = str(tmp_path)

    built = cli(config, *overrides)
    model_config = built.model.hparams.model_config
    assert model_config["architecture"] == "resnet18"
    assert tuple(model_config["input_shape"]) == (1, 1, 224, 224)
    assert model_config["out_channels"] == 2
    assert built.datamodule.mmap_mode == "r"
    # CV folds keep models local and thin the val images
    assert "--upload_models false" in shlex.join([config, *overrides])
    assert built.trainer.checkpoint_callback.upload is False
    assert built.model.plot_every_n_epochs == 10
    assert built.datamodule.data_path == str(tmp_path)
    assert built.trainer.logger._run_name.startswith("resnet18_2d_ann_pneumoniamnist_f1_")
    assert built.datamodule.fold == 1


@pytest.mark.unit
def test_pipeline_timestamp_is_taken_once_per_pipeline():
    experiments = load_experiments(os.path.join(ROOT, "jobs/base.yaml"))
    groups = {e["overrides"]["trainer.logger.init_args.tags"]["run_group"] for e in experiments}
    models = {e["overrides"]["model.model_config.architecture"] for e in experiments}
    assert len(groups) == len(models)


@pytest.mark.integration
def test_runs_of_a_group_nest_under_one_parent(cli, tmp_path):
    from mlflow import MlflowClient

    group = ["--trainer.logger.init_args.tags", '{"run_group": "resnet18_20260101_120000"}']
    first = cli(TASK_CONFIGS[0], *group)
    second = cli(TASK_CONFIGS[0], *group)
    other = cli(TASK_CONFIGS[0], "--trainer.logger.init_args.tags", '{"run_group": "mobilevit_20260101_120000"}')

    client = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    parent_of = lambda built: client.get_run(built.trainer.logger.run_id).data.tags["mlflow.parentRunId"]
    assert parent_of(first) == parent_of(second) != parent_of(other)

    parent = client.get_run(parent_of(first))
    assert parent.info.run_name == "resnet18_20260101_120000"
    assert parent.info.status == "FINISHED"


@pytest.mark.integration
def test_runs_without_group_are_not_nested(cli):
    from mlflow import MlflowClient

    built = cli(TASK_CONFIGS[0])
    tags = MlflowClient(os.environ["MLFLOW_TRACKING_URI"]).get_run(built.trainer.logger.run_id).data.tags
    assert "mlflow.parentRunId" not in tags


@pytest.mark.unit
def test_pipeline_ends_with_one_summary_job_per_pipeline():
    from generate_pipeline import build_pipeline

    experiments = load_experiments(os.path.join(ROOT, "jobs/base.yaml"), timestamp="20260101_120000")
    pipeline = build_pipeline(experiments)

    assert pipeline["stages"] == ["train", "summarize"]
    summary = pipeline["summarize-cv"]
    assert summary["stage"] == "summarize" and summary["when"] == "always"
    assert "needs" not in summary  # waits for the whole train stage
    groups = {e["overrides"]["trainer.logger.init_args.tags"]["run_group"] for e in experiments}
    assert summary["script"] == [
        "python summarize_cv.py " + " ".join(f"--run-group {g}" for g in sorted(groups))
    ]


@pytest.mark.integration
def test_models_upload_by_default(cli):
    built = cli(TASK_CONFIGS[0])
    assert built.trainer.checkpoint_callback.upload is True
    assert built.model.plot_every_n_epochs == 1
