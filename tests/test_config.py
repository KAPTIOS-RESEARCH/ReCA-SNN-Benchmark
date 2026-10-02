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

    # linked from MNISTDataModule rather than written in the YAML
    assert model_config["in_channels"] == built.datamodule.input_channels == 1
    assert model_config["out_channels"] == built.datamodule.num_classes == 10
    assert built.model(built.model.example_input_array).shape == (1, 10)


@pytest.mark.integration
def test_snn_override(cli):
    built = cli(TASK_CONFIGS[0], "--model.init_args.model_config.network_type", "snn")
    assert isinstance(built.model.model, SpikingWrapper)
    assert built.trainer.logger._run_name.startswith("simple_cnn_2d_snn_")


@pytest.mark.unit
def test_jobs_expand_to_ann_and_snn():
    experiments = load_experiments(os.path.join(ROOT, "jobs/base.yaml"))
    by_name = {exp["name"]: exp for exp in experiments}

    assert set(by_name) == {"mnist_ann", "mnist_snn"}
    assert by_name["mnist_ann"]["overrides"]["model.model_config.network_type"] == "ann"
    assert by_name["mnist_snn"]["overrides"]["model.model_config.network_type"] == "snn"

    script = build_script(by_name["mnist_snn"])[-1]
    assert script.startswith("python main.py fit --config ./config/tasks/classification/train.yaml")
    assert "--model.model_config.network_type snn" in script
