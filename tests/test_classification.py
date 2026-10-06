import pytest
import torch
import lightning as L
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.models.builder import build_task
from src.tasks.classification import ClassificationTask


class TupleOutputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.firing_rate = nn.Parameter(torch.arange(10, dtype=torch.float32))
        self.reg_loss = nn.Parameter(torch.tensor(0.25))
        self.register_buffer("avg_activity", torch.tensor(0.75))

    def forward(self, x):
        firing_rate = self.firing_rate.expand(x.shape[0], -1)
        return firing_rate, self.reg_loss, self.avg_activity


class RandomDigits(L.LightningDataModule):
    """MNIST-shaped random data, so the training loop runs without a download."""

    def __init__(self, n: int = 16):
        super().__init__()
        x = torch.randn(n, 1, 28, 28)
        y = torch.randint(0, 10, (n,))
        self.dataset = TensorDataset(x, y)

    def train_dataloader(self):
        return DataLoader(self.dataset, batch_size=4)

    val_dataloader = test_dataloader = train_dataloader


@pytest.mark.unit
def test_build_task_from_registry(make_config):
    task = build_task(make_config(), "classification")
    assert isinstance(task, ClassificationTask)


@pytest.mark.unit
def test_tuple_model_output_adds_regularization_and_logs_activity(make_config, monkeypatch):
    task = ClassificationTask(make_config())
    task.model = TupleOutputModel()
    logged = {}
    monkeypatch.setattr(task, "log", lambda name, value, **kwargs: logged.setdefault(name, value))

    data = torch.randn(2, 1, 28, 28)
    targets = torch.tensor([9, 8])
    loss, probs, y, avg_activity = task.step((data, targets))
    expected_ce = task.criterion(
        task.model.firing_rate.expand(2, -1),
        targets,
    )

    assert torch.allclose(loss, expected_ce + task.model.reg_loss)
    assert torch.equal(y, targets)
    assert torch.allclose(probs, torch.softmax(task.model.firing_rate.expand(2, -1), dim=1))
    assert avg_activity.item() == pytest.approx(0.75)

    task.training_step((data, targets), 0)
    assert logged["train_avg_activity"].item() == pytest.approx(0.75)
    assert task.predict_step((data, targets), 0).tolist() == [9, 9]


@pytest.mark.integration
def test_tuple_model_activity_is_logged_for_each_stage(make_config):
    task = ClassificationTask(make_config(), test_every_epoch=False)
    task.model = TupleOutputModel()
    task.configure_optimizers = lambda: torch.optim.SGD(task.parameters(), lr=1e-3)
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    datamodule = RandomDigits(n=4)

    trainer.fit(task, datamodule=datamodule)
    assert trainer.callback_metrics["train_avg_activity"].item() == pytest.approx(0.75)
    assert trainer.callback_metrics["val_avg_activity"].item() == pytest.approx(0.75)

    trainer.test(task, datamodule=datamodule, verbose=False)
    assert trainer.callback_metrics["test_avg_activity"].item() == pytest.approx(0.75)


@pytest.mark.integration
@pytest.mark.parametrize("network_type", ["ann", "snn"])
def test_fit_and_test_loop(make_config, network_type):
    task = ClassificationTask(make_config(network_type=network_type))
    # main.py's LightningCLI injects the optimizer from the YAML config
    task.configure_optimizers = lambda: torch.optim.AdamW(task.parameters(), lr=1e-3)
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    datamodule = RandomDigits()

    trainer.fit(task, datamodule=datamodule)
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert "val_f1" in trainer.callback_metrics
    # no per-class metrics, only the macro averages
    assert not any("_class_" in key for key in trainer.callback_metrics)

    results = trainer.test(task, datamodule=datamodule, verbose=False)
    assert 0.0 <= results[0]["test_acc"] <= 1.0
