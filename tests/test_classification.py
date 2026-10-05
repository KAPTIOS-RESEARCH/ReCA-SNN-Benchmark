import pytest
import torch
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
from src.models.builder import build_task
from src.tasks.classification import ClassificationTask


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
