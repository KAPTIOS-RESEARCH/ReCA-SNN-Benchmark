import lightning as L
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch import nn
from torchmetrics import Accuracy, F1Score
from torchmetrics.classification import MulticlassConfusionMatrix
from lightning.pytorch.loggers import MLFlowLogger

from src.models.config import ModelConfig
from src.models.builder import build_model
from src.tasks import TASK_REGISTRY


@TASK_REGISTRY.register("classification")
class ClassificationTask(L.LightningModule):
    """Multiclass image classification for any registered backbone, ANN or SNN.

    `model_config.out_channels` is the number of classes (linked from the
    datamodule's `num_classes` by main.py).
    """

    def __init__(
        self,
        model_config: ModelConfig,
        criterion: nn.Module = None,
    ):
        super().__init__()
        self.model = build_model(model_config)
        self.example_input_array = torch.randn(model_config.input_shape)

        self.criterion = criterion or nn.CrossEntropyLoss()

        num_classes = model_config.out_channels

        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.val_f1 = F1Score(task="multiclass", num_classes=num_classes, average=None)
        self.test_f1 = F1Score(task="multiclass", num_classes=num_classes, average=None)

        self.val_confusion = MulticlassConfusionMatrix(num_classes=num_classes)

        self.save_hyperparameters(ignore=["model", "criterion"])

    def forward(self, x):
        return self.model(x)

    def step(self, batch):
        x, y = batch
        y = y.long()

        logits = self(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)

        return loss, preds, y

    def training_step(self, batch, batch_idx):
        loss, _, _ = self.step(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, preds, y = self.step(batch)

        self.val_acc(preds, y)
        self.val_f1.update(preds, y)
        self.val_confusion.update(preds, y)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def on_validation_epoch_end(self):
        for i, score in enumerate(self.val_f1.compute()):
            self.log(f"val_f1_class_{i}", score)
        self.val_f1.reset()

        if not self.trainer.sanity_checking:
            self.plot_confusion_matrix(self.val_confusion.compute())
        self.val_confusion.reset()

    def test_step(self, batch, batch_idx):
        loss, preds, y = self.step(batch)

        self.test_acc(preds, y)
        self.test_f1.update(preds, y)

        self.log("test_loss", loss, prog_bar=True)
        self.log("test_acc", self.test_acc, on_step=False, on_epoch=True)

        return loss

    def on_test_epoch_end(self):
        for i, score in enumerate(self.test_f1.compute()):
            self.log(f"test_f1_class_{i}", score)
        self.test_f1.reset()

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        return torch.argmax(self(x), dim=1)

    def plot_confusion_matrix(self, cm: torch.Tensor):
        if not isinstance(self.logger, MLFlowLogger):
            return

        fig, ax = plt.subplots(figsize=(6, 6))
        sns.heatmap(cm.cpu().numpy(), annot=True, fmt="d", cmap="Blues", ax=ax)

        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Validation Confusion Matrix (epoch {self.current_epoch})")

        self.logger.experiment.log_figure(
            self.logger.run_id,
            figure=fig,
            artifact_file=f"confusion_matrix/epoch_{self.current_epoch:03d}.png",
        )

        plt.close(fig)
