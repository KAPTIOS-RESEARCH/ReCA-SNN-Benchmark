import io

import lightning as L
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassCohenKappa,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassROC,
)
from torchmetrics.wrappers import ClasswiseWrapper

from src.models.config import ModelConfig
from src.models.builder import build_model
from src.tasks import TASK_REGISTRY


def _scalar_metrics(num_classes: int) -> MetricCollection:
    """Epoch-level summary metrics. Threshold-free ones (AUROC, AP) take probabilities."""
    return MetricCollection({
        "acc": MulticlassAccuracy(num_classes, average="micro"),
        "balanced_acc": MulticlassAccuracy(num_classes, average="macro"),
        "precision": MulticlassPrecision(num_classes, average="macro"),
        "recall": MulticlassRecall(num_classes, average="macro"),
        "f1": MulticlassF1Score(num_classes, average="macro"),
        "auroc": MulticlassAUROC(num_classes, average="macro"),
        "average_precision": MulticlassAveragePrecision(num_classes, average="macro"),
        "mcc": MulticlassMatthewsCorrCoef(num_classes),
        "cohen_kappa": MulticlassCohenKappa(num_classes),
    })


def _classwise_metrics(num_classes: int) -> MetricCollection:
    """Per-class metrics, logged as e.g. `val_f1_class_3`."""
    return MetricCollection({
        name: ClasswiseWrapper(metric(num_classes, average=None), prefix=f"{name}_class_")
        for name, metric in {
            "precision": MulticlassPrecision,
            "recall": MulticlassRecall,
            "f1": MulticlassF1Score,
            "auroc": MulticlassAUROC,
        }.items()
    }, compute_groups=False)


@TASK_REGISTRY.register("classification")
class ClassificationTask(L.LightningModule):
    """Multiclass image classification for any registered backbone, ANN or SNN.

    `model_config.out_channels` is the number of classes (linked from the
    datamodule's `num_classes` by main.py).

    `plot_every_n_epochs` thins the validation confusion-matrix and ROC images
    (each one an upload to MLflow): they are logged every n-th epoch and on the
    last one (`max_epochs`). Metrics are logged every epoch and test images
    always.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        criterion: nn.Module = None,
        plot_every_n_epochs: int = 1,
    ):
        super().__init__()
        self.plot_every_n_epochs = max(1, plot_every_n_epochs)
        self.model = build_model(model_config)
        self.example_input_array = torch.randn(model_config.input_shape)

        self.criterion = criterion or nn.CrossEntropyLoss()

        num_classes = model_config.out_channels
        self.num_classes = num_classes

        # Epoch-level training accuracy, for train-vs-val curves
        self.train_acc = MulticlassAccuracy(num_classes, average="micro")
        self.val_metrics = _scalar_metrics(num_classes).clone(prefix="val_")
        self.test_metrics = _scalar_metrics(num_classes).clone(prefix="test_")

        self.val_classwise = _classwise_metrics(num_classes).clone(prefix="val_")
        self.test_classwise = _classwise_metrics(num_classes).clone(prefix="test_")

        self.val_confusion = MulticlassConfusionMatrix(num_classes=num_classes)
        self.test_confusion = MulticlassConfusionMatrix(num_classes=num_classes)

        # Binned thresholds keep memory constant regardless of dataset size
        self.val_roc = MulticlassROC(num_classes=num_classes, thresholds=200)
        self.test_roc = MulticlassROC(num_classes=num_classes, thresholds=200)

        self.save_hyperparameters(ignore=["model", "criterion"])

    def forward(self, x):
        return self.model(x)

    def step(self, batch):
        x, y = batch
        y = y.long()

        logits = self(x)
        loss = self.criterion(logits, y)
        probs = torch.softmax(logits, dim=1)

        return loss, probs, y

    def training_step(self, batch, batch_idx):
        loss, probs, y = self.step(batch)
        self.train_acc(probs, y)
        self.log("train_loss", loss, prog_bar=True)
        # Per-epoch averages alongside the per-step loss: epoch curves are what
        # cross-validation folds are aligned and averaged on
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, probs, y = self.step(batch)
        self._update_metrics("val", probs, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        self._log_epoch_metrics("val", plot=self._plot_this_val_epoch())

    def test_step(self, batch, batch_idx):
        loss, probs, y = self.step(batch)
        self._update_metrics("test", probs, y)
        self.log("test_loss", loss, prog_bar=True)
        return loss

    def on_test_epoch_end(self):
        self._log_epoch_metrics("test", plot=True)

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        return torch.argmax(self(x), dim=1)

    def _plot_this_val_epoch(self) -> bool:
        if self.trainer.sanity_checking:
            return False
        last = self.trainer.max_epochs is not None and self.current_epoch == self.trainer.max_epochs - 1
        return last or self.current_epoch % self.plot_every_n_epochs == 0

    def _update_metrics(self, stage: str, probs: torch.Tensor, y: torch.Tensor) -> None:
        getattr(self, f"{stage}_metrics").update(probs, y)
        getattr(self, f"{stage}_classwise").update(probs, y)
        getattr(self, f"{stage}_confusion").update(probs, y)
        getattr(self, f"{stage}_roc").update(probs, y)

    def _log_epoch_metrics(self, stage: str, plot: bool) -> None:
        scalars = getattr(self, f"{stage}_metrics")
        classwise = getattr(self, f"{stage}_classwise")
        confusion = getattr(self, f"{stage}_confusion")
        roc = getattr(self, f"{stage}_roc")

        computed = scalars.compute()
        self.log(f"{stage}_acc", computed.pop(f"{stage}_acc"), prog_bar=True)
        self.log_dict(computed)
        self.log_dict(classwise.compute())

        if plot:
            self.plot_confusion_matrix(confusion.compute(), stage)
            self.plot_roc_curves(*roc.compute(), stage)

        for metric in (scalars, classwise, confusion, roc):
            metric.reset()

    def plot_confusion_matrix(self, cm: torch.Tensor, stage: str) -> None:
        cm = cm.cpu()
        # Colour by row-normalised recall so imbalanced classes stay readable,
        # annotate with raw counts
        normed = cm.float() / cm.sum(dim=1, keepdim=True).clamp(min=1)

        size = max(6, 0.5 * self.num_classes)
        fig, ax = plt.subplots(figsize=(size, size))
        sns.heatmap(
            normed.numpy(), annot=cm.numpy(), fmt="d", cmap="Blues",
            vmin=0, vmax=1, square=True, cbar_kws={"label": "Recall"}, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{stage.capitalize()} confusion matrix (epoch {self.current_epoch})")

        self._log_to_experiment(fig, key=f"{stage}_confusion_matrix")

    def plot_roc_curves(self, fpr, tpr, _thresholds, stage: str) -> None:
        fig, ax = plt.subplots(figsize=(6, 6))
        for i in range(self.num_classes):
            if tpr[i].max() == 0:  # no positives for this class in the split
                continue
            auc = torch.trapz(tpr[i], fpr[i]).abs().item()
            ax.plot(fpr[i].cpu(), tpr[i].cpu(), lw=1, label=f"class {i} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"{stage.capitalize()} ROC, one-vs-rest (epoch {self.current_epoch})")
        ax.legend(loc="lower right", fontsize="small")

        self._log_to_experiment(fig, key=f"{stage}_roc_curves")

    def _log_to_experiment(self, fig, key: str) -> None:
        if hasattr(self.logger, "run_id") and self.trainer.is_global_zero:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
            buf.seek(0)
            self.logger.experiment.log_image(
                run_id=self.logger.run_id,
                image=Image.open(buf),
                key=key,
                step=self.current_epoch,
            )
            buf.close()
        plt.close(fig)
