import io
import time

import lightning as L
import torch
import torch.nn.functional as F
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
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassROC,
)

from src.models.config import ModelConfig, NetworkType
from src.models.builder import build_model
from src.tasks import TASK_REGISTRY


class ConfigurableClassificationLoss(nn.Module):
    """Classification loss selectable through the LightningCLI config."""

    def __init__(
        self,
        loss_type: str = "cross_entropy",
        regularization_weight: float = 1.0,
    ):
        super().__init__()
        if loss_type not in {"cross_entropy", "bce", "mse"}:
            raise ValueError(
                f"Unsupported loss function: {loss_type}. "
                "Choose from: cross_entropy, bce, mse"
            )
        self.loss_type = loss_type
        self.regularization_weight = regularization_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        reg_loss: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if predictions.ndim != 2:
            raise ValueError("Classification predictions must have shape [batch, outputs]")

        targets = targets.reshape(-1)
        if self.loss_type == "cross_entropy":
            loss = F.cross_entropy(predictions, targets.long())
        elif predictions.shape[1] == 1:
            binary_targets = targets.to(dtype=predictions.dtype).reshape_as(predictions)
            if self.loss_type == "bce":
                loss = F.binary_cross_entropy_with_logits(predictions, binary_targets)
            else:
                loss = F.mse_loss(predictions, binary_targets)
        else:
            class_targets = F.one_hot(
                targets.long(), num_classes=predictions.shape[1]
            ).to(dtype=predictions.dtype)
            if self.loss_type == "bce":
                loss = F.binary_cross_entropy_with_logits(predictions, class_targets)
            else:
                loss = F.mse_loss(predictions, class_targets)

        if reg_loss is not None:
            loss = loss + self.regularization_weight * reg_loss
        return loss


class ClassVotingStrategy:
    @staticmethod
    def compute_votes(
        spike_count: torch.Tensor,
        num_classes: int,
        num_outputs: int,
    ) -> torch.Tensor:
        if spike_count.ndim != 2:
            raise ValueError("Spike counts must have shape [batch, outputs]")
        if spike_count.shape[1] != num_outputs:
            raise ValueError(
                f"num_outputs is {num_outputs}, but spike_count has "
                f"{spike_count.shape[1]} output neurons"
            )
        if num_classes < 2:
            raise ValueError("Class voting requires at least two classes")

        if num_classes == 2 and num_outputs == 1:
            predicted_class = (spike_count[:, 0] >= 0.5).long()
            return F.one_hot(predicted_class, num_classes=2).to(spike_count.dtype)
        if num_outputs < num_classes:
            raise ValueError(
                "Class voting requires at least one output neuron per class, "
                "except for the one-neuron binary case"
            )

        votes_per_class = num_outputs // num_classes
        votes = []
        for class_idx in range(num_classes):
            start = class_idx * votes_per_class
            end = (
                (class_idx + 1) * votes_per_class
                if class_idx < num_classes - 1
                else num_outputs
            )
            votes.append(spike_count[:, start:end].sum(dim=1))
        return torch.stack(votes, dim=1)


def _scalar_metrics(num_classes: int) -> MetricCollection:
    """Epoch-level summary metrics. Threshold-free ones (AUROC, AP) take probabilities."""
    return MetricCollection({
        "acc": MulticlassAccuracy(num_classes, average="micro"),
        "precision": MulticlassPrecision(num_classes, average="macro"),
        "recall": MulticlassRecall(num_classes, average="macro"),
        "f1": MulticlassF1Score(num_classes, average="macro"),
        "auroc": MulticlassAUROC(num_classes, average="macro"),
        "average_precision": MulticlassAveragePrecision(num_classes, average="macro"),
    })


@TASK_REGISTRY.register("classification")
class ClassificationTask(L.LightningModule):
    """Multiclass image classification for any registered backbone, ANN or SNN.

    `model_config.out_channels` is the number of classes (linked from the
    datamodule's `num_classes` by main.py).

    `plot_every_n_epochs` thins the validation confusion-matrix and ROC images
    (each one an upload to MLflow): they are logged every n-th epoch and on the
    last one (`max_epochs`). Metrics are logged every epoch and test images
    always.

    `test_every_epoch` scores the test split after every validation epoch
    and logs `test_*` epoch-wise, at the same step as `val_*`, so train, val
    and test curves can be compared (test images follow the val schedule).
    The test run after training is then skipped (see main.py). Test scores
    never steer training: checkpointing and early stopping still monitor val.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        criterion: nn.Module = None,
        snn_criterion: nn.Module = None,
        plot_every_n_epochs: int = 1,
        test_every_epoch: bool = True,
        prediction_strategy: str = "argmax",
    ):
        super().__init__()
        if prediction_strategy not in {"auto", "argmax", "voting"}:
            raise ValueError(
                "prediction_strategy must be 'auto', 'argmax', or 'voting'"
            )
        if prediction_strategy == "auto":
            prediction_strategy = (
                "voting"
                if model_config.network_type == NetworkType.SPIKING
                else "argmax"
            )
        if (
            prediction_strategy == "voting"
            and model_config.network_type != NetworkType.SPIKING
        ):
            raise ValueError("prediction_strategy='voting' is only valid for SNN models")
        self.prediction_strategy = prediction_strategy
        self.plot_every_n_epochs = max(1, plot_every_n_epochs)
        self.test_every_epoch = test_every_epoch
        self._epoch_test_loader = None
        self._train_epoch_seconds = 0.0
        self._train_batch_started_at = None
        self._test_epoch_started_at = None
        self.model = build_model(model_config)
        self.example_input_array = torch.randn(model_config.input_shape)

        self.criterion = criterion or nn.CrossEntropyLoss()
        self.snn_criterion = snn_criterion

        num_classes = model_config.out_channels
        self.num_classes = num_classes

        # Epoch-level training accuracy, for train-vs-val curves
        self.train_acc = MulticlassAccuracy(num_classes, average="micro")
        self.val_metrics = _scalar_metrics(num_classes).clone(prefix="val_")
        self.test_metrics = _scalar_metrics(num_classes).clone(prefix="test_")


        self.val_confusion = MulticlassConfusionMatrix(num_classes=num_classes)
        self.test_confusion = MulticlassConfusionMatrix(num_classes=num_classes)

        # Binned thresholds keep memory constant regardless of dataset size
        self.val_roc = MulticlassROC(num_classes=num_classes, thresholds=None) #200
        self.test_roc = MulticlassROC(num_classes=num_classes, thresholds=None) #200

        self.save_hyperparameters(ignore=["model", "criterion", "snn_criterion"])

    def forward(self, x):
        return self.model(x)

    @staticmethod
    def _unpack_model_output(model_output):
        if isinstance(model_output, tuple):
            if len(model_output) != 3:
                raise ValueError(
                    "Classification models returning a tuple must provide "
                    "(firing_rate, reg_loss, avg_activity)"
                )
            return model_output
        return model_output, None, None

    def step(self, batch):
        x, y = batch
        y = y.long()

        model_output = self(x)
        firing_rate, reg_loss, avg_activity = self._unpack_model_output(model_output)
        if isinstance(model_output, tuple) and self.snn_criterion is not None:
            if isinstance(self.snn_criterion, ConfigurableClassificationLoss):
                loss = self.snn_criterion(firing_rate, y, reg_loss)
            else:
                loss = self.snn_criterion(firing_rate, y)
                if reg_loss is not None:
                    loss = loss + reg_loss
        else:
            loss = self.criterion(firing_rate, y)
            if isinstance(model_output, tuple) and reg_loss is not None:
                loss = loss + reg_loss
        if self.prediction_strategy == "voting":
            class_votes = ClassVotingStrategy.compute_votes(
                firing_rate,
                num_classes=self.num_classes,
                num_outputs=firing_rate.shape[1],
            )
            probs = torch.softmax(class_votes, dim=1)
        else:
            probs = torch.softmax(firing_rate, dim=1)

        return loss, probs, y, avg_activity

    def _log_avg_activity(self, stage: str, avg_activity) -> None:
        if avg_activity is not None:
            self.log(
                f"{stage}_avg_activity",
                avg_activity,
                on_step=False,
                on_epoch=True,
            )

    def training_step(self, batch, batch_idx):
        loss, probs, y, avg_activity = self.step(batch)
        self.train_acc(probs, y)
        # per-batch loss on the progress bar only: MLflow gets epoch-level
        # metrics, stepped by epoch (see src/loggers/mlflow.py)
        self.log("train_loss", loss, prog_bar=True, logger=False)
        # Per-epoch averages: epoch curves are what repeated runs are aligned
        # and averaged on
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True)
        self._log_avg_activity("train", avg_activity)
        return loss

    def on_train_epoch_start(self):
        self._train_epoch_seconds = 0.0
        

    def on_train_batch_start(self, batch, batch_idx):
        torch.cuda.synchronize()
        self._train_batch_started_at = time.perf_counter()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self._train_batch_started_at is None:
            raise RuntimeError("Training batch timer was not started")
        torch.cuda.synchronize()
        self._train_epoch_seconds += time.perf_counter() - self._train_batch_started_at
        self._train_batch_started_at = None

    def on_train_epoch_end(self):
        self.log(
            "train_epoch_time_seconds",
            self._train_epoch_seconds,
            on_step=False,
            on_epoch=True,
        )

    def validation_step(self, batch, batch_idx):
        loss, probs, y, avg_activity = self.step(batch)
        self._update_metrics("val", probs, y)
        self.log("val_loss", loss, prog_bar=True)
        self._log_avg_activity("val", avg_activity)
        return loss

    def on_fit_start(self):
        if not self.test_every_epoch:
            return
        datamodule = self.trainer.datamodule
        if datamodule is None:
            raise ValueError("test_every_epoch needs a datamodule providing test_dataloader()")
        datamodule.setup("test")
        self._epoch_test_loader = datamodule.test_dataloader()

    def on_validation_epoch_end(self):
        plot = self._plot_this_val_epoch()
        self._log_epoch_metrics("val", plot=plot)
        if self._epoch_test_loader is not None and not self.trainer.sanity_checking:
            self._test_epoch(plot)

    def _test_epoch(self, plot: bool) -> None:
        """Score the test split inside the validation epoch (model in eval
        mode, no gradients) and log it like the val metrics."""
        strategy = self.trainer.strategy
        total_samples = 0
        self._notify_callbacks("on_epoch_test_start")
        torch.cuda.synchronize()
        test_started_at = time.perf_counter()
        with torch.no_grad(), strategy.precision_plugin.forward_context():
            for batch in self._epoch_test_loader:
                batch = strategy.batch_to_device(batch, dataloader_idx=0)
                _, probs, y, avg_activity = self.step(batch)
                self._update_metrics("test", probs, y)
                self._log_avg_activity("test", avg_activity)
                total_samples += batch[0].shape[0]



        torch.cuda.synchronize()
        self.log(
            "test_inference_time_seconds",
            time.perf_counter() - test_started_at,
            on_step=False,
            on_epoch=True,
        )
        self._notify_callbacks("on_epoch_test_end")
        self._log_epoch_metrics("test", plot=plot)

    def _notify_callbacks(self, hook: str) -> None:
        """Lightning has no hooks around a test pass run inside validation:
        call `hook(trainer, module)` on the callbacks that define it (e.g.
        CodeCarbon measuring the pass apart from validation)."""
        for callback in self.trainer.callbacks:
            method = getattr(callback, hook, None)
            if callable(method):
                method(self.trainer, self)

    def test_step(self, batch, batch_idx):
        _, probs, y, avg_activity = self.step(batch)
        self._update_metrics("test", probs, y)
        self._log_avg_activity("test", avg_activity)

    def on_test_epoch_start(self):
        torch.cuda.synchronize()
        self._test_epoch_started_at = time.perf_counter()

    def on_test_epoch_end(self):
        
        if self._test_epoch_started_at is None:
            raise RuntimeError("Test inference timer was not started")
        torch.cuda.synchronize()


        self.log(
            "test_inference_time_seconds",
            on_step=False,
            on_epoch=True,
        )

        self.log(
            "test_throughput_images_per_second",
            on_step=False,
            on_epoch=True,
        )

        """self.log(
            "test_inference_time_seconds",
            time.perf_counter() - self._test_epoch_started_at,
            on_step=False,
            on_epoch=True,
        )"""
        self._test_epoch_started_at = None
        self._log_epoch_metrics("test", plot=True)

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        firing_rate, _, _ = self._unpack_model_output(self(x))
        if self.prediction_strategy == "voting":
            firing_rate = ClassVotingStrategy.compute_votes(
                firing_rate,
                num_classes=self.num_classes,
                num_outputs=firing_rate.shape[1],
            )
        return torch.argmax(firing_rate, dim=1)

    def _plot_this_val_epoch(self) -> bool:
        if self.trainer.sanity_checking:
            return False
        last = self.trainer.max_epochs is not None and self.current_epoch == self.trainer.max_epochs - 1
        return last or self.current_epoch % self.plot_every_n_epochs == 0

    def _update_metrics(self, stage: str, probs: torch.Tensor, y: torch.Tensor) -> None:
        getattr(self, f"{stage}_metrics").update(probs, y)
        getattr(self, f"{stage}_confusion").update(probs, y)
        getattr(self, f"{stage}_roc").update(probs, y)

    def _log_epoch_metrics(self, stage: str, plot: bool) -> None:
        scalars = getattr(self, f"{stage}_metrics")
        confusion = getattr(self, f"{stage}_confusion")
        roc = getattr(self, f"{stage}_roc")

        computed = scalars.compute()
        self.log(f"{stage}_acc", computed.pop(f"{stage}_acc"), prog_bar=True)
        self.log_dict(computed)

        if plot:
            self.plot_confusion_matrix(confusion.compute(), stage)
            self.plot_roc_curves(*roc.compute(), stage)

        for metric in (scalars, confusion, roc):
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
    
    def _warmup_inference(self, batch, n_warmup=10):
        """Warm up GPU execution."""
        x = batch[0]

        with torch.inference_mode(), self.trainer.strategy.precision_plugin.forward_context():
            for _ in range(n_warmup):
                self(x)

        if x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
