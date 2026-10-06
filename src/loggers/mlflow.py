from typing import Mapping, Optional

from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.utilities import rank_zero_only


class EpochMLFlowLogger(MLFlowLogger):
    """`MLFlowLogger` whose MLflow step is the epoch, not the optimizer step.
    Lightning logs every metric at the global step.

    `bind_trainer` must be called once the trainer exists (CustomLightningCLI
    does it); until then the step Lightning passes is kept.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._trainer = None

    def bind_trainer(self, trainer) -> None:
        self._trainer = trainer

    @rank_zero_only
    def log_metrics(self, metrics: Mapping[str, float], step: Optional[int] = None) -> None:
        if self._trainer is not None:
            step = self._trainer.current_epoch
        super().log_metrics(metrics, step)
