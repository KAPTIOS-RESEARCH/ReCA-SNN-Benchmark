import logging
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

log = logging.getLogger(__name__)

class MLflowModelCheckpoint(ModelCheckpoint):
    """`ModelCheckpoint` that can upload the best checkpoint to the MLflow run.

    The upload is not tied to a trainer hook: `CustomLightningCLI.after_fit`
    calls `upload_best_checkpoint` once the test split has been scored, so a
    slow upload never delays the test metrics. `upload=False` (set for every
    callback by the CLI's `upload_models` option) keeps the checkpoint local
    only, e.g. for cross-validation folds.
    """

    def __init__(self, artifact_path: str = "checkpoints", upload: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.artifact_path = artifact_path
        self.upload = upload

    def upload_best_checkpoint(self, trainer: L.Trainer) -> None:
        if not self.upload or not self.best_model_path:
            return
        if not hasattr(trainer.logger, "run_id"):
            return
        try:
            trainer.logger.experiment.log_artifact(
                trainer.logger.run_id,
                self.best_model_path,
                artifact_path=self.artifact_path,
            )
            log.info(f"[MLflowModelCheckpoint] uploaded {self.best_model_path}")
        except Exception as e:
            log.warning(f"[MLflowModelCheckpoint] artifact upload failed: {e}")
