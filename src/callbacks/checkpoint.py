import logging
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

log = logging.getLogger(__name__)

class MLflowModelCheckpoint(ModelCheckpoint):
    def __init__(self, artifact_path: str = "checkpoints", **kwargs):
        super().__init__(**kwargs)
        self.artifact_path = artifact_path

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del pl_module
        if not self.best_model_path:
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
