from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger
from codecarbon import OfflineEmissionsTracker

class CodeCarbonCallback(Callback):
    def __init__(self, project_name: str, save_to_file: bool = False, log_level: str = 'error'):
        self.project_name = project_name
        self.save_to_file = save_to_file
        self.log_level = log_level
        self.tracker = self._new_tracker()
        self._stopped = False

    def _new_tracker(self) -> OfflineEmissionsTracker:
        return OfflineEmissionsTracker(
            project_name=self.project_name,
            save_to_file=self.save_to_file,
            log_level=self.log_level,
            country_iso_code="FRA",
            tracking_mode="process",
        )

    def _start_tracker(self, phase: str):
        # A stopped tracker cannot start new tasks (its power monitor is torn
        # down), e.g. a test run right after fit: start a fresh one
        if self._stopped:
            self.tracker = self._new_tracker()
            self._stopped = False
        self.tracker.start_task(phase)

    def _stop_task(self, trainer, phase: str):
        emissions = self.tracker.stop_task(phase)
        if isinstance(trainer.logger, MLFlowLogger):
            run_id = trainer.logger.run_id
            trainer.logger.experiment.log_metric(run_id=run_id, key=f"{phase}_emissions", value=emissions.emissions)
            trainer.logger.experiment.log_metric(run_id=run_id, key=f"{phase}_energy", value=emissions.energy_consumed)
        return emissions

    def on_fit_start(self, trainer, pl_module):
        self._start_tracker("training")

    def on_fit_end(self, trainer, pl_module):
        self._stop_task(trainer, "training")
        self.tracker.stop()
        self._stopped = True

    def on_test_start(self, trainer, pl_module):
        self._start_tracker("testing")

    def on_test_end(self, trainer, pl_module):
        self._stop_task(trainer, "testing")
        self.tracker.stop()
        self._stopped = True