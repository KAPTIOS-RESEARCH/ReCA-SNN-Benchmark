from collections import defaultdict

from lightning.pytorch.callbacks import Callback
from codecarbon import OfflineEmissionsTracker

PHASES = ("training", "validation", "testing")


class CodeCarbonCallback(Callback):
    """Per-epoch energy (kWh) and emissions (kg CO2eq) of training, validation
    and testing, logged as `<phase>_energy` / `<phase>_emissions` at each
    epoch's end, at the same step as the other epoch metrics.

    One CodeCarbon task runs at a time, switched at phase boundaries.
    Lightning validates inside the training epoch, so training is measured
    until validation starts; a task's per-epoch test pass
    (`test_every_epoch`) signals `on_epoch_test_start/end` and is measured
    apart from validation. A standalone test after fit logs `testing_*` once.
    Sanity-check validation is not measured.
    """

    def __init__(self, project_name: str, save_to_file: bool = False, log_level: str = 'error'):
        self.project_name = project_name
        self.save_to_file = save_to_file
        self.log_level = log_level
        self.tracker = self._new_tracker()
        self._stopped = False
        self._active = None
        self._epoch = defaultdict(lambda: [0.0, 0.0])  # phase -> [energy, emissions]

    def _new_tracker(self) -> OfflineEmissionsTracker:
        return OfflineEmissionsTracker(
            project_name=self.project_name,
            save_to_file=self.save_to_file,
            log_level=self.log_level,
            country_iso_code="FRA",
            tracking_mode="process",
        )

    # ------------------------------------------------------------ task switching

    def _start(self, phase: str) -> None:
        self._stop()
        # A stopped tracker cannot start new tasks (its power monitor is torn
        # down), e.g. a test run right after fit: start a fresh one
        if self._stopped:
            self.tracker = self._new_tracker()
            self._stopped = False
        self.tracker.start_task(phase)
        self._active = phase

    def _stop(self) -> None:
        """End the running task and add it to the current epoch's totals."""
        if self._active is None:
            return
        # No task name: CodeCarbon renames a reused one (`validation` ->
        # `validation_<uuid>`), so stop whatever task is actually running
        data = self.tracker.stop_task()
        if data is not None:
            totals = self._epoch[self._active]
            totals[0] += data.energy_consumed
            totals[1] += data.emissions
        self._active = None

    def _log_epoch(self, pl_module) -> None:
        for phase in PHASES:
            if phase in self._epoch:
                energy, emissions = self._epoch[phase]
                pl_module.log(f"{phase}_energy", energy, on_step=False, on_epoch=True)
                pl_module.log(f"{phase}_emissions", emissions, on_step=False, on_epoch=True)
        self._epoch.clear()

    def _shutdown(self) -> None:
        self._stop()
        self.tracker.stop()
        self._stopped = True

    # ------------------------------------------------------------------- fitting

    def on_train_epoch_start(self, trainer, pl_module):
        self._start("training")

    def on_validation_start(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._start("validation")

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._stop()

    def on_epoch_test_start(self, trainer, pl_module):
        self._start("testing")

    def on_epoch_test_end(self, trainer, pl_module):
        # back to validation: what remains of its epoch end is logging
        self._start("validation")

    def on_train_epoch_end(self, trainer, pl_module):
        self._stop()  # training, when no validation ran this epoch
        self._log_epoch(pl_module)

    def on_fit_end(self, trainer, pl_module):
        self._shutdown()

    # ------------------------------------------------------------------- testing

    def on_test_epoch_start(self, trainer, pl_module):
        self._start("testing")

    def on_test_epoch_end(self, trainer, pl_module):
        self._stop()
        self._log_epoch(pl_module)

    def on_test_end(self, trainer, pl_module):
        self._shutdown()
