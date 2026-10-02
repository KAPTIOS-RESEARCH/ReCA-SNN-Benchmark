import logging
from typing import Optional

import lightning as L
import psutil
import torch

from src.models.config import ModelConfig
from src.utils.memory import (
    DEFAULT_ACTIVATION_FACTOR,
    DEFAULT_CHECKPOINTING_FACTOR,
    GiB,
    estimate_training_memory,
)


class MemoryGuardError(MemoryError):
    """Raised when the estimated training footprint exceeds available memory."""

class MemoryGuardCallback(L.Callback):
    """
    Aborts a fit before it starts if the estimated training memory does not fit.

    :param max_memory_fraction: Fraction of currently-available device memory the
        estimate may occupy. Above it, MemoryGuardError is raised.
    :param warn_memory_fraction: Above this fraction a warning is logged but the
        run proceeds.
    :param optimizer: Optimizer family used for state-size arithmetic. Lightning
        configures optimizers after `setup`, so this cannot be introspected here;
        it must match the experiment config ("adamw", "adam", "sgd", "none").
    :param batch_size: Override; by default taken from the datamodule.
    :param cuda_context_overhead_gb: Fixed CUDA context + allocator slack added
        to the estimate on GPU runs.
    :param activation_factor / checkpointing_factor: Estimator calibration knobs,
        see src/utils/memory.py.
    """

    def __init__(
        self,
        max_memory_fraction: float = 0.9,
        warn_memory_fraction: float = 0.75,
        optimizer: str = "adamw",
        batch_size: Optional[int] = None,
        cuda_context_overhead_gb: float = 1.0,
        activation_factor: float = DEFAULT_ACTIVATION_FACTOR,
        checkpointing_factor: float = DEFAULT_CHECKPOINTING_FACTOR,
    ):
        super().__init__()
        assert 0 < warn_memory_fraction <= max_memory_fraction <= 1.0
        self.max_memory_fraction = max_memory_fraction
        self.warn_memory_fraction = warn_memory_fraction
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.cuda_context_overhead_gb = cuda_context_overhead_gb
        self.activation_factor = activation_factor
        self.checkpointing_factor = checkpointing_factor

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str):
        if stage != "fit":
            return

        model_config = self._resolve_model_config(pl_module)
        if model_config is None:
            logging.warning(
                "[MemoryGuard] LightningModule exposes no 'model_config' hparam; "
                "skipping memory check."
            )
            return

        batch_size = self._resolve_batch_size(trainer, model_config)
        device = trainer.strategy.root_device
        is_cuda = device.type == "cuda"

        estimate = estimate_training_memory(
            model_config,
            batch_size=batch_size,
            precision=trainer.precision,
            optimizer=self.optimizer,
            activation_factor=self.activation_factor,
            checkpointing_factor=self.checkpointing_factor,
            overhead_bytes=int(self.cuda_context_overhead_gb * GiB) if is_cuda else 0,
        )
        available, mem_source = self._available_bytes(device)
        breakdown = estimate.format_breakdown(available_bytes=available)
        budget = self.max_memory_fraction * available
        ratio = estimate.total_bytes / available

        logging.info(
            f"[MemoryGuard] Estimated training peak for '{model_config.architecture}' "
            f"on {device} ({mem_source}):\n{breakdown}"
        )

        if estimate.total_bytes > budget:
            raise MemoryGuardError(
                f"Estimated training memory ({estimate.total_bytes / GiB:.2f} GiB) exceeds "
                f"{self.max_memory_fraction:.0%} of available {device} memory "
                f"({available / GiB:.2f} GiB, {mem_source}).\n"
                f"{breakdown}\n"
                f"Options: reduce batch_size (currently {batch_size}), reduce "
                f"model_params.features, enable model_params.gradient_checkpointing, "
                f"use a *-mixed precision, or train on a larger device."
            )
        if estimate.total_bytes > self.warn_memory_fraction * available:
            logging.warning(
                f"[MemoryGuard] Estimated peak uses {ratio:.0%} of available {device} "
                f"memory — close to the limit; consider a smaller batch or "
                f"gradient checkpointing."
            )
        else:
            logging.info(
                f"[MemoryGuard] OK — estimated peak is {ratio:.0%} of available memory."
            )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_model_config(pl_module: L.LightningModule) -> Optional[ModelConfig]:
        cfg = getattr(pl_module.hparams, "model_config", None)
        if isinstance(cfg, ModelConfig):
            return cfg
        if isinstance(cfg, dict):
            return ModelConfig(**cfg)
        return None

    def _resolve_batch_size(self, trainer: L.Trainer, model_config: ModelConfig) -> int:
        if self.batch_size is not None:
            return self.batch_size
        datamodule = getattr(trainer, "datamodule", None)
        bs = getattr(datamodule, "batch_size", None)
        if bs is not None:
            return bs
        bs = model_config.input_shape[0]
        logging.warning(
            f"[MemoryGuard] Could not read batch_size from the datamodule; "
            f"falling back to input_shape[0]={bs}."
        )
        return bs

    @staticmethod
    def _available_bytes(device: torch.device) -> tuple:
        """Memory currently available on the training device, in bytes."""
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            return free, f"free VRAM, {total / GiB:.1f} GiB total"
        vm = psutil.virtual_memory()
        return vm.available, f"available RAM, {vm.total / GiB:.1f} GiB total"
