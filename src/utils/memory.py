from dataclasses import dataclass, replace, field
from typing import Optional

import torch

from src.models.config import ModelConfig

GiB = 1024 ** 3

# Bytes per activation element, keyed by Lightning precision flag.
_ACTIVATION_BYTES = {
    "64-true": 8,
    "32-true": 4,
    "32": 4,
    "16-mixed": 2,
    "16-true": 2,
    "bf16-mixed": 2,
    "bf16-true": 2,
}

# fp32 states held per parameter, keyed by optimizer name.
_OPTIMIZER_STATES = {
    "adamw": 2.0,
    "adam": 2.0,
    "rmsprop": 1.0,
    "sgd": 1.0,       # with momentum; 0 without, we assume the safer case
    "none": 0.0,
}

# Multiplies the leaf-module activation numel to approximate peak activation
# memory (autograd-saved tensors + cuDNN workspace the numel hook can't see).
# Calibrated against measured CUDA peaks (RTX 5090, torch 2.7, AdamW, 3 steps)
# for the static-feature U-Net family (`unet`, `attention_unet`): the implied
# activation-only factor is ~0.9-0.95 across both 2D (32x32, B=8) and full 3D
# (184x128x184, B=1). 1.2 keeps ~25% headroom over the worst measured.
#
# Fixed per-process overhead (CUDA context + allocator granularity) is NOT
# folded in here — it is added separately as an absolute term via
# MemoryGuardCallback.cuda_context_overhead_gb. Folding it into this factor is
# what made the previous default (6.5, tuned on a since-removed dense-bottleneck
# "auto-depth" UNet) over-predict large 3D activations by ~7x.
DEFAULT_ACTIVATION_FACTOR = 1.2

# Fraction of activations that survive when torch.utils.checkpoint wraps the
# encoder/decoder blocks. Measured: 0.55-0.75 of the raw hook count, i.e.
# 0.37-0.5 of the factored estimate; 0.6 keeps headroom.
DEFAULT_CHECKPOINTING_FACTOR = 0.6


@dataclass
class MemoryEstimate:
    """All values in bytes. `total` is the estimated peak during a training step."""
    params_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    autocast_cache_bytes: int
    input_bytes: int
    activations_bytes: int
    overhead_bytes: int
    n_parameters: int
    batch_size: int
    precision: str
    optimizer: str
    notes: list = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return (
            self.params_bytes
            + self.gradients_bytes
            + self.optimizer_bytes
            + self.autocast_cache_bytes
            + self.input_bytes
            + self.activations_bytes
            + self.overhead_bytes
        )

    def format_breakdown(self, available_bytes: Optional[int] = None) -> str:
        rows = [
            ("parameters (fp32)", self.params_bytes),
            ("gradients (fp32)", self.gradients_bytes),
            (f"optimizer states ({self.optimizer})", self.optimizer_bytes),
            ("autocast weight cache", self.autocast_cache_bytes),
            (f"input batch (B={self.batch_size})", self.input_bytes),
            ("activations (fwd/bwd)", self.activations_bytes),
            ("framework overhead", self.overhead_bytes),
        ]
        width = max(len(name) for name, _ in rows)
        lines = [f"  {name:<{width}} : {b / GiB:7.2f} GiB" for name, b in rows]
        lines.append(f"  {'-' * width}---{'-' * 12}")
        lines.append(f"  {'estimated peak':<{width}} : {self.total_bytes / GiB:7.2f} GiB")
        if available_bytes is not None:
            lines.append(f"  {'available':<{width}} : {available_bytes / GiB:7.2f} GiB")
        lines.append(
            f"  ({self.n_parameters / 1e6:.2f}M params, precision={self.precision})"
        )
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _trace_activation_numel(model: torch.nn.Module, x: torch.Tensor) -> int:
    """Run a meta-device forward pass, summing output elements of leaf modules."""
    counted = 0
    handles = []

    def hook(module, args, output):
        nonlocal counted
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        for out in outputs:
            if isinstance(out, torch.Tensor):
                counted += out.numel()

    for module in model.modules():
        if next(module.children(), None) is None:  # leaf modules only
            handles.append(module.register_forward_hook(hook))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()
    return counted


def estimate_training_memory(
    model_config: ModelConfig,
    batch_size: int,
    precision: str = "32-true",
    optimizer: str = "adamw",
    activation_factor: float = DEFAULT_ACTIVATION_FACTOR,
    checkpointing_factor: float = DEFAULT_CHECKPOINTING_FACTOR,
    overhead_bytes: int = 0,
) -> MemoryEstimate:
    """
    Estimate peak training memory for one optimizer step of `model_config`.

    The spatial input size is taken from `model_config.input_shape`
    (B, C, *spatial); the batch dimension is replaced by `batch_size`.
    """
    from src.models.builder import build_model  # local import: avoids cycle at module load

    precision = str(precision)
    act_bytes_per_elt = _ACTIVATION_BYTES.get(precision)
    notes = []
    if act_bytes_per_elt is None:
        act_bytes_per_elt = 4
        notes.append(f"unknown precision '{precision}', assuming fp32 activations")

    opt_states = _OPTIMIZER_STATES.get(optimizer.lower())
    if opt_states is None:
        opt_states = 2.0
        notes.append(f"unknown optimizer '{optimizer}', assuming 2 fp32 states (Adam-like)")

    # Build on the meta device: full module tree, zero real memory.
    meta_config = replace(model_config, checkpoint_path=None)
    with torch.device("meta"):
        model = build_model(meta_config)
        x = torch.empty(batch_size, *model_config.input_shape[1:])
        activation_numel = _trace_activation_numel(model, x)

    n_params = sum(p.numel() for p in model.parameters())

    activations = int(activation_numel * act_bytes_per_elt * activation_factor)
    if model_config.model_params.get("gradient_checkpointing", False):
        activations = int(activations * checkpointing_factor)
        notes.append(
            f"gradient checkpointing enabled: activations scaled by {checkpointing_factor}"
        )

    mixed = precision.endswith("-mixed")
    return MemoryEstimate(
        params_bytes=n_params * 4,
        gradients_bytes=n_params * 4,
        optimizer_bytes=int(n_params * 4 * opt_states),
        autocast_cache_bytes=n_params * 2 if mixed else 0,
        input_bytes=int(x.numel() * 4),  # input batch arrives as fp32
        activations_bytes=activations,
        overhead_bytes=overhead_bytes,
        n_parameters=n_params,
        batch_size=batch_size,
        precision=precision,
        optimizer=optimizer,
        notes=notes,
    )
