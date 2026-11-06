
# ======================== PLAN 5 ========================


"""PLAN 5 — supervise cumulative intermediate membrane readouts.

IMPORTANT: pass targets=y when training:
    logits, reg, activity = model(x, targets=y)
    loss = cross_entropy(logits, y) + reg
If targets is not passed, this is functionally the baseline architecture.
"""
import torch
from torch.nn import functional as F
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p5_temporal_supervision")
class ViARCSNNP5TemporalSupervision(ViARCSNNBase):
    def __init__(self, config, aux_weight: float = 0.1, **kwargs):
        super().__init__(config, **kwargs)
        if aux_weight < 0:
            raise ValueError("aux_weight must be >= 0")
        self.aux_weight = aux_weight

    def _extra_loss(self, membrane_trace: torch.Tensor,
                    targets: torch.Tensor | None) -> torch.Tensor:
        if targets is None or not self.training or self.n_steps <= 2:
            return membrane_trace.new_zeros(())
        # Cumulative readouts: t=1..T; supervise t=2..T-1.
        count = torch.arange(1, self.n_steps + 1,
                             device=membrane_trace.device,
                             dtype=membrane_trace.dtype).view(-1, 1, 1)
        cumulative = torch.cumsum(membrane_trace, dim=0) / count
        intermediate = cumulative[1:-1]     # [T-2,B,C]
        losses = [F.cross_entropy(step_logits, targets)
                  for step_logits in intermediate]
        return self.aux_weight * torch.stack(losses).mean()


