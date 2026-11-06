# ======================== PLAN 7 ========================


"""PLAN 7 — low-rank cross-neuron recurrence in HORN.

Retains RLeaky's self-feedback but adds W_up W_down S_horn(t-1) to the
next input current, with zero-initialized W_up for a stable starting point.
"""
import torch
from torch import nn
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p7_lowrank_horn")
class ViARCSNNP7LowRankHORN(ViARCSNNBase):
    def __init__(self, config, horn_rank: int = 64, **kwargs):
        if kwargs.get("all_to_all", False) or kwargs.get("recurrent_all_to_all", False):
            raise ValueError("Plan 7 requires all_to_all=False (avoid double full recurrence)")
        super().__init__(config, **kwargs)
        if horn_rank < 1:
            raise ValueError("horn_rank must be >= 1")
        self.horn_down = nn.Linear(self.n_hidden_RNN, horn_rank, bias=False)
        self.horn_up = nn.Linear(horn_rank, self.n_hidden_RNN, bias=False)
        nn.init.zeros_(self.horn_up.weight)

    def _horn_step(self, first_spikes: torch.Tensor, state):
        drive = self.fcR(first_spikes)
        previous = state.get("last_horn_spikes")
        if previous is not None:
            drive = drive + self.horn_up(self.horn_down(previous))
        spikes, mem = self.Rleaky_1(drive)
        state["last_horn_spikes"] = spikes
        return spikes, mem
