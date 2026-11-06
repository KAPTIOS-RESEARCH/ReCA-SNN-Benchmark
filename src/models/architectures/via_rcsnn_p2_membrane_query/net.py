
# ======================== PLAN 2 ========================


"""PLAN 2 — feed HORN's recurrent membrane voltage into cross-attention.

HORN still spikes normally for activity/regression reporting; just its query
is now analog. Baseline's other layers and membrane readout are unchanged.
"""
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p2_membrane_query")
class ViARCSNNP2MembraneQuery(ViARCSNNBase):
    def _query(self, horn_spikes: torch.Tensor, horn_mem: torch.Tensor, state):
        return horn_mem

