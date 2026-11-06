# ======================== PLAN 4 ========================


"""PLAN 4 — learn beta and threshold for all LIF/RLeaky populations.

Same topology. HORN starts at its original threshold of 1.0 to keep this
ablation separate from plan 1.
"""
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p4_learnable_dynamics")
class ViARCSNNP4LearnableDynamics(ViARCSNNBase):
    def __init__(self, config, **kwargs):
        super().__init__(config, learn_dynamics=True, **kwargs)


