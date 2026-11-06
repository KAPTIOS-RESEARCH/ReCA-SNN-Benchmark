
# ======================== PLAN 3 ========================


"""PLAN 3 — replace 256x256 softmax attention with a 256-wide feature gate."""
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import FeatureGate, ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p3_feature_gating")
class ViARCSNNP3FeatureGate(ViARCSNNBase):
    def __init__(self, config, gate_temperature: float = 1.0, **kwargs):
        super().__init__(config, **kwargs)
        self.crossATT = FeatureGate(
            query_dim=self.n_hidden_RNN,
            key_dim=self.n_hidden,
            attention_dim=256,
            output_dim=self.n_output,
            temperature=gate_temperature,
        )

