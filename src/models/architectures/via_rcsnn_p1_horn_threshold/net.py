# ======================== PLAN 1 ========================


"""PLAN 1 — match HORN's firing threshold to CoreSNN's (0.5 by default)."""


from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p1_horn_threshold")
class ViARCSNNP1Threshold(ViARCSNNBase):
    def __init__(self, config, **kwargs):
        threshold = kwargs.get("threshold", 0.5)
        super().__init__(config, horn_threshold=threshold, **kwargs)

