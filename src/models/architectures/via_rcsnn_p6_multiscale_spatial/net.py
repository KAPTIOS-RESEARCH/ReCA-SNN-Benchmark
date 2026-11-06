
# ======================== PLAN 6 ========================


"""PLAN 6 — reduced-overlap patch branch PLUS a cheap fine-detail branch.

Ablates compute reduction and spatial representation TOGETHER, since
reducing overlap alone was empirically harmful in the user's experiments.
No residual additions: features are concatenated and fused by learned convs.
Preserves a 4x4 compact spatial grid (rather than baseline 2x2) while
keeping the flattened channel size close to the baseline (1024 vs 768).
"""
import torch
from torch import nn
from torch.nn import functional as F
import torch

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p6_multiscale_spatial")
class ViARCSNNP6MultiScaleSpatial(ViARCSNNBase):
    def __init__(self, config, patch_overlap: float = 0.5, **kwargs):
        super().__init__(config, patch_overlap=patch_overlap, **kwargs)
        # The original large conv block is replaced rather than retained.
        self.conv_block = nn.Identity()
        self.coarse_front = nn.Sequential(
            nn.Conv2d(self.embed_dim, 96, 3, padding=1),
            nn.BatchNorm2d(96), nn.GELU(),
            nn.MaxPool2d(2),
        )
        # High-resolution local details from the ORIGINAL image, downsampled
        # gradually via small-kernel depthwise operations (not patch tokenization).
        self.detail_front = nn.Sequential(
            nn.Conv2d(config.in_channels, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32),
            nn.Conv2d(32, 48, 1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1, groups=48),
            nn.Conv2d(48, 64, 1), nn.BatchNorm2d(64), nn.GELU(),
        )
        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(96 + 64, 192, 3, padding=1),
            nn.BatchNorm2d(192), nn.GELU(),
            nn.Conv2d(192, 64, 1),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.layers[0] = nn.Linear(64 * 4 * 4, 1000)

    def _encode(self, x: torch.Tensor):
        coarse = self.coarse_front(self.patch_embed(x))
        detail = self.detail_front(x)
        detail = F.adaptive_avg_pool2d(detail, coarse.shape[-2:])
        fused = self.spatial_fusion(torch.cat([coarse, detail], dim=1))
        return self.layers[0](fused.flatten(1)), {}
