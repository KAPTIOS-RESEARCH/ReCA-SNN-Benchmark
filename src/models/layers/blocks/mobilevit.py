import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.config import ModelConfig, DimensionType
from src.models.layers import BLOCK_REGISTRY
from src.models.layers.utils import LayerProvider


@BLOCK_REGISTRY.register("mobilevit_block")
class MobileViTBlock(nn.Module):
    """MobileViT block (Mehta & Rastegari, arXiv:2110.02178, Fig. 1b).

    Local n x n conv representation -> 1x1 projection to `transformer_dim` ->
    unfold into non-overlapping patches -> transformer across patches, one
    sequence per pixel position within a patch -> fold back -> 1x1 projection
    to `channels` -> concat with the input and fuse with an n x n conv.

    Works for 2D and 3D feature maps; spatial sizes not divisible by
    `patch_size` are resized to the next multiple and resized back after folding.
    """

    def __init__(
        self,
        config: ModelConfig,
        channels,
        transformer_dim,
        ffn_dim,
        n_layers=2,
        num_heads=4,
        patch_size=2,
        kernel_size=3,
        dropout=0.0,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        activation="auto_silu",
    ):
        super().__init__()
        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")
        self.patch_size = patch_size
        self.interp_mode = "trilinear" if config.dimensions == DimensionType.THREE_D else "bilinear"

        self.local_rep = nn.Sequential(
            conv_norm_act(config, channels, channels, kernel_size=kernel_size, activation_layer=activation),
            conv_norm_act(config, channels, transformer_dim, kernel_size=1, norm_layer=None, activation_layer=None),
        )
        self.global_rep = nn.Sequential(
            *[
                BLOCK_REGISTRY.get("transformer_encoder")(
                    config, transformer_dim, ffn_dim, num_heads,
                    dropout=dropout, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ],
            LayerProvider.get_backend_class(config, "LayerNorm")(transformer_dim),
        )
        self.conv_proj = conv_norm_act(config, transformer_dim, channels, kernel_size=1, activation_layer=activation)
        self.fusion = conv_norm_act(config, 2 * channels, channels, kernel_size=kernel_size, activation_layer=activation)

    def _unfold(self, x):
        """[B, C, *S] -> [B * P, N, C], P = patch_size**ndim pixels per patch, N patches."""
        B, C, *spatial = x.shape
        p = self.patch_size
        size = [math.ceil(s / p) * p for s in spatial]
        if size != spatial:
            x = F.interpolate(x, size=size, mode=self.interp_mode, align_corners=False)

        grid = [s // p for s in size]
        k = len(grid)
        # [B, C, n1, p, n2, p, ...] -> [B, p, p, ..., n1, n2, ..., C]
        x = x.reshape(B, C, *[d for n in grid for d in (n, p)])
        perm = [0, *(3 + 2 * i for i in range(k)), *(2 + 2 * i for i in range(k)), 1]
        x = x.permute(perm).reshape(B * p ** k, math.prod(grid), C)
        return x, (B, C, spatial, size, grid, perm)

    def _fold(self, x, info):
        B, C, spatial, size, grid, perm = info
        x = x.reshape(B, *[self.patch_size] * len(grid), *grid, C)
        x = x.permute([perm.index(i) for i in range(len(perm))]).reshape(B, C, *size)
        if size != spatial:
            x = F.interpolate(x, size=spatial, mode=self.interp_mode, align_corners=False)
        return x

    def forward(self, x):
        res = x
        x, info = self._unfold(self.local_rep(x))
        x = self._fold(self.global_rep(x), info)
        x = self.conv_proj(x)
        return self.fusion(torch.cat((res, x), dim=1))
