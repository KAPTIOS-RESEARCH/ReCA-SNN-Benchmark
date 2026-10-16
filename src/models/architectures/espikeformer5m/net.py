
import logging

import torch
from torch import nn

from src.models.architectures.base import BaseModel
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY

# Reuse the same SFA-based building blocks as E-SpikeFormer 10M.
from src.models.architectures.espikeformer10m import (
    MultiSpikeNorm,
    SpikingConvBlock,
    SpikingTransformerBlock,
    SpikingDownSampling,
)


@BACKBONE_REGISTRY.register("e_spikeformer5m")
@BACKBONE_REGISTRY.register("e_spikeformer_5m")
@BACKBONE_REGISTRY.register("sdtv3_5m")
class ESpikeFormer5M(BaseModel):
    """
    E-SpikeFormer 5M / SDT-V3 Small.

    Adaptation of Efficient_Spiking_Transformer_s.

    Input:  [B, C, H, W]
    Output: [B, num_classes]

    Published configuration:
        embed_dim = [32, 64, 128, 192]
        num_heads = 8
        mlp_ratio = 4
        transformer blocks = 6 + 2
        image_size = 224

    Uses stateless SFA multi-spike training.
    Does not simulate T separate LIF timesteps.
    """

    manages_spiking_dynamics = True

    def __init__(
        self,
        config: ModelConfig,
        image_size=None,
        timesteps=4,
        preserve_rgb_input=True,
    ):
        super().__init__(config.checkpoint_path)

        if timesteps != 4:
            raise ValueError(
                "Published E-SpikeFormer 5M uses T=4 "
                "for spike-driven inference."
            )

        self.image_size = (
            config.input_shape[-1]
            if image_size is None
            else image_size
        )

        self.timesteps = timesteps
        self.preserve_rgb_input = preserve_rgb_input

        if self.image_size != 224:
            logging.warning(
                "E-SpikeFormer 5M is benchmarked at 224x224; "
                "configured image_size=%s.",
                self.image_size,
            )

        in_channels = (
            3 if preserve_rgb_input else config.in_channels
        )

        # Official Small channel dimensions
        embed_dim = [32, 64, 128, 192]

        # ----------------------------------------------------
        # Stage 1: 224 -> 112 -> 56
        # ----------------------------------------------------

        self.downsample1_1 = SpikingDownSampling(
            in_channels=in_channels,
            out_channels=embed_dim[0] // 2,  # 16
            kernel_size=7,
            stride=2,
            padding=3,
            first_layer=True,
        )

        self.ConvBlock1_1 = nn.ModuleList([
            SpikingConvBlock(
                dim=embed_dim[0] // 2  # 16
            )
        ])

        self.downsample1_2 = SpikingDownSampling(
            in_channels=embed_dim[0] // 2,
            out_channels=embed_dim[0],  # 32
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.ConvBlock1_2 = nn.ModuleList([
            SpikingConvBlock(
                dim=embed_dim[0]  # 32
            )
        ])

        # ----------------------------------------------------
        # Stage 2: 56 -> 28
        # ----------------------------------------------------

        self.downsample2 = SpikingDownSampling(
            in_channels=embed_dim[0],
            out_channels=embed_dim[1],  # 64
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.ConvBlock2_1 = nn.ModuleList([
            SpikingConvBlock(
                dim=embed_dim[1]  # 64
            )
        ])

        self.ConvBlock2_2 = nn.ModuleList([
            SpikingConvBlock(
                dim=embed_dim[1]  # 64
            )
        ])

        # ----------------------------------------------------
        # Stage 3: 28 -> 14
        # Six transformer blocks, C=128
        # ----------------------------------------------------

        self.downsample3 = SpikingDownSampling(
            in_channels=embed_dim[1],
            out_channels=embed_dim[2],  # 128
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.block3 = nn.ModuleList([
            SpikingTransformerBlock(
                dim=embed_dim[2],
                num_heads=8,
                mlp_ratio=4,
            )
            for _ in range(6)
        ])

        # ----------------------------------------------------
        # Stage 4: 14 -> 14
        # Two transformer blocks, C=192
        # ----------------------------------------------------

        self.downsample4 = SpikingDownSampling(
            in_channels=embed_dim[2],
            out_channels=embed_dim[3],  # 192
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.block4 = nn.ModuleList([
            SpikingTransformerBlock(
                dim=embed_dim[3],
                num_heads=8,
                mlp_ratio=4,
            )
            for _ in range(2)
        ])

        # ----------------------------------------------------
        # Classification head
        # ----------------------------------------------------

        self.spike = MultiSpikeNorm()

        self.head = nn.Linear(
            embed_dim[3],
            config.out_channels,
        )

        self.apply(self._init_weights)

        n_params = sum(
            p.numel() for p in self.parameters()
        )

        logging.info(
            "E-SpikeFormer 5M: %.3f M parameters",
            n_params / 1e6,
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(
                module.weight,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, x):
        # Stage 1
        x = self.downsample1_1(x)

        for block in self.ConvBlock1_1:
            x = block(x)

        x = self.downsample1_2(x)

        for block in self.ConvBlock1_2:
            x = block(x)

        # Stage 2
        x = self.downsample2(x)

        for block in self.ConvBlock2_1:
            x = block(x)

        for block in self.ConvBlock2_2:
            x = block(x)

        # Stage 3
        x = self.downsample3(x)

        for block in self.block3:
            x = block(x)

        # Stage 4
        x = self.downsample4(x)

        for block in self.block4:
            x = block(x)

        # Global average pooling
        x = self.spike(x)
        x = x.flatten(2).mean(dim=-1)

        return x  # [B, 192]

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "E-SpikeFormer 5M expects [B, C, H, W]."
            )

        if x.shape[-2:] != (
            self.image_size,
            self.image_size,
        ):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size}, "
                f"got {tuple(x.shape[-2:])}."
            )

        if self.preserve_rgb_input:
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)

            elif x.shape[1] != 3:
                raise ValueError(
                    "With preserve_rgb_input=True, "
                    "expected 1 or 3 input channels."
                )

        features = self.forward_features(x)
        logits = self.head(features)

        return logits

    def reset_state(self):
        """
        SFA multi-spike training is stateless.
        No membrane potentials to reset.
        """
        pass
