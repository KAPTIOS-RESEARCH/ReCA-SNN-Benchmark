
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


@BACKBONE_REGISTRY.register("CNN_MLP")
class ViARCSNN_ANN_MLP(BaseModel):
    """
    Parameter-matched ANN-MLP counterpart of ReCA-SNN.

    Identical patch embedding and convolutional backbone.
    LIF neurons are replaced by ReLU activations.
    HORN and cross-attention are replaced by an MLP readout.
    """

    manages_spiking_dynamics = False

    def __init__(
        self,
        config: ModelConfig,
        image_size: int | None = None,
        patch_size: int = 16,
        patch_overlap: float = 0.7,
        embed_dim: int = 64,
        n_hidden: int = 1000,
        n_hidden_RNN: int = 500,
        n_steps: int = 5,              # Legacy parameter
        beta: float = 0.8,             # Legacy parameter
        threshold: float = 0.5,        # Legacy parameter
        cross_last: bool = True,       # Legacy parameter
        all_to_all: bool = False,      # Legacy parameter
        lm_spk_num: float = 0.01,      # Legacy parameter
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,
        recurrent_all_to_all: bool | None = None,
        mlp_hidden: int | None = None,
    ):
        super().__init__(config.checkpoint_path)

        if config.dimensions != DimensionType.TWO_D:
            raise ValueError(
                "This architecture supports only 2-D inputs."
            )

        self.image_size = (
            config.input_shape[-1]
            if image_size is None
            else image_size
        )

        if patch_size <= 0 or not 0 <= patch_overlap < 1:
            raise ValueError(
                "patch_size must be positive and "
                "patch_overlap in [0, 1)."
            )

        if self.image_size < patch_size:
            raise ValueError(
                "image_size must be at least patch_size."
            )

        if hidden_dim is not None:
            n_hidden = hidden_dim

        if recurrent_dim is not None:
            n_hidden_RNN = recurrent_dim

        if n_output is not None and n_output != config.out_channels:
            raise ValueError(
                "n_output must match config.out_channels."
            )

        self.n_output = config.out_channels

        self.stride = int(patch_size * (1 - patch_overlap))

        if self.stride <= 0:
            raise ValueError(
                "patch_overlap results in an invalid stride."
            )

        # -------------------------------------------------
        # 1. Patch embedding (unchanged)
        # -------------------------------------------------

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=self.stride,
        )

        # -------------------------------------------------
        # 2. Convolutional backbone (unchanged)
        # -------------------------------------------------

        self.conv_block = nn.Sequential(
            nn.Conv2d(
                embed_dim, 96, kernel_size=3, padding=1
            ),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(
                96, 192, kernel_size=3, padding=1
            ),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2)),
        )

        # -------------------------------------------------
        # 3. ANN core: identical to recann
        # -------------------------------------------------

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),
            nn.ReLU(),

            nn.Linear(1000, n_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
        )

        # -------------------------------------------------
        # 4. Parameter-matched MLP readout
        # -------------------------------------------------

        attention_dim = 256

        # Parameter count of the removed modules,
        # including biases:
        #
        # fcR:    1000 -> n_hidden_RNN
        # Q:      n_hidden_RNN -> attention_dim
        # K:      n_hidden -> attention_dim
        # V:      n_hidden -> attention_dim

        removed_params = (
            (1000 + 1) * n_hidden_RNN
            + (n_hidden_RNN + 1) * attention_dim
            + 2 * (n_hidden + 1) * attention_dim
        )

        # MLP parameter count:
        #
        # (n_hidden + 1) * mlp_hidden
        # + (mlp_hidden + 1) * attention_dim

        if mlp_hidden is None:
            mlp_hidden = max(
                1,
                round(
                    (removed_params - attention_dim)
                    / (n_hidden + attention_dim + 1)
                ),
            )

        if mlp_hidden <= 0:
            raise ValueError("mlp_hidden must be positive.")

        self.mlp_hidden = mlp_hidden

        self.readout = nn.Sequential(
            nn.Linear(n_hidden, mlp_hidden),
            nn.ReLU(),

            nn.Linear(mlp_hidden, attention_dim),
            nn.ReLU(),

            nn.Linear(attention_dim, self.n_output),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim != 4:
            raise ValueError(
                f"Expected [B, C, H, W], got {tuple(x.shape)}."
            )

        # Spatial feature extraction
        x = self.patch_embed(x)
        x = self.conv_block(x)
        x = x.flatten(1)

        # ANN feature processing
        x = self.layers(x)

        # MLP classification readout
        logits = self.readout(x)

        return logits
