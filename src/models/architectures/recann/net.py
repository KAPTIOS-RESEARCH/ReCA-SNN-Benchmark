from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


class CrossAttention(nn.Module):
    """Feature-based cross-attention, unchanged from the SNN model."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        attention_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention_dim = attention_dim
        self.q_proj = nn.Linear(query_dim, attention_dim)
        self.k_proj = nn.Linear(key_dim, attention_dim)
        self.v_proj = nn.Linear(key_dim, attention_dim)
        self.output_proj = nn.Linear(attention_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(query).unsqueeze(-1)
        k = self.k_proj(key).unsqueeze(-1)
        v = self.v_proj(value).unsqueeze(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.attention_dim ** 0.5)
        weights = self.dropout(F.softmax(scores, dim=-1))
        return self.output_proj(torch.matmul(weights, v).squeeze(-1))


@BACKBONE_REGISTRY.register("via_rcsnn_light_relu")
class ViARCSNN_pos(BaseModel):
    """ANN/ReLU counterpart: same convolution, widths and cross-attention."""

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
        n_steps: int = 5,                 # Legacy config parameter; unused for ANN
        beta: float = 0.8,               # Legacy config parameter; unused
        threshold: float = 0.5,          # Legacy config parameter; unused
        cross_last: bool = True,         # Legacy config parameter; unused
        all_to_all: bool = False,        # Legacy config parameter; unused
        lm_spk_num: float = 0.01,        # Legacy config parameter; unused
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,  # Legacy config parameter; unused
        recurrent_all_to_all: bool | None = None,   # Legacy config parameter; unused
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("This architecture supports only 2-D inputs.")

        self.image_size = config.input_shape[-1] if image_size is None else image_size
        if patch_size <= 0 or not 0 <= patch_overlap < 1:
            raise ValueError("patch_size must be positive and patch_overlap in [0, 1).")
        if self.image_size < patch_size:
            raise ValueError("image_size must be at least patch_size.")
        if hidden_dim is not None:
            n_hidden = hidden_dim
        if recurrent_dim is not None:
            n_hidden_RNN = recurrent_dim
        if n_output is not None and n_output != config.out_channels:
            raise ValueError("n_output must match config.out_channels.")

        self.n_output = config.out_channels
        self.stride = int(patch_size * (1 - patch_overlap))
        if self.stride <= 0:
            raise ValueError("patch_overlap results in an invalid stride.")

        self.patch_embed = nn.Conv2d(
            config.in_channels, embed_dim,
            kernel_size=patch_size, stride=self.stride,
        )
        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2)),
        )

        # Each spiking Leaky is replaced by a stateless ReLU.
        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),
            nn.ReLU(),
            nn.Linear(1000, n_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
        )

        # RLeaky/HORN is replaced by a feedforward ReLU branch.
        self.fcR = nn.Linear(1000, n_hidden_RNN)
        self.relu_query = nn.ReLU()

        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,
            key_dim=n_hidden,
            attention_dim=256,
            output_dim=self.n_output,
        )
        # No spiking output cell. Attention output is used as classification logits.
        # Do not apply ReLU here: logits should be free to be negative.

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W], got {tuple(x.shape)}.")

        x = self.patch_embed(x)
        x = self.conv_block(x)
        x = x.flatten(1)

        shared_features = self.layers[1](self.layers[0](x))
        core_second = self.layers[3](self.layers[2](shared_features))
        core_third = self.layers[6](self.layers[5](self.layers[4](core_second)))

        query_features = self.relu_query(self.fcR(shared_features))
        logits = self.crossATT(
            query=query_features,
            key=core_third,
            value=core_third,
        )

        # Preserve the original (prediction, regularization, activity) interface.
        # With no spikes, both auxiliary terms are identically zero.
        zero = logits.new_zeros(())
        return logits #, zero, zero
