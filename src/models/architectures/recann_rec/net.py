from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


class CrossAttention(nn.Module):
    """Feature-based cross-attention."""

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

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(query).unsqueeze(-1)
        k = self.k_proj(key).unsqueeze(-1)
        v = self.v_proj(value).unsqueeze(-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (
            self.attention_dim ** 0.5
        )
        weights = self.dropout(F.softmax(scores, dim=-1))
        attended = torch.matmul(weights, v).squeeze(-1)
        return self.output_proj(attended)


@BACKBONE_REGISTRY.register("recann_rec")
class ViARCSNN_pos(BaseModel):
    """ReCA-ANN with a ReLU RNN in the query branch."""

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
        n_steps: int = 4,
        beta: float = 0.8,  # Legacy config parameter
        threshold: float = 0.5,  # Legacy config parameter
        cross_last: bool = True,  # Legacy config parameter
        all_to_all: bool = False,  # Legacy config parameter
        lm_spk_num: float = 0.01,  # Legacy config parameter
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,  # Legacy config parameter
        recurrent_all_to_all: bool | None = None,  # Legacy config parameter
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("This architecture supports only 2-D inputs.")

        self.image_size = config.input_shape[-1] if image_size is None else image_size
        if patch_size <= 0 or not 0 <= patch_overlap < 1:
            raise ValueError("patch_size must be positive and patch_overlap in [0, 1).")
        if self.image_size < patch_size:
            raise ValueError("image_size must be at least patch_size.")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1.")

        if hidden_dim is not None:
            n_hidden = hidden_dim
        if recurrent_dim is not None:
            n_hidden_RNN = recurrent_dim
        if n_output is not None and n_output != config.out_channels:
            raise ValueError("n_output must match config.out_channels.")

        self.n_output = config.out_channels
        self.n_steps = n_steps
        self.stride = int(patch_size * (1 - patch_overlap))
        if self.stride <= 0:
            raise ValueError("patch_overlap results in an invalid stride.")

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=self.stride,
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

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),
            nn.ReLU(),
            nn.Linear(1000, n_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
        )

        self.fcR = nn.RNN(
            input_size=1000,
            hidden_size=n_hidden_RNN,
            nonlinearity="relu",
            batch_first=True,
        )

        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,
            key_dim=n_hidden,
            attention_dim=256,
            output_dim=self.n_output,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W], got {tuple(x.shape)}.")

        x = self.patch_embed(x)
        x = self.conv_block(x)
        x = x.flatten(1)

        shared_features = self.layers[1](self.layers[0](x))
        core_second = self.layers[3](self.layers[2](shared_features))
        core_third = self.layers[6](self.layers[5](self.layers[4](core_second)))

        # Each step receives the same image features. The RNN starts from zero state.
        query_sequence = shared_features.unsqueeze(1).expand(-1, self.n_steps, -1)
        _, final_state = self.fcR(query_sequence)
        query_features = final_state.squeeze(0)

        return self.crossATT(
            query=query_features,
            key=core_third,
            value=core_third,
        )
