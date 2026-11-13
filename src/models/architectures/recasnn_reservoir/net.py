from __future__ import annotations

from typing import Sequence
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.pooling import SafeAdaptiveAvgPool2d
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional
import snntorch as snn
from snntorch import utils
import torch
import torch.nn.functional as F

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import init_weights


from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


"""class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        d_model: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.q_proj = nn.Linear(query_dim, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = query.size(0)
        q = self.q_proj(query).view(batch_size, -1, self.d_model).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.d_model).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.d_model).transpose(1, 2)

        attention = F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1)
        attended = torch.matmul(attention, v)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        return self.output_proj(attended)"""


class CrossAttention(nn.Module):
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

        self.output_proj = nn.Linear(
            attention_dim,
            output_dim,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):

        q = self.q_proj(query)  # [B, D]
        k = self.k_proj(key)    # [B, D]
        v = self.v_proj(value)  # [B, D]

        q = q.unsqueeze(-1)     # [B, D, 1]
        k = k.unsqueeze(-1)     # [B, D, 1]
        v = v.unsqueeze(-1)     # [B, D, 1]

        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) / (self.attention_dim ** 0.5)

        attention = F.softmax(
            scores,
            dim=-1,
        )

        attention = self.dropout(attention)

        attended = torch.matmul(
            attention,
            v,
        ).squeeze(-1)

        return self.output_proj(attended)

class FixedReservoir(nn.Module):
    """Echo-state reservoir with fixed recurrent weights and trainable readout.

    State update: h_t = (1-leak) h_(t-1) + leak*tanh(u_t + W_rec h_(t-1))
    Inputs u_t are supplied by the trainable fcR layer.
    """

    def __init__(self, dim: int, spectral_radius: float = 0.9,
                 leak: float = 0.5, connectivity: float = 0.1):
        super().__init__()
        if not 0.0 < leak <= 1.0:
            raise ValueError("reservoir_leak must be in (0, 1].")
        if not 0.0 < connectivity <= 1.0:
            raise ValueError("reservoir_connectivity must be in (0, 1].")
        if spectral_radius <= 0:
            raise ValueError("reservoir_spectral_radius must be positive.")

        weights = torch.randn(dim, dim) / (dim * connectivity) ** 0.5
        weights *= (torch.rand(dim, dim) < connectivity)
        # Scale the actual spectral radius (not the largest singular value).
        radius = torch.linalg.eigvals(weights).abs().max().real
        weights *= spectral_radius / radius.clamp_min(1e-8)
        self.register_buffer("recurrent_weight", weights)
        self.leak = leak

    def forward(self, input_current: torch.Tensor,
                previous_state: torch.Tensor) -> torch.Tensor:
        candidate = torch.tanh(
            input_current + F.linear(previous_state, self.recurrent_weight)
        )
        return (1.0 - self.leak) * previous_state + self.leak * candidate


@BACKBONE_REGISTRY.register("recasnn_reservoir")
class ViARCSNN_pos(BaseModel):
    """Independent port of the earlier recasnn implementation."""

    manages_spiking_dynamics = True

    def __init__(
        self,
        config: ModelConfig,
        image_size: int | None = None,
        patch_size: int = 16,
        patch_overlap: float = 0.7, # 0.5
        embed_dim: int = 64,
        n_hidden: int = 1000,
        n_hidden_RNN: int = 500,
        n_steps: int = 5,
        beta: float = 0.8,
        threshold: float = 0.5,
        cross_last: bool = True,
        all_to_all: bool = False,
        lm_spk_num: float = 0.01, #0.01
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,
        recurrent_all_to_all: bool | None = None,
        reservoir_spectral_radius: float = 0.9,
        reservoir_leak: float = 0.5,
        reservoir_connectivity: float = 0.1,
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("via_rcsnn_old supports only 2-D inputs.")

        self.image_size = (
            config.input_shape[-1] if image_size is None else image_size
        )
        if self.image_size < patch_size:
            raise ValueError("image_size must be at least patch_size.")
        if patch_size <= 0 or not 0.0 <= patch_overlap < 1.0:
            raise ValueError("patch_size must be positive and patch_overlap in [0, 1).")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive.")

        if hidden_dim is not None:
            n_hidden = hidden_dim
        if recurrent_dim is not None:
            n_hidden_RNN = recurrent_dim
        if spike_regularization is not None:
            lm_spk_num = spike_regularization
        if recurrent_all_to_all is not None:
            all_to_all = recurrent_all_to_all
        if n_output is not None and n_output != config.out_channels:
            raise ValueError(
                f"n_output ({n_output}) must match config.out_channels "
                f"({config.out_channels})."
            )
        if not cross_last and n_hidden != config.out_channels:
            raise ValueError(
                "cross_last=False makes the output width n_hidden; "
                "it must match config.out_channels for classification."
            )

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_hidden = n_hidden
        self.n_hidden_RNN = n_hidden_RNN
        self.n_output = config.out_channels
        self.n_steps = n_steps
        self.beta = beta
        self.threshold = threshold
        self.lm_spN = lm_spk_num
        self.spike_regularization = lm_spk_num
        self.cross_last = cross_last

        self.stride = int(patch_size * (1.0 - patch_overlap))
        if self.stride <= 0:
            raise ValueError("patch_overlap and patch_size must produce a positive stride.")
        patches_per_side = (self.image_size - patch_size) // self.stride + 1
        self.num_patches = patches_per_side * patches_per_side

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=self.stride,
        )
        """self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim)
        )"""
        """self.pos_embed = nn.Parameter(
            torch.zeros(1, 256, 4, 4) #256
        )"""
        #nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1), #128
            nn.BatchNorm2d(96),#128
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(96, 192, kernel_size=3, padding=1),#128. 256
            nn.BatchNorm2d(192), #256
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2)) #4, 4
            #SafeAdaptiveAvgPool2d((4, 4)),
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),#256 * 4 *4 
            snn.Leaky(
                beta=beta,
                threshold=threshold,
                init_hidden=True,
                output=False,
                learn_threshold=False,
                learn_beta=False,
            ),
            nn.Linear(1000, n_hidden),
            snn.Leaky(
                beta=beta,
                threshold=threshold,
                init_hidden=True,
                output=False,
                learn_threshold=False,
                learn_beta=False,
            ),
            nn.Dropout(0.3),
            nn.Linear(n_hidden, n_hidden),
            snn.Leaky(
                beta=beta,
                threshold=threshold,
                init_hidden=True,
                output=False,
                learn_threshold=False,
                learn_beta=False,
            ),
        )

        # HORN replacement: fixed recurrent reservoir + trainable spiking readout.
        # Keep the same 1000 -> 500 input mapping and 500-dim attention query.
        self.fcR = nn.Linear(1000, n_hidden_RNN)
        self.reservoir = FixedReservoir(
            dim=n_hidden_RNN,
            spectral_radius=reservoir_spectral_radius,
            leak=reservoir_leak,
            connectivity=reservoir_connectivity,
        )
        self.reservoir_readout = nn.Linear(n_hidden_RNN, n_hidden_RNN)
        self.reservoir_spike = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=True,
            output=True,
            learn_threshold=False,
            learn_beta=False,
        )

        attention_output_dim = config.out_channels if cross_last else n_hidden
        """self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,
            d_model=n_hidden,
            
            output_dim=attention_output_dim,
        )"""
        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,  # 500
            key_dim=n_hidden,  # 1000
            attention_dim=256, # 128
            output_dim=self.n_output, #attention_output_dim
        )
        self.Leaky_out = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=True,
            output=True,
            learn_threshold=False,
            learn_beta=False,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        if x.ndim != 4:
            raise ValueError(
                f"Expected input with shape [B, C, H, W], "
                f"got {tuple(x.shape)}."
            )

        x = self.patch_embed(x)
        x = self.conv_block(x)
        x = x.flatten(1)

        # Initialization
        output_spikes = []
        output_mems = []

        total_activity = x.new_zeros(())
        activity_loss = x.new_zeros(())
        temporal_loss = x.new_zeros(())

        previous_activity = None


        shared_current = self.layers[0](x)

        utils.reset(self)
        reservoir_state = shared_current.new_zeros(
            shared_current.size(0), self.n_hidden_RNN
        )

        for step in range(self.n_steps):

            # First spiking layer
            shared_features = self.layers[1](shared_current)

            # Second spiking layer
            core_second = self.layers[3](
                self.layers[2](shared_features)
            )

            # Third spiking layer
            core_third = self.layers[6](
                self.layers[5](
                    self.layers[4](core_second)
                )
            )

            # Fixed-weight recurrent reservoir (state persists across timesteps).
            reservoir_state = self.reservoir(
                self.fcR(shared_features), reservoir_state
            )
            reservoir_spikes, _ = self.reservoir_spike(
                self.reservoir_readout(reservoir_state)
            )

            # Cross-attention
            attended = self.crossATT(
                query=reservoir_spikes,
                key=core_third,
                value=core_third
            ).squeeze(1)

            # Output spiking layer
            output_spike, output_mem = self.Leaky_out(attended)
            output_spikes.append(output_spike)
            output_mems.append(output_mem)

            # ------------------------------------------
            # SPIKING ACTIVITY
            # ------------------------------------------

            current_spikes = [
                shared_features,
                core_second,
                core_third,
                reservoir_spikes,
                output_spike
            ]

            # Mean activity weighted by neuron count
            activity_t = (
                sum(spk.sum() for spk in current_spikes)
                / sum(spk.numel() for spk in current_spikes)
            )

            total_activity += activity_t

            # ------------------------------------------
            # REGULARIZATION
            # ------------------------------------------

            # 1. Penalize overall spiking activity
            activity_loss += activity_t

            # 2. Penalize temporal changes in mean activity
            if previous_activity is not None:
                temporal_loss += torch.abs(
                    activity_t - previous_activity
                )

            previous_activity = activity_t

        # ------------------------------------------
        # FINAL OUTPUTS
        # ------------------------------------------

        # Mean firing activity across timesteps
        average_activity = total_activity / self.n_steps

        # Normalize each penalty by its number of observations
        activity_loss = activity_loss / self.n_steps

        if self.n_steps > 1:
            temporal_loss = temporal_loss / (self.n_steps - 1)

        # Combined regularization
        reg_loss = self.lm_spN * (
            activity_loss + temporal_loss
        )

        # Mean output spike rate for classification
        firing_rate = torch.stack(
            output_spikes, dim=0
        ).mean(dim=0)

        membran_potential = torch.stack(
            output_mems, dim=0
        ).mean(dim=0)

        return membran_potential, reg_loss, average_activity