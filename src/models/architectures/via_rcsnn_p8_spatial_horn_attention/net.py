"""Eight ViA-RCSNN architecture ablations in ONE importable module.

Shared ViA-RCSNN baseline for eight controlled architecture ablations.

Uses vanilla torch.nn layers (no BLOCK_REGISTRY, POOL_REGISTRY, LayerProvider).
Only the variant classes register into the project's BACKBONE_REGISTRY.
The primary output is always the MEAN OUTPUT MEMBRANE POTENTIAL [B, C].
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import snntorch as snn
from snntorch import utils

from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


class CrossAttention(nn.Module):
    """Feature-dimension attention, retained exactly in spirit from baseline."""

    def __init__(self, query_dim: int, key_dim: int, attention_dim: int,
                 output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention_dim = attention_dim
        self.q_proj = nn.Linear(query_dim, attention_dim)
        self.k_proj = nn.Linear(key_dim, attention_dim)
        self.v_proj = nn.Linear(key_dim, attention_dim)
        self.output_proj = nn.Linear(attention_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                *, return_attention: bool = False):
        q = self.q_proj(query).unsqueeze(-1)       # [B,D,1]
        k = self.k_proj(key).unsqueeze(-1)
        v = self.v_proj(value).unsqueeze(-1)
        scores = (q @ k.transpose(-2, -1)) / (self.attention_dim ** 0.5)
        weights = F.softmax(scores, dim=-1)       # [B,D,D]
        result = (self.dropout(weights) @ v).squeeze(-1)
        output = self.output_proj(result)         # [B,C]
        return (output, weights) if return_attention else output


class FeatureGate(nn.Module):
    """Linear-complexity HORN-to-Core feature modulation (plan 3).

    Feature gate is NOT the same operator as original 2-D cross-attention.
    """

    def __init__(self, query_dim: int, key_dim: int, attention_dim: int,
                 output_dim: int, dropout: float = 0.1,
                 temperature: float = 1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.q_proj = nn.Linear(query_dim, attention_dim, bias=False)
        self.k_proj = nn.Linear(key_dim, attention_dim)
        self.v_proj = nn.Linear(key_dim, attention_dim)
        self.output_proj = nn.Linear(attention_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.temperature = temperature

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                *, return_attention: bool = False):
        gate = torch.sigmoid(
            self.q_proj(query) * self.k_proj(key) / self.temperature
        )                                                       # [B,D]
        result = self.dropout(gate * self.v_proj(value))
        output = self.output_proj(result)                        # [B,C]
        return (output, gate) if return_attention else output


class ViARCSNNBase(BaseModel):
    """Common baseline; subclass hooks isolate changes to one experiment.

    Args use names of the user's previous class to support existing YAMLs.
    By default HORN uses snn.RLeaky's ORIGINAL default threshold=1.0.
    Plan 1 deliberately sets it to the other layers' threshold=0.5.
    """
    manages_spiking_dynamics = True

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
        beta: float = 0.8,
        threshold: float = 0.5,
        cross_last: bool = True,
        all_to_all: bool = False,
        lm_spk_num: float = 0.01,
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,
        recurrent_all_to_all: bool | None = None,
        *,
        horn_threshold: float | None = None,
        learn_dynamics: bool = False,
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("ViA-RCSNN accepts only 2-D images")
        if hidden_dim is not None:
            n_hidden = hidden_dim
        if recurrent_dim is not None:
            n_hidden_RNN = recurrent_dim
        if spike_regularization is not None:
            lm_spk_num = spike_regularization
        if recurrent_all_to_all is not None:
            all_to_all = recurrent_all_to_all
        if n_output is not None and n_output != config.out_channels:
            raise ValueError("n_output must match config.out_channels")
        if not cross_last and n_hidden != config.out_channels:
            raise ValueError("cross_last=False requires n_hidden == config.out_channels")
        if patch_size < 1 or not 0 <= patch_overlap < 1:
            raise ValueError("Invalid patch_size or patch_overlap")
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        self.image_size = config.input_shape[-1] if image_size is None else image_size
        if self.image_size < patch_size:
            raise ValueError("image_size must be >= patch_size")
        self.stride = int(patch_size * (1 - patch_overlap))
        if self.stride < 1:
            raise ValueError("Overlap gives zero stride")
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_hidden = n_hidden
        self.n_hidden_RNN = n_hidden_RNN
        self.n_output = config.out_channels
        self.n_steps = n_steps
        self.beta = beta
        self.threshold = threshold
        self.horn_threshold = 1.0 if horn_threshold is None else horn_threshold
        self.lm_spN = lm_spk_num
        self.spike_regularization = lm_spk_num
        self.cross_last = cross_last
        self.disable_horn = False
        self.learn_dynamics = learn_dynamics

        patches_per_side = (self.image_size - patch_size) // self.stride + 1
        self.num_patches = patches_per_side ** 2
        self.patch_embed = nn.Conv2d(config.in_channels, embed_dim,
                                     kernel_size=patch_size, stride=self.stride)
        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, 3, padding=1),
            nn.BatchNorm2d(96), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 192, 3, padding=1),
            nn.BatchNorm2d(192), nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2)),
        )
        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),
            self._make_lif(),
            nn.Linear(1000, n_hidden),
            self._make_lif(),
            nn.Dropout(0.3),
            nn.Linear(n_hidden, n_hidden),
            self._make_lif(),
        )
        self.fcR = nn.Linear(1000, n_hidden_RNN)
        self.Rleaky_1 = snn.RLeaky(
            beta=beta, threshold=self.horn_threshold,
            linear_features=n_hidden_RNN if all_to_all else None,
            output=True, all_to_all=all_to_all,
            learn_beta=learn_dynamics,
            learn_threshold=learn_dynamics,
        )
        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN, key_dim=n_hidden,
            attention_dim=256, output_dim=self.n_output,
        )
        self.Leaky_out = self._make_lif(output=True)

    def _make_lif(self, *, output: bool = False):
        return snn.Leaky(
            beta=self.beta, threshold=self.threshold,
            init_hidden=True, output=output,
            learn_beta=self.learn_dynamics,
            learn_threshold=self.learn_dynamics,
        )

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        y = self.conv_block(self.patch_embed(x)).flatten(1)
        return self.layers[0](y), {}

    def _horn_step(self, first_spikes: torch.Tensor,
                   state: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.Rleaky_1(self.fcR(first_spikes))

    def _query(self, horn_spikes: torch.Tensor, horn_mem: torch.Tensor,
               state: dict[str, Any]) -> torch.Tensor:
        return horn_spikes

    def _attend(self, query: torch.Tensor, core: torch.Tensor,
                state: dict[str, Any], return_attention: bool):
        if return_attention:
            return self.crossATT(query, core, core, return_attention=True)
        return self.crossATT(query, core, core), None

    def _extra_loss(self, membrane_trace: torch.Tensor,
                    targets: torch.Tensor | None) -> torch.Tensor:
        return membrane_trace.new_zeros(())

    def forward(
        self, x: torch.Tensor, return_trace: bool = False,
        disable_horn: bool | None = None,
        targets: torch.Tensor | None = None,
    ):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
        disable = self.disable_horn if disable_horn is None else bool(disable_horn)
        shared_current, state = self._encode(x)
        utils.reset(self)
        output_spikes, output_mems = [], []
        attention_trace, horn_trace, query_trace = [], [], []
        total_activity = shared_current.new_zeros(())
        activity_loss = shared_current.new_zeros(())
        temporal_loss = shared_current.new_zeros(())
        previous_activity = None

        for _ in range(self.n_steps):
            first = self.layers[1](shared_current)
            second = self.layers[3](self.layers[2](first))
            third = self.layers[6](self.layers[5](self.layers[4](second)))
            horn_spikes, horn_mem = self._horn_step(first, state)
            raw_query = self._query(horn_spikes, horn_mem, state)
            query = torch.zeros_like(raw_query) if disable else raw_query
            attended, attn = self._attend(query, third, state, return_trace)
            spike, membrane = self.Leaky_out(attended)
            output_spikes.append(spike)
            output_mems.append(membrane)
            if return_trace:
                attention_trace.append(attn)
                horn_trace.append(horn_spikes)
                query_trace.append(query)

            spike_tensors = (first, second, third, horn_spikes, spike)
            activity_t = sum(s.sum() for s in spike_tensors) / sum(
                s.numel() for s in spike_tensors
            )
            total_activity = total_activity + activity_t
            activity_loss = activity_loss + activity_t
            if previous_activity is not None:
                temporal_loss = temporal_loss + (activity_t - previous_activity).abs()
            previous_activity = activity_t

        average_activity = total_activity / self.n_steps
        activity_loss = activity_loss / self.n_steps
        if self.n_steps > 1:
            temporal_loss = temporal_loss / (self.n_steps - 1)
        reg_loss = self.lm_spN * (activity_loss + temporal_loss)
        spike_trace = torch.stack(output_spikes, dim=0)     # [T,B,C]
        membrane_trace = torch.stack(output_mems, dim=0)   # [T,B,C]
        membrane_potential = membrane_trace.mean(dim=0)   # [B,C]
        reg_loss = reg_loss + self._extra_loss(membrane_trace, targets)
        if return_trace:
            trace = {
                "attention": torch.stack(attention_trace, dim=0),
                "output_spikes": spike_trace,
                "output_membrane": membrane_trace,
                "horn_spikes": torch.stack(horn_trace, dim=0),
                "horn_query": torch.stack(query_trace, dim=0),
            }
            return membrane_potential, reg_loss, average_activity, trace
        return membrane_potential, reg_loss, average_activity



from src.models.architectures import BACKBONE_REGISTRY






# ======================== PLAN 8 ========================


"""PLAN 8 — HORN-guided 7x7 spatial attention (not token entropy).

Instead of restricting HORN to a flattened 2x2 feature map, this variant
preserves a 7x7 feature grid before final classification pooling.
HORN selects locations via a learned spatial scorer, and the pooled
spatial context is CONCATENATED with CoreSNN features before the original
cross-attention. No residual addition and no token-entropy mechanism.
"""
import torch
from torch import nn
from torch.nn import functional as F


class HORNSpatialSelector(nn.Module):
    def __init__(self, recurrent_dim: int, feature_dim: int = 192,
                 attention_dim: int = 64):
        super().__init__()
        self.spatial_proj = nn.Conv2d(feature_dim, attention_dim, 1)
        self.horn_proj = nn.Linear(recurrent_dim, attention_dim)
        self.scorer = nn.Conv2d(attention_dim, 1, 1)

    def forward(self, query: torch.Tensor, feature_grid: torch.Tensor):
        q = self.horn_proj(query)[:, :, None, None]
        energy = self.scorer(torch.tanh(self.spatial_proj(feature_grid) + q))
        weights = F.softmax(energy.flatten(1), dim=1)          # [B,H*W]
        attended = (feature_grid.flatten(2) * weights.unsqueeze(1)).sum(dim=-1)
        return attended, weights                             # [B,192], [B,49]


@BACKBONE_REGISTRY.register("via_rcsnn_p8_spatial_horn_attention")
class ViARCSNNP8SpatialHORN(ViARCSNNBase):
    def __init__(self, config, spatial_size: int = 7, **kwargs):
        super().__init__(config, **kwargs)
        if spatial_size < 2:
            raise ValueError("spatial_size must be >=2")
        self.spatial_size = spatial_size
        # Replace baseline conv_block with explicit pre-pool representation.
        self.conv_block = nn.Identity()
        self.prepool = nn.Sequential(
            nn.Conv2d(self.embed_dim, 96, 3, padding=1),
            nn.BatchNorm2d(96), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 192, 3, padding=1),
            nn.BatchNorm2d(192), nn.ReLU(),
        )
        self.classifier_pool = nn.AdaptiveMaxPool2d((2, 2))
        self.spatial_pool = nn.AdaptiveAvgPool2d((spatial_size, spatial_size))
        self.spatial_selector = HORNSpatialSelector(self.n_hidden_RNN)
        self.spatial_fuse = nn.Linear(self.n_hidden + 192, self.n_hidden)

    def _encode(self, x: torch.Tensor):
        prepool = self.prepool(self.patch_embed(x))
        classification = self.classifier_pool(prepool).flatten(1)
        spatial_grid = self.spatial_pool(prepool)
        return self.layers[0](classification), {"spatial_grid": spatial_grid}

    def _attend(self, query, core, state, return_attention):
        context, spatial_weights = self.spatial_selector(
            query, state["spatial_grid"]
        )
        enriched_core = self.spatial_fuse(torch.cat([core, context], dim=1))
        attended = self.crossATT(query, enriched_core, enriched_core)
        return attended, spatial_weights if return_attention else None


# Extra P0 control (same code as variants, no modifications)
@BACKBONE_REGISTRY.register("via_rcsnn_p0_baseline")
class ViARCSNNP0Baseline(ViARCSNNBase):
    pass
