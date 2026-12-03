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


#The old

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


"""attention = self.dropout(attention)

        attended = torch.matmul(
            attention,
            v,
        ).squeeze(-1)

# Output spikes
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

    def forward(self, query, key, value, *, return_attention: bool = False):
        q = self.q_proj(query)  # [B, D]
        k = self.k_proj(key)  # [B, D]
        v = self.v_proj(value)  # [B, D]

        q = q.unsqueeze(-1)  # [B, D, 1]
        k = k.unsqueeze(-1)  # [B, D, 1]
        v = v.unsqueeze(-1)  # [B, D, 1]

        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) / (self.attention_dim ** 0.5)


        
        # Keep normalized probabilities BEFORE dropout for valid entropy measurements.
        attention_probs = F.softmax(scores, dim=-1)  # [B, D, D]
        attention_used = self.dropout(attention_probs)

        output = torch.matmul(attention_used, v).squeeze(-1)



        if return_attention:
            return self.output_proj(output), attention_probs

        return self.output_proj(output)


@BACKBONE_REGISTRY.register("via_rcsnn_light")
class ViARCSNN_pos(BaseModel):
    #Independent port of the earlier ViA-CRSNN implementation.
@BACKBONE_REGISTRY.register("recasnn_analysis")
class RECASNN_analysis(BaseModel):

    manages_spiking_dynamics = True

    def __init__(
            self,
            config: ModelConfig,
            image_size: int | None = None,
            patch_size: int = 16,
            patch_overlap: float = 0.7,  # 0.5
            embed_dim: int = 64,
            n_hidden: int = 1000,
            n_hidden_RNN: int = 500,
            n_steps: int = 5,
            beta: float = 0.8,
            threshold: float = 0.5,
            cross_last: bool = True,
            all_to_all: bool = False,
            lm_spk_num: float = 0.01,  # 0.01
            n_output: int | None = None,
            hidden_dim: int | None = None,
            recurrent_dim: int | None = None,
            spike_regularization: float | None = None,
            recurrent_all_to_all: bool | None = None,
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("RECASNN_analysis supports only 2-D inputs.")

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
  
        # nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1),  # 128
            nn.BatchNorm2d(96),  # 128
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(96, 192, kernel_size=3, padding=1),  # 128. 256
            nn.BatchNorm2d(192),  # 256
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2))  # 4, 4
            # SafeAdaptiveAvgPool2d((4, 4)),
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),  # 256 * 4 *4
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

        self.fcR = nn.Linear(1000, n_hidden_RNN)
        self.Rleaky_1 = snn.RLeaky(
            beta=beta,
            linear_features=n_hidden_RNN if all_to_all else None,
            output=True,
            learn_threshold=False,
            learn_beta=False,
            all_to_all=all_to_all,
        )

        attention_output_dim = config.out_channels if cross_last else n_hidden
        
        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,  # 500
            key_dim=n_hidden,  # 1000
            attention_dim=256,  # 128
            output_dim= self.n_output,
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
            x: torch.Tensor, return_trace: bool = True, disable_horn=False): #-> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        self.disable_horn = disable_horn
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
        attention_trace = [] if return_trace else None

        total_activity = x.new_zeros(())
        activity_loss = x.new_zeros(())
        temporal_loss = x.new_zeros(())

        previous_activity = None

        shared_current = self.layers[0](x)

        utils.reset(self)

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

            # Recurrent HORN layer
            horn_spikes, _ = self.Rleaky_1(
                self.fcR(shared_features)
            )

            # Cross-attention
       
            horn_query = (
                torch.zeros_like(horn_spikes)
                if self.disable_horn
                else horn_spikes
            )

            if return_trace:

                attended, attention_probs = self.crossATT(
                    query=horn_query, #horn_spikes,
                    key=core_third,
                    value=core_third,
                    return_attention=True,
                )

                attention_trace.append(attention_probs)
            else:
                attended = self.crossATT(
                    query=horn_spikes,
                    key=core_third,
                    value=core_third,
                )
            attended = attended.squeeze(1)

            # Output spiking layer
            output_spike, _ = self.Leaky_out(attended)
            output_spikes.append(output_spike)

            # ------------------------------------------
            # SPIKING ACTIVITY
            # ------------------------------------------

            current_spikes = [
                shared_features,
                core_second,
                core_third,
                horn_spikes,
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
        spike_trace = torch.stack(
            output_spikes, dim=0
        )
        firing_rate = spike_trace.mean(dim=0)

        if return_trace:
            return firing_rate, reg_loss, average_activity, {
                "attention": torch.stack(attention_trace, dim=0),  # [T, B, D, D]
                "output_spikes": spike_trace,  # [T, B, C]
            }

        return firing_rate, reg_loss, average_activity"""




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

    def forward(self, query, key, value, *, return_attention: bool = False):
        q = self.q_proj(query).unsqueeze(-1)  # [B, D, 1]
        k = self.k_proj(key).unsqueeze(-1)
        v = self.v_proj(value).unsqueeze(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.attention_dim ** 0.5)
        attention_probs = F.softmax(scores, dim=-1)  # probabilities before dropout
        attention_used = self.dropout(attention_probs)
        attended = torch.matmul(attention_used, v).squeeze(-1)
        output = self.output_proj(attended)
        if return_attention:
            return output, attention_probs
        return output


@BACKBONE_REGISTRY.register("recasnn_analysis")
class RECASNN_analysis(BaseModel):
    """Independent port of the earlier RECASNN implementation."""

    manages_spiking_dynamics = True

    def __init__(
            self,
            config: ModelConfig,
            image_size: int | None = None,
            patch_size: int = 16,
            patch_overlap: float = 0.7,  # 0.5
            embed_dim: int = 64,
            n_hidden: int = 1000,
            n_hidden_RNN: int = 500,
            n_steps: int = 5,
            beta: float = 0.8,
            threshold: float = 0.5,
            cross_last: bool = True,
            all_to_all: bool = False,
            lm_spk_num: float = 0.01,  # 0.01
            n_output: int | None = None,
            hidden_dim: int | None = None,
            recurrent_dim: int | None = None,
            spike_regularization: float | None = None,
            recurrent_all_to_all: bool | None = None,
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("RECASNN_analysis supports only 2-D inputs.")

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
        self.disable_horn = False  # default: HORN enabled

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
        # nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1),  # 128
            nn.BatchNorm2d(96),  # 128
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(96, 192, kernel_size=3, padding=1),  # 128. 256
            nn.BatchNorm2d(192),  # 256
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2))  # 4, 4
            # SafeAdaptiveAvgPool2d((4, 4)),
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),  # 256 * 4 *4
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

        self.fcR = nn.Linear(1000, n_hidden_RNN)
        self.Rleaky_1 = snn.RLeaky(
            beta=beta,
            linear_features=n_hidden_RNN if all_to_all else None,
            output=True,
            learn_threshold=False,
            learn_beta=False,
            all_to_all=all_to_all,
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
            attention_dim=256,  # 128
            output_dim=self.n_output,  # attention_output_dim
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
            return_trace: bool = False,
            disable_horn: bool | None = None,
    ):
        """Return mean membrane potential, regularization, activity and optional trace.

        disable_horn=None uses self.disable_horn; True replaces only the
        cross-attention query with zero, leaving the recurrent state dynamics intact.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W], got {tuple(x.shape)}")
        disable = self.disable_horn if disable_horn is None else bool(disable_horn)

        x = self.patch_embed(x)
        x = self.conv_block(x)
        x = x.flatten(1)
        shared_current = self.layers[0](x)
        utils.reset(self)

        output_spikes = []
        output_mems = []
        attention_trace = [] if return_trace else None
        horn_trace = [] if return_trace else None
        query_trace = [] if return_trace else None

        total_activity = x.new_zeros(())
        activity_loss = x.new_zeros(())
        temporal_loss = x.new_zeros(())
        previous_activity = None

        for step in range(self.n_steps):
            shared_features = self.layers[1](shared_current)
            core_second = self.layers[3](self.layers[2](shared_features))
            core_third = self.layers[6](self.layers[5](self.layers[4](core_second)))

            horn_spikes, _ = self.Rleaky_1(self.fcR(shared_features))
            #horn_query = torch.zeros_like(horn_spikes) if disable else horn_spikes


            horn_query = (
                F.normalize(torch.randn_like(horn_spikes), p=2, dim=-1)
                * torch.linalg.vector_norm(horn_spikes, ord=2, dim=-1, keepdim=True)
                if disable
                else horn_spikes
            )

            if return_trace:
                attended, attention_probs = self.crossATT(
                    query=horn_query,
                    key=core_third,
                    value=core_third,
                    return_attention=True,
                )
                attention_trace.append(attention_probs)
                horn_trace.append(horn_spikes)
                query_trace.append(horn_query)
            else:
                attended = self.crossATT(
                    query=horn_query,
                    key=core_third,
                    value=core_third,
                )

            output_spike, output_mem = self.Leaky_out(attended.squeeze(1))
            output_spikes.append(output_spike)
            output_mems.append(output_mem)

            current_spikes = [shared_features, core_second, core_third,
                              horn_spikes, output_spike]
            activity_t = (sum(spk.sum() for spk in current_spikes)
                          / sum(spk.numel() for spk in current_spikes))
            total_activity += activity_t
            activity_loss += activity_t
            if previous_activity is not None:
                temporal_loss += torch.abs(activity_t - previous_activity)
            previous_activity = activity_t

        average_activity = total_activity / self.n_steps
        activity_loss = activity_loss / self.n_steps
        if self.n_steps > 1:
            temporal_loss = temporal_loss / (self.n_steps - 1)
        reg_loss = self.lm_spN * (activity_loss + temporal_loss)

        spike_trace = torch.stack(output_spikes, dim=0)  # [T, B, C]
        membrane_trace = torch.stack(output_mems, dim=0)  # [T, B, C]
        membrane_potential = membrane_trace.mean(dim=0)  # model's original readout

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
