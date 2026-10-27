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

<<<<<<< HEAD
=======

>>>>>>> 0e03818 (viarcsnnlight)
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


class CrossAttention(nn.Module):
    def __init__(
<<<<<<< HEAD
            self,
            query_dim: int,
            d_model: int,
            output_dim: int,
            dropout: float = 0.1,
=======
        self,
        query_dim: int,
        d_model: int,
        output_dim: int,
        dropout: float = 0.1,
>>>>>>> 0e03818 (viarcsnnlight)
    ):
        super().__init__()
        self.d_model = d_model
        self.q_proj = nn.Linear(query_dim, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
<<<<<<< HEAD
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
=======
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
>>>>>>> 0e03818 (viarcsnnlight)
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
        return self.output_proj(attended)


class CrossAttention(nn.Module):
    def __init__(
<<<<<<< HEAD
            self,
            query_dim: int,
            key_dim: int,
            attention_dim: int,
            output_dim: int,
            dropout: float = 0.1,
=======
        self,
        query_dim: int,
        key_dim: int,
        attention_dim: int,
        output_dim: int,
        dropout: float = 0.1,
>>>>>>> 0e03818 (viarcsnnlight)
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
<<<<<<< HEAD
        q = self.q_proj(query)  # [B, D]
        k = self.k_proj(key)  # [B, D]
        v = self.v_proj(value)  # [B, D]

        q = q.unsqueeze(-1)  # [B, D, 1]
        k = k.unsqueeze(-1)  # [B, D, 1]
        v = v.unsqueeze(-1)  # [B, D, 1]
=======

        q = self.q_proj(query)  # [B, D]
        k = self.k_proj(key)    # [B, D]
        v = self.v_proj(value)  # [B, D]

        q = q.unsqueeze(-1)     # [B, D, 1]
        k = k.unsqueeze(-1)     # [B, D, 1]
        v = v.unsqueeze(-1)     # [B, D, 1]
>>>>>>> 0e03818 (viarcsnnlight)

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

<<<<<<< HEAD

@BACKBONE_REGISTRY.register("via_rcsnn_light")
class ViARCSNN_light(BaseModel):
=======
@BACKBONE_REGISTRY.register("via_rcsnn_light")
class ViARCSNN_pos(BaseModel):
>>>>>>> 0e03818 (viarcsnnlight)
    """Independent port of the earlier ViA-CRSNN implementation."""

    manages_spiking_dynamics = True

    def __init__(
<<<<<<< HEAD
            self,
            config: ModelConfig,
            image_size: int | None = None,
            patch_size: int = 16,
            patch_overlap: float = 0.7,  # 0.5
            embed_dim: int = 64,
            n_hidden: int = 1000,
            n_hidden_RNN: int = 500,
            n_steps: int = 4,  # 5,
            beta: float = 0.8,
            threshold: float = 0.5,
            cross_last: bool = True,
            all_to_all: bool = False,
            lm_spk_num: float = 0.001,
            n_output: int | None = None,
            hidden_dim: int | None = None,
            recurrent_dim: int | None = None,
            spike_regularization: float | None = None,
            recurrent_all_to_all: bool | None = None,
=======
        self,
        config: ModelConfig,
        image_size: int | None = None,
        patch_size: int = 16,
        patch_overlap: float = 0.7, # 0.5
        embed_dim: int = 64,
        n_hidden: int = 1000,
        n_hidden_RNN: int = 500,
        n_steps: int = 4, #5,
        beta: float = 0.8,
        threshold: float = 0.5,
        cross_last: bool = True,
        all_to_all: bool = False,
        lm_spk_num: float = 0.001,
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = None,
        recurrent_all_to_all: bool | None = None,
>>>>>>> 0e03818 (viarcsnnlight)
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
<<<<<<< HEAD
        # nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1),  # 128
            nn.BatchNorm2d(96),  # 128
=======
        #nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1), #128
            nn.BatchNorm2d(96),#128
>>>>>>> 0e03818 (viarcsnnlight)
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2),

<<<<<<< HEAD
            nn.Conv2d(96, 192, kernel_size=3, padding=1),  # 128. 256
            nn.BatchNorm2d(192),  # 256
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2))  # 4, 4
            # SafeAdaptiveAvgPool2d((4, 4)),
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),  # 256 * 4 *4
=======
            nn.Conv2d(96, 192, kernel_size=3, padding=1),#128. 256
            nn.BatchNorm2d(192), #256
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2)) #4, 4
            #SafeAdaptiveAvgPool2d((4, 4)),
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),#256 * 4 *4 
>>>>>>> 0e03818 (viarcsnnlight)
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
<<<<<<< HEAD

=======
            
>>>>>>> 0e03818 (viarcsnnlight)
            output_dim=attention_output_dim,
        )"""
        self.crossATT = CrossAttention(
            query_dim=n_hidden_RNN,  # 500
            key_dim=n_hidden,  # 1000
<<<<<<< HEAD
            attention_dim=256,  # 128
=======
            attention_dim=256, # 128
>>>>>>> 0e03818 (viarcsnnlight)
            output_dim=attention_output_dim,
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
<<<<<<< HEAD
            self,
            x: torch.Tensor,
=======
        self,
        x: torch.Tensor,
>>>>>>> 0e03818 (viarcsnnlight)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected input with shape [B, C, H, W], got {tuple(x.shape)}.")

        x = self.patch_embed(x)
<<<<<<< HEAD
        x = self.conv_block(x)  # .flatten(1)
        x = x  # + self.pos_embed
        x = x.flatten(1)

        # temporal_input = x.unsqueeze(0).expand(self.n_steps, -1, -1)

=======
        x = self.conv_block(x) #.flatten(1)
        x = x #+ self.pos_embed
        x = x.flatten(1)

        #temporal_input = x.unsqueeze(0).expand(self.n_steps, -1, -1)

        
>>>>>>> 0e03818 (viarcsnnlight)
        output_spikes = []
        mean_spikes = x.new_zeros(())
        reg_loss = x.new_zeros(())
        previous_activity = None

<<<<<<< HEAD
        shared_current = self.layers[0](x)
=======
        shared_current=self.layers[0](x)
>>>>>>> 0e03818 (viarcsnnlight)

        utils.reset(self)

        for step in range(self.n_steps):
<<<<<<< HEAD
            # x_t = temporal_input[step]
            # mean_spikes = mean_spikes + x_t.mean()
            # shared_features =self.layers[1](self.layers[0](x_t))
=======
            #x_t = temporal_input[step]
            #mean_spikes = mean_spikes + x_t.mean()
            #shared_features =self.layers[1](self.layers[0](x_t))
>>>>>>> 0e03818 (viarcsnnlight)
            shared_features = self.layers[1](shared_current)

            # The original network advances this shared LIF once for CoreSNN
            # and a second time for the HORN input at every simulation step.
<<<<<<< HEAD
            # core_first = self.layers[1](shared_features)
=======
            #core_first = self.layers[1](shared_features)
>>>>>>> 0e03818 (viarcsnnlight)
            core_second = self.layers[3](self.layers[2](shared_features))
            core_third = self.layers[6](
                self.layers[5](self.layers[4](core_second))
            )
            mean_spikes = (
<<<<<<< HEAD
                    mean_spikes

                    + core_second.mean()
                    + core_third.mean()
            )

            # horn_shared = self.layers[1](shared_features)
            horn_spikes, _ = self.Rleaky_1(self.fcR(shared_features))
            mean_spikes = (
                    mean_spikes
                    + shared_features.mean()
                    + horn_spikes.mean()
=======
                mean_spikes

                + core_second.mean()
                + core_third.mean()
            )

            #horn_shared = self.layers[1](shared_features)
            horn_spikes, _ = self.Rleaky_1(self.fcR(shared_features))
            mean_spikes = (
                mean_spikes
                + shared_features.mean()
                + horn_spikes.mean()
>>>>>>> 0e03818 (viarcsnnlight)
            )

            attended = self.crossATT(
                query=horn_spikes,
                key=core_third,
                value=core_third,
            ).squeeze(1)

            output_spike, _ = self.Leaky_out(attended)
            mean_spikes = mean_spikes + output_spike.mean()
            output_spikes.append(output_spike)

            reg_loss = reg_loss + self.lm_spN * mean_spikes
            if previous_activity is not None:
                reg_loss = reg_loss + self.lm_spN * torch.abs(
                    mean_spikes - previous_activity
                )
            previous_activity = mean_spikes

        firing_rate = torch.stack(output_spikes, dim=0).mean(dim=0)
        reg_loss = reg_loss / self.n_steps
        average_activity = mean_spikes / (7 * self.n_steps)
        return firing_rate, reg_loss, average_activity
