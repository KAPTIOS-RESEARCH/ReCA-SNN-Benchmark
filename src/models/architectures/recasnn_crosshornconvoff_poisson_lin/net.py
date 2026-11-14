from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import utils

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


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

        q = self.q_proj(query)
        k = self.k_proj(key)    # [B, D]
        v = self.v_proj(value)  # [B, D]

        q = q.unsqueeze(-1)     # [B, D, 1]
        k = k.unsqueeze(-1)     # [B, D, 1]
        v = v.unsqueeze(-1)     # [B, D, 1]

        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) / 1 # (self.attention_dim ** 0.5)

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

@BACKBONE_REGISTRY.register("recasnn_crosshornconvoff_poisson_lin")
class ViARCSNN_HornOptionalNoConv(BaseModel):
    """Optional HORN + cross-attention versus parameter-matched MLP readout."""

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
        n_steps: int = 4,
        beta: float = 0.8,
        threshold: float = 0.5,
        cross_last: bool = True,
        all_to_all: bool = True,
        lm_spk_num: float = 0.001, #0.01
        n_output: int | None = None,
        hidden_dim: int | None = None,
        recurrent_dim: int | None = None,
        spike_regularization: float | None = 0.001,
        recurrent_all_to_all: bool | None = True,
        horn_enabled: bool = False,
        poisson_encoding: bool = True,
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("recasnn_crosshornconvoff supports only 2-D inputs.")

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
        self.horn_enabled = horn_enabled
        self.poisson_encoding = poisson_encoding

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

        # Remove convolutional block; retain compact spatial pooling.
        self.patch_pool = nn.AdaptiveMaxPool2d((2, 2))
        #patch_features = self.num_patches * embed_dim

    
        self.layers = nn.Sequential(
            #nn.Linear(patch_features, 1000),
            nn.Linear(embed_dim * 2 * 2, 1000), 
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

        # Instantiate ONLY the active branch: inactive parameters are not counted.
        # HORN-ON keeps the original recurrent query and cross-attention.
        if self.horn_enabled:
            self.fcR = nn.Linear(1000, n_hidden_RNN)
            self.Rleaky_1 = snn.RLeaky(
                beta=beta,
                linear_features=n_hidden_RNN if all_to_all else None,
                output=True,
                learn_threshold=False,
                learn_beta=False,
                all_to_all=all_to_all,
            )
            self.crossATT = CrossAttention(
                query_dim=n_hidden_RNN,
                key_dim=n_hidden,
                attention_dim=256,
                output_dim=self.n_output,
            )
        else:
            # NO HORN, NO cross-attention, NO query projection.
            # Default: 1000 -> 1024 -> 358 -> C.
            # Approximately matches the trainable parameters of
            # fcR + all-to-all RLeaky + CrossAttention when
            # n_hidden_RNN=500, n_hidden=1000, attention_dim=256.
            # For C=11: ON = 1,394,595; OFF = 1,395,923 (delta 0.095%).
            self.mlp_readout = nn.Sequential(
                nn.Linear(n_hidden, 1024),
                snn.Leaky(
                    beta=beta,
                    threshold=threshold,
                    init_hidden=True,
                    output=False,
                    learn_threshold=False,
                    learn_beta=False,
                ),
                nn.Linear(1024, 358),
                snn.Leaky(
                    beta=beta,
                    threshold=threshold,
                    init_hidden=True,
                    output=False,
                    learn_threshold=False,
                    learn_beta=False,
                ),
                nn.Linear(358, self.n_output),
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

        utils.reset(self)
        if x.ndim != 4:
            raise ValueError(
                f"Expected input with shape [B, C, H, W], "
                f"got {tuple(x.shape)}."
            )   


        # Poisson rate encoding is applied to the raw image at every timestep.
        # Expected input intensities are in [0, 1]. A Bernoulli draw gives
        # one binary spike per pixel and timestep, without differentiating
        # through the random sampling operation. The patch embedding and
        # first Linear remain trainable because they follow the sampler.
        
        if self.poisson_encoding:
            print(
                "Poisson input:",
                "min =", x.min().item(),
                "max =", x.max().item(),
                "shape =", x.shape
            )
            if not torch.is_floating_point(x):
                x = x.float()
            if torch.any((x < 0) | (x > 1)):
                raise ValueError(
                    "Poisson encoding requires image intensities in [0, 1]. "
                    "Remove input normalization or rescale appropriately."
                )

        # Initialization
        output_mems = []
        total_activity = x.new_zeros(())
        activity_loss = x.new_zeros(())
        temporal_loss = x.new_zeros(())
        previous_activity = None

        for step in range(self.n_steps):
            if self.poisson_encoding:
                input_t = (torch.rand_like(x) < x).to(dtype=x.dtype)
            else:
                input_t = x

            # Patch embedding is re-evaluated at each timestep because
            # the Poisson input changes from step to step.
            patch_t = self.patch_embed(input_t)
            patch_t = self.patch_pool(patch_t)
            patch_t = patch_t.flatten(1)
            shared_current = self.layers[0](patch_t)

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

            if self.horn_enabled:
                # Original recurrent HORN query and cross-attention.
                horn_spikes, _ = self.Rleaky_1(self.fcR(shared_features))
                attended = self.crossATT(
                    query=horn_spikes,
                    key=core_third,
                    value=core_third,
                )
            else:
                # Direct feedforward classification from the Core-SNN.
                # Neither HORN nor attention is executed.
                # HORN OFF: Spiking MLP
                mlp_spk1 = self.mlp_readout[1](
                    self.mlp_readout[0](core_third)
                )

                mlp_spk2 = self.mlp_readout[3](
                    self.mlp_readout[2](mlp_spk1)
                )

                attended = self.mlp_readout[4](mlp_spk2)

            # Output spiking layer
            output_spike, output_mem = self.Leaky_out(attended)
            output_mems.append(output_mem)

            # ------------------------------------------
            # SPIKING ACTIVITY
            # ------------------------------------------

            current_spikes = [
                shared_features,
                core_second,
                core_third,
                output_spike,
            ]

            if self.horn_enabled:
                current_spikes.append(horn_spikes)
            else:
                current_spikes.extend([
                    mlp_spk1,
                    mlp_spk2,
                ])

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
                temporal_loss += 0.00001 * torch.abs(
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

        membran_potential = torch.stack(
            output_mems, dim=0
        ).mean(dim=0)

        return membran_potential, reg_loss, average_activity
    



