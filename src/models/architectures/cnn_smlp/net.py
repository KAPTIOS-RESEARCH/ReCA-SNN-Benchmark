"""Import this module to register the CNN_SMLP backbone."""
from __future__ import annotations

import snntorch as snn
import torch
from snntorch import utils
from torch import nn

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import DimensionType, ModelConfig


@BACKBONE_REGISTRY.register("recasnn_crsshornoff2")
@BACKBONE_REGISTRY.register("cnn_smlp")

class CNN_SMLP(BaseModel):
    """Core SNN with a weight-shared two-linear-layer spiking readout."""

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
        n_steps: int = 5,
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
    ):
        super().__init__(config.checkpoint_path)
        if config.dimensions != DimensionType.TWO_D:
            raise ValueError("CNN_SMLP supports only 2-D inputs.")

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
        self.conv_block = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 2))
        )

        self.layers = nn.Sequential(
            nn.Linear(192 * 2 * 2, 1000),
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

        # Count the baseline fcR, RLeaky recurrence, Q/K/V and output projections.
        # snnTorch's default one-to-one RLeaky uses one shared trainable scalar.
        attention_dim = 256
        recurrent_params = n_hidden_RNN * (n_hidden_RNN + 1) if all_to_all else 1
        self.reference_readout_params = (
            (1000 + 1) * n_hidden_RNN
            + recurrent_params
            + (n_hidden_RNN + 1) * attention_dim
            + 2 * (n_hidden + 1) * attention_dim
            + (attention_dim + 1) * self.n_output
        )
        # Two biased linear layers have W * (n_hidden + 1 + n_output) + n_output
        # trainable parameters. Choose the nearest realizable integer width.
        self.readout_width = max(1, round(
            (self.reference_readout_params - self.n_output)
            / (n_hidden + 1 + self.n_output)
        ))
        self.readout_in = nn.Linear(n_hidden, self.readout_width)
        self.readout_lif = snn.Leaky(
            beta=beta, threshold=threshold, init_hidden=True,
            learn_threshold=False, learn_beta=False,
        )
        self.readout_dropout = nn.Dropout(0.1)
        self.readout_out = nn.Linear(self.readout_width, self.n_output)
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
        output_mems = []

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

            readout_spikes = self.readout_lif(self.readout_in(core_third))
            output_current = self.readout_out(self.readout_dropout(readout_spikes))
            output_spike, output_mem = self.Leaky_out(output_current)
            output_mems.append(output_mem)

            # ------------------------------------------
            # SPIKING ACTIVITY
            # ------------------------------------------

            current_spikes = [
                shared_features,
                core_second,
                core_third,
                readout_spikes,
                output_spike
            ]

            # Mean activity weighted by neuron count
            activity_t = (
                sum(spk.sum() for spk in current_spikes)
                / sum(spk.numel() for spk in current_spikes)
            )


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

        average_activity = activity_loss / self.n_steps
        if self.n_steps > 1:
            temporal_loss = temporal_loss / (self.n_steps - 1)
        reg_loss = self.lm_spN * (average_activity + temporal_loss)

        mean_output_membrane = torch.stack(output_mems).mean(dim=0)
        return mean_output_membrane, reg_loss, average_activity
