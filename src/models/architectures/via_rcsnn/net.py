from __future__ import annotations

from typing import Sequence
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional
import snntorch as snn
from snntorch import utils

# Adjust these imports to your repository
# from ...base import BaseModel
# from ...config import ModelConfig
# from ...registry import BLOCK_REGISTRY, POOL_REGISTRY
# from ...layers import LayerProvider
# from ...utils import init_weights


class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        d_model: int,
        out_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model

        self.q_proj = nn.Linear(query_dim, d_model)
        self.k_proj = nn.Linear(key_dim, d_model)
        self.v_proj = nn.Linear(key_dim, d_model)

        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(d_model, out_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # Treat each feature vector as one token.
        q = q.unsqueeze(1)   # (B, 1, D)
        k = k.unsqueeze(1)   # (B, 1, D)
        v = v.unsqueeze(1)   # (B, 1, D)

        attn_scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        ) / (self.d_model ** 0.5)

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        x = torch.matmul(attn_probs, v)
        x = self.output_proj(x)

        return x.squeeze(1)

@BACKBONE_REGISTRY.register("via_rcsnn")
class ViARCSNN(BaseModel):
    """
    Vision-Attention Convolutional Recurrent Spiking Neural Network.

    Architecture:
        patch embedding
            -> convolutional feature extractor
            -> CoreSNN
              \
               -> cross-attention -> output LIF
              /
            -> recurrent HORN

    Parameters
    ----------
    config:
        Repository-wide ModelConfig.

    image_size:
        Input image resolution.

    patch_size:
        Spatial size of patch-embedding kernel.

    patch_overlap:
        Fractional overlap between adjacent patches.

    embed_dim:
        Number of patch embedding channels.

    hidden_dim:
        Hidden dimension of the feedforward CoreSNN.

    recurrent_dim:
        Hidden dimension of the recurrent HORN branch.

    n_steps:
        Number of SNN simulation steps.

    beta:
        LIF membrane decay.

    threshold:
        LIF firing threshold.

    spike_regularization:
        Coefficient applied to activity regularization.
    """

    manages_spiking_dynamics = True

    def __init__(
        self,
        config: ModelConfig,
        image_size: int = 224,
        patch_size: int = 16,
        patch_overlap: float = 0.7,
        embed_dim: int = 64,
        hidden_dim: int = 500,
        recurrent_dim: int = 500,
        n_steps: int = 5,
        beta: float = 0.95,
        threshold: float = 0.5,
        spike_regularization: float = 1e-3,
        recurrent_all_to_all: bool = False,
    ):
        super().__init__(config.checkpoint_path)

        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.hidden_dim = hidden_dim
        self.recurrent_dim = recurrent_dim

        self.n_steps = n_steps
        self.beta = beta
        self.threshold = threshold

        self.spike_regularization = spike_regularization

        self.num_classes = config.out_channels

        # ------------------------------------------------------------------
        # Patch embedding
        # ------------------------------------------------------------------

        stride = max(
            1,
            int(patch_size * (1.0 - patch_overlap)),
        )

        self.patch_embedding = LayerProvider.get_backend_class(
            config,
            "Conv2d",
        )(
            config.in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
        )

        # ------------------------------------------------------------------
        # Convolutional feature extractor
        # ------------------------------------------------------------------

        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")

        self.feature_extractor = nn.Sequential(
            conv_norm_act(
                config,
                embed_dim,
                128,
                kernel_size=3,
                stride=1,
            ),
            conv_norm_act(
                config,
                128,
                256,
                kernel_size=3,
                stride=1,
            ),
            POOL_REGISTRY.get("adaptive_avg_pooling")(
                config,
                4,
            ),
        )

        feature_dim = 256 * 4 * 4

        # ------------------------------------------------------------------
        # Core SNN
        # ------------------------------------------------------------------

        Linear = LayerProvider.get_backend_class(config, "Linear")

        self.core_fc1 = Linear(
            feature_dim,
            1000,
        )

        self.core_lif1 = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=True,
            output=False,
            learn_threshold=False,
            learn_beta=False,
        )

        self.core_fc2 = Linear(
            1000,
            hidden_dim,
        )

        self.core_lif2 = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=True,
            output=False,
            learn_threshold=False,
            learn_beta=False,
        )

        self.core_dropout = nn.Dropout(0.3)

        self.core_fc3 = Linear(
            hidden_dim,
            hidden_dim,
        )

        self.core_lif3 = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=True,
            output=False,
            learn_threshold=False,
            learn_beta=False,
        )

        # ------------------------------------------------------------------
        # HORN
        # ------------------------------------------------------------------

        self.horn_fc = Linear(
            1000,
            recurrent_dim,
        )

        self.horn_lif = snn.RLeaky(
            beta=beta,
            linear_features=(
                recurrent_dim
                if recurrent_all_to_all
                else None
            ),
            output=True,
            learn_threshold=False,
            learn_beta=False,
            all_to_all=recurrent_all_to_all,
        )

        # ------------------------------------------------------------------
        # Cross attention
        # ------------------------------------------------------------------

        self.cross_attention = CrossAttention(
            query_dim=recurrent_dim,
            key_dim=hidden_dim,
            d_model=hidden_dim,
            out_dim=self.num_classes,
            dropout=0.1,
        )

        # ------------------------------------------------------------------
        # Output neuron
        # ------------------------------------------------------------------

        self.output_lif = snn.Leaky(
            beta=beta,
            threshold=threshold,
            init_hidden=False, #True
            output=True,
            learn_threshold=False,
            learn_beta=False,
        )

        self.apply(init_weights)

    # ----------------------------------------------------------------------
    # Feature encoding
    # ----------------------------------------------------------------------

    def encode(self, x: torch.Tensor) -> torch.Tensor:

        x = self.patch_embedding(x)
        x = self.feature_extractor(x)
        x = torch.flatten(x, 1)

        return x

    # ----------------------------------------------------------------------
    # One SNN timestep
    # ----------------------------------------------------------------------

    def _core_forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Shared first CoreSNN layer
        core_1 = self.core_fc1(x)
        core_1 = self.core_lif1(core_1)

        if isinstance(core_1, tuple):
            core_1 = core_1[0]

        # Feedforward CoreSNN branch
        core = self.core_fc2(core_1)
        core = self.core_lif2(core)

        if isinstance(core, tuple):
            core = core[0]

        core = self.core_dropout(core)

        core = self.core_fc3(core)
        core = self.core_lif3(core)

        if isinstance(core, tuple):
            core = core[0]

        return core_1, core

    # ----------------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
    ):

        # --------------------------------------------------------------
        # Image encoding
        # --------------------------------------------------------------

        x = self.encode(x)

        # Direct temporal encoding:
        # same feature vector at every simulation step
        x = x.unsqueeze(0).expand(
            self.n_steps,
            -1,
            -1,
        )

        # --------------------------------------------------------------
        # Reset SNN state
        # --------------------------------------------------------------

        functional.reset_net(self)
        utils.reset(self)

        horn_spk, horn_mem = self.horn_lif.init_rleaky()
        output_mem = self.output_lif.init_leaky()

        output_spikes = []

        activity_sum = torch.zeros(
            (),
            device=x.device,
            dtype=x.dtype,
        )

        previous_activity = None
        reg_loss = torch.zeros_like(activity_sum)

        # --------------------------------------------------------------
        # Temporal simulation
        # --------------------------------------------------------------

        for step in range(self.n_steps):

            x_t = x[step]

            # ----------------------------------------------------------
            # CoreSNN
            # ----------------------------------------------------------

            shared_spikes, core_spikes = self._core_forward(x_t)

            # ----------------------------------------------------------
            # HORN
            # ----------------------------------------------------------

            horn_input = self.horn_fc(shared_spikes)

            horn_spk, horn_mem = self.horn_lif(
                horn_input,
                horn_spk,
                horn_mem,
            )

            if isinstance(horn_spk, tuple):
                horn_spk = horn_spk[0]

            # ----------------------------------------------------------
            # Cross attention
            # ----------------------------------------------------------

            attended = self.cross_attention(
                query=horn_spk,
                key=core_spikes,
                value=core_spikes,
            )

            # ----------------------------------------------------------
            # Output LIF
            # ----------------------------------------------------------

            output_spk, output_mem = self.output_lif(
                attended,
                output_mem,
            )

            output_spikes.append(output_spk)

            # ----------------------------------------------------------
            # Activity regularization
            # ----------------------------------------------------------

            activity = (
                shared_spikes.mean()
                + core_spikes.mean()
                + horn_spk.mean()
                + output_spk.mean()
            )

            activity_sum = activity_sum + activity

            reg_loss = (
                reg_loss
                + self.spike_regularization * activity
            )

            if previous_activity is not None:
                reg_loss = (
                    reg_loss
                    + self.spike_regularization
                    * torch.abs(
                        activity - previous_activity
                    )
                )

            previous_activity = activity

        # --------------------------------------------------------------
        # Temporal aggregation
        # --------------------------------------------------------------

        spike_record = torch.stack(
            output_spikes,
            dim=0,
        )

        firing_rate = spike_record.mean(dim=0)

        reg_loss = reg_loss / self.n_steps
        avg_activity = activity_sum / self.n_steps

        return firing_rate, reg_loss, avg_activity