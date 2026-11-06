"""ViA-RCSNN P9: recurrent HORN-guided spatial + channel feedback on P6.

Drop this file into src/models/architectures/ next to
via_rcsnn_common.py and via_rcsnn_p6_multiscale_spatial.py. Then import this
module in architectures/__init__.py AFTER the P6 import.

For fair controls:
  forward(x)                     -> learned HORN top-down feedback
  forward(x, disable_feedback=True) -> P6 visual pathway; HORN attention remains
  forward(x, disable_horn=True)  -> both HORN attention query and feedback disabled
  forward(x, disable_attention_query=True) -> feedback only, no HORN query

Standard repo return: (mean_membrane_logits, regularization, spike_activity)
Optional return_trace=True adds original trace keys plus HORN gate diagnostics.

The P6 CNN, patching, CoreSNN, HORN recurrent cell and output readout are kept.
No residual connection or token-entropy loss is used.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from snntorch import utils

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p6_multiscale_spatial.net import ViARCSNNP6MultiScaleSpatial


@BACKBONE_REGISTRY.register("via_rcsnn_p9_horn_topdown_feedback")
class ViARCSNNP9HORNTopDownFeedback(ViARCSNNP6MultiScaleSpatial):
    """P6 with one-step delayed HORN-controlled spatial/channel multiplicative gates.

    At t=1, the feature map is unchanged. At t>1, HORN's previous membrane
    state produces channel and spatial logits, broadcast and combined into
    a [B,64,4,4] gate 2*sigmoid(channel + spatial).

    Both heads have zero-initialized weights/biases: gate=1 on initialization,
    including for non-zero HORN states. The weights learn end-to-end through
    the classification objective; the HORN state receives a temporal gradient.

    HORN continues to supply the query for the original cross-attention at
    each step. P6 produces the shared visual grid only once per image, so
    CNN computation is not repeated across simulation steps.
    """

    def __init__(
        self,
        config,
        feedback_strength: float = 1.0,
        feedback_use_membrane: bool = True,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        if not 0.0 <= feedback_strength <= 1.0:
            raise ValueError("feedback_strength must be in [0,1]")
        self.feedback_strength = feedback_strength
        self.feedback_use_membrane = feedback_use_membrane

        self.feedback_channels = 64
        self.feedback_spatial_size = 4
        self.horn_channel_gate = nn.Linear(self.n_hidden_RNN, 64)
        self.horn_spatial_gate = nn.Linear(self.n_hidden_RNN, 16)
        nn.init.zeros_(self.horn_channel_gate.weight)
        nn.init.zeros_(self.horn_channel_gate.bias)
        nn.init.zeros_(self.horn_spatial_gate.weight)
        nn.init.zeros_(self.horn_spatial_gate.bias)

    def _make_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """Exact same P6 front-end: returns [B,64,4,4]."""
        coarse = self.coarse_front(self.patch_embed(x))
        detail = self.detail_front(x)
        detail = F.adaptive_avg_pool2d(detail, coarse.shape[-2:])
        spatial_features = self.spatial_fusion(torch.cat((coarse, detail), dim=1))
        if spatial_features.shape[-3:] != (64, 4, 4):
            raise RuntimeError("P9 expects P6 spatial_fusion output [B,64,4,4]")
        return spatial_features

    def _feedback_gate(self, horn_state: torch.Tensor):
        """Returns full, channel, spatial gates; all start as ones."""
        batch = horn_state.shape[0]
        channel_logits = self.horn_channel_gate(horn_state).reshape(batch, 64, 1, 1)
        spatial_logits = self.horn_spatial_gate(horn_state).reshape(batch, 1, 4, 4)
        # Center at 1: no modulation at t=1 or at initial weights.
        full = 1.0 + self.feedback_strength * torch.tanh(channel_logits + spatial_logits)
        channel = 1.0 + self.feedback_strength * torch.tanh(channel_logits)
        spatial = 1.0 + self.feedback_strength * torch.tanh(spatial_logits)
        return full, channel.flatten(1), spatial.squeeze(1)

    def forward(
        self,
        x: torch.Tensor,
        return_trace: bool = False,
        disable_horn: bool | None = None,
        targets: torch.Tensor | None = None,
        disable_feedback: bool = False,
        disable_attention_query: bool = False,
    ):
        if x.ndim != 4:
            raise ValueError(f"Expected input [B,C,H,W], got {tuple(x.shape)}")
        disable_all = self.disable_horn if disable_horn is None else bool(disable_horn)
        no_feedback = disable_all or disable_feedback or self.feedback_strength == 0.0
        no_query = disable_all or disable_attention_query

        features = self._make_spatial_features(x)
        utils.reset(self)
        output_spikes, output_mems = [], []
        attention_trace, horn_trace, query_trace = [], [], []
        gate_trace, spatial_trace, channel_trace = [], [], []
        total_activity = features.new_zeros(())
        activity_loss = features.new_zeros(())
        temporal_loss = features.new_zeros(())
        previous_activity = None
        previous_horn_state = None

        for step in range(self.n_steps):
            if step == 0 or no_feedback:
                gate = None
            else:
                gate, channel_gate, spatial_gate = self._feedback_gate(previous_horn_state)

            # The CNN is run once; only the compact 1024->1000 dense projection
            # and the spiking layers run again for each simulation timestep.
            if gate is None:
                shared_current = self.layers[0](features.flatten(1))
            else:
                shared_current = self.layers[0]((features * gate).flatten(1))
            first = self.layers[1](shared_current)
            second = self.layers[3](self.layers[2](first))
            third = self.layers[6](self.layers[5](self.layers[4](second)))

            horn_spikes, horn_mem = self._horn_step(first, {})
            horn_state = horn_mem if self.feedback_use_membrane else horn_spikes
            previous_horn_state = horn_state
            raw_query = self._query(horn_spikes, horn_mem, {})
            query = torch.zeros_like(raw_query) if no_query else raw_query

            attended, attn = self._attend(query, third, {}, return_trace)
            output_spike, output_mem = self.Leaky_out(attended)
            output_spikes.append(output_spike)
            output_mems.append(output_mem)

            if return_trace:
                attention_trace.append(attn)
                horn_trace.append(horn_spikes)
                query_trace.append(query)
                if gate is None:
                    gate_trace.append(torch.ones_like(features))
                    channel_trace.append(features.new_ones((x.shape[0], 64)))
                    spatial_trace.append(features.new_ones((x.shape[0], 4, 4)))
                else:
                    gate_trace.append(gate)
                    channel_trace.append(channel_gate)
                    spatial_trace.append(spatial_gate)

            spike_tensors = (first, second, third, horn_spikes, output_spike)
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
        spike_trace = torch.stack(output_spikes, dim=0)
        membrane_trace = torch.stack(output_mems, dim=0)
        membrane_potential = membrane_trace.mean(dim=0)
        reg_loss = reg_loss + self._extra_loss(membrane_trace, targets)

        if return_trace:
            trace = {
                "attention": torch.stack(attention_trace, dim=0),
                "output_spikes": spike_trace,
                "output_membrane": membrane_trace,
                "horn_spikes": torch.stack(horn_trace, dim=0),
                "horn_query": torch.stack(query_trace, dim=0),
                "horn_feedback_gate": torch.stack(gate_trace, dim=0),
                "horn_feedback_channel": torch.stack(channel_trace, dim=0),
                "horn_feedback_spatial": torch.stack(spatial_trace, dim=0),
            }
            return membrane_potential, reg_loss, average_activity, trace
        return membrane_potential, reg_loss, average_activity
