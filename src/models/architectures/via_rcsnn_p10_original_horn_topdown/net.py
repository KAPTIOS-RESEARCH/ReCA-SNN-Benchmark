"""P10: ORIGINAL ViA-RCSNN visual backbone + lightweight HORN top-down feedback.

Installation: place next to via_rcsnn_common.py, add after baseline's registry
initialization in src/models/architectures/__init__.py:
    from . import via_rcsnn_p10_original_horn_topdown

Registry key: via_rcsnn_p10_original_horn_topdown

The visual backbone is the ORIGINAL ViA-RCSNN (16x16 patches, overlap=0.7,
stride=4 for patch_size=16, standard Conv 64->96->192, max-pool to 2x2).
The CoreSNN, RLeaky HORN, original cross-attention, and mean membrane-potential
readout are inherited unchanged from ViARCSNNBase.

HORN feedback is applied to the ORIGINAL pooled 192x2x2 visual map before the
first CoreSNN dense layer at the next timestep. The CNN runs ONCE per image.
The low-rank gate uses ~5,776 extra parameters for HORN=500, rank=8, C=192,
H=W=2; a full un-factorized linear pair would use 98,196 parameters.

Supported forward calls:
    output, reg, activity = model(x)
    output, reg, activity, trace = model(x, return_trace=True)
    model(x, disable_feedback=True)  # disable only top-down feedback
    model(x, disable_attention_query=True) # disable HORN attention query only
    model(x, disable_horn=True)      # disable BOTH effects of HORN

CAUTION: this is an experimental architecture. Performance must be evaluated.
"""
from __future__ import annotations

import torch
from torch import nn
from snntorch import utils

from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.via_rcsnn_p8_spatial_horn_attention.net import ViARCSNNBase


@BACKBONE_REGISTRY.register("via_rcsnn_p10_original_horn_topdown")
class ViARCSNNP10OriginalHORNTopDown(ViARCSNNBase):
    """Original ViA-RCSNN with one-step-delayed spatial+channel HORN gating.

    Every visual frontend layer and the classifier retain the baseline shapes.
    A small, learnable rank-r projection of HORN's previous state produces one
    channel gate and one spatial gate. The combined gate is initially EXACTLY 1.
    """

    def __init__(
        self,
        config,
        feedback_rank: int = 8,
        feedback_strength: float = 1.0,
        feedback_use_membrane: bool = True,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        if feedback_rank < 1:
            raise ValueError("feedback_rank must be >= 1")
        if not 0.0 <= feedback_strength <= 1.0:
            raise ValueError("feedback_strength must be in [0, 1]")
        self.feedback_rank = int(feedback_rank)
        self.feedback_strength = float(feedback_strength)
        self.feedback_use_membrane = bool(feedback_use_membrane)

        # ORIGINAL output of conv_block: [B, 192, 2, 2].
        self.feedback_channels = 192
        self.feedback_spatial_size = 2
        self.horn_feedback_bottleneck = nn.Linear(self.n_hidden_RNN, feedback_rank)
        self.horn_channel_gate = nn.Linear(feedback_rank, 192)
        self.horn_spatial_gate = nn.Linear(feedback_rank, 4)
        nn.init.zeros_(self.horn_channel_gate.weight)
        nn.init.zeros_(self.horn_channel_gate.bias)
        nn.init.zeros_(self.horn_spatial_gate.weight)
        nn.init.zeros_(self.horn_spatial_gate.bias)

    def _feedback_gate(self, horn_state: torch.Tensor):
        b = horn_state.shape[0]
        reduced = torch.tanh(self.horn_feedback_bottleneck(horn_state))
        ch_logits = self.horn_channel_gate(reduced).reshape(b, 192, 1, 1)
        sp_logits = self.horn_spatial_gate(reduced).reshape(b, 1, 2, 2)
        # P9-style identity-centered multiplicative gate, bounded in [1-a,1+a].
        full_gate = 1.0 + self.feedback_strength * torch.tanh(ch_logits + sp_logits)
        channel_gate = 1.0 + self.feedback_strength * torch.tanh(ch_logits)
        spatial_gate = 1.0 + self.feedback_strength * torch.tanh(sp_logits)
        return full_gate, channel_gate.flatten(1), spatial_gate.squeeze(1)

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

        # Original patch and conv feature extractor; evaluated only once.
        features = self.conv_block(self.patch_embed(x))
        if features.shape[1:] != (192, 2, 2):
            raise RuntimeError(
                f"P10 requires original [B,192,2,2] features, got {tuple(features.shape)}"
            )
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

            # Re-embed each timestep because the HORN gate changes the input.
            # With gate disabled, this is the same dense transform as baseline.
            if gate is None:
                shared_current = self.layers[0](features.flatten(1))
            else:
                shared_current = self.layers[0]((features * gate).flatten(1))

            first = self.layers[1](shared_current)
            second = self.layers[3](self.layers[2](first))
            third = self.layers[6](self.layers[5](self.layers[4](second)))

            horn_spikes, horn_mem = self._horn_step(first, {})
            previous_horn_state = horn_mem if self.feedback_use_membrane else horn_spikes
            raw_query = self._query(horn_spikes, horn_mem, {})
            query = torch.zeros_like(raw_query) if no_query else raw_query
            attended, attention = self._attend(query, third, {}, return_trace)
            output_spike, output_mem = self.Leaky_out(attended)
            output_spikes.append(output_spike)
            output_mems.append(output_mem)

            if return_trace:
                attention_trace.append(attention)
                horn_trace.append(horn_spikes)
                query_trace.append(query)
                if gate is None:
                    gate_trace.append(torch.ones_like(features))
                    channel_trace.append(features.new_ones((x.shape[0], 192)))
                    spatial_trace.append(features.new_ones((x.shape[0], 2, 2)))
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
        spikes = torch.stack(output_spikes, dim=0)
        membranes = torch.stack(output_mems, dim=0)
        mean_membrane = membranes.mean(dim=0)
        reg_loss = reg_loss + self._extra_loss(membranes, targets)

        if return_trace:
            trace = {
                "attention": torch.stack(attention_trace, dim=0),
                "output_spikes": spikes,
                "output_membrane": membranes,
                "horn_spikes": torch.stack(horn_trace, dim=0),
                "horn_query": torch.stack(query_trace, dim=0),
                "horn_feedback_gate": torch.stack(gate_trace, dim=0),
                "horn_feedback_channel": torch.stack(channel_trace, dim=0),
                "horn_feedback_spatial": torch.stack(spatial_trace, dim=0),
            }
            return mean_membrane, reg_loss, average_activity, trace
        return mean_membrane, reg_loss, average_activity
