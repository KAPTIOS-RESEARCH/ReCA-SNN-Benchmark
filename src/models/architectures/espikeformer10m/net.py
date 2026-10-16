
import logging

import torch
from torch import nn

from src.models.architectures.base import BaseModel
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY


# ------------------------------------------------------------
# 1. Spike Firing Approximation (SFA)
# ------------------------------------------------------------

class SFAQuantize(torch.autograd.Function):
    """
    Integer-valued activation with straight-through gradient.

    Forward: round(clamp(x, 0, 4))
    Backward: pass gradients for values inside [0, 4].

    This is the multi-spike training approximation,
    NOT a stateful LIF neuron.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.round(torch.clamp(x, min=0.0, max=4.0))

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        mask = (x >= 0.0) & (x <= 4.0)
        return grad_output * mask.to(grad_output.dtype)


class MultiSpikeNorm(nn.Module):
    """SFA activation: output values 0, .25, .5, .75, 1."""

    def __init__(self, norm=4.0):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        return SFAQuantize.apply(x) / self.norm


# ------------------------------------------------------------
# 2. Spike separable convolution
# ------------------------------------------------------------

class SpikeSepConv(nn.Module):
    """
    Inverted separable convolution with SFA activations.

    Input/output: [B, C, H, W].
    """

    def __init__(
        self,
        dim,
        expansion_ratio=2,
        kernel_size=7,
        padding=3,
    ):
        super().__init__()

        hidden_dim = int(dim * expansion_ratio)

        self.spike1 = MultiSpikeNorm()
        self.pwconv1 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )

        self.spike2 = MultiSpikeNorm()
        self.dwconv = nn.Sequential(
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=kernel_size,
                padding=padding,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
        )

        self.spike3 = MultiSpikeNorm()
        self.pwconv2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        x = self.pwconv1(self.spike1(x))
        x = self.dwconv(self.spike2(x))
        x = self.pwconv2(self.spike3(x))
        return x


# ------------------------------------------------------------
# 3. Convolutional MetaFormer block
# ------------------------------------------------------------

class SpikingConvBlock(nn.Module):
    """Convolutional block used in the early stages."""

    def __init__(self, dim, mlp_ratio=4):
        super().__init__()

        hidden_dim = int(dim * mlp_ratio)

        self.Conv = SpikeSepConv(dim=dim)

        self.spike1 = MultiSpikeNorm()
        self.conv1 = nn.Conv2d(
            dim, hidden_dim, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(hidden_dim)

        self.spike2 = MultiSpikeNorm()
        self.conv2 = nn.Conv2d(
            hidden_dim, dim, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x):
        x = x + self.Conv(x)
        residual = x

        x = self.bn1(self.conv1(self.spike1(x)))
        x = self.bn2(self.conv2(self.spike2(x)))

        return residual + x


# ------------------------------------------------------------
# 4. Spiking MLP
# ------------------------------------------------------------

class SpikingMLP(nn.Module):
    """SFA MLP, input/output [B, C, H, W]."""

    def __init__(self, dim, mlp_ratio=4):
        super().__init__()

        hidden_dim = int(dim * mlp_ratio)

        self.fc1_spike = MultiSpikeNorm()
        self.fc1_conv = nn.Conv1d(
            dim, hidden_dim, kernel_size=1
        )
        self.fc1_bn = nn.BatchNorm1d(hidden_dim)

        self.fc2_spike = MultiSpikeNorm()
        self.fc2_conv = nn.Conv1d(
            hidden_dim, dim, kernel_size=1
        )
        self.fc2_bn = nn.BatchNorm1d(dim)

    def forward(self, x):
        B, C, H, W = x.shape

        x = x.flatten(2)  # [B, C, H*W]

        x = self.fc1_spike(x)
        x = self.fc1_bn(self.fc1_conv(x))

        x = self.fc2_spike(x)
        x = self.fc2_bn(self.fc2_conv(x))

        return x.reshape(B, C, H, W).contiguous()


# ------------------------------------------------------------
# 5. SFA self-attention
# ------------------------------------------------------------

class SpikingSelfAttention(nn.Module):
    """
    Attention used in the SDT-V3 10M backbone.

    Q/K dimension: C
    V dimension: 4*C

    No softmax.

    Input/output: [B, C, H, W].
    """

    def __init__(self, dim, num_heads=8, value_ratio=4):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by heads={num_heads}"
            )

        value_dim = int(dim * value_ratio)

        if value_dim % num_heads != 0:
            raise ValueError(
                "Value dimension must be divisible by num_heads."
            )

        self.dim = dim
        self.num_heads = num_heads
        self.value_dim = value_dim
        self.scale = (dim // num_heads) ** -0.5

        self.head_spike = MultiSpikeNorm()

        self.q_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.k_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(dim, value_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(value_dim),
        )

        self.q_spike = MultiSpikeNorm()
        self.k_spike = MultiSpikeNorm()
        self.v_spike = MultiSpikeNorm()

        self.attn_spike = MultiSpikeNorm()

        self.proj_conv = nn.Sequential(
            nn.Conv2d(value_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def _to_heads(self, x):
        B, C, H, W = x.shape
        N = H * W

        return (
            x.flatten(2)
            .transpose(1, 2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.head_spike(x)

        q = self._to_heads(self.q_spike(self.q_conv(x)))
        k = self._to_heads(self.k_spike(self.k_conv(x)))
        v = self._to_heads(self.v_spike(self.v_conv(x)))

        # Matches the attention ordering in the SDT-V3
        # backbone source: (Q @ K.T) @ V.
        # No softmax.
        attn = q @ k.transpose(-2, -1)
        out = (attn @ v) * (self.scale * 2.0)

        out = (
            out.transpose(2, 3)
            .reshape(B, self.value_dim, H * W)
            .contiguous()
        )

        out = self.attn_spike(out)
        out = out.reshape(B, self.value_dim, H, W)

        return self.proj_conv(out)


# ------------------------------------------------------------
# 6. Transformer block with layer scaling
# ------------------------------------------------------------

class SpikingTransformerBlock(nn.Module):
    """
    SepConv + attention + MLP with three residual branches.
    """

    def __init__(
        self,
        dim,
        num_heads=8,
        mlp_ratio=4,
        layer_scale_init=1e-6,
    ):
        super().__init__()

        self.conv = SpikeSepConv(
            dim=dim,
            kernel_size=3,
            padding=1,
        )

        self.attn = SpikingSelfAttention(
            dim=dim,
            num_heads=num_heads,
            value_ratio=4,
        )

        self.mlp = SpikingMLP(
            dim=dim,
            mlp_ratio=mlp_ratio,
        )

        self.layer_scale1 = nn.Parameter(
            torch.full((dim,), layer_scale_init)
        )
        self.layer_scale2 = nn.Parameter(
            torch.full((dim,), layer_scale_init)
        )
        self.layer_scale3 = nn.Parameter(
            torch.full((dim,), layer_scale_init)
        )

    @staticmethod
    def _scale(x, gamma):
        return x * gamma.view(1, -1, 1, 1)

    def forward(self, x):
        x = x + self._scale(self.conv(x), self.layer_scale1)
        x = x + self._scale(self.attn(x), self.layer_scale2)
        x = x + self._scale(self.mlp(x), self.layer_scale3)
        return x


# ------------------------------------------------------------
# 7. Downsampling
# ------------------------------------------------------------

class SpikingDownSampling(nn.Module):
    """Convolutional downsampling with optional SFA input."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=2,
        padding=1,
        first_layer=False,
    ):
        super().__init__()

        self.encode_spike = (
            nn.Identity() if first_layer else MultiSpikeNorm()
        )

        self.encode_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.encode_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.encode_spike(x)
        x = self.encode_conv(x)
        return self.encode_bn(x)


# ------------------------------------------------------------
# 8. E-SpikeFormer 10M
# ------------------------------------------------------------

@BACKBONE_REGISTRY.register("e_spikeformer10m")
@BACKBONE_REGISTRY.register("e_spikeformer_10m")
@BACKBONE_REGISTRY.register("sdtv3_10m")
class ESpikeFormer10M(BaseModel):
    """
    E-SpikeFormer 10M / SDT-V3, SFA training-mode port.

    Input:  [B, C, 224, 224]
    Output: [B, num_classes]

    Channel widths: 48, 96, 192, 240
    Transformer blocks: 6 + 2
    Attention heads: 8

    SFA training uses 4-level normalized integer activations.
    T=4 is metadata for the published spiking inference,
    NOT an explicit temporal dimension in this forward().
    """

    manages_spiking_dynamics = True

    def __init__(
        self,
        config: ModelConfig,
        image_size=None,
        timesteps=4,
        preserve_rgb_input=True,
    ):
        super().__init__(config.checkpoint_path)

        if timesteps != 4:
            raise ValueError(
                "Published E-SpikeFormer 10M uses 4 firing steps "
                "for spike-driven inference."
            )

        self.image_size = (
            config.input_shape[-1]
            if image_size is None
            else image_size
        )
        self.timesteps = timesteps
        self.preserve_rgb_input = preserve_rgb_input

        if self.image_size != 224:
            logging.warning(
                "E-SpikeFormer 10M is benchmarked at 224x224; "
                "configured resolution is %s.",
                self.image_size,
            )

        in_channels = (
            3 if preserve_rgb_input else config.in_channels
        )

        # Stage 1: 224 -> 112 -> 56
        self.downsample1_1 = SpikingDownSampling(
            in_channels, 24,
            kernel_size=7, stride=2, padding=3,
            first_layer=True,
        )
        self.ConvBlock1_1 = nn.ModuleList([
            SpikingConvBlock(24)
        ])

        self.downsample1_2 = SpikingDownSampling(
            24, 48, kernel_size=3, stride=2, padding=1
        )
        self.ConvBlock1_2 = nn.ModuleList([
            SpikingConvBlock(48)
        ])

        # Stage 2: 56 -> 28
        self.downsample2 = SpikingDownSampling(
            48, 96, kernel_size=3, stride=2, padding=1
        )
        self.ConvBlock2_1 = nn.ModuleList([
            SpikingConvBlock(96)
        ])
        self.ConvBlock2_2 = nn.ModuleList([
            SpikingConvBlock(96)
        ])

        # Stage 3: 28 -> 14, six transformer blocks
        self.downsample3 = SpikingDownSampling(
            96, 192, kernel_size=3, stride=2, padding=1
        )
        self.block3 = nn.ModuleList([
            SpikingTransformerBlock(
                dim=192, num_heads=8, mlp_ratio=4
            )
            for _ in range(6)
        ])

        # Stage 4: remains 14x14, two transformer blocks
        self.downsample4 = SpikingDownSampling(
            192, 240, kernel_size=3, stride=1, padding=1
        )
        self.block4 = nn.ModuleList([
            SpikingTransformerBlock(
                dim=240, num_heads=8, mlp_ratio=4
            )
            for _ in range(2)
        ])

        self.spike = MultiSpikeNorm()
        self.head = nn.Linear(240, config.out_channels)

        self.apply(self._init_weights)

        n_params = sum(p.numel() for p in self.parameters())
        logging.info(
            "E-SpikeFormer 10M: %.3f M parameters",
            n_params / 1e6,
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, x):
        x = self.downsample1_1(x)
        for block in self.ConvBlock1_1:
            x = block(x)

        x = self.downsample1_2(x)
        for block in self.ConvBlock1_2:
            x = block(x)

        x = self.downsample2(x)
        for block in self.ConvBlock2_1:
            x = block(x)
        for block in self.ConvBlock2_2:
            x = block(x)

        x = self.downsample3(x)
        for block in self.block3:
            x = block(x)

        x = self.downsample4(x)
        for block in self.block4:
            x = block(x)

        x = self.spike(x)
        return x.flatten(2).mean(dim=-1)  # [B, 240]

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "Expected input [B, C, H, W]."
            )

        if x.shape[-2:] != (
            self.image_size, self.image_size
        ):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size}, "
                f"got {tuple(x.shape[-2:])}."
            )

        if self.preserve_rgb_input:
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            elif x.shape[1] != 3:
                raise ValueError(
                    "Expected 1 or 3 input channels."
                )

        features = self.forward_features(x)
        return self.head(features)

    def reset_state(self):
        # SFA multi-spike training is stateless.
        # There is no LIF membrane to reset.
        pass
