import torch
import torch.nn as nn
from src.models.layers import BLOCK_REGISTRY, NORM_REGISTRY, CONV_REGISTRY, ACT_REGISTRY
from src.models.config import ModelConfig


def _make_divisible(v: int, divisor: int = 8) -> int:
    """Round v to the nearest multiple of divisor without dropping more than
    10% below v (MobileNet/EfficientNet channel alignment)."""
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

@BLOCK_REGISTRY.register("conv_norm_act")
class ConvNormActivation(nn.Sequential):
    def __init__(
        self, 
        config: ModelConfig, 
        in_channels, 
        out_channels, 
        kernel_size=3, 
        stride=1, 
        padding=None, 
        groups=1,
        bias=False,
        dilation=1,
        activation_layer="auto_relu",
        norm_layer="auto",
        norm_kwargs=None,
        **kwargs
    ):
        norm_kwargs = norm_kwargs or {}
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation
            
        layers = []
        
        conv_layer = CONV_REGISTRY.get(config.conv_type)(
            config, 
            in_channels, 
            out_channels, 
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
            dilation=dilation
        )
        layers.append(conv_layer)
        
        n_type = config.norm_type if norm_layer == "auto" else norm_layer
        if n_type is not None:
            layers.append(NORM_REGISTRY.get(n_type)(config, out_channels, **norm_kwargs))
            
        a_type = activation_layer
        if a_type is not None:
            layers.append(ACT_REGISTRY.get(a_type)(config, **config.activation_params))
            
        super().__init__(*layers)
        
@BLOCK_REGISTRY.register("conv_norm")
class ConvNorm(nn.Sequential):
    def __init__(
        self, 
        config: ModelConfig, 
        in_channels, 
        out_channels, 
        kernel_size=3, 
        stride=1, 
        padding=None, 
        groups=1,
        bias=False,
        dilation=1,
        norm_layer="auto",
        norm_kwargs=None,
        **kwargs
    ):
        norm_kwargs = norm_kwargs or {}
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation
            
        layers = []
        
        conv_layer = CONV_REGISTRY.get(config.conv_type)(
            config, 
            in_channels, 
            out_channels, 
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
            dilation=dilation
        )
        layers.append(conv_layer)
        
        n_type = config.norm_type if norm_layer == "auto" else norm_layer
        if n_type is not None:
            layers.append(NORM_REGISTRY.get(n_type)(config, out_channels, **norm_kwargs))

        super().__init__(*layers)

@BLOCK_REGISTRY.register("ic_component")
class IndependentComponent(nn.Sequential):
    """Pre-norm conv block: GroupNorm → Dropout → Conv → Act.

    Normalising the *input* before the convolution (pre-norm) keeps the
    distribution stable across depths and makes the small dropout rate
    (default 0.01) act on zero-centred, unit-variance features — giving
    a predictable regularisation effect independent of layer depth.
    The conv type (standard, depthwise-separable, …) is resolved by the
    registry from ``config.conv_type``; this block does not hard-code it.
    """

    def __init__(
        self,
        config: ModelConfig,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None,
        groups=1,
        bias=False,
        dilation=1,
        dropout: float = 0.01,
        activation_layer="auto_relu",
        **_,
    ):
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation

        layers = [
            NORM_REGISTRY.get("group")(config, in_channels),
            nn.Dropout(p=dropout),
            CONV_REGISTRY.get(config.conv_type)(
                config,
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=bias,
                dilation=dilation,
            ),
            ACT_REGISTRY.get(activation_layer)(config, **config.activation_params),
        ]
        super().__init__(*layers)


@BLOCK_REGISTRY.register("depthwise_ic_block")
class DepthwiseICBlock(nn.Module):
    """MobileNetV2-style inverted residual where every sub-conv follows
    the IC pre-norm pattern (GroupNorm → Dropout → Conv → Act).

    Three phases, all using the *standard* conv primitive so that
    ``groups`` is respected (this block IS the dw-sep structure):

        Expand   — 1×1 pointwise  : in_ch → in_ch × expansion
        Depthwise— 3×3 grouped    : expanded → expanded  (groups = expanded)
        Project  — 1×1 pointwise  : expanded → out_ch

    A residual shortcut is added when stride == 1 and in_ch == out_ch.
    """

    def __init__(
        self,
        config: ModelConfig,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion: int = 6,
        dropout: float = 0.01,
    ) -> None:
        super().__init__()
        expanded = _make_divisible(in_channels * expansion)

        def _norm(ch):
            return NORM_REGISTRY.get("group")(config, ch)

        def _act():
            return ACT_REGISTRY.get("auto_relu")(config, **config.activation_params)

        def _pw(in_c: int, out_c: int) -> nn.Module:
            return CONV_REGISTRY.get("standard")(
                config, in_c, out_c, kernel_size=1, bias=False
            )

        def _dw(ch: int) -> nn.Module:
            pad = 1 if stride == 1 else 0
            return CONV_REGISTRY.get("standard")(
                config, ch, ch,
                kernel_size=3, stride=stride, padding=pad, groups=ch, bias=False,
            )

        self.expand = (
            nn.Sequential(_norm(in_channels), nn.Dropout(dropout), _pw(in_channels, expanded), _act())
            if expansion != 1 else nn.Identity()
        )
        self.depthwise = nn.Sequential(_norm(expanded), nn.Dropout(dropout), _dw(expanded), _act())
        self.project   = nn.Sequential(_norm(expanded), nn.Dropout(dropout), _pw(expanded, out_channels), _act())

        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.expand(x)
        x = self.depthwise(x)
        x = self.project(x)
        if self.use_residual:
            x = x + identity
        return x
