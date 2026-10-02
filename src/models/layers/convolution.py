import torch.nn as nn
from . import CONV_REGISTRY
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig, DimensionType


class AxialDW(nn.Module):
    """Factorized depthwise conv: H×1 and 1×W branches with residual addition."""
    def __init__(self, config: ModelConfig, dim, kernel_size=7, dilation=1):
        super().__init__()
        suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
        conv_cls = LayerProvider.get_backend_class(config, f"Conv{suffix}")
        self.dw_h = conv_cls(dim, dim, kernel_size=(kernel_size, 1), padding='same', groups=dim, dilation=dilation)
        self.dw_w = conv_cls(dim, dim, kernel_size=(1, kernel_size), padding='same', groups=dim, dilation=dilation)

    def forward(self, x):
        return x + self.dw_h(x) + self.dw_w(x)

@CONV_REGISTRY.register("standard")
def build_standard_conv(config: ModelConfig, in_c, out_c, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    base_name = f"Conv{suffix}"
    conv_cls = LayerProvider.get_backend_class(config, base_name)
    return conv_cls(in_c, out_c, **kwargs)

@CONV_REGISTRY.register("depthwise_separable")
def build_depthwise_separable_conv(config: ModelConfig, in_c, out_c, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    conv_cls = LayerProvider.get_backend_class(config, f"Conv{suffix}")
    
    kernel_size = kwargs.get("kernel_size", 3)
    stride = kwargs.get("stride", 1)
    padding = kwargs.get("padding", 0)
    dilation = kwargs.get("dilation", 1)
    bias = kwargs.get("bias", False)

    depthwise = conv_cls(
        in_channels=in_c,
        out_channels=in_c,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=in_c,
        bias=bias
    )

    pointwise = conv_cls(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=bias
    )
    return nn.Sequential(depthwise, pointwise)


@CONV_REGISTRY.register("axial_dw")
def build_axial_dw_conv(config: ModelConfig, in_c, **kwargs):
    kernel_size = kwargs.get("kernel_size", (7, 7))
    dilation = kwargs.get("dilation", 1)
    axial = AxialDW(config, in_c, kernel_size=kernel_size, dilation=dilation)
    return axial