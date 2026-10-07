import torch
import torch.nn as nn
import torch.nn.functional as F
from . import POOL_REGISTRY
from src.models.config import ModelConfig, DimensionType
from src.models.layers.utils import LayerProvider

class SafeAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """
    AdaptiveAvgPool2d that falls back to CPU on MPS when input dimensions are not
    divisible by output dimensions, to avoid a RuntimeError on MPS.
    """
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "mps":
            h_in, w_in = input.shape[-2:]
            if isinstance(self.output_size, int):
                h_out, w_out = self.output_size, self.output_size
            else:
                h_out, w_out = self.output_size

            h_out = h_out if h_out is not None else h_in
            w_out = w_out if w_out is not None else w_in

            if h_in % h_out != 0 or w_in % w_out != 0:
                return F.adaptive_avg_pool2d(input.cpu(), self.output_size).to(input.device)
        return super().forward(input)

@POOL_REGISTRY.register("max_pooling")
def build_max_pooling(config: ModelConfig, size, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    base_name = f"MaxPool{suffix}"
    max_pool_cls = LayerProvider.get_backend_class(config, base_name)
    return max_pool_cls(size, **kwargs)

@POOL_REGISTRY.register("avg_pooling")
def build_avg_pooling(config: ModelConfig, size, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    base_name = f"AvgPool{suffix}"
    avg_pool_cls = LayerProvider.get_backend_class(config, base_name)
    return avg_pool_cls(size, **kwargs)

@POOL_REGISTRY.register("adaptive_avg_pooling")
def build_adaptive_avg_pooling(config: ModelConfig, size, **kwargs):
    if config.dimensions == DimensionType.TWO_D:
        return SafeAdaptiveAvgPool2d(size, **kwargs)
    
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    base_name = f"AdaptiveAvgPool{suffix}"
    max_pool_cls = LayerProvider.get_backend_class(config, base_name)
    return max_pool_cls(size, **kwargs)
