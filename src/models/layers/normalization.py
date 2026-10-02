from torch import nn
from . import NORM_REGISTRY
from src.models.config import ModelConfig, DimensionType
from src.models.layers.utils import LayerProvider

@NORM_REGISTRY.register("batch")
def build_batch_norm(config: ModelConfig, num_features, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    norm_cls = LayerProvider.get_backend_class(config, f"BatchNorm{suffix}")
    return norm_cls(num_features, **kwargs)

@NORM_REGISTRY.register("group")
def build_group_norm(config: ModelConfig, num_channels, num_groups=8, **kwargs):
    if num_channels % num_groups != 0:
        num_groups = num_channels 
    norm_cls = LayerProvider.get_backend_class(config, "GroupNorm")
    return norm_cls(num_groups=num_groups, num_channels=num_channels, **kwargs)

@NORM_REGISTRY.register("instance")
def build_instance_norm(config: ModelConfig, num_features, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    norm_cls = LayerProvider.get_backend_class(config, f"InstanceNorm{suffix}")
    return norm_cls(num_features, **kwargs)

@NORM_REGISTRY.register("none")
def build_no_norm(config: ModelConfig, num_features, **kwargs):
    return nn.Identity()
