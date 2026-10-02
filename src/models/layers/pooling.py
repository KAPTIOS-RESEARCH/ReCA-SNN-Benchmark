from . import POOL_REGISTRY
from src.models.config import ModelConfig, DimensionType
from src.models.layers.utils import LayerProvider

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
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    base_name = f"AdaptiveAvgPool{suffix}"
    max_pool_cls = LayerProvider.get_backend_class(config, base_name)
    return max_pool_cls(size, **kwargs)
