from . import REGULARIZATION_REGISTRY
from src.models.config import ModelConfig, DimensionType
from src.models.layers.utils import LayerProvider

@REGULARIZATION_REGISTRY.register("spatial_dropout")
def build_spatial_dropout(config: ModelConfig, p, **kwargs):
    suffix = "3d" if config.dimensions == DimensionType.THREE_D else "2d"
    dropout_cls = LayerProvider.get_backend_class(config, f"Dropout{suffix}")
    return dropout_cls(p, **kwargs)
