import math
from typing import Sequence
from torch import nn
from src.models.architectures.base import BaseModel
from src.models.layers import ACT_REGISTRY, BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register('simple_cnn')
class SimpleCNN(BaseModel):
    """Conv-norm-act stack, one pooling, then a two-layer classifier head.

    Every layer comes from the registries, so the same blueprint builds as a
    2D/3D, ANN/SNN network from `config` alone. The head's input width is
    derived from `config.input_shape`, so it follows the dataset's image size.
    """

    def __init__(
        self,
        config: ModelConfig,
        channels: Sequence[int] = (32, 64),
        hidden_features: int = 128,
    ):
        super().__init__(config.checkpoint_path)

        layers = []
        in_c = config.in_channels
        for out_c in channels:
            layers.append(BLOCK_REGISTRY.get("conv_norm_act")(
                config, in_c, out_c, kernel_size=3, activation_layer="auto_relu",
            ))
            in_c = out_c
        layers.append(POOL_REGISTRY.get(config.pool_type)(config, 2))
        self.feature_extraction = nn.Sequential(*layers)

        flatten_cls = LayerProvider.get_backend_class(config, "Flatten")
        linear_cls = LayerProvider.get_backend_class(config, "Linear")
        # "same" padding keeps the spatial size; the single pooling halves it.
        spatial = math.prod(size // 2 for size in config.input_shape[2:])

        self.classifier = nn.Sequential(
            flatten_cls(1),
            linear_cls(in_c * spatial, hidden_features),
            ACT_REGISTRY.get('auto_relu')(config, **config.activation_params),
            linear_cls(hidden_features, config.out_channels),
        )

    def forward(self, x):
        x = self.feature_extraction(x)
        x = self.classifier(x)
        return x
