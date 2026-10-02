import math
from typing import Optional
from torch import nn
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.blocks.standard import _make_divisible
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY

#: EfficientNet-B0 MBConv stages: (expand_ratio, kernel, stride, out_c, repeats)
#: (Tan & Le, 2019, Table 1).
_B0_STAGES = [
    (1, 3, 1, 16, 1),
    (6, 3, 2, 24, 2),
    (6, 5, 2, 40, 2),
    (6, 3, 2, 80, 3),
    (6, 5, 1, 112, 3),
    (6, 5, 2, 192, 4),
    (6, 3, 1, 320, 1),
]

#: Compound scaling: (width_mult, depth_mult, classifier dropout). The
#: matching input resolution (224 for B0 ... 600 for B7) is a data-side choice.
_VARIANTS = {
    "b0": (1.0, 1.0, 0.2),
    "b1": (1.0, 1.1, 0.2),
    "b2": (1.1, 1.2, 0.3),
    "b3": (1.2, 1.4, 0.3),
    "b4": (1.4, 1.8, 0.4),
    "b5": (1.6, 2.2, 0.4),
    "b6": (1.8, 2.6, 0.5),
    "b7": (2.0, 3.1, 0.5),
}


@BACKBONE_REGISTRY.register("efficientnet")
class EfficientNet(BaseModel):
    """EfficientNet-B0..B7 (Tan & Le, 2019) built from MBConv blocks with
    sigmoid squeeze-excitation and linearly increasing stochastic depth.

    `dropout` overrides the variant's classifier dropout; `small_input` makes
    the stem stride 1 instead of 2 for small images.
    """

    def __init__(
        self,
        config: ModelConfig,
        variant: str = "b0",
        stochastic_depth_prob: float = 0.2,
        dropout: Optional[float] = None,
        small_input: bool = False,
    ):
        super().__init__(config.checkpoint_path)
        if variant not in _VARIANTS:
            raise ValueError(f"Unknown EfficientNet variant '{variant}', expected one of {list(_VARIANTS)}")
        width_mult, depth_mult, default_dropout = _VARIANTS[variant]
        scale = lambda c: _make_divisible(c * width_mult)
        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")

        in_c = scale(32)
        layers = [conv_norm_act(
            config, config.in_channels, in_c, kernel_size=3,
            stride=1 if small_input else 2, activation_layer="auto_silu",
        )]

        repeats = [math.ceil(n * depth_mult) for *_, n in _B0_STAGES]
        total_blocks, block_id = sum(repeats), 0
        for (expand, kernel, stride, out_c, _), n in zip(_B0_STAGES, repeats):
            out_c = scale(out_c)
            for i in range(n):
                layers.append(BLOCK_REGISTRY.get("inverted_residual")(
                    config, in_c, _make_divisible(in_c * expand), out_c, kernel,
                    stride if i == 0 else 1,
                    se_squeezed=max(1, in_c // 4),
                    activation="auto_silu",
                    se_scale_activation="sigmoid",
                    stochastic_depth_prob=stochastic_depth_prob * block_id / total_blocks,
                ))
                in_c = out_c
                block_id += 1

        head_c = 4 * in_c
        layers.append(conv_norm_act(config, in_c, head_c, kernel_size=1, activation_layer="auto_silu"))
        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1),
            LayerProvider.get_backend_class(config, "Flatten")(1),
            LayerProvider.get_backend_class(config, "Dropout")(default_dropout if dropout is None else dropout),
            LayerProvider.get_backend_class(config, "Linear")(head_c, config.out_channels),
        )
        self.apply(init_weights)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
