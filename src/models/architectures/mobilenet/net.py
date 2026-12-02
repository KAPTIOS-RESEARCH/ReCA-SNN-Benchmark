from torch import nn
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import ACT_REGISTRY, BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.blocks.standard import _make_divisible
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY


# =============================================================================
# MobileNetV3 (Large and Small)
# =============================================================================
#
# Based on the architecture introduced by Howard et al.:
#
# "Searching for MobileNetV3"
# IEEE/CVF International Conference on Computer Vision (ICCV), 2019.
#
# Original paper:
# https://arxiv.org/abs/1905.02244
#
# Original repository:
# https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet
#
# Original architecture source code:
# https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet_v3.py
#
# PyTorch reference implementation (TorchVision):
# https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py
#
# Architecture configuration:
#   - MobileNetV3-Large: 15 inverted residual blocks.
#   - MobileNetV3-Small: 11 inverted residual blocks.
#   - Depthwise separable convolutions.
#   - Inverted residual connections.
#   - Squeeze-and-Excitation (SE) modules.
#   - ReLU and Hard-Swish activation functions.
#   - Global average pooling.
#   - Classifier hidden dimension: 1280 (Large), 1024 (Small).
#
# Default configuration:
#   - Variant: MobileNetV3-Large
#   - Width multiplier: 1.0
#   - Classifier dropout: 0.2
#   - Initial convolution stride: 2
#
# Adaptations:
#   - PyTorch-based implementation within the local training framework.
#   - Modular implementation using custom layer and block registries.
#   - Configurable input channels and number of output classes.
#   - Configurable width multiplier and classifier dropout.
#   - Optional adjustment of the initial stride for small input images.
#   - Weight initialization through the local initialization function.
#
# The architectural configurations follow Tables 1 and 2 of the
# original publication.
#
# This implementation is an adaptation of the original architecture,
# rather than an unmodified copy of the official source code.
#
# Credit for the original architecture belongs to Howard et al.
# =============================================================================


RE, HS = "auto_relu", "auto_swish"

#: (in_c, kernel, exp_c, out_c, use_se, activation, stride) per inverted
#: residual, plus the classifier's hidden width (Howard et al., 2019, Tables 1-2).
_VARIANTS = {
    "large": ([
        (16, 3, 16, 16, False, RE, 1),
        (16, 3, 64, 24, False, RE, 2),
        (24, 3, 72, 24, False, RE, 1),
        (24, 5, 72, 40, True, RE, 2),
        (40, 5, 120, 40, True, RE, 1),
        (40, 5, 120, 40, True, RE, 1),
        (40, 3, 240, 80, False, HS, 2),
        (80, 3, 200, 80, False, HS, 1),
        (80, 3, 184, 80, False, HS, 1),
        (80, 3, 184, 80, False, HS, 1),
        (80, 3, 480, 112, True, HS, 1),
        (112, 3, 672, 112, True, HS, 1),
        (112, 5, 672, 160, True, HS, 2),
        (160, 5, 960, 160, True, HS, 1),
        (160, 5, 960, 160, True, HS, 1),
    ], 1280),
    "small": ([
        (16, 3, 16, 16, True, RE, 2),
        (16, 3, 72, 24, False, RE, 2),
        (24, 3, 88, 24, False, RE, 1),
        (24, 5, 96, 40, True, HS, 2),
        (40, 5, 240, 40, True, HS, 1),
        (40, 5, 240, 40, True, HS, 1),
        (40, 5, 120, 48, True, HS, 1),
        (48, 5, 144, 48, True, HS, 1),
        (48, 5, 288, 96, True, HS, 2),
        (96, 5, 576, 96, True, HS, 1),
        (96, 5, 576, 96, True, HS, 1),
    ], 1024),
}


@BACKBONE_REGISTRY.register("mobilenet")
@BACKBONE_REGISTRY.register("mobilenet_v3")
class MobileNetV3(BaseModel):
    """MobileNetV3 (Howard et al., 2019), `variant` "large" or "small".

    `width_mult` scales every channel count; `small_input` makes the stem
    stride 1 instead of 2 for small images.
    """

    def __init__(
        self,
        config: ModelConfig,
        variant: str = "large",
        width_mult: float = 1.0,
        dropout: float = 0.2,
        small_input: bool = False,
    ):
        super().__init__(config.checkpoint_path)
        if variant not in _VARIANTS:
            raise ValueError(f"Unknown MobileNetV3 variant '{variant}', expected one of {list(_VARIANTS)}")
        settings, last_channel = _VARIANTS[variant]
        scale = lambda c: _make_divisible(c * width_mult)
        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")

        layers = [conv_norm_act(
            config, config.in_channels, scale(settings[0][0]), kernel_size=3,
            stride=1 if small_input else 2, activation_layer=HS,
        )]
        for in_c, kernel, exp_c, out_c, use_se, activation, stride in settings:
            exp_c = scale(exp_c)
            layers.append(BLOCK_REGISTRY.get("inverted_residual")(
                config, scale(in_c), exp_c, scale(out_c), kernel, stride,
                se_squeezed=_make_divisible(exp_c // 4) if use_se else None,
                activation=activation,
                se_activation=RE,
            ))
        last_in = scale(settings[-1][3])
        last_conv = 6 * last_in
        layers.append(conv_norm_act(config, last_in, last_conv, kernel_size=1, activation_layer=HS))
        self.features = nn.Sequential(*layers)

        linear_cls = LayerProvider.get_backend_class(config, "Linear")
        last_channel = scale(last_channel)
        self.classifier = nn.Sequential(
            POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1),
            LayerProvider.get_backend_class(config, "Flatten")(1),
            linear_cls(last_conv, last_channel),
            ACT_REGISTRY.get(HS)(config, **config.activation_params),
            LayerProvider.get_backend_class(config, "Dropout")(dropout),
            linear_cls(last_channel, config.out_channels),
        )
        self.apply(init_weights)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
