import torch.nn as nn
from torchvision.ops import StochasticDepth
from src.models.config import ModelConfig
from src.models.layers import CONV_REGISTRY, POOL_REGISTRY, BLOCK_REGISTRY, ACT_REGISTRY

#: Gates for the SE excitation: MobileNetV3 uses hard-sigmoid, EfficientNet sigmoid.
_SCALE_ACTIVATIONS = {
    "hard_sigmoid": lambda: nn.Hardsigmoid(inplace=True),
    "sigmoid": nn.Sigmoid,
}

@BLOCK_REGISTRY.register("squeeze_excitation")
class SqueezeExcitation(nn.Module):
    def __init__(self, config: ModelConfig, channels, squeezed_channels, activation, scale_activation="hard_sigmoid"):
        super().__init__()
        self.avg_pool = POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1)

        self.fc1 = CONV_REGISTRY.get(config.conv_type)(
            config, channels, squeezed_channels, kernel_size=1
        )
        self.fc2 = CONV_REGISTRY.get(config.conv_type)(
            config, squeezed_channels, channels, kernel_size=1
        )
        self.activation = ACT_REGISTRY.get(activation)(config, **config.activation_params)
        self.scale_activation = _SCALE_ACTIVATIONS[scale_activation]()

    def forward(self, x):
        scale = self.avg_pool(x)
        scale = self.fc1(scale)
        scale = self.activation(scale)
        scale = self.fc2(scale)
        scale = self.scale_activation(scale)
        return x * scale

@BLOCK_REGISTRY.register("inverted_residual")
class InvertedResidual(nn.Module):
    """MobileNetV2/V3 inverted residual, also EfficientNet's MBConv.

    `se_activation` defaults to the block activation; MobileNetV3 overrides it
    with ReLU. `stochastic_depth_prob` randomly drops the residual branch
    per sample during training (EfficientNet) and only applies when the block
    has a residual connection.
    """
    def __init__(
        self,
        config,
        in_c,
        exp_c,
        out_c,
        kernel_size,
        stride,
        se_squeezed=None,
        activation="auto_relu",
        se_activation=None,
        se_scale_activation="hard_sigmoid",
        stochastic_depth_prob=0.0,
    ):
        super().__init__()
        self.use_res_connect = stride == 1 and in_c == out_c

        layers = []

        # 1. Expansion
        if exp_c != in_c:
            layers.append(BLOCK_REGISTRY.get("conv_norm_act")(
                config,
                in_channels=in_c,
                out_channels=exp_c,
                kernel_size=1,
                activation_layer=activation
            ))

        # 2. Depthwise
        layers.append(BLOCK_REGISTRY.get("conv_norm_act")(
            config,
            in_channels=exp_c,
            out_channels=exp_c,
            kernel_size=kernel_size,
            stride=stride,
            groups=exp_c,
            activation_layer=activation
        ))

        # 3. Squeeze and Excitation
        if se_squeezed is not None:
            layers.append(BLOCK_REGISTRY.get("squeeze_excitation")(
                config,
                channels=exp_c,
                squeezed_channels=se_squeezed,
                activation=se_activation or activation,
                scale_activation=se_scale_activation,
            ))

        # 4. Projection
        layers.append(BLOCK_REGISTRY.get("conv_norm_act")(
            config,
            in_channels=exp_c,
            out_channels=out_c,
            kernel_size=1,
            activation_layer=None
        ))

        self.block = nn.Sequential(*layers)
        self.stochastic_depth = (
            StochasticDepth(stochastic_depth_prob, "row")
            if self.use_res_connect and stochastic_depth_prob > 0 else nn.Identity()
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.stochastic_depth(self.block(x))
        return self.block(x)
