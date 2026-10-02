import torch.nn as nn
from src.models.config import ModelConfig
from src.models.layers import BLOCK_REGISTRY, ACT_REGISTRY


@BLOCK_REGISTRY.register("basic_block")
class BasicBlock(nn.Module):
    """ResNet-18/34 residual block: two 3x3 conv-norms, a 1x1 projection
    shortcut when the shape changes, and the activation after the addition."""

    def __init__(self, config: ModelConfig, in_c, out_c, stride=1, activation="auto_relu"):
        super().__init__()
        self.block = nn.Sequential(
            BLOCK_REGISTRY.get("conv_norm_act")(
                config, in_c, out_c, kernel_size=3, stride=stride, activation_layer=activation,
            ),
            BLOCK_REGISTRY.get("conv_norm")(config, out_c, out_c, kernel_size=3),
        )
        self.shortcut = (
            BLOCK_REGISTRY.get("conv_norm")(config, in_c, out_c, kernel_size=1, stride=stride)
            if stride != 1 or in_c != out_c else nn.Identity()
        )
        self.activation = ACT_REGISTRY.get(activation)(config, **config.activation_params)

    def forward(self, x):
        return self.activation(self.block(x) + self.shortcut(x))
