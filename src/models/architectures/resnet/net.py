from typing import Sequence
from torch import nn
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY


# =============================================================================
# ResNet-18 / ResNet-34 (Residual Neural Network)
# =============================================================================
#
# Based on the architecture introduced by He et al.:
#
# "Deep Residual Learning for Image Recognition"
# IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
#
# Authors: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.
#
# Original paper:
# https://arxiv.org/abs/1512.03385
#
# Original repository:
# https://github.com/KaimingHe/deep-residual-networks
#
# PyTorch reference implementation (TorchVision):
# https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
#
# Architecture configuration:
#   - ResNet-18: 8 basic residual blocks, distributed as [2, 2, 2, 2].
#   - ResNet-34: 16 basic residual blocks, distributed as [3, 4, 6, 3].
#   - Four residual stages with channel widths [64, 128, 256, 512].
#   - Residual connections with identity or projection shortcuts.
#   - Initial 7x7 convolution with stride 2.
#   - 3x3 max pooling with stride 2.
#   - Progressive spatial downsampling across residual stages.
#   - Global average pooling.
#   - Fully connected classification layer.
#
# Default configuration (ResNet-18):
#   - Stage depths: (2, 2, 2, 2).
#   - Channel widths: (64, 128, 256, 512).
#   - Standard ImageNet-style convolutional stem.
#   - small_input: False.
#
# Adaptations:
#   - PyTorch-based implementation within the local training framework.
#   - Modular implementation using custom layer and block registries.
#   - Configurable input channels and number of output classes.
#   - Configurable residual stage depths and channel widths.
#   - Optional CIFAR-style stem for small input images
#     (3x3 convolution with stride 1, without initial max pooling).
#   - Weight initialization through the local initialization function.
#
# The default architectural configuration follows ResNet-18
# described in Table 1 of the original publication.
#
# This implementation is an adaptation of the original architecture,
# rather than an unmodified copy of the official source code.
#
# Credit for the original architecture belongs to He et al.
# =============================================================================


@BACKBONE_REGISTRY.register("resnet")
@BACKBONE_REGISTRY.register("resnet18")
class ResNet(BaseModel):
    """ResNet with basic blocks (He et al., 2016). Defaults are ResNet-18;
    `depths=(3, 4, 6, 3)` gives ResNet-34.

    `small_input` swaps the 7x7/stride-2 stem and max-pool for a 3x3/stride-1
    stem (CIFAR-style), keeping more resolution on small images like MNIST.
    """

    def __init__(
        self,
        config: ModelConfig,
        depths: Sequence[int] = (2, 2, 2, 2),
        widths: Sequence[int] = (64, 128, 256, 512),
        small_input: bool = False,
    ):
        super().__init__(config.checkpoint_path)
        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")

        if small_input:
            stem = [conv_norm_act(config, config.in_channels, widths[0], kernel_size=3)]
        else:
            stem = [
                conv_norm_act(config, config.in_channels, widths[0], kernel_size=7, stride=2),
                POOL_REGISTRY.get("max_pooling")(config, 3, stride=2, padding=1),
            ]
        self.stem = nn.Sequential(*stem)

        blocks = []
        in_c = widths[0]
        for stage, (depth, width) in enumerate(zip(depths, widths)):
            for i in range(depth):
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(BLOCK_REGISTRY.get("basic_block")(config, in_c, width, stride=stride))
                in_c = width
        self.stages = nn.Sequential(*blocks)

        self.classifier = nn.Sequential(
            POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1),
            LayerProvider.get_backend_class(config, "Flatten")(1),
            LayerProvider.get_backend_class(config, "Linear")(in_c, config.out_channels),
        )
        self.apply(init_weights)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        return self.classifier(x)
