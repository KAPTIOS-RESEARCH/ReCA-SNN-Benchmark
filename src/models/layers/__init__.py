from src.models.registry import Registry

CONV_REGISTRY           = Registry("convolution")
NORM_REGISTRY           = Registry("normalization")
POOL_REGISTRY           = Registry("pooling")
ACT_REGISTRY            = Registry("activation")
BLOCK_REGISTRY          = Registry("blocks")
REGULARIZATION_REGISTRY = Registry("regularization")

from . import convolution, normalization, pooling, activation, regularization
from .blocks import standard, mobilenet, resnet, transformer, mobilevit