from src.models.registry import Registry

BACKBONE_REGISTRY = Registry("backbone")

from . import simple_cnn, resnet, mobilenet, efficientnet, mobilevit, via_rcsnn
from .via_rcsnn import via_rcsnn_old
