from src.models.registry import Registry

BACKBONE_REGISTRY = Registry("backbone")

from . import simple_cnn, resnet, mobilenet, efficientnet, mobilevit, via_rcsnn, spikingformer, espikeformer10m, espikeformer5m, via_rcsnn_residual, via_rcsnn_emb_analysis, via_rcsnn_light, via_rcsnn_light_2, via_rcsnn_light_3, via_rcsnn_densenet, via_rcsnn_light0
