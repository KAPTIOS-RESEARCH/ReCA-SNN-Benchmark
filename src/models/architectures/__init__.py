from src.models.registry import Registry

BACKBONE_REGISTRY = Registry("backbone")

# Benchmark study
from . import resnet, mobilenet, espikeformer5m, recasnn, recasnn_simplified_crossatt, recasnn_t2

# Ablation study
from . import cnn_smlp
from . import recann
from . import cnn_mlp

# Recurrent and cross attention analysis
from . import recasnn_hornoff
from . import recasnn_analysis
