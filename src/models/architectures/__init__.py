from src.models.registry import Registry

BACKBONE_REGISTRY = Registry("backbone")

from . import simple_cnn, resnet, mobilenet, efficientnet, mobilevit, via_rcsnn, spikingformer, espikeformer10m, espikeformer5m, via_rcsnn_residual, via_rcsnn_emb_analysis, via_rcsnn_light, via_rcsnn_light_regis, via_rcsnn_light_3, via_rcsnn_densenet, via_rcsnn_light0
from . import via_rcsnn_light_regis


# Import des architectures après la création du registre
from . import via_rcsnn_p1_horn_threshold
from . import via_rcsnn_p2_membrane_query
from . import via_rcsnn_p3_feature_gating
from . import via_rcsnn_p4_learnable_lif
from . import via_rcsnn_p5_temporal_supervision
from . import via_rcsnn_p6_multiscale_spatial
from . import via_rcsnn_p7_lowrank_horn
from . import via_rcsnn_p8_spatial_horn_attention
from . import via_rcsnn_p9_horn_topdown_feedback
from . import via_rcsnn_p10_original_horn_topdown

from . import recasnn_hornoff
from . import recasnn_crosshornoff
from . import recasnn_crosshornconvoff
from . import recasnn_reservoir
from . import recasnn_spatial_horn
from . import recasnn_crosshorn_linearpatch
from . import recasnn_crosshornconvoff_poisson_lin
from . import recann
from . import CNN_MLP
from . import recasnn_crsshornoff2
from . import recann_rec
from . import recasnn_late_residual