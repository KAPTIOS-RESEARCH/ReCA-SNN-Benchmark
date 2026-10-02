from torch import nn
from . import ACT_REGISTRY
from src.models.config import NetworkType, ModelConfig

@ACT_REGISTRY.register("lif")
def build_lif_activation(config: ModelConfig, tau=2.0, surrogate_function=None, **kwargs):
    from spikingjelly.activation_based import neuron, surrogate
    if surrogate_function is None:
        surrogate_function = surrogate.ATan()
    return neuron.LIFNode(
        tau=tau, 
        surrogate_function=surrogate_function,
        **kwargs
    )


@ACT_REGISTRY.register("relu")
def build_relu_activation(config: ModelConfig, **kwargs):
    return nn.ReLU(inplace=True)

@ACT_REGISTRY.register("hard_swish")
def build_hard_swish(config: ModelConfig, **kwargs):
    return nn.Hardswish(inplace=True)

@ACT_REGISTRY.register("leaky_relu")
def build_leaky_relu(config: ModelConfig, **kwargs):
    return nn.LeakyReLU(inplace=True)

@ACT_REGISTRY.register("gelu")
def build_gelu(config: ModelConfig, **kwargs):
    # ConvNeXt/MedNeXt-style blocks are specified with GELU; it has no in-place
    # variant, so unlike the ReLU builders no `inplace` flag is passed.
    return nn.GELU()

@ACT_REGISTRY.register("auto_leaky_relu")
def build_auto_leaky_relu_activation(config: ModelConfig, **kwargs):
    if config.network_type == NetworkType.SPIKING:
        return build_lif_activation(config, **kwargs)
    return build_leaky_relu(config, **kwargs)

@ACT_REGISTRY.register("auto_relu")
def build_auto_relu_activation(config: ModelConfig, **kwargs):
    if config.network_type == NetworkType.SPIKING:
        return build_lif_activation(config, **kwargs)
    return build_relu_activation(config, **kwargs)

@ACT_REGISTRY.register("auto_swish")
def build_auto_swish_activation(config: ModelConfig, **kwargs):
    if config.network_type == NetworkType.SPIKING:
        return build_lif_activation(config, **kwargs)
    return build_hard_swish(config, **kwargs)
@ACT_REGISTRY.register("silu")
def build_silu(config: ModelConfig, **kwargs):
    return nn.SiLU(inplace=True)

@ACT_REGISTRY.register("auto_silu")
def build_auto_silu_activation(config: ModelConfig, **kwargs):
    if config.network_type == NetworkType.SPIKING:
        return build_lif_activation(config, **kwargs)
    return build_silu(config, **kwargs)
