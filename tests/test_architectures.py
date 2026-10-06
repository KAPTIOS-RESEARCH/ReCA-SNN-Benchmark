import pytest
import torch
from src.models.builder import build_model
from src.models.architectures import BACKBONE_REGISTRY
from src.models.layers import NORM_REGISTRY

# Native ViA-CRSNN architectures are tested separately: they only support 2-D
# images and return (firing_rate, reg_loss, avg_activity), unlike the generic
# ANN backbones and wrapped SNN backbones covered below.
ARCHITECTURES = [
    name
    for name in BACKBONE_REGISTRY._module_dict
    if name not in {"via_rcsnn", "via_rcsnn_new", "via_rcsnn_old"}
]
NORM_TYPES = list(NORM_REGISTRY._module_dict.keys())
#: axial_dw keeps the channel width (no out_c), so it cannot open a backbone.
CONV_TYPES = ["standard", "depthwise_separable"]
SHAPES = {"2d": (2, 1, 28, 28), "3d": (2, 1, 32, 32, 32)}
#: Shrunk widths keep the sweep fast; `small_input` stops the stride-32
#: backbones collapsing the test inputs to a single voxel, where InstanceNorm
#: is undefined.
MODEL_PARAMS = {
    "simple_cnn": {"channels": [4, 8], "hidden_features": 16},
    "resnet": {"depths": [1, 1, 1, 1], "widths": [8, 8, 16, 16], "small_input": True},
    "resnet18": {"widths": [8, 8, 16, 16], "small_input": True},
    "mobilenet": {"variant": "small", "width_mult": 0.25, "small_input": True},
    "mobilenet_v3": {"variant": "large", "width_mult": 0.25, "small_input": True},
    "efficientnet": {"variant": "b0", "small_input": True},
    "mobilevit": {"variant": "xxs", "small_input": True},
}


@pytest.mark.unit
@pytest.mark.parametrize("arch_name", ARCHITECTURES)
@pytest.mark.parametrize("dimensions", list(SHAPES))
@pytest.mark.parametrize("conv_type", CONV_TYPES)
@pytest.mark.parametrize("norm_type", NORM_TYPES)
@pytest.mark.parametrize("network_type", ["ann", "snn"])
def test_architecture_forward(make_config, arch_name, dimensions, conv_type, norm_type, network_type):
    config = make_config(
        architecture=arch_name,
        dimensions=dimensions,
        conv_type=conv_type,
        norm_type=norm_type,
        network_type=network_type,
        input_shape=SHAPES[dimensions],
        model_params=MODEL_PARAMS[arch_name],
    )
    model = build_model(config).eval()

    with torch.no_grad():
        output = model(torch.randn(config.input_shape))

    assert output.shape == (config.input_shape[0], config.out_channels)


@pytest.mark.unit
@pytest.mark.parametrize("arch_name, model_params", [
    ("resnet18", {}),
    ("mobilenet", {"variant": "large"}),
    ("mobilenet", {"variant": "small"}),
    ("efficientnet", {"variant": "b0"}),
    ("mobilevit", {"variant": "xxs"}),
    ("mobilevit", {"variant": "xs"}),
    ("mobilevit", {"variant": "s"}),
])
@pytest.mark.parametrize("network_type", ["ann", "snn"])
def test_default_variants_forward(make_config, arch_name, model_params, network_type):
    """Full-size variants with their stride-2 stems on an ImageNet-like input."""
    config = make_config(
        architecture=arch_name,
        in_channels=3,
        input_shape=(2, 3, 64, 64),
        network_type=network_type,
        model_params=model_params,
    )
    model = build_model(config).eval()

    with torch.no_grad():
        output = model(torch.randn(config.input_shape))

    assert output.shape == (2, config.out_channels)


@pytest.mark.unit
def test_input_shape_follows_linked_in_channels(make_config):
    config = make_config(in_channels=3, input_shape=(1, 1, 28, 28))
    assert config.input_shape == (1, 3, 28, 28)


@pytest.mark.unit
def test_invalid_enum_value_is_rejected(make_config):
    with pytest.raises(ValueError, match="network_type"):
        make_config(network_type="quantum")
