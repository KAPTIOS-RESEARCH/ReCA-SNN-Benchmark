import pytest
import torch
from src.models.builder import build_model
from src.models.architectures import BACKBONE_REGISTRY
from src.models.layers import NORM_REGISTRY

ARCHITECTURES = list(BACKBONE_REGISTRY._module_dict.keys())
NORM_TYPES = list(NORM_REGISTRY._module_dict.keys())
#: axial_dw keeps the channel width (no out_c), so it cannot open a backbone.
CONV_TYPES = ["standard", "depthwise_separable"]
SHAPES = {"2d": (2, 1, 28, 28), "3d": (2, 1, 8, 8, 8)}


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
    )
    model = build_model(config).eval()

    with torch.no_grad():
        output = model(torch.randn(config.input_shape))

    assert output.shape == (config.input_shape[0], config.out_channels)


@pytest.mark.unit
def test_input_shape_follows_linked_in_channels(make_config):
    config = make_config(in_channels=3, input_shape=(1, 1, 28, 28))
    assert config.input_shape == (1, 3, 28, 28)


@pytest.mark.unit
def test_invalid_enum_value_is_rejected(make_config):
    with pytest.raises(ValueError, match="network_type"):
        make_config(network_type="quantum")
