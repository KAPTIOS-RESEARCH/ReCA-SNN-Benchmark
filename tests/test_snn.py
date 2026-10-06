import pytest
import torch
from spikingjelly.activation_based import neuron
from src.models.builder import build_model
from src.models.config import SNNReadout
from src.models.architectures.via_rcsnn.net import ViARCSNN_new
from src.models.wrapper import SpikingWrapper


@pytest.mark.unit
def test_snn_is_wrapped_with_lif_neurons(make_config):
    model = build_model(make_config(network_type="snn", snn_config={"n_steps": 3}))

    assert isinstance(model, SpikingWrapper)
    assert model.n_steps == 3
    assert any(isinstance(m, neuron.LIFNode) for m in model.modules())


@pytest.mark.unit
def test_native_snn_architecture_is_not_wrapped(make_config):
    model = build_model(
        make_config(
            architecture="via_rcsnn",
            network_type="snn",
            model_params={},
        )
    )

    assert not isinstance(model, SpikingWrapper)
    output = model(torch.randn(1, 1, 28, 28))
    assert isinstance(output, tuple)
    assert len(output) == 3
    assert output[0].shape == (1, 10)


@pytest.mark.unit
def test_native_snn_resets_nested_surrogate_states_between_backwards(make_config):
    model = build_model(
        make_config(
            architecture="via_rcsnn",
            network_type="snn",
            model_params={},
        )
    ).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        firing_rate, reg_loss, _ = model(torch.randn(1, 1, 28, 28))
        loss = torch.nn.functional.cross_entropy(
            firing_rate,
            torch.tensor([1]),
        ) + reg_loss
        loss.backward()
        optimizer.step()


@pytest.mark.unit
def test_legacy_via_rcsnn_is_selectable_and_returns_class_scores(make_config):
    model = build_model(
        make_config(
            architecture="via_rcsnn_old",
            network_type="snn",
            model_params={},
        )
    ).eval()

    assert not isinstance(model, SpikingWrapper)
    assert not isinstance(model, ViARCSNN_new)
    assert model.conv_block[0].__class__.__name__ == "Conv2d"
    assert model.crossATT.__class__.__name__ == "LegacyCrossAttention"
    assert model.patch_embed.__class__.__name__ == "Conv2d"
    with torch.no_grad():
        firing_rate, reg_loss, activity = model(torch.randn(2, 1, 28, 28))

    assert firing_rate.shape == (2, 10)
    assert reg_loss.ndim == 0
    assert activity.ndim == 0


@pytest.mark.unit
def test_legacy_via_rcsnn_supports_consecutive_training_backwards(make_config):
    model = build_model(
        make_config(
            architecture="via_rcsnn_old",
            network_type="snn",
            model_params={},
        )
    ).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        firing_rate, reg_loss, _ = model(torch.randn(1, 1, 28, 28))
        loss = torch.nn.functional.cross_entropy(
            firing_rate,
            torch.tensor([1]),
        ) + reg_loss
        loss.backward()
        optimizer.step()


@pytest.mark.unit
def test_ann_has_no_spiking_neurons(make_config):
    model = build_model(make_config(network_type="ann"))

    assert not isinstance(model, SpikingWrapper)
    assert not any(isinstance(m, neuron.BaseNode) for m in model.modules())


@pytest.mark.unit
@pytest.mark.parametrize("readout", ["rate", "membrane"])
def test_snn_readouts(make_config, readout):
    config = make_config(network_type="snn", snn_config={"n_steps": 2, "readout": readout})
    model = build_model(config).eval()
    assert model.readout == SNNReadout(readout)

    with torch.no_grad():
        out = model(torch.randn(config.input_shape))

    assert out.shape == (config.input_shape[0], config.out_channels)
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_snn_state_is_reset_between_forwards(make_config):
    config = make_config(network_type="snn", snn_config={"n_steps": 2})
    model = build_model(config).eval()
    x = torch.randn(config.input_shape)

    with torch.no_grad():
        first, second = model(x), model(x)

    torch.testing.assert_close(first, second)


@pytest.mark.unit
def test_snn_gradients_flow_through_surrogate(make_config):
    config = make_config(network_type="snn", snn_config={"n_steps": 2, "mpp_std": 0.1})
    model = build_model(config).train()

    model(torch.randn(config.input_shape)).sum().backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
