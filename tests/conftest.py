import pytest
from src.models.config import ModelConfig


@pytest.fixture
def make_config():
    """ModelConfig for a 1-channel, 10-class 28x28 problem, overridable per test."""
    def _make(**overrides):
        kwargs = dict(
            in_channels=1,
            out_channels=10,
            input_shape=(2, 1, 28, 28),
            architecture="simple_cnn",
            dimensions="2d",
            conv_type="standard",
            norm_type="batch",
            pool_type="max_pooling",
            network_type="ann",
            model_params={"channels": [4, 8], "hidden_features": 16},
        )
        kwargs.update(overrides)
        return ModelConfig(**kwargs)
    return _make
