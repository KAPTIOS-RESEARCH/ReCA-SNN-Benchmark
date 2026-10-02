# Step-by-Step Guide to Creating a New Model

To add a new architecture (e.g. `my_resnet`), follow these steps.

## Step 1: Define the Backbone

Create `src/models/architectures/my_resnet/net.py`. Build every layer through the registries instead of instantiating `nn.Conv2d` & co. directly, so the same blueprint works for 2D/3D and ANN/SNN.

```python
from torch import nn
from src.models.architectures import BACKBONE_REGISTRY
from src.models.architectures.base import BaseModel
from src.models.config import ModelConfig
from src.models.layers import ACT_REGISTRY, BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.utils import LayerProvider


@BACKBONE_REGISTRY.register("my_resnet")
class MyResNet(BaseModel):
    def __init__(self, config: ModelConfig, width: int = 64):
        super().__init__(config.checkpoint_path)
        # conv -> norm (config.norm_type) -> act (ReLU for ANN, LIF for SNN)
        self.stem = BLOCK_REGISTRY.get("conv_norm_act")(config, config.in_channels, width, kernel_size=7, stride=2)
        self.pool = POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1)
        self.flatten = LayerProvider.get_backend_class(config, "Flatten")(1)
        self.head = LayerProvider.get_backend_class(config, "Linear")(width, config.out_channels)
        # ...
```

Keyword arguments of `__init__` (here `width`) are filled from `model_config.model_params`.

## Step 2: Register the Blueprint

Create `src/models/architectures/my_resnet/__init__.py` containing `from . import net`, and import the package in `src/models/architectures/__init__.py` so the decorator runs:

```python
from . import simple_cnn
from . import my_resnet
```

`tests/test_architectures.py` picks every registered backbone up automatically and checks its forward pass for ANN/SNN, 2D/3D, and every conv/norm type.

## Step 3: Point a Config at it

```yaml
# config/tasks/classification/model.yaml
model_config:
  architecture: my_resnet
  network_type: snn
  model_params:
    width: 64
```

## Step 4 (optional): Define a new Task

If you need a different loss, metrics or training logic, add a `LightningModule` in `src/tasks/`, register it with `@TASK_REGISTRY.register("<name>")`, import it from `src/tasks/__init__.py`, and give it a `config/tasks/<name>/` folder.

## Building in Python

```python
from src.models.config import ModelConfig
from src.models.builder import build_model, build_task

config = ModelConfig(
    in_channels=1,
    out_channels=10,
    input_shape=(1, 1, 28, 28),
    architecture="my_resnet",
    dimensions="2d",        # Conv2d / BatchNorm2d / MaxPool2d ...
    conv_type="standard",
    norm_type="batch",
    pool_type="max_pooling",
    network_type="snn",     # spikingjelly layers, LIF neurons, SpikingWrapper
)
model = build_model(config)
task = build_task(config, "classification")
```
