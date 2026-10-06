# Available Backbones

Set `architecture` and `model_params` in `config/tasks/classification/model.yaml`. All of them build for 2D/3D and ANN/SNN.

| `architecture` | Model | `model_params` (defaults) |
|---|---|---|
| `simple_cnn` | Conv stack + MLP head | `channels: [32, 64]`, `hidden_features: 128` |
| `resnet18` / `resnet` | ResNet-18 (He et al., 2016) | `depths: [2, 2, 2, 2]` (`[3, 4, 6, 3]` = ResNet-34), `widths: [64, 128, 256, 512]`, `small_input: false` |
| `mobilenet` / `mobilenet_v3` | MobileNetV3 (Howard et al., 2019) | `variant: large` (or `small`), `width_mult: 1.0`, `dropout: 0.2`, `small_input: false` |
| `efficientnet` | EfficientNet (Tan & Le, 2019) | `variant: b0` (`b0`-`b7`), `stochastic_depth_prob: 0.2`, `dropout: null` (variant default), `small_input: false` |
| `mobilevit` | MobileViT ([arXiv:2110.02178](https://arxiv.org/abs/2110.02178)) | `variant: s` (or `xs`, `xxs`), `patch_size: 2`, `num_heads: 4`, `classifier_dropout: 0.1`, `small_input: false` |
| `via_rcsnn_old` | Standalone port of the earlier ViA-CRSNN | `patch_size: 16`, `patch_overlap: 0.7`, `embed_dim: 64`, `n_hidden: 1000`, `n_hidden_RNN: 500`, `n_steps: 5`, `beta: 0.8`, `threshold: 0.5`, `lm_spk_num: 0.001` |

The ImageNet backbones downsample by 32, so a 28x28 MNIST image ends up 1x1. `small_input: true` uses a stride-1 stem (and, for ResNet, drops the max-pool) to keep more resolution on small images. At 3 input channels and 1000 classes, ResNet-18, MobileNetV3 and EfficientNet match torchvision's parameter counts exactly, and MobileViT matches the paper (XXS 1.3M, XS 2.3M, S 5.6M). No pretrained weights are loaded.

In SNN mode, every activation becomes a LIF neuron, including MobileViT's transformer FFNs. MobileViT's attention softmax, the squeeze-excitation gates and LayerNorm stay real-valued.

`via_rcsnn_old` is a 2-D SNN with its own temporal loop; it is not wrapped by the generic SNN wrapper. Select it by setting `model_config.architecture: via_rcsnn_old`. Its class output width comes from `model_config.out_channels`.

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
    input_shape=(1, 1, 28, 28),  # linked from the datamodule by main.py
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
