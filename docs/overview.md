# Framework Documentation: Strategy-Driven Deep Learning

This framework is built on the principle of **Inversion of Control**. Instead of hard-coding architectures (e.g., "This is a 2D CNN"), we define **blueprints** that ask a **Registry** for their technical components (SNN vs. ANN, 2D vs. 3D).

## Core Architecture & Concepts

### 1. The Power of Registries

At the heart of the framework are `Registries`. They act as a dictionary for your model components.

* **`BACKBONE_REGISTRY`**: Stores model bodies (`simple_cnn`, `resnet`, `mobilenet`, `efficientnet`, `mobilevit`).
* **`TASK_REGISTRY`**: Stores LightningModules (`classification`, ...).
* **`CONV_REGISTRY` / `NORM_REGISTRY` / `POOL_REGISTRY` / `ACT_REGISTRY` / `BLOCK_REGISTRY` / `REGULARIZATION_REGISTRY`**: Low-level strategy selectors.

### 2. The Model Config (The Controller)

`ModelConfig` (`src/models/config.py`) is the single source of truth. By using Enums and a `__post_init__` hook, it ensures that passing a simple string like `"snn"` or `"3d"` correctly configures the entire pipeline. `SNNConfig` holds the spiking-specific settings (timesteps, readout, membrane noise).

### 3. ANN vs. SNN

* `LayerProvider.get_backend_class` returns `spikingjelly.activation_based.layer.<Name>` for SNNs and `torch.nn.<Name>` for ANNs (falling back to `torch.nn` for layers spikingjelly does not wrap).
* `auto_*` activations (`auto_relu`, `auto_leaky_relu`, `auto_swish`) build a LIF neuron for SNNs and the named activation for ANNs.
* `build_model` wraps SNN backbones in `SpikingWrapper`, which resets neuron state, replays the input for `n_steps` timesteps and reads out the rate or membrane potential.

### 4. The Discovery Mechanism

To avoid `KeyError`, the framework uses a "trigger" system in `__init__.py` files.

* **Registration**: Using the `@REGISTRY.register("name")` decorator.
* **Discovery**: Importing submodules in `__init__.py` to ensure decorators execute before `build_model` is called.

## Extending the Framework

### How to add a New Strategy

To add e.g. "Ghost Convolutions":

1. **Implement**: In `src/models/layers/convolution.py`, add:
```python
@CONV_REGISTRY.register("ghost")
def build_ghost_conv(config, in_c, out_c, **kwargs):
    # Implementation logic here
    return GhostConv(in_c, out_c, **kwargs)
```

2. **Use**: Add `GHOST = "ghost"` to `ConvType`, then set `conv_type: ghost` in your config.

### How to add a New Dimension (e.g., 1D)

1. **Update Enum**: Add `ONE_D = "1d"` to `DimensionType`.
2. **Update the builders**: the layer builders pick their suffix from `config.dimensions`:
```python
suffix = "1d" if config.dimensions == DimensionType.ONE_D else ...
```

## Troubleshooting & Best Practices

### The "Circular Import" Rule

**Never import `builder.py` or `architectures` inside the `layers/` folder.**
Layers are the foundation. They should only import from `utils.py`, `config.py`, or external libraries (Torch/SpikingJelly).

### Why am I getting a `KeyError`?

1. **Check Spelling**: Does the string in `@REGISTRY.register("name")` match `config.architecture`?
2. **Check `__init__.py`**: Did you import the file where the model is defined?
