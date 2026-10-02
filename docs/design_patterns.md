# Design Patterns used in our code

## 1. The Strategy Pattern (The Core)

This is the most prominent pattern in the code. Instead of a model deciding how to convolve or activate, it delegates that "strategy" to the registries.

* **The Problem:** Hard-coding `nn.Conv2d` makes a model useless for 3D data or Spiking Neurons.
* **The Solution:** The `SimpleCNN` uses a "Strategy Selector" (`CONV_REGISTRY.get`). The "Strategy" (2D vs 3D) is swapped at runtime based on the `ModelConfig`.

## 2. The Factory Method Pattern

The `build_model` function and your `LayerProvider` act as **Factories**.

* **The Intent:** To provide a single interface for creating objects without specifying the exact class of the object that will be created.
* **In Practice:** You ask for a "standard" convolution. The factory (`LayerProvider`) looks at the environment (SNN vs ANN) and the requirements (2D vs 3D) and "manufactures" the correct PyTorch or SpikingJelly class for you.

## 3. The Registry Pattern (Service Locator)

Your `Registry` class is a specialized version of the **Service Locator** pattern.

* **The Intent:** To decouple the *definition* of a component from its *usage*.
* **In Practice:** By using decorators (`@BACKBONE_REGISTRY.register`), you can add new architectures in separate files without ever touching the `builder.py` file. This follows the **Open/Closed Principle** (Open for extension, closed for modification).

## 4. The Dependency Injection Pattern

The `ModelConfig` is "injected" into every layer and backbone.

* **The Intent:** To ensure that low-level components are aware of the global state (like `network_type`) without using global variables.
* **In Practice:** Passing `config` into the `__init__` of every block allows those blocks to configure themselves dynamically (e.g., deciding whether to include a Squeeze-and-Excitation block based on dimension).