# via_rsnn

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/Lightning-792EE5?style=for-the-badge&logo=lightning&logoColor=white)
![MLFlow](https://img.shields.io/badge/MLFlow-000000?style=for-the-badge&logo=mlflow&logoColor=white)
![CodeCarbon](https://img.shields.io/badge/CodeCarbon-00C853?style=for-the-badge&logo=leaflet&logoColor=white)

ANN and SNN experiments built on the Neural Weaver template

**Corresponding Author:** Brad Niepceron <brad.niepce@kaptios.com>

---

## 1. Installation

### Install pyenv

```bash
curl -fsSL https://pyenv.run | bash
```

Export variables in `.bashrc`

```bash
export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - bash)"
```

### Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Setup Project

```bash
git clone <repository-url>
cd via-rsnn
uv venv
source .venv/bin/activate
uv sync              # uv sync --extra cuda  -> cupy backend for SNNs on GPU
```

## 2. Tracking

This project uses **MLFlow** for experiment tracking. Create a `.env` file from the example and add your credentials:

```bash
cp .env.example .env
nano .env

MLFLOW_TRACKING_URI="http://localhost:5000"
MLFLOW_TRACKING_USERNAME="admin"
MLFLOW_TRACKING_PASSWORD="password"
```

For a quick local run without a server, `MLFLOW_TRACKING_URI="sqlite:///mlflow.db"` works too.

Each run is named `<architecture>_<dimensions>_<network_type>_<timestamp>` and tagged with the same fields. It logs the merged config (`configs/config.yaml`), the best checkpoint and the ONNX export (`checkpoints/`), per-epoch validation confusion matrices, and CodeCarbon energy/emissions.

### 2.1. Use Claude with an MLFlow MCP for experiment analyses

```bash
claude mcp add mlflow-mcp -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  -- uv run --with "mlflow-mcp" mlflow mcp run
```

Or add it to a project-local `.mcp.json`:

```json
{
  "mcpServers": {
    "mlflow": {
      "command": "uvx",
      "args": ["mlflow-mcp"],
      "env": {
        "MLFLOW_TRACKING_URI": "http://localhost:5000",
        "MLFLOW_TRACKING_USERNAME": "admin",
        "MLFLOW_TRACKING_PASSWORD": "password"
      }
    }
  }
}
```

## 3. Run training

Runs follow the **PyTorch Lightning CLI** workflow: a task is fully described by a YAML file.

The template ships one task: **MNIST classification**, trainable as an ANN or an SNN from the same config.

```bash
# ANN (default)
python main.py fit --config ./config/tasks/classification/train.yaml

# SNN: same blueprint, spikingjelly layers + LIF neurons, rate-coded over n_steps
python main.py fit --config ./config/tasks/classification/train.yaml \
    --model.model_config.network_type snn

# Smoke test: one batch, no logging or checkpointing
python main.py fit --config ./config/tasks/classification/debug.yaml
```

Any key can be overridden the same way (`--data.batch_size 128`, `--trainer.max_epochs 5`, `--model.model_config.snn_config.n_steps 8`, ...). See the [**Lightning documentation**](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli_advanced.html).

### 3.1. Config layout

Configs are composed from small files with the `${include:<path>}` resolver (paths relative to the repo root):

```
config/
├── composition/             # shared across tasks
│   ├── callbacks.yaml       # checkpoint, memory guard, ONNX export, CodeCarbon, early stopping
│   ├── optimizer.yaml
│   ├── lr_scheduler.yaml
│   └── trainers/{base,debug}.yaml
└── tasks/
    └── classification/
        ├── model.yaml       # task + ModelConfig (architecture, ann/snn, snn_config, ...)
        ├── dataset.yaml     # MNISTDataModule
        ├── train.yaml       # trainer/base + model + data + optimizer + scheduler
        └── debug.yaml       # same, with trainer/debug
```

`model_config.in_channels` and `model_config.out_channels` are **not** written in the YAML: `main.py` links them from the datamodule's `input_channels` and `num_classes`. Any new datamodule must expose both attributes.

### 3.2. SNN options

`model.model_config.snn_config` (only read when `network_type: snn`):

| key | default | meaning |
| --- | --- | --- |
| `n_steps` | `2` | timesteps the static input is replayed for |
| `readout` | `rate` | `rate`: mean of per-step outputs; `membrane`: final potential of a non-spiking LIF integrator |
| `mpp_std` | `0.0` | std of training-time Gaussian noise on membrane potentials (regularizer) |
| `channel_as_time` | `false` | step over depth (5-D) or channels (4-D) instead of repeating the input |

## 4. Custom callbacks

### 4.1. Pre-flight memory guard

`src.callbacks.memory_guard.MemoryGuardCallback` estimates the peak memory of one training step **before** the model is moved to the device, and aborts the run if it does not fit.

The model is rebuilt on PyTorch's `meta` device (shapes only, zero allocation) and a traced forward pass counts activation memory (for SNNs, every timestep), combined with parameter, gradient, optimizer-state and precision-dependent terms. The result is compared against free VRAM on GPU runs, or available RAM on CPU runs:

```
[MemoryGuard] Estimated training peak for 'simple_cnn' on cuda:0 (free VRAM, 31.4 GiB total):
  ...
  estimated peak           :    1.31 GiB
[MemoryGuard] OK — estimated peak is 4% of available memory.
```

Above `max_memory_fraction` (default 90%) a `MemoryGuardError` is raised; above `warn_memory_fraction` (75%) a warning is logged. The optimizer family cannot be introspected at setup time, so keep its `optimizer` argument in step with `config/composition/optimizer.yaml`.

### 4.2. ONNX export

`src.callbacks.export.ONNXExportCallback` writes `model.onnx` (opset 18, batch-dynamic) at the end of `fit`. Set `edge: True` to also write a static-shape, low-opset `model_edge.onnx` for TensorRT / Jetson targets.

## 5. Extending the template

- **New architecture**: register it in `src/models/architectures/` — see [docs/usage.md](./docs/usage.md) and [docs/design_patterns.md](./docs/design_patterns.md).
- **New dataset**: add a `LightningDataModule` under `src/data/<name>/` exposing `input_channels` and `num_classes` (or whatever your task links), export it from `src/data/__init__.py`, and add a `dataset.yaml`.
- **New task**: add a `LightningModule` under `src/tasks/`, register it in `TASK_REGISTRY`, and create `config/tasks/<task>/{model,dataset,train,debug}.yaml`.

## 6. Run tests

```bash
uv run pytest                 # everything
uv run pytest -m unit         # fast, isolated
uv run pytest -m integration  # CLI/config composition and short fit loops (no download)
```

## 7. Dynamic GitLab CI pipeline

Experiments are declared in `jobs/*.yaml` and expanded into one GitLab job each:

```yaml
config: ./config/tasks/classification/train.yaml

experiments:
  - name: mnist_${network}
    run_group: mnist classification      # shared MLflow tag for the sweep
    matrix:
      network: [ann, snn]                # cartesian product -> mnist_ann, mnist_snn
    overrides:
      - ${include:jobs/composition/networks/${network}.yaml}
```

`overrides` is a list of layers deep-merged in order; each layer maps a dotted CLI key to a value, and `${include:...}` pulls a layer from `jobs/composition/`.

```bash
python generate_pipeline.py jobs/base.yaml   # writes generated-pipeline.yml
```

`.gitlab-ci.yml` runs `build-image → generate-pipeline → trigger-experiments`. Training jobs run on `via-rsnn-train:latest`, built from `Dockerfile.ci` into the GPU runner's local Docker store whenever `pyproject.toml`, `uv.lock` or `Dockerfile.ci` change.
