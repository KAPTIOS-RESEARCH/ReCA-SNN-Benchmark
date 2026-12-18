# ReCA-SNN

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/Lightning-792EE5?style=for-the-badge&logo=lightning&logoColor=white)
![MLFlow](https://img.shields.io/badge/MLFlow-000000?style=for-the-badge&logo=mlflow&logoColor=white)
![CodeCarbon](https://img.shields.io/badge/CodeCarbon-00C853?style=for-the-badge&logo=leaflet&logoColor=white)


**Corresponding Author:** Kenza Garreau <kenza.garreau@kaptios.com>

---

ReCA-SNN is a light-weight attention-based spiking neural network for medical image classification tasks. This repository supports experimental comparison between ResNet18, E-SpikFormer, MobileNetV3 and ReCA-SNN (and its variant) on the MedMNIST dataset collection. Training and evaluation pipelines are implemented in PyTorch framework. Metrics including energy consumption (kWh), accuracy, and AUROC, are tracked using Weights & Biases (W&B) and Comet-ML.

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
cd recasnn-benchmark
uv venv
source .venv/bin/activate
uv sync              # uv sync --extra cuda  -> cupy backend for SNNs on GPU
# Blackwell GPUs (RTX 50xx, sm_120) need PyTorch's CUDA 13.2 build instead of the default CUDA 12.6 one:
#   uv sync --extra cuda --group blackwell --no-group cu126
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

Runs log through `src.loggers.EpochMLFlowLogger`: every metric's MLflow step is the epoch (not Lightning's optimizer step), so MLflow charts show epochs on the x-axis. Only epoch-level metrics are logged; the per-batch `train_loss` stays on the progress bar, and MLflow gets `train_loss_epoch`. A test run after training lands one step past the last epoch.

Each run is named `<architecture>_<dimensions>_<network_type>_<timestamp>` and tagged with the same fields. It logs the merged config (`configs/config.yaml`), the best checkpoint and the ONNX export (`checkpoints/`), per-epoch validation confusion matrices, and CodeCarbon energy (kWh) and emissions (kg CO2eq) per epoch for each phase: `training_*`, `validation_*` and `testing_*` (every epoch with `test_every_epoch`, otherwise once for the final test).

## 2. Run training

Runs follow the **PyTorch Lightning CLI** workflow: a task is fully described by a YAML file.

The template ships one task: **MNIST classification**, trainable as an ANN or an SNN from the same config.

```bash
# ANN (default)
python main.py fit --config ./config/tasks/classification/train.yaml

# ANN (no logs from Lighthning to MLflow, no ONNX files)
python3 main.py fit \
  --config ./config/tasks/classification/train.yaml \
  --trainer.logger false \ 
  --upload_models false

# SNN: same blueprint, spikingjelly layers + LIF neurons, rate-coded over n_steps
python main.py fit --config ./config/tasks/classification/train.yaml \
    --model.model_config.network_type snn

# Smoke test: one batch, no logging or checkpointing
python main.py fit --config ./config/tasks/classification/debug.yaml
```

Any key can be overridden the same way (`--data.batch_size 128`, `--trainer.max_epochs 5`, `--model.model_config.snn_config.n_steps 8`, ...). See the [**Lightning documentation**](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli_advanced.html).

### 2.1. Config layout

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
        ├── mnist/dataset.yaml     # MNISTDataModule (default)
        ├── medmnist/dataset.yaml  # MedMNISTDataModule (swap in with --data)
        ├── train.yaml       # trainer/base + model + data + optimizer + scheduler
        └── debug.yaml       # same, with trainer/debug
```

`model_config.in_channels`, `model_config.out_channels` and `model_config.input_shape` are **not** written in the YAML: `main.py` links them from the datamodule's `input_channels`, `num_classes` and `image_shape`. Any new datamodule must expose all three. `model_config.dimensions` is still set by hand, and must be `3d` for volumetric data.

### 2.2. Datasets

| datamodule | config | notes |
| --- | --- | --- |
| `MNISTDataModule` | `mnist/dataset.yaml` (default) | 28x28 digits, 10 classes |
| `MedMNISTDataModule` | `medmnist/dataset.yaml` | [MedMNIST+](https://github.com/MedMNIST/MedMNIST/blob/main/on_medmnist_plus.md): `flag` picks the subset, `size` the resolution |

```bash
# OCTMNIST at 128x128 on ResNet-18
python main.py fit --config ./config/tasks/classification/train.yaml \
    --data ./config/tasks/classification/medmnist/dataset.yaml \
    --data.init_args.flag octmnist --data.init_args.size 128 \
    --model.model_config.architecture resnet18 --model.model_config.model_params '{}'

# A 3D subset needs a 3D model
python main.py fit --config ./config/tasks/classification/train.yaml \
    --data ./config/tasks/classification/medmnist/dataset.yaml \
    --data.init_args.flag nodulemnist3d --data.init_args.size 64 \
    --model.model_config.dimensions 3d
```

- **2D subsets** (`size` 28/64/128/224): `pathmnist`, `dermamnist`, `octmnist`, `pneumoniamnist`, `retinamnist`, `breastmnist`, `bloodmnist`, `tissuemnist`, `organamnist`, `organcmnist`, `organsmnist`.
- **3D subsets** (`size` 28/64): `organmnist3d`, `nodulemnist3d`, `adrenalmnist3d`, `fracturemnist3d`, `vesselmnist3d`, `synapsemnist3d`.
- `chestmnist` is multi-label and is rejected by the softmax classification task.
- The official train/val/test splits are used. Files download once to `data_path` (`<flag>[_<size>].npz`).
- `as_rgb: true` turns greyscale into 3 channels. `mmap_mode: "r"` reads the large 128/224 files from disk instead of RAM; the first run unpacks the `.npz` to `.npy` files next to it, doubling that dataset's disk use.
- When switching `architecture` on the CLI, also override `model_params`, so values meant for another architecture aren't passed to it.

**K-fold cross-validation.** `fold: k` (with `num_folds`, `fold_seed`) pools the official train and val splits and splits them into `num_folds` stratified folds. Fold `k` is the validation set (early stopping, checkpoint selection), and the official test split stays held out for every fold. `fold: null` (default) uses the official splits. A fixed `fold_seed` gives every model identical folds, so models can be compared fold by fold.

After `fit`, every run is scored on the test split using the best checkpoint, and only then uploads its checkpoint and ONNX export to MLflow. `--upload_models false` keeps those two files local; metrics and figures are logged either way. `--model.plot_every_n_epochs N` logs the validation confusion-matrix and ROC images every N epochs and on the last one, instead of every epoch. `--model.test_every_epoch true` instead scores the test split after every validation epoch and logs `test_*` epoch-wise (same step as `val_*`), so train/val/test curves can be compared; the test after `fit` is then skipped, and the CV summary reports each run's test scores from its lowest-`val_loss` epoch. Test scores never steer training: checkpointing and early stopping still monitor `val_loss`. `jobs/base.yaml` sets the upload and plot options (`false`, `10`) for the cross-validation folds, because uploads to the MLflow server are slow. Runs are tagged `dataset`, `image_size`, `fold` (when set) and `seed`, and named `<arch>_<dims>_<network>_<dataset>[_f<k>]_s<seed>_<timestamp>`.

Generated GitLab training jobs retain `logs/<run_name>/model.ckpt` as a downloadable job artifact indefinitely, even when MLflow uploads are disabled. The checkpoint callback uses `save_top_k: 1`, so this is the single best checkpoint by `val_loss` for that run, not a checkpoint from every epoch.

### 2.3. SNN options

`model.model_config.snn_config` (only read when `network_type: snn`):

| key | default | meaning |
| --- | --- | --- |
| `n_steps` | `4` | timesteps the static input is replayed for |
| `readout` | `rate` | `rate`: mean of per-step outputs; `membrane`: final potential of a non-spiking LIF integrator |
| `mpp_std` | `0.0` | std of training-time Gaussian noise on membrane potentials (regularizer) |
| `channel_as_time` | `false` | step over depth (5-D) or channels (4-D) instead of repeating the input |

## 3. Custom callbacks

### 3.1. ONNX export

`src.callbacks.export.ONNXExportCallback` writes `model.onnx` (opset 18, batch-dynamic) at the end of `fit`. Set `edge: True` to also write a static-shape, low-opset `model_edge.onnx` for TensorRT / Jetson targets.

## 5. Extending the template

- **New architecture**: register it in `src/models/architectures/` — see [docs/usage.md](./docs/usage.md) and [docs/design_patterns.md](./docs/design_patterns.md).
- **New dataset**: add a `LightningDataModule` under `src/data/<name>/` exposing `input_channels`, `num_classes` and `image_shape` (or whatever your task links), export it from `src/data/__init__.py`, and add a `dataset.yaml`.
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
  - name: ${model}_${dataset}_224_${network}_s${seed}
    run_group: ${model}_${pipeline_timestamp}   # one MLflow parent run per model per pipeline
    matrix:                                      # cartesian product
      model: [resnet18]
      dataset: [pneumoniamnist, breastmnist]
      network: [ann]
      seed: [0, 1, 2]                            # repeated runs on the official splits
    overrides:
      - data.init_args.flag: ${dataset}
        seed_everything: ${seed}
        model.model_config.architecture: ${model}
      - ${include:jobs/composition/networks/${network}.yaml}
```

`overrides` is a list of layers deep-merged in order; each layer maps a dotted CLI key to a value, and `${include:...}` pulls a layer from `jobs/composition/`. `${pipeline_timestamp}` is taken once per generated pipeline. For k-fold cross-validation instead of seeds, use a `fold: [0, 1, 2]` axis with `data.init_args.fold: ${fold}` and `data.init_args.num_folds: 3`.

**Run groups.** Every run with a `run_group` tag nests under one MLflow parent run named after the group; the first job creates it. A final `summarize-cv` stage, which runs even if some jobs failed, calls `summarize_cv.py` on each group. For every (model, dataset) pair, it logs to the parent run:

- `<pair>/<metric>_mean` and `_std` per epoch (step = epoch) for `train_loss_epoch`, `val_loss`, `train_acc` and the val metrics, which MLflow can chart directly;
- `<pair>/test_<metric>_mean` / `_std` over the runs' (seeds' or folds') test scores, and `<pair>/n_runs`;
- an image `<pair>_cv_curves`, with mean ± 1 std bands per curve (dashed where early stopping left fewer than all runs);
- an image `cv_test_summary`, with test mean ± std per pair; and `cv_summary.json` with all the numbers;
- both figures as vector PDFs under `figures/` (`<pair>_cv_curves.pdf`, `cv_test_summary.pdf`).

Run it by hand with `python summarize_cv.py --run-group resnet18_20261002_141500`.

```bash
python generate_pipeline.py jobs/base.yaml
```

`.gitlab-ci.yml` runs `build-image → generate-pipeline → trigger-experiments`. Training jobs run on `via-rsnn-train:latest`, built from `Dockerfile.ci` into the GPU runner's local Docker store. `build-image` runs on every branch pipeline. It rebuilds only when the image is missing or a hash of `pyproject.toml`, `uv.lock` and `Dockerfile.ci` differs from the hash stored on the image.
