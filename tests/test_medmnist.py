"""MedMNISTDataModule on small fake `.npz` files, so nothing is downloaded."""
import os
import numpy as np
import pytest
import torch

from src.data import MedMNISTDataModule

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = {"train": 6, "val": 3, "test": 4}


def write_fake_npz(root, flag, size, image_shape, num_classes, monkeypatch=None):
    """Write `<flag>[_<size>].npz` with the official keys."""
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in SPLITS.items():
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, *image_shape), dtype=np.uint8)
        arrays[f"{split}_labels"] = rng.integers(0, num_classes, (n, 1))
    suffix = "" if size == 28 else f"_{size}"
    np.savez(os.path.join(root, f"{flag}{suffix}.npz"), **arrays)


@pytest.mark.unit
@pytest.mark.parametrize("flag, size, image_shape, expected", [
    # (channels, num_classes, sample shape)
    ("octmnist", 64, (64, 64), (1, 4, (1, 64, 64))),
    ("PneumoniaMNIST", 28, (28, 28), (1, 2, (1, 28, 28))),
    ("dermamnist", 128, (128, 128, 3), (3, 7, (3, 128, 128))),
    ("organmnist3d", 64, (64, 64, 64), (1, 11, (1, 64, 64, 64))),
])
def test_loaders(tmp_path, monkeypatch, flag, size, image_shape, expected):
    channels, num_classes, sample_shape = expected
    write_fake_npz(tmp_path, flag.lower(), size, image_shape, num_classes, monkeypatch)
    dm = MedMNISTDataModule(flag=flag, size=size, data_path=str(tmp_path), batch_size=4, num_workers=0)

    assert dm.input_channels == channels
    assert dm.num_classes == num_classes
    assert dm.image_shape == sample_shape[1:]

    dm.prepare_data()  # file exists: must not try to download
    dm.setup("fit")
    dm.setup("test")
    assert [len(dm.train_set), len(dm.val_set), len(dm.test_set)] == list(SPLITS.values())

    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (4, *sample_shape) and x.dtype == torch.float32
    assert -1.0 <= x.min() and x.max() <= 1.0
    assert y.shape == (4,) and y.dtype == torch.long


@pytest.mark.unit
def test_as_rgb_gives_three_channels(tmp_path, monkeypatch):
    write_fake_npz(tmp_path, "breastmnist", 28, (28, 28), 2, monkeypatch)
    dm = MedMNISTDataModule(flag="breastmnist", data_path=str(tmp_path), as_rgb=True, num_workers=0)
    dm.setup("fit")
    assert dm.input_channels == 3
    assert dm.train_set[0][0].shape == (3, 28, 28)


@pytest.mark.unit
def test_mmap_mode_reads_from_disk(tmp_path):
    write_fake_npz(tmp_path, "pathmnist", 64, (64, 64, 3), 9)
    in_ram = MedMNISTDataModule(flag="pathmnist", size=64, data_path=str(tmp_path), num_workers=0)
    on_disk = MedMNISTDataModule(flag="pathmnist", size=64, data_path=str(tmp_path), num_workers=0, mmap_mode="r")
    for dm in (in_ram, on_disk):
        dm.prepare_data()
        dm.setup("fit")

    assert os.path.exists(tmp_path / "pathmnist_64" / "train_images.npy")
    assert isinstance(on_disk.train_set.images, np.memmap)
    assert not isinstance(in_ram.train_set.images, np.memmap)
    x_ram, y_ram = in_ram.train_set[2]
    x_disk, y_disk = on_disk.train_set[2]
    assert torch.equal(x_ram, x_disk) and y_ram == y_disk


@pytest.mark.unit
def test_missing_file_without_download(tmp_path):
    dm = MedMNISTDataModule(flag="octmnist", data_path=str(tmp_path), download=False)
    with pytest.raises(FileNotFoundError):
        dm.prepare_data()


@pytest.mark.unit
@pytest.mark.parametrize("kwargs, match", [
    ({"flag": "chestmnist"}, "multi-label"),
    ({"flag": "notamnist"}, "Unknown MedMNIST flag"),
    ({"flag": "organmnist3d", "size": 128}, "not available"),
    ({"flag": "octmnist", "size": 32}, "not available"),
    ({"flag": "octmnist", "mmap_mode": "r+"}, "mmap_mode"),
])
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MedMNISTDataModule(**kwargs)


@pytest.mark.integration
def test_cli_links_medmnist_into_model(tmp_path, monkeypatch):
    """`--data <medmnist/dataset.yaml>` swaps the dataset and the model follows."""
    write_fake_npz(tmp_path, "dermamnist", 64, (64, 64, 3), 7, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    from main import CustomLightningCLI

    built = CustomLightningCLI(
        run=False,
        args=[
            "--config", os.path.join(ROOT, "config/tasks/classification/train.yaml"),
            "--data", os.path.join(ROOT, "config/tasks/classification/medmnist/dataset.yaml"),
            "--data.init_args.flag", "dermamnist",
            "--data.init_args.size", "64",
            "--data.init_args.data_path", str(tmp_path),
        ],
        save_config_callback=None,
        parser_kwargs={"parser_mode": "omegaconf"},
    )
    model_config = built.model.hparams.model_config
    assert model_config["in_channels"] == 3
    assert model_config["out_channels"] == 7
    assert tuple(model_config["input_shape"]) == (1, 3, 64, 64)
    assert built.model(built.model.example_input_array).shape == (1, 7)
