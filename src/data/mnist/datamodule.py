import torch
import lightning as L
from torch.utils.data import random_split, DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms


class MNISTDataModule(L.LightningDataModule):
    """MNIST digits, 28x28 greyscale, 10 classes.

    `input_channels`, `num_classes` and `image_shape` are read by main.py to
    fill the model's `in_channels` / `out_channels` / `input_shape`: any new
    datamodule must expose all three.
    """

    input_channels = 1
    num_classes = 10
    image_shape = (28, 28)

    def __init__(
        self,
        data_path: str = "./data",
        batch_size: int = 64,
        num_workers: int = 4,
        val_size: int = 5000,
        split_seed: int = 42,
    ):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_size = val_size
        self.split_seed = split_seed
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

    def prepare_data(self):
        MNIST(self.data_path, train=True, download=True)
        MNIST(self.data_path, train=False, download=True)

    def setup(self, stage: str):
        if stage in ("fit", "validate"):
            mnist_full = MNIST(self.data_path, train=True, transform=self.transform)
            self.mnist_train, self.mnist_val = random_split(
                mnist_full,
                [len(mnist_full) - self.val_size, self.val_size],
                generator=torch.Generator().manual_seed(self.split_seed),
            )

        if stage == "test":
            self.mnist_test = MNIST(self.data_path, train=False, transform=self.transform)

        if stage == "predict":
            self.mnist_predict = MNIST(self.data_path, train=False, transform=self.transform)

    def _loader(self, dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self):
        return self._loader(self.mnist_train, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.mnist_val)

    def test_dataloader(self):
        return self._loader(self.mnist_test)

    def predict_dataloader(self):
        return self._loader(self.mnist_predict)
