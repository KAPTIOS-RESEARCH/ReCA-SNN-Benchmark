import os
import zipfile
import numpy as np
import torch
import lightning as L
import medmnist
from medmnist import INFO
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision.datasets.utils import download_url


class MedMNISTSplit(Dataset):
    """One split of a MedMNIST `.npz`, as uint8 images [N, *spatial(, 3)] and
    labels [N, 1]. `images` may be a read-only memmap.

    Samples come out as float tensors [C, *spatial] in [-1, 1] ((x - 0.5) / 0.5,
    as in the MedMNIST benchmarks) and integer class indices.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, rgb_input: bool, as_rgb: bool):
        self.images = images
        self.labels = labels
        self.rgb_input = rgb_input
        self.as_rgb = as_rgb

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index):
        x = torch.from_numpy(np.array(self.images[index], dtype=np.float32)) / 255.0
        # channels-last RGB -> channels-first; greyscale gains a channel axis
        x = x.movedim(-1, 0) if self.rgb_input else x.unsqueeze(0)
        if self.as_rgb and x.shape[0] == 1:
            x = x.expand(3, *x.shape[1:])
        return x, int(self.labels[index][0]) # (x - 0.5) / 0.5, int(self.labels[index][0])


class MedMNISTDataModule(L.LightningDataModule):
    """MedMNIST+ (https://github.com/MedMNIST/MedMNIST): 12 2D and 6 3D
    biomedical datasets with the official train/val/test splits.

    `flag` picks the subset (case-insensitive, e.g. "OCTMNIST", "breastmnist",
    "organmnist3d"). `size` picks the resolution: 28, 64, 128 or 224 for 2D
    subsets, 28 or 64 for 3D ones; the model's `dimensions` must match.

    `input_channels`, `num_classes` and `image_shape` are read by main.py to
    fill the model's `in_channels`, `out_channels` and `input_shape`.

    ChestMNIST is multi-label and is rejected, since the classification task
    trains with softmax cross-entropy. RetinaMNIST (ordinal) is treated as
    plain multi-class, as in the MedMNIST benchmarks.

    `mmap_mode="r"` reads images from disk instead of loading the whole split
    into RAM; worthwhile for the large 128/224 files (PathMNIST-224's train
    split alone is ~13.5 GB). An `.npz` cannot be memory-mapped, so its arrays
    are first unpacked once to `<data_path>/<flag>[_<size>]/<split>_images.npy`
    (doubling disk use for that dataset).

    K-fold cross-validation: with `fold` set, the official train and val
    splits are pooled and divided into `num_folds` stratified folds; fold
    `fold` becomes the validation set (early stopping, checkpoint selection)
    and the others the training set. The official test split is never part of
    a fold, so every fold is scored on the same held-out data and results stay
    comparable with the MedMNIST benchmarks. `fold_seed` fixes the partition,
    so every model sees identical folds. `fold=None` keeps the official splits.
    """

    def __init__(
        self,
        flag: str = "octmnist",
        size: int = 224,
        data_path: str = "./data/medmnist",
        batch_size: int = 64,
        num_workers: int = 4,
        as_rgb: bool = False,
        mmap_mode: str | None = None,
        download: bool = True,
        fold: int | None = None,
        num_folds: int = 5,
        fold_seed: int = 42,
    ):
        super().__init__()
        flag = flag.lower()
        if flag not in INFO:
            raise ValueError(f"Unknown MedMNIST flag '{flag}'. Available: {list(INFO)}")
        info = INFO[flag]
        if info["task"].startswith("multi-label"):
            raise ValueError(
                f"'{flag}' is a multi-label dataset, which the softmax "
                "classification task does not support."
            )

        dataset_cls = getattr(medmnist, info["python_class"])
        if size not in dataset_cls.available_sizes:
            raise ValueError(
                f"Size {size} is not available for '{flag}'. "
                f"Available: {dataset_cls.available_sizes}"
            )
        if mmap_mode not in (None, "r"):
            raise ValueError(f"mmap_mode must be None or 'r', got {mmap_mode!r}")
        if fold is not None and not 0 <= fold < num_folds:
            raise ValueError(f"fold must be in [0, {num_folds}), got {fold}")
        is_3d = issubclass(dataset_cls, medmnist.dataset.MedMNIST3D)

        self.flag = flag
        self.size = size
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.as_rgb = as_rgb
        self.mmap_mode = mmap_mode
        self.download = download
        self.fold = fold
        self.num_folds = num_folds
        self.fold_seed = fold_seed

        self.info = info
        self.task = info["task"]
        self.label_names = [info["label"][str(i)] for i in range(len(info["label"]))]
        self.num_classes = len(self.label_names)
        self.input_channels = 3 if as_rgb else info["n_channels"]
        self.image_shape = (size,) * (3 if is_3d else 2)

    @property
    def _name(self) -> str:
        """`<flag>` at 28, `<flag>_<size>` otherwise: medmnist's file naming."""
        return self.flag if self.size == 28 else f"{self.flag}_{self.size}"

    @property
    def _npz_path(self) -> str:
        return os.path.join(self.data_path, f"{self._name}.npz")

    def prepare_data(self):
        os.makedirs(self.data_path, exist_ok=True)
        if not os.path.exists(self._npz_path):
            if not self.download:
                raise FileNotFoundError(f"{self._npz_path} not found and download=False")
            suffix = "" if self.size == 28 else f"_{self.size}"
            # Called directly: medmnist's own download re-hashes the file on
            # every run and then loads the whole train split into RAM.
            download_url(
                self.info[f"url{suffix}"], self.data_path,
                filename=f"{self._name}.npz", md5=self.info[f"MD5{suffix}"],
            )
        if self.mmap_mode:
            self._unpack_npz()

    def _unpack_npz(self) -> None:
        """Stream every array of the `.npz` (a zip of `.npy` files) to disk
        without loading it, so it can be memory-mapped."""
        out_dir = os.path.join(self.data_path, self._name)
        with zipfile.ZipFile(self._npz_path) as archive:
            for member in archive.namelist():
                target = os.path.join(out_dir, member)
                if not os.path.exists(target):
                    os.makedirs(out_dir, exist_ok=True)
                    archive.extract(member, out_dir)

    def _dataset(self, split: str) -> MedMNISTSplit:
        if self.mmap_mode:
            out_dir = os.path.join(self.data_path, self._name)
            images = np.load(os.path.join(out_dir, f"{split}_images.npy"), mmap_mode=self.mmap_mode)
            labels = np.load(os.path.join(out_dir, f"{split}_labels.npy"))
        else:
            with np.load(self._npz_path) as npz:
                images, labels = npz[f"{split}_images"], npz[f"{split}_labels"]
        rgb_input = self.info["n_channels"] == 3
        return MedMNISTSplit(images, labels, rgb_input=rgb_input, as_rgb=self.as_rgb)

    def fold_indices(self, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(train, val) indices of fold `self.fold` into the pooled train+val
        samples, stratified on `labels` so each fold keeps the class balance."""
        splitter = StratifiedKFold(n_splits=self.num_folds, shuffle=True, random_state=self.fold_seed)
        folds = list(splitter.split(np.zeros(len(labels)), labels))
        return folds[self.fold]

    def setup(self, stage: str):
        if stage in ("fit", "validate"):
            train, val = self._dataset("train"), self._dataset("val")
            if self.fold is None:
                self.train_set, self.val_set = train, val
            else:
                # Index into the two splits instead of concatenating the arrays,
                # so memory-mapped images stay on disk
                pooled = ConcatDataset([train, val])
                labels = np.concatenate([train.labels, val.labels])[:, 0]
                train_idx, val_idx = self.fold_indices(labels)
                self.train_set, self.val_set = Subset(pooled, train_idx), Subset(pooled, val_idx)

        if stage in ("test", "predict"):
            self.test_set = self._dataset("test")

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
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_set)

    def test_dataloader(self):
        return self._loader(self.test_set)

    def predict_dataloader(self):
        return self._loader(self.test_set)
