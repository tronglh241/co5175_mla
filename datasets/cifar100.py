import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import gdown
from torch.utils.data import Dataset
from torchvision import datasets as torchvision_datasets
from torchvision.datasets.utils import check_integrity


Split = Literal['train', 'valid', 'test']

_GDRIVE_FILE_ID = '1l4l7zPuTNhn1FFaEk2NmKtXf6kzmuvNb'
_CIFAR100_DIRNAME = 'cifar-100-python'
_CIFAR100_ARCHIVE = 'cifar-100-python.tar.gz'
_REQUIRED_FILES = ('train', 'test', 'meta')


def _is_cifar100_ready(
    root: Path,
) -> bool:
    dataset_dir = root / _CIFAR100_DIRNAME

    return all((dataset_dir / name).exists() for name in _REQUIRED_FILES)


def _archive_is_valid(archive: Path) -> bool:
    return archive.exists() and check_integrity(
        str(archive),
        torchvision_datasets.CIFAR100.tgz_md5,
    )


def _download_cifar100_archive(root: Path) -> None:
    root.mkdir(
        parents=True,
        exist_ok=True,
    )
    archive = root / _CIFAR100_ARCHIVE

    if _archive_is_valid(archive):
        return

    if archive.exists():
        archive.unlink()

    gdown.download(
        id=_GDRIVE_FILE_ID,
        output=str(archive),
        quiet=False,
        resume=True,
    )

    if not _archive_is_valid(archive):
        if archive.exists():
            archive.unlink()

        raise RuntimeError('Downloaded CIFAR-100 archive failed MD5 verification')


def _validate_arguments(
    split: str,
    percentage: float,
    val_fraction: float,
    max_samples: int | None,
) -> None:
    if split not in ('train', 'valid', 'test'):
        raise ValueError('split must be train, valid, or test')

    if not 0 < percentage <= 100:
        raise ValueError('percentage must be in (0, 100]')

    if not 0 <= val_fraction < 1:
        raise ValueError('val_fraction must be in [0, 1)')

    if max_samples is not None and (
        isinstance(
            max_samples,
            bool,
        )
        or not isinstance(
            max_samples,
            int,
        )
        or max_samples <= 0
    ):
        raise ValueError('max_samples must be a positive integer or None')


def _group_indices_by_class(targets: Sequence[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}

    for index, target in enumerate(targets):
        groups.setdefault(
            int(target),
            [],
        ).append(index)

    return groups


def _shuffled_groups(
    targets: Sequence[int],
    seed: int,
) -> dict[int, list[int]]:
    groups = _group_indices_by_class(targets)
    rng = random.Random(seed)

    for class_index in sorted(groups):
        rng.shuffle(groups[class_index])

    return groups


def _stratified_train_valid_indices(
    targets: Sequence[int],
    percentage: float,
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    groups = _shuffled_groups(
        targets,
        seed,
    )
    train_indices: list[int] = []
    valid_indices: list[int] = []

    for class_index in sorted(groups):
        class_indices = groups[class_index]
        valid_count = math.floor(len(class_indices) * val_fraction)
        valid_indices.extend(class_indices[:valid_count])
        train_pool = class_indices[valid_count:]
        train_indices.extend(train_pool)

    train_target = math.ceil(len(train_indices) * percentage / 100)
    capped = _cap_stratified(
        train_indices,
        targets,
        train_target,
    )
    return capped, valid_indices


def _cap_stratified(
    indices: list[int],
    targets: Sequence[int],
    max_samples: int | None,
) -> list[int]:
    if max_samples is None or len(indices) <= max_samples:
        return indices

    groups: dict[int, list[int]] = {}

    for index in indices:
        groups.setdefault(
            int(targets[index]),
            [],
        ).append(index)

    total = len(indices)
    quotas = {label: max_samples * len(group) // total for label, group in groups.items()}
    remaining = max_samples - sum(quotas.values())
    ranked_labels = sorted(
        groups,
        key=lambda label: (max_samples * len(groups[label]) % total, label),
        reverse=True,
    )

    for label in ranked_labels:
        if remaining == 0:
            break

        if quotas[label] < len(groups[label]):
            quotas[label] += 1
            remaining -= 1

    selected: list[int] = []

    for label in sorted(groups):
        selected.extend(groups[label][: quotas[label]])

    return selected


class CIFAR100(Dataset):
    def __init__(
        self,
        root: str | Path = 'data',
        split: Split = 'train',
        percentage: float = 100.0,
        val_fraction: float = 0.0,
        max_samples: int | None = None,
        seed: int = 42,
        transform: Callable[[Any], Any] | None = None,
        target_transform: Callable[[Any], Any] | None = None,
        download: bool = False,
    ) -> None:
        _validate_arguments(
            split,
            percentage,
            val_fraction,
            max_samples,
        )
        self.split = split
        self.percentage = float(percentage)
        self.val_fraction = float(val_fraction)
        self.max_samples = max_samples
        self.seed = seed
        root_path = Path(root)
        ready = _is_cifar100_ready(root_path)

        if download and not ready:
            _download_cifar100_archive(root_path)

        self._dataset = torchvision_datasets.CIFAR100(
            root=root_path,
            train=split != 'test',
            transform=transform,
            target_transform=target_transform,
            download=download and not ready,
        )

        if split == 'test':
            indices = list(range(len(self._dataset)))
        else:
            train_indices, valid_indices = _stratified_train_valid_indices(
                self._dataset.targets,
                self.percentage,
                self.val_fraction,
                self.seed,
            )
            indices = train_indices if split == 'train' else valid_indices

        capped = _cap_stratified(
            indices,
            self._dataset.targets,
            self.max_samples,
        )
        self.indices = sorted(capped)
        self.targets = [int(self._dataset.targets[index]) for index in self.indices]
        self.classes = self._dataset.classes

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(
        self,
        index: int,
    ) -> Any:
        return self._dataset[self.indices[index]]
