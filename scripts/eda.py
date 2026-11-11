import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from datasets.cifar100 import CIFAR100, Split


DATA_ROOT = ROOT / 'data'
VAL_FRACTION = 0.1
BATCH_SIZE = 512


def _build_loader() -> DataLoader[Any]:
    dataset = CIFAR100(
        root=DATA_ROOT,
        split='train',
        percentage=100.0,
        val_fraction=VAL_FRACTION,
        transform=transforms.ToTensor(),
        download=True,
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )


def _build_raw_dataset(
    split: Split,
) -> CIFAR100:
    return CIFAR100(
        root=DATA_ROOT,
        split=split,
        percentage=100.0,
        val_fraction=VAL_FRACTION,
        download=True,
    )


def _channel_mean_std(
    loader: DataLoader[Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros(
        3,
        dtype=torch.float64,
    )
    sums_sq = torch.zeros(
        3,
        dtype=torch.float64,
    )
    count = 0

    for images, _ in loader:
        images = images.to(dtype=torch.float64)
        sums += images.sum(dim=(0, 2, 3))
        sums_sq += (images**2).sum(dim=(0, 2, 3))
        count += images.size(0) * images.size(2) * images.size(3)

    if count == 0:
        raise ValueError('dataset split is empty')

    mean = sums / count
    variance = sums_sq / count - mean**2
    return mean, variance.clamp_min(0).sqrt()


def _image_size_counts(
    split: Split,
) -> Counter[tuple[int, int]]:
    dataset = _build_raw_dataset(split)
    sizes: Counter[tuple[int, int]] = Counter()

    for index in range(len(dataset)):
        image, _ = dataset[index]
        size: tuple[int, int] = image.size
        sizes[size] += 1

    return sizes


def check_mean_std() -> None:
    mean, std = _channel_mean_std(_build_loader())
    print(f'mean=({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})')
    print(f'std=({std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f})')


def check_image_sizes() -> None:
    for split in ('train', 'valid', 'test'):
        sizes = _image_size_counts(split)

        if len(sizes) != 1:
            raise ValueError(f'{split}: mixed image sizes: {sorted(sizes)}')

        size = next(iter(sizes))
        print(f'{split}: image_size={size}')


CHECKS: tuple[Callable[[], None], ...] = (
    check_mean_std,
    check_image_sizes,
)


def main() -> None:
    for check in CHECKS:
        check()


if __name__ == '__main__':
    main()
