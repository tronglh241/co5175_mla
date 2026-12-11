import argparse
import pickle
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets as torchvision_datasets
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
SUPERCLASS = 'trees'
SAMPLES_PER_CLASS = 8
SAMPLE_SEED = 0
CHANNELS = (
    ('R', '#d64545'),
    ('G', '#008a17'),
    ('B', '#257de0'),
)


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


def _original_train() -> torchvision_datasets.CIFAR100:
    _build_raw_dataset('train')
    return torchvision_datasets.CIFAR100(
        root=DATA_ROOT,
        train=True,
        download=False,
    )


def _train_pixels() -> np.ndarray:
    indices = np.asarray(_build_raw_dataset('train').indices)
    return _original_train().data[indices]


def _coarse_labels() -> tuple[np.ndarray, list[str]]:
    dataset_dir = DATA_ROOT / 'cifar-100-python'

    with (dataset_dir / 'train').open('rb') as file:
        train = pickle.load(
            file,
            encoding='latin1',
        )

    with (dataset_dir / 'meta').open('rb') as file:
        meta = pickle.load(
            file,
            encoding='latin1',
        )

    return np.asarray(train['coarse_labels']), list(meta['coarse_label_names'])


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


def plot_superclass(
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    dataset = _original_train()
    coarse_labels, coarse_names = _coarse_labels()
    fine_labels = np.asarray(dataset.targets)
    members = sorted(set(fine_labels[coarse_labels == coarse_names.index(SUPERCLASS)].tolist()))
    rng = np.random.default_rng(SAMPLE_SEED)
    figure, axes = plt.subplots(
        len(members),
        SAMPLES_PER_CLASS,
        figsize=(6.3, 4.2),
        squeeze=False,
    )

    for row, class_index in enumerate(members):
        samples = rng.choice(
            np.flatnonzero(fine_labels == class_index),
            size=SAMPLES_PER_CLASS,
            replace=False,
        )

        for column, sample in enumerate(samples):
            axis = axes[row, column]
            axis.imshow(
                dataset.data[sample],
                interpolation='nearest',
            )
            axis.set_xticks([])
            axis.set_yticks([])

            for spine in axis.spines.values():
                spine.set_visible(False)

        axes[row, 0].set_ylabel(
            dataset.classes[class_index].replace('_', ' '),
            fontsize=9,
            rotation=0,
            ha='right',
            va='center',
        )

    figure.subplots_adjust(
        wspace=0.05,
        hspace=0.05,
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output,
        bbox_inches='tight',
    )
    plt.close(figure)
    print(f'wrote {output}')


def plot_pixel_histograms(
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pixels = _train_pixels()
    levels = np.arange(256) / 255
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(6.3, 2.2),
        sharey=True,
    )
    panels = zip(
        axes,
        CHANNELS,
        strict=True,
    )

    for channel, (axis, (name, color)) in enumerate(panels):
        values = pixels[..., channel].ravel()
        counts = np.bincount(
            values,
            minlength=256,
        )
        percentages = counts / counts.sum() * 100
        mean = values.mean() / 255
        std = values.std() / 255
        axis.fill_between(
            levels,
            percentages,
            step='mid',
            color=color,
            alpha=0.25,
            linewidth=0,
        )
        axis.step(
            levels,
            percentages,
            where='mid',
            color=color,
            linewidth=1.2,
        )
        axis.axvline(
            mean,
            color='#666666',
            linewidth=0.8,
            linestyle='--',
        )
        axis.text(
            0.97,
            0.95,
            f'$\\mu={mean:.3f}$\n$\\sigma={std:.3f}$',
            transform=axis.transAxes,
            ha='right',
            va='top',
            fontsize=8,
        )
        axis.set_title(
            f'Kênh {name}',
            fontsize=9,
        )
        axis.set_xlim(
            0,
            1,
        )
        axis.set_xlabel(
            'Giá trị điểm ảnh',
            fontsize=8,
        )
        axis.tick_params(labelsize=7)
        axis.grid(
            True,
            axis='y',
            alpha=0.3,
        )
        axis.spines[['top', 'right']].set_visible(False)

    axes[0].set_ylabel(
        'Tỉ lệ điểm ảnh (%)',
        fontsize=8,
    )
    figure.tight_layout()
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output,
        bbox_inches='tight',
    )
    plt.close(figure)
    print(f'wrote {output}')


CHECKS: tuple[Callable[[], None], ...] = (
    check_mean_std,
    check_image_sizes,
)
PLOTS: tuple[tuple[Callable[[Path], None], str], ...] = (
    (plot_superclass, 'eda_superclass.pdf'),
    (plot_pixel_histograms, 'eda_pixel_hist.pdf'),
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run EDA checks and plot EDA figures for CIFAR-100.')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'reports' / 'images',
        help='directory for EDA figures',
    )
    parser.add_argument(
        '--no-checks',
        action='store_true',
        help='skip printing dataset statistics',
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='skip plotting',
    )
    args = parser.parse_args()

    if not args.no_checks:
        for check in CHECKS:
            check()

    if not args.no_plot:
        for plot, filename in PLOTS:
            plot(args.output_dir / filename)


if __name__ == '__main__':
    main()
