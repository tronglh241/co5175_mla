from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from datasets import cifar100 as cifar100_module
from datasets.cifar100 import CIFAR100


DATA_ROOT = Path(__file__).resolve().parents[2] / 'data' / 'cifar-100-python'


@pytest.fixture
def fake_cifar(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    def install(
        num_classes: int = 10,
        train_per_class: int = 100,
        test_per_class: int = 20,
    ) -> type:
        class FakeCIFAR100:
            instances: list[FakeCIFAR100] = []
            download_calls: list[Path] = []

            def __init__(
                self,
                root: str | Path,
                train: bool,
                transform: Callable[[Any], Any] | None = None,
                target_transform: Callable[[Any], Any] | None = None,
                download: bool = False,
            ) -> None:
                self.root = Path(root)
                self.train = train
                self.transform = transform
                self.target_transform = target_transform
                self.download = download
                self.classes = [str(index) for index in range(num_classes)]
                per_class = train_per_class if train else test_per_class
                self.targets = [label for label in range(num_classes) for _ in range(per_class)]
                self.data = list(range(len(self.targets)))
                FakeCIFAR100.instances.append(self)

            def __len__(self) -> int:
                return len(self.targets)

            def __getitem__(
                self,
                index: int,
            ) -> tuple[Any, int]:
                value: Any = self.data[index]

                if self.transform is not None:
                    value = self.transform(value)

                target = self.targets[index]

                if self.target_transform is not None:
                    target = self.target_transform(target)

                return value, target

        def record_download(root: Path) -> None:
            FakeCIFAR100.download_calls.append(root)

        monkeypatch.setattr(
            cifar100_module,
            '_download_cifar100_archive',
            record_download,
        )
        monkeypatch.setattr(
            cifar100_module.torchvision_datasets,
            'CIFAR100',
            FakeCIFAR100,
        )
        return FakeCIFAR100

    return install


def test_split_sizes_are_stratified(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    train = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=10,
        val_fraction=0.1,
    )
    valid = CIFAR100(
        root=tmp_path,
        split='valid',
        percentage=10,
        val_fraction=0.1,
    )

    assert len(train) == 90
    assert len(valid) == 100
    assert sorted(Counter(train.targets).values()) == [9] * 10
    assert sorted(Counter(valid.targets).values()) == [10] * 10


def test_train_valid_are_disjoint(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    train = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=10,
        val_fraction=0.1,
    )
    valid = CIFAR100(
        root=tmp_path,
        split='valid',
        percentage=10,
        val_fraction=0.1,
    )

    assert set(train.indices).isdisjoint(valid.indices)


def test_percentage_ladder_is_nested(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    train_sets = [
        set(
            CIFAR100(
                root=tmp_path,
                split='train',
                percentage=percentage,
                val_fraction=0.1,
            ).indices
        )
        for percentage in (1, 5, 10, 25, 50, 100)
    ]

    for smaller, larger in zip(
        train_sets,
        train_sets[1:],
        strict=False,
    ):
        assert smaller <= larger


def test_percentage_one_matches_max_samples(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=500,
    )

    percentage = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=1,
        val_fraction=0.1,
    )
    capped = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=100,
        val_fraction=0.1,
        max_samples=45,
    )

    assert len(percentage) == 45
    assert percentage.indices == capped.indices


def test_percentage_ladder_sizes_are_exact(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=500,
    )

    sizes = [
        len(
            CIFAR100(
                root=tmp_path,
                split='train',
                percentage=percentage,
                val_fraction=0.1,
            )
        )
        for percentage in (1, 5, 10, 50, 100)
    ]

    assert sizes == [45, 225, 450, 2250, 4500]


def test_validation_is_stable_across_percentages(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    valid_indices = [
        CIFAR100(
            root=tmp_path,
            split='valid',
            percentage=percentage,
            val_fraction=0.1,
        ).indices
        for percentage in (1, 5, 10, 25, 50, 100)
    ]

    assert all(indices == valid_indices[0] for indices in valid_indices[1:])


def test_seed_controls_sampling(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    first = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=25,
        seed=1,
    ).indices
    second = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=25,
        seed=1,
    ).indices
    different = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=25,
        seed=2,
    ).indices

    assert first == second
    assert first != different


def test_max_samples_caps_train_valid_and_test(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
        test_per_class=100,
    )

    train = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=100,
        max_samples=150,
    )
    valid = CIFAR100(
        root=tmp_path,
        split='valid',
        val_fraction=0.5,
        max_samples=150,
    )
    test = CIFAR100(
        root=tmp_path,
        split='test',
        max_samples=150,
    )

    assert len(train) == 150
    assert len(valid) == 150
    assert len(test) == 150


def test_max_samples_is_stratified(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=100,
        train_per_class=10,
    )

    dataset = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=100,
        max_samples=250,
    )
    counts = Counter(dataset.targets)

    assert len(dataset) == 250
    assert len(counts) == 100
    assert max(counts.values()) - min(counts.values()) <= 1


def test_nested_ladder_with_max_samples(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        train_per_class=100,
    )

    datasets = [
        CIFAR100(
            root=tmp_path,
            split='train',
            percentage=percentage,
            val_fraction=0.1,
            max_samples=50,
        )
        for percentage in (1, 5, 10, 25, 50, 100)
    ]
    train_sets = [set(dataset.indices) for dataset in datasets]

    assert all(len(dataset) <= 50 for dataset in datasets)

    for smaller, larger in zip(
        train_sets,
        train_sets[1:],
        strict=False,
    ):
        assert smaller <= larger


def test_test_split_ignores_percentage_and_validation(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake_cifar(
        num_classes=10,
        test_per_class=20,
    )

    dataset = CIFAR100(
        root=tmp_path,
        split='test',
        percentage=1,
        val_fraction=0.9,
    )

    assert len(dataset) == 200
    assert dataset.indices == list(range(200))


@pytest.mark.parametrize(
    'kwargs',
    [
        {'split': 'bad'},
        {'percentage': 0},
        {'percentage': 100.1},
        {'val_fraction': -0.1},
        {'val_fraction': 1.0},
        {'max_samples': 0},
        {'max_samples': -1},
        {'max_samples': 1.5},
        {'max_samples': True},
    ],
)
def test_invalid_arguments_raise(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
    kwargs: dict[str, Any],
) -> None:
    fake_cifar(num_classes=10)

    with pytest.raises(ValueError):
        CIFAR100(
            root=tmp_path,
            **kwargs,
        )


def test_base_dataset_kwargs(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake = fake_cifar(num_classes=10)

    def transform(value: Any) -> Any:
        return value

    def target_transform(value: Any) -> Any:
        return value

    CIFAR100(
        root=tmp_path,
        split='train',
        transform=transform,
        target_transform=target_transform,
        download=True,
    )
    CIFAR100(
        root=tmp_path,
        split='valid',
    )
    CIFAR100(
        root=tmp_path,
        split='test',
    )

    train, valid, test = fake.instances

    assert train.train is True
    assert valid.train is True
    assert test.train is False
    assert train.root == tmp_path
    assert train.transform is transform
    assert train.target_transform is target_transform
    assert train.download is True
    assert fake.download_calls == [tmp_path]


def test_ready_dataset_disables_torchvision_download(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake = fake_cifar(num_classes=10)
    dataset_dir = tmp_path / 'cifar-100-python'
    dataset_dir.mkdir()

    for name in ('train', 'test', 'meta'):
        (dataset_dir / name).write_text('ready')

    CIFAR100(
        root=tmp_path,
        split='train',
        download=True,
    )

    assert fake.instances[0].download is False
    assert fake.download_calls == []


def test_getitem_delegates_to_selected_indices(
    fake_cifar: Callable[..., Any],
    tmp_path: Path,
) -> None:
    fake = fake_cifar(num_classes=10)
    dataset = CIFAR100(
        root=tmp_path,
        split='train',
        percentage=10,
    )
    base = fake.instances[0]
    expected_index = dataset.indices[0]

    assert dataset[0] == (base.data[expected_index], base.targets[expected_index])


def test_download_archive_skips_valid_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive = tmp_path / cifar100_module._CIFAR100_ARCHIVE
    archive.write_bytes(b'valid')
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(kwargs['output'])

    monkeypatch.setattr(
        cifar100_module,
        '_archive_is_valid',
        lambda path: True,
    )
    monkeypatch.setattr(
        cifar100_module.gdown,
        'download',
        fake_download,
    )

    cifar100_module._download_cifar100_archive(tmp_path)

    assert calls == []
    assert archive.exists()


def test_download_archive_uses_gdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        Path(kwargs['output']).write_bytes(b'archive')
        return str(kwargs['output'])

    def archive_is_valid(archive: Path) -> bool:
        return archive.exists()

    monkeypatch.setattr(
        cifar100_module,
        '_archive_is_valid',
        archive_is_valid,
    )
    monkeypatch.setattr(
        cifar100_module.gdown,
        'download',
        fake_download,
    )

    cifar100_module._download_cifar100_archive(tmp_path)

    assert len(calls) == 1
    assert calls[0]['id'] == cifar100_module._GDRIVE_FILE_ID
    assert calls[0]['output'] == str(tmp_path / cifar100_module._CIFAR100_ARCHIVE)
    assert calls[0]['quiet'] is False
    assert calls[0]['resume'] is True


def test_download_archive_replaces_invalid_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / cifar100_module._CIFAR100_ARCHIVE
    archive_path.write_bytes(b'bad')
    existed_during_download: list[bool] = []

    def fake_download(**kwargs: Any) -> str:
        output = Path(kwargs['output'])
        existed_during_download.append(output.exists())
        output.write_bytes(b'fresh')
        return str(output)

    def archive_is_valid(archive: Path) -> bool:
        return archive.exists() and archive.read_bytes() == b'fresh'

    monkeypatch.setattr(
        cifar100_module,
        '_archive_is_valid',
        archive_is_valid,
    )
    monkeypatch.setattr(
        cifar100_module.gdown,
        'download',
        fake_download,
    )

    cifar100_module._download_cifar100_archive(tmp_path)

    assert existed_during_download == [False]
    assert archive_path.read_bytes() == b'fresh'


def test_download_archive_rejects_invalid_md5(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / cifar100_module._CIFAR100_ARCHIVE

    def fake_download(**kwargs: Any) -> str:
        Path(kwargs['output']).write_bytes(b'bad')
        return str(kwargs['output'])

    monkeypatch.setattr(
        cifar100_module,
        '_archive_is_valid',
        lambda path: False,
    )
    monkeypatch.setattr(
        cifar100_module.gdown,
        'download',
        fake_download,
    )

    with pytest.raises(RuntimeError):
        cifar100_module._download_cifar100_archive(tmp_path)

    assert not archive_path.exists()


@pytest.mark.skipif(
    not DATA_ROOT.exists(),
    reason='CIFAR-100 data is not available',
)
def test_real_cifar100_percentage_ladder_is_nested() -> None:
    directory = DATA_ROOT.parent

    small = CIFAR100(
        root=directory,
        split='train',
        percentage=1,
        val_fraction=0.1,
        download=False,
    )
    large = CIFAR100(
        root=directory,
        split='train',
        percentage=5,
        val_fraction=0.1,
        download=False,
    )

    assert set(small.indices) <= set(large.indices)


@pytest.mark.skipif(
    not DATA_ROOT.exists(),
    reason='CIFAR-100 data is not available',
)
def test_real_cifar100_one_percent_is_450() -> None:
    dataset = CIFAR100(
        root=DATA_ROOT.parent,
        split='train',
        percentage=1,
        val_fraction=0.1,
        download=False,
    )

    assert len(dataset) == 450
