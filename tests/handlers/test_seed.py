from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from yacs.config import CfgNode

from handlers.seed import Seed


CONFIG_ROOT = Path(__file__).resolve().parents[2] / 'configs'


def test_python_seed() -> None:
    Seed(seed=123)

    assert random.random() == random.Random(123).random()


def test_numpy_seed() -> None:
    Seed(seed=123)

    assert np.random.rand() == np.random.RandomState(123).rand()


def test_torch_seed() -> None:
    Seed(seed=123)
    generator = torch.Generator().manual_seed(123)
    expected = torch.rand(
        1,
        generator=generator,
    ).item()

    assert torch.rand(1).item() == expected


def test_deterministic_flags() -> None:
    Seed(
        seed=123,
        deterministic=True,
    )

    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
    assert torch.are_deterministic_algorithms_enabled()

    Seed(
        seed=123,
        deterministic=False,
    )

    assert not torch.backends.cudnn.deterministic
    assert not torch.are_deterministic_algorithms_enabled()


def test_configs_start_with_seed() -> None:
    for path in sorted(CONFIG_ROOT.glob('*.yml')):
        with path.open() as file:
            config = CfgNode.load_cfg(file)

        assert next(iter(config)) == 'seed', path.name
