from __future__ import annotations

import torch

from models.logistic import LogisticRegression
from models.resnet34 import ResNet34
from models.vit import SmallViT


def _param_count(
    model: torch.nn.Module,
) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _assert_forward(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
) -> None:
    x = torch.randn(
        2,
        *shape,
    )

    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 100)
    assert torch.isfinite(y).all()


def test_resnet34() -> None:
    model = ResNet34(
        num_classes=100,
        pretrained=False,
    )
    _assert_forward(
        model,
        (3, 224, 224),
    )

    assert 21_000_000 <= _param_count(model) <= 22_500_000


def test_small_vit_patch16() -> None:
    model = SmallViT(
        num_classes=100,
        patch_size=16,
        pretrained=False,
    )
    _assert_forward(
        model,
        (3, 224, 224),
    )

    assert 21_000_000 <= _param_count(model) <= 22_500_000


def test_small_vit_patch8() -> None:
    model = SmallViT(
        num_classes=100,
        patch_size=8,
        pretrained=False,
    )
    _assert_forward(
        model,
        (3, 224, 224),
    )

    assert 21_000_000 <= _param_count(model) <= 22_500_000


def test_small_vit_patch8_32() -> None:
    model = SmallViT(
        num_classes=100,
        patch_size=8,
        pretrained=False,
        img_size=32,
    )
    _assert_forward(
        model,
        (3, 32, 32),
    )

    assert 21_000_000 <= _param_count(model) <= 22_500_000


def test_logistic_regression() -> None:
    model = LogisticRegression(
        num_classes=100,
    )
    _assert_forward(
        model,
        (3, 32, 32),
    )

    assert 300_000 <= _param_count(model) <= 310_000
