from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from handlers.trainer import Trainer


def _build() -> tuple[
    torch.nn.Module,
    DataLoader,
    torch.optim.Optimizer,
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
]:
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(
            3 * 8 * 8,
            2,
        ),
    )
    images = torch.randn(
        8,
        3,
        8,
        8,
    )
    targets = torch.randint(
        0,
        2,
        (8,),
    )
    loader = DataLoader(
        TensorDataset(
            images,
            targets,
        ),
        batch_size=4,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.1,
    )

    def loss_fn(
        y_pred: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return (
            F.cross_entropy(
                y_pred,
                y,
            )
            * 1000
        )

    return model, loader, optimizer, loss_fn


def _grad_norm(
    model: torch.nn.Module,
) -> float:
    total = torch.zeros(
        (),
        device='cpu',
    )

    for parameter in model.parameters():
        if parameter.grad is not None:
            total += parameter.grad.detach().pow(2).sum()

    return total.sqrt().item()


def test_clips_grad_norm() -> None:
    model, loader, optimizer, loss_fn = _build()
    trainer = Trainer.factory(
        model=model,
        data=loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device='cpu',
        max_epochs=1,
        max_grad_norm=1.0,
    )

    trainer.run()

    assert _grad_norm(model) <= 1.0 + 1e-6


def test_does_not_clip_without_max_grad_norm() -> None:
    model, loader, optimizer, loss_fn = _build()
    trainer = Trainer.factory(
        model=model,
        data=loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device='cpu',
        max_epochs=1,
    )

    trainer.run()

    assert _grad_norm(model) > 1.0


def test_max_epochs_runs_expected_iterations() -> None:
    model, loader, optimizer, loss_fn = _build()
    trainer = Trainer.factory(
        model=model,
        data=loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device='cpu',
        max_epochs=2,
    )

    trainer.run()

    assert trainer.state.iteration == 4


def test_max_iters_runs_expected_iterations() -> None:
    model, loader, optimizer, loss_fn = _build()
    trainer = Trainer.factory(
        model=model,
        data=loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device='cpu',
        max_iters=4,
    )

    trainer.run()

    assert trainer.state.iteration == 4


def test_rejects_max_epochs_and_max_iters() -> None:
    model, loader, optimizer, loss_fn = _build()

    with pytest.raises(ValueError):
        Trainer.factory(
            model=model,
            data=loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device='cpu',
            max_epochs=1,
            max_iters=1,
        )


def test_rejects_non_positive_max_grad_norm() -> None:
    model, loader, optimizer, loss_fn = _build()

    with pytest.raises(ValueError):
        Trainer.factory(
            model=model,
            data=loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device='cpu',
            max_epochs=1,
            max_grad_norm=0,
        )
