from collections.abc import Callable
from typing import Any

import torch
from flame.engine import Trainer as FlameTrainer
from flame.engine.utils import _loss_fn, _prepare_batch
from ignite.engine import Engine as IgniteEngine
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def _clip_grad_norm(
    optimizer: Optimizer,
    max_grad_norm: float,
) -> None:
    params = [param for group in optimizer.param_groups for param in group['params']]
    torch.nn.utils.clip_grad_norm_(
        params,
        max_grad_norm,
    )


def _training_step(
    model: Module,
    optimizer: Optimizer,
    loss_fn: Callable,
    device: str | torch.device,
    max_grad_norm: float | None,
) -> Callable:
    def step(
        engine: Any,
        batch: Any,
    ) -> float:
        optimizer.zero_grad()
        model.train()
        x, y = _prepare_batch(
            batch,
            device=device,
        )
        y_pred = model(x)
        loss = loss_fn(
            y_pred,
            y,
        )
        loss.backward()

        if max_grad_norm is not None:
            _clip_grad_norm(
                optimizer,
                max_grad_norm,
            )

        optimizer.step()

        return loss.item()

    return step


class Trainer(FlameTrainer):
    def __init__(
        self,
        *args: Any,
        max_iters: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            **kwargs,
        )
        self.max_iters = max_iters

    def run(self) -> None:
        IgniteEngine.run(
            self,
            data=self.data,
            max_epochs=self.max_epochs,
            max_iters=self.max_iters,
        )

    @staticmethod
    def factory(
        model: Module,
        data: DataLoader,
        optimizer: Optimizer,
        loss_fn: Callable | Module,
        device: str | torch.device = 'cuda',
        max_epochs: int | None = None,
        max_iters: int | None = None,
        max_grad_norm: float | None = None,
    ) -> 'Trainer':
        if max_epochs is not None and max_iters is not None:
            raise ValueError('max_epochs and max_iters are mutually exclusive')

        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError('max_grad_norm must be positive or None')

        model.to(device)

        update = _training_step(
            model=model,
            optimizer=optimizer,
            loss_fn=_loss_fn(loss_fn),
            device=device,
            max_grad_norm=max_grad_norm,
        )

        return Trainer(
            optimizer=optimizer,
            loss_fn=loss_fn,
            data=data,
            model=model,
            process_function=update,
            device=device,
            max_epochs=max_epochs,
            max_iters=max_iters,
        )
