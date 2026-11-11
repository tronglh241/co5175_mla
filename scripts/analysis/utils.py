from pathlib import Path
from typing import Any

import torch
from flame.cli.run import setup
from yacs.config import CfgNode


def load_context(config_path: Path) -> dict[str, Any]:
    with config_path.open() as file:
        config = CfgNode.load_cfg(file)

    _, _, context = setup(config)

    return context


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
) -> None:
    checkpoint = torch.load(
        checkpoint_path,
        map_location='cpu',
        weights_only=False,
    )

    if (
        isinstance(
            checkpoint,
            dict,
        )
        and 'model' in checkpoint
    ):
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
