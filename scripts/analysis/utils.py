import ast
import csv
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

import numpy as np
import torch
from flame.cli.run import setup
from torch.utils.data import DataLoader
from torchvision import transforms
from yacs.config import CfgNode

from datasets.cifar100 import CIFAR100


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_config(config_path: Path) -> CfgNode:
    with config_path.open() as file:
        return CfgNode.load_cfg(file)


def load_context(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    _, _, context = setup(config)

    return context


def parse_string(
    value: Any,
) -> Any:
    if not isinstance(value, str):
        return value

    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def build_test_loader(
    config: CfgNode,
    batch_size: int | None = None,
    shuffle: bool = True,
) -> DataLoader[Any]:
    data_config = config['data']['valid']
    dataset_config = dict(data_config['kwargs']['dataset']['kwargs'])
    transform = eval(
        dataset_config['transform'],
        {'transforms': transforms},
    )
    seed = int(parse_string(dataset_config['seed']))
    dataset = CIFAR100(
        root=Path(parse_string(dataset_config['root'])),
        split='test',
        percentage=100,
        val_fraction=0,
        max_samples=None,
        seed=seed,
        transform=transform,
        download=True,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size or int(data_config['kwargs']['batch_size']),
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=True,
    )


def get_loader(
    config_path: Path,
    context: dict[str, Any],
    split: str,
    batch_size: int | None = None,
) -> DataLoader[Any]:
    if split != 'test':
        return context['data'][split]

    return build_test_loader(
        load_config(config_path),
        batch_size=batch_size,
        shuffle=False,
    )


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


def predict(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    model.eval()

    with torch.no_grad():
        logits = model(images.to(device))

    return logits.argmax(dim=1).cpu()


def select_indices(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    num_correct: int,
    num_incorrect: int,
) -> list[int]:
    correct = (predictions == labels).nonzero(as_tuple=True)[0].tolist()
    incorrect = (predictions != labels).nonzero(as_tuple=True)[0].tolist()

    if len(correct) < num_correct:
        raise ValueError(f'requested {num_correct} correct examples, found {len(correct)}')

    if len(incorrect) < num_incorrect:
        raise ValueError(f'requested {num_incorrect} incorrect examples, found {len(incorrect)}')

    return correct[:num_correct] + incorrect[:num_incorrect]


def unnormalize(
    image: torch.Tensor,
) -> torch.Tensor:
    mean = MEAN.to(image.device)
    std = STD.to(image.device)

    return (image * std + mean).clamp(
        0,
        1,
    )


def draw_overlay(
    axis: Any,
    image: torch.Tensor,
    heatmap: torch.Tensor,
    alpha: float = 0.6,
) -> None:
    base = unnormalize(image.unsqueeze(0))[0].permute(1, 2, 0).cpu().numpy()
    heat = heatmap.detach().cpu().numpy()
    axis.imshow(
        base,
        interpolation='nearest',
    )
    axis.imshow(
        heat,
        cmap='jet',
        alpha=np.clip(
            heat * alpha,
            0.0,
            alpha,
        ),
        vmin=0.0,
        vmax=1.0,
        interpolation='bilinear',
    )
    axis.axis('off')


def save_overlay(
    image: torch.Tensor,
    heatmap: torch.Tensor,
    output: Path,
    alpha: float = 0.6,
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(2.4, 2.4))
    draw_overlay(
        axis,
        image,
        heatmap,
        alpha,
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output,
        dpi=150,
        bbox_inches='tight',
        pad_inches=0.02,
    )
    plt.close(figure)


def write_manifest(
    rows: list[dict[str, Any]],
    output: Path,
) -> None:
    if not rows:
        return

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        'w',
        newline='',
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)
