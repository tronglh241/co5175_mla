import argparse
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torchvision.utils import save_image


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.analysis.utils import load_checkpoint, load_context


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _vit_blocks(model: torch.nn.Module) -> Any:
    inner = getattr(
        model,
        'model',
        model,
    )

    if not hasattr(
        inner,
        'blocks',
    ):
        raise RuntimeError('model does not expose ViT blocks')

    return inner.blocks


def _unnormalize(image: torch.Tensor) -> torch.Tensor:
    mean = MEAN.to(image.device)
    std = STD.to(image.device)

    return (image * std + mean).clamp(
        0,
        1,
    )


def _rollout(attentions: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(attentions)
    averaged = stacked.mean(dim=2)
    tokens = averaged.shape[-1]
    identity = torch.eye(
        tokens,
        device=averaged.device,
    )
    averaged = averaged + identity
    averaged = averaged / averaged.sum(
        dim=-1,
        keepdim=True,
    )
    rollout = averaged[0]

    for layer in averaged[1:]:
        rollout = torch.matmul(
            layer,
            rollout,
        )

    return rollout


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate attention rollout maps for a ViT.')
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--num-images',
        type=int,
        default=16,
    )
    parser.add_argument(
        '--device',
        default='cuda',
    )
    args = parser.parse_args()

    context = load_context(args.config)
    model = context['model']
    load_checkpoint(
        model,
        args.checkpoint,
    )
    model.to(args.device)
    model.eval()

    data = context['data']
    data_key = 'test' if 'test' in data else 'valid'
    images, _ = next(iter(data[data_key]))
    images = images[: args.num_images].to(args.device)
    blocks = _vit_blocks(model)
    attentions: list[torch.Tensor] = []

    def make_hook() -> Any:
        def hook(
            module: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
        ) -> None:
            attentions.append(inputs[0].detach())

        return hook

    handles: list[Any] = []
    fused_attn: list[tuple[Any, bool]] = []

    for block in blocks:
        if hasattr(
            block.attn,
            'fused_attn',
        ):
            fused_attn.append((block.attn, bool(block.attn.fused_attn)))
            block.attn.fused_attn = False

        handles.append(block.attn.attn_drop.register_forward_pre_hook(make_hook()))

    with torch.no_grad():
        model(images)

    for handle in handles:
        handle.remove()

    for attention, value in fused_attn:
        attention.fused_attn = value

    rollout = _rollout(attentions)
    tokens = rollout.shape[-1]
    grid = int(math.sqrt(tokens - 1))
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, image in enumerate(images):
        cam = rollout[index, 0, 1:].reshape(
            grid,
            grid,
        )
        cam = cam / (cam.max() + 1e-8)
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=image.shape[-2:],
            mode='bilinear',
            align_corners=False,
        ).squeeze()
        save_image(
            _unnormalize(image),
            args.output_dir / f'image_{index}.png',
        )
        save_image(
            cam,
            args.output_dir / f'attention_{index}.png',
        )


if __name__ == '__main__':
    main()
