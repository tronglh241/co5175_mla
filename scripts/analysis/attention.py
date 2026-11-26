import argparse
import math
import sys
from pathlib import Path
from typing import Any, cast

import torch
from torchvision.utils import save_image


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from datasets.cifar100 import CIFAR100
from scripts.analysis.utils import (
    get_loader,
    load_checkpoint,
    load_context,
    predict,
    save_overlay,
    select_indices,
    unnormalize,
    write_manifest,
)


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


def _attention_rollout(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    blocks = _vit_blocks(model)
    attentions: list[torch.Tensor] = []
    handles: list[Any] = []
    fused_attn: list[tuple[Any, bool]] = []

    def make_hook() -> Any:
        def hook(
            module: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
        ) -> None:
            attentions.append(inputs[0].detach())

        return hook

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

    return _rollout(attentions)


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
        '--num-correct',
        type=int,
        default=8,
    )
    parser.add_argument(
        '--num-incorrect',
        type=int,
        default=8,
    )
    parser.add_argument(
        '--split',
        type=str,
        default='valid',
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

    loader = get_loader(
        args.config,
        context,
        args.split,
    )
    images, labels = next(iter(loader))
    predictions = predict(
        model,
        images,
        args.device,
    )
    indices = select_indices(
        predictions,
        labels,
        args.num_correct,
        args.num_incorrect,
    )
    selected_images = images[indices].to(args.device)
    rollout = _attention_rollout(
        model,
        selected_images,
    )
    tokens = rollout.shape[-1]
    grid = int(math.sqrt(tokens - 1))
    class_names = list(cast(CIFAR100, loader.dataset).classes)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    rows: list[dict[str, Any]] = []

    for position, index in enumerate(indices):
        image = selected_images[position]
        cam = rollout[position, 0, 1:].reshape(
            grid,
            grid,
        )
        cam = cam / (cam.max() + 1e-8)
        cam = (
            torch.nn.functional.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=image.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            .squeeze(0)
            .squeeze(0)
        )
        prediction = int(predictions[index])
        label = int(labels[index])
        correct = prediction == label
        stem = f'{index:04d}_{"correct" if correct else "incorrect"}'
        save_image(
            unnormalize(image.unsqueeze(0))[0],
            args.output_dir / f'image_{stem}.png',
        )
        save_image(
            cam,
            args.output_dir / f'attention_{stem}.png',
        )
        save_overlay(
            image,
            cam,
            args.output_dir / f'overlay_{stem}.png',
        )
        rows.append(
            {
                'index': index,
                'true_label': label,
                'true_class': class_names[label],
                'predicted_label': prediction,
                'predicted_class': class_names[prediction],
                'correct': correct,
            }
        )
        print(f'{stem}: true={class_names[label]} pred={class_names[prediction]}')

    write_manifest(rows, args.output_dir / 'manifest.csv')


if __name__ == '__main__':
    main()
