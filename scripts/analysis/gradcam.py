import argparse
import sys
from collections.abc import Callable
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


def _record_shape(
    module_name: str,
    shapes: dict[str, tuple[int, ...]],
) -> Callable:
    def hook(
        module: torch.nn.Module,
        inputs: object,
        output: torch.Tensor,
    ) -> None:
        shapes[module_name] = tuple(output.shape)

    return hook


def _find_target_layer(
    model: torch.nn.Module,
    input_size: tuple[int, int],
    name: str | None,
) -> tuple[str, torch.nn.Conv2d]:
    layers = [
        (module_name, module) for module_name, module in model.named_modules() if isinstance(module, torch.nn.Conv2d)
    ]

    if name is not None:
        for module_name, module in layers:
            if module_name == name:
                return module_name, module

        raise ValueError(f'target layer {name!r} is not a Conv2d module')

    if not layers:
        raise RuntimeError('no Conv2d layer found for Grad-CAM')

    shapes: dict[str, tuple[int, ...]] = {}
    handles = []

    for module_name, module in layers:
        handles.append(module.register_forward_hook(_record_shape(module_name, shapes)))

    device = next(model.parameters()).device
    dummy = torch.zeros(
        1,
        3,
        input_size[0],
        input_size[1],
        device=device,
    )

    with torch.no_grad():
        model(dummy)

    for handle in handles:
        handle.remove()

    spatial = [
        (module_name, module)
        for module_name, module in layers
        if shapes[module_name][-2] >= 4 and shapes[module_name][-1] >= 4
    ]

    if spatial:
        return spatial[-1]

    return layers[-1]


def _gradcam(
    model: torch.nn.Module,
    target_layer: torch.nn.Conv2d,
    image: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(
        module: torch.nn.Module,
        inputs: object,
        output: torch.Tensor,
    ) -> None:
        activations['value'] = output.detach()

    def backward_hook(
        module: torch.nn.Module,
        grad_input: object,
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        gradients['value'] = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad()
    output = model(image.unsqueeze(0))
    prediction = output.argmax(dim=1).item()
    output[0, prediction].backward()

    forward_handle.remove()
    backward_handle.remove()

    weights = gradients['value'].mean(
        dim=(2, 3),
        keepdim=True,
    )
    cam = (weights * activations['value']).sum(dim=1).clamp_min(0).squeeze(0)
    cam = torch.nn.functional.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=image.shape[-2:],
        mode='bilinear',
        align_corners=False,
    ).squeeze()
    cam = cam / (cam.max() + 1e-8)

    return cam, prediction


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Grad-CAM maps for a CNN.')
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
        '--target-layer',
        type=str,
        default=None,
        help='Conv2d module name; defaults to the last conv with spatial size at least 4x4',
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
    input_size = (int(images.shape[-2]), int(images.shape[-1]))
    target_name, target_layer = _find_target_layer(
        model,
        input_size,
        args.target_layer,
    )
    class_names = list(cast(CIFAR100, loader.dataset).classes)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    rows: list[dict[str, Any]] = []

    for index in indices:
        image = images[index].to(args.device)
        cam, prediction = _gradcam(
            model=model,
            target_layer=target_layer,
            image=image,
        )
        label = int(labels[index])
        correct = prediction == label
        stem = f'{index:04d}_{"correct" if correct else "incorrect"}'
        save_image(
            unnormalize(image.unsqueeze(0))[0],
            args.output_dir / f'image_{stem}.png',
        )
        save_image(
            cam,
            args.output_dir / f'cam_{stem}.png',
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
                'target_layer': target_name,
            }
        )
        print(f'{stem}: true={class_names[label]} pred={class_names[prediction]}')

    write_manifest(rows, args.output_dir / 'manifest.csv')
    print(f'target layer: {target_name}')


if __name__ == '__main__':
    main()
