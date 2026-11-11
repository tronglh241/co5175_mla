import argparse
import sys
from pathlib import Path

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


def _find_last_conv(model: torch.nn.Module) -> torch.nn.Conv2d:
    layers = [
        module
        for module in model.modules()
        if isinstance(
            module,
            torch.nn.Conv2d,
        )
    ]

    if not layers:
        raise RuntimeError('no Conv2d layer found for Grad-CAM')

    return layers[-1]


def _unnormalize(image: torch.Tensor) -> torch.Tensor:
    mean = MEAN.to(image.device)
    std = STD.to(image.device)

    return (image * std + mean).clamp(
        0,
        1,
    )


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
    cam = (weights * activations['value']).sum(dim=1).clamp_min(0).squeeze()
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
    target_layer = _find_last_conv(model)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, image in enumerate(images):
        cam, prediction = _gradcam(
            model=model,
            target_layer=target_layer,
            image=image,
        )
        save_image(
            _unnormalize(image),
            args.output_dir / f'image_{index}.png',
        )
        save_image(
            cam,
            args.output_dir / f'cam_{index}.png',
        )
        print(f'image {index}: prediction={prediction}')


if __name__ == '__main__':
    main()
