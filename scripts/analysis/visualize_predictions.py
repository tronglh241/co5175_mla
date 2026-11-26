import argparse
import math
import sys
from pathlib import Path
from typing import cast

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from datasets.cifar100 import CIFAR100
from scripts.analysis.attention import _attention_rollout
from scripts.analysis.gradcam import _find_target_layer, _gradcam
from scripts.analysis.utils import (
    draw_overlay,
    get_loader,
    load_checkpoint,
    load_context,
    predict,
    unnormalize,
)


def _select_indices(
    resnet_predictions: torch.Tensor,
    vit_predictions: torch.Tensor,
    labels: torch.Tensor,
    num_correct: int,
    num_incorrect: int,
) -> list[int]:
    resnet_correct = resnet_predictions == labels
    vit_correct = vit_predictions == labels
    both_correct = (resnet_correct & vit_correct).nonzero(as_tuple=True)[0].tolist()
    either_correct = (resnet_correct | vit_correct).nonzero(as_tuple=True)[0].tolist()
    both_wrong = (~resnet_correct & ~vit_correct).nonzero(as_tuple=True)[0].tolist()
    one_wrong = (resnet_correct ^ vit_correct).nonzero(as_tuple=True)[0].tolist()
    correct = both_correct + [index for index in either_correct if index not in both_correct]
    incorrect = both_wrong + one_wrong

    if len(correct) < num_correct:
        raise ValueError(f'requested {num_correct} correct examples, found {len(correct)}')

    if len(incorrect) < num_incorrect:
        raise ValueError(f'requested {num_incorrect} incorrect examples, found {len(incorrect)}')

    return correct[:num_correct] + incorrect[:num_incorrect]


def _order_selected(
    selected: list[int],
    resnet_predictions: torch.Tensor,
    vit_predictions: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[list[int], int]:
    correct: list[int] = []
    incorrect: list[int] = []

    for index in selected:
        label = int(labels[index])
        resnet_correct = int(resnet_predictions[index]) == label
        vit_correct = int(vit_predictions[index]) == label

        if resnet_correct and vit_correct:
            correct.append(index)
        else:
            incorrect.append(index)

    return correct + incorrect, len(correct)


def _plot(
    images: torch.Tensor,
    labels: torch.Tensor,
    selected: list[int],
    resnet_predictions: torch.Tensor,
    vit_predictions: torch.Tensor,
    cams: list[torch.Tensor],
    attentions: list[torch.Tensor],
    class_names: list[str],
    num_correct: int,
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    columns = len(selected)
    figure, axes = plt.subplots(
        3,
        columns,
        figsize=(1.7 * columns, 5.0),
        squeeze=False,
    )
    row_labels = [
        'Ảnh gốc',
        'ResNet-34\nGrad-CAM',
        'ViT-S/8\nattention',
    ]

    for column, index in enumerate(selected):
        image = images[index]
        label = int(labels[index])
        group = 'Đúng' if column < num_correct else 'Sai'
        axes[0, column].imshow(
            unnormalize(image.unsqueeze(0))[0].permute(1, 2, 0).cpu().numpy(),
            interpolation='nearest',
        )
        axes[0, column].set_title(
            f'{group} | true: {class_names[label]}',
            fontsize=9,
        )
        axes[0, column].axis('off')

        draw_overlay(
            axes[1, column],
            image,
            cams[column],
        )
        resnet_prediction = int(resnet_predictions[index])
        axes[1, column].set_title(
            f'pred: {class_names[resnet_prediction]}',
            fontsize=9,
            color='green' if resnet_prediction == label else 'red',
        )

        draw_overlay(
            axes[2, column],
            image,
            attentions[column],
        )
        vit_prediction = int(vit_predictions[index])
        axes[2, column].set_title(
            f'pred: {class_names[vit_prediction]}',
            fontsize=9,
            color='green' if vit_prediction == label else 'red',
        )

    for row, row_label in enumerate(row_labels):
        axes[row, 0].text(
            -0.12,
            0.5,
            row_label,
            transform=axes[row, 0].transAxes,
            ha='right',
            va='center',
            fontsize=9,
        )

    figure.tight_layout()
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output,
        dpi=200,
        bbox_inches='tight',
    )
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Plot Grad-CAM and attention examples for the report.')
    parser.add_argument(
        '--resnet-config',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--resnet-checkpoint',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--vit-config',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--vit-checkpoint',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('reports/images/gradcam_attention.pdf'),
    )
    parser.add_argument(
        '--resnet-layer',
        type=str,
        default=None,
    )
    parser.add_argument(
        '--num-correct',
        type=int,
        default=2,
    )
    parser.add_argument(
        '--num-incorrect',
        type=int,
        default=2,
    )
    parser.add_argument(
        '--indices',
        type=str,
        default=None,
        help='comma-separated split indices; correct examples are moved first',
    )
    parser.add_argument(
        '--split',
        type=str,
        default='test',
    )
    parser.add_argument(
        '--device',
        default='cuda',
    )

    return parser.parse_args()


def _prepare_model(
    model: torch.nn.Module,
    checkpoint: Path,
    device: str,
) -> None:
    load_checkpoint(
        model,
        checkpoint,
    )
    model.to(device)
    model.eval()


def _gradcams(
    model: torch.nn.Module,
    target_layer: torch.nn.Conv2d,
    images: torch.Tensor,
    selected: list[int],
    device: str,
) -> list[torch.Tensor]:
    cams: list[torch.Tensor] = []

    for index in selected:
        cam, _ = _gradcam(
            model=model,
            target_layer=target_layer,
            image=images[index].to(device),
        )
        cams.append(cam)

    return cams


def _attention_maps(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> list[torch.Tensor]:
    rollout = _attention_rollout(
        model,
        images,
    )
    tokens = rollout.shape[-1]
    grid = int(math.sqrt(tokens - 1))
    attentions: list[torch.Tensor] = []

    for position in range(rollout.shape[0]):
        cam = rollout[position, 0, 1:].reshape(
            grid,
            grid,
        )
        cam = cam / (cam.max() + 1e-8)
        cam = (
            torch.nn.functional.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=images.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            .squeeze(0)
            .squeeze(0)
        )
        attentions.append(cam)

    return attentions


def main() -> None:
    args = _parse_args()
    resnet_context = load_context(args.resnet_config)
    resnet_model = resnet_context['model']
    _prepare_model(
        resnet_model,
        args.resnet_checkpoint,
        args.device,
    )
    vit_context = load_context(args.vit_config)
    vit_model = vit_context['model']
    _prepare_model(
        vit_model,
        args.vit_checkpoint,
        args.device,
    )
    loader = get_loader(
        args.resnet_config,
        resnet_context,
        args.split,
        batch_size=5000,
    )
    images, labels = next(iter(loader))
    resnet_predictions = predict(
        resnet_model,
        images,
        args.device,
    )
    vit_predictions = predict(
        vit_model,
        images,
        args.device,
    )
    if args.indices is not None:
        selected, num_correct = _order_selected(
            [int(value) for value in args.indices.split(',')],
            resnet_predictions,
            vit_predictions,
            labels,
        )
    else:
        selected = _select_indices(
            resnet_predictions,
            vit_predictions,
            labels,
            args.num_correct,
            args.num_incorrect,
        )
        num_correct = args.num_correct

    input_size = (int(images.shape[-2]), int(images.shape[-1]))
    target_name, target_layer = _find_target_layer(
        resnet_model,
        input_size,
        args.resnet_layer,
    )
    cams = _gradcams(
        resnet_model,
        target_layer,
        images,
        selected,
        args.device,
    )
    selected_images = images[selected].to(args.device)
    attentions = _attention_maps(
        vit_model,
        selected_images,
    )
    class_names = list(cast(CIFAR100, loader.dataset).classes)
    _plot(
        images,
        labels,
        selected,
        resnet_predictions,
        vit_predictions,
        cams,
        attentions,
        class_names,
        num_correct,
        args.output,
    )
    print(f'selected indices: {selected}')
    print(f'target layer: {target_name}')
    print(f'wrote {args.output}')
    print(f'wrote {args.output.with_suffix(".pdf")}')


if __name__ == '__main__':
    main()
