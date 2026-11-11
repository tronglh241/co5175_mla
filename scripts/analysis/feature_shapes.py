import argparse
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch.nn import Module
from yacs.config import CfgNode


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


def _load_model(
    config: CfgNode,
) -> Module:
    model_config = config['model']
    module = import_module(model_config['module'])
    model_class = getattr(
        module,
        model_config['name'],
    )

    return model_class(
        **dict(model_config['kwargs']),
    )


def _input_size(
    config: CfgNode,
) -> int:
    transform = config['data']['train']['kwargs']['dataset']['kwargs']['transform']
    match = _find_size(
        transform,
        'RandomResizedCrop',
    )

    if match is None:
        match = _find_size(
            transform,
            'Resize',
        )

    return int(match) if match is not None else 32


def _find_size(
    transform: str,
    name: str,
) -> str | None:
    marker = f'{name}('
    start = transform.find(marker)

    if start == -1:
        return None

    start += len(marker)
    end = start

    while end < len(transform) and transform[end].isdigit():
        end += 1

    return transform[start:end] if end > start else None


def _block_names(
    model: Module,
) -> list[str]:
    names = dict(model.named_modules())

    if 'patch_embed' in names or 'blocks' in names:
        return _vit_block_names(names)

    if 'layer1' in names:
        return [
            name
            for name in (
                'conv1',
                'bn1',
                'relu',
                'maxpool',
                'layer1',
                'layer2',
                'layer3',
                'layer4',
                'avgpool',
                'fc',
            )
            if name in names
        ]

    return [name for name in names if name and '.' not in name]


def _vit_block_names(
    names: dict[str, Module],
) -> list[str]:
    selected: list[str] = []

    if 'patch_embed' in names:
        selected.append('patch_embed')

    indices = sorted(int(name.split('.')[-1]) for name in names if name.startswith('blocks.') and name.count('.') == 1)
    selected.extend(f'blocks.{index}' for index in indices)

    if 'norm' in names:
        selected.append('norm')

    if 'head' in names:
        selected.append('head')

    return selected


def _shape(
    value: Any,
) -> Any:
    if isinstance(
        value,
        torch.Tensor,
    ):
        return tuple(value.shape)

    if isinstance(
        value,
        (tuple, list),
    ):
        return [_shape(item) for item in value]

    return type(value).__name__


def _make_hook(
    name: str,
) -> Any:
    def hook(
        module: Module,
        inputs: Any,
        output: Any,
    ) -> None:
        print(f'{name}: {_shape(output)}')

    return hook


def _print_shapes(
    model: Module,
    input_size: int,
    device: str,
) -> None:
    model.eval()
    model.to(device)
    target = model.model if hasattr(model, 'model') and isinstance(model.model, Module) else model
    modules = dict(target.named_modules())
    handles = []

    for name in _block_names(target):
        handle = modules[name].register_forward_hook(
            _make_hook(name),
        )
        handles.append(handle)

    x = torch.randn(
        1,
        3,
        input_size,
        input_size,
        device=device,
    )
    print(f'input: {tuple(x.shape)}')

    with torch.no_grad():
        model(x)

    for handle in handles:
        handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description='Print feature shapes after each model block.')
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
        help='flame config path',
    )
    parser.add_argument(
        '--input-size',
        type=int,
        default=None,
        help='override input size',
    )
    parser.add_argument(
        '--device',
        default='cpu',
        help='device to run the model on',
    )
    args = parser.parse_args()

    with args.config.open() as file:
        config = CfgNode.load_cfg(file)

    model = _load_model(config)
    input_size = args.input_size or _input_size(config)
    _print_shapes(
        model,
        input_size,
        args.device,
    )


if __name__ == '__main__':
    main()
