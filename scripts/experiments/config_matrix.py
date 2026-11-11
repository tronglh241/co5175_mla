from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

TEMPLATE_PATH = ROOT / 'configs' / 'experiments' / 'template.yml'


def _yaml_literal(
    value: str | None,
) -> str:
    if value is None:
        return 'null'

    return json.dumps(repr(value))


def _yaml_block(
    value: str,
    indent: int,
) -> str:
    pad = ' ' * indent
    lines = value.splitlines()
    body = '\n'.join(f'{pad}{line}' if line else '' for line in lines)
    return '|-\n' + body


def _normalization(
    root: dict[str, Any],
    model_name: str,
) -> tuple[str, str]:
    model = root['models'][model_name]
    regime = root['regimes'][model['regime']]
    name = model.get('normalization', regime['normalization'])

    if name == 'half':
        return '(0.5, 0.5, 0.5)', '(0.5, 0.5, 0.5)'

    if name == 'cifar':
        return '(0.5072, 0.4867, 0.4412)', '(0.2675, 0.2566, 0.2763)'

    return '(0.485, 0.456, 0.406)', '(0.229, 0.224, 0.225)'


def _train_transform(
    resolution: int,
    mean: str,
    std: str,
    augmentation: str,
    overfit: bool = False,
) -> str:
    if overfit:
        return f"""transforms.Compose([
    transforms.Resize({resolution}, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize({mean}, {std}),
])"""

    if augmentation == 'none':
        return f"""transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize({mean}, {std}),
])"""

    return f"""transforms.Compose([
    transforms.RandomResizedCrop(
        {resolution},
        scale=(0.8, 1.0),
        interpolation=transforms.InterpolationMode.BICUBIC,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05),
        shear=5,
        fill=128,
    ),
    transforms.ToTensor(),
    transforms.Normalize({mean}, {std}),
])"""


def _eval_transform(
    resolution: int,
    mean: str,
    std: str,
    augmentation: str,
) -> str:
    if augmentation == 'none':
        return f"""transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize({mean}, {std}),
])"""

    return f"""transforms.Compose([
    transforms.Resize({resolution}, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize({mean}, {std}),
])"""


def _model_values(
    root: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    model = root['models'][spec['model']]
    regime = root['regimes'][model['regime']]

    if 'pretrained' not in model:
        pretrained = None
    else:
        pretrained = spec.get('pretrained')

        if pretrained is None:
            pretrained = model['pretrained']

    return {
        'model_module': model['module'],
        'model_name': model['name'],
        'pretrained': pretrained,
        'patch_size': model.get('patch_size'),
        'img_size': regime['resolution'] if model['module'] == 'models.vit' else None,
    }


def _data_values(
    root: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    model_name = spec['model']
    regime_name = root['models'][model_name]['regime']
    regime = root['regimes'][regime_name]
    mean, std = _normalization(
        root,
        model_name,
    )
    max_samples = spec.get('max_samples')
    overfit = max_samples is not None
    train_transform = _train_transform(
        regime['resolution'],
        mean,
        std,
        regime['augmentation'],
        overfit=overfit,
    )
    eval_transform = _eval_transform(
        regime['resolution'],
        mean,
        std,
        regime['augmentation'],
    )
    val_fraction = root['dataset']['val_size'] / (root['dataset']['pool_size'] + root['dataset']['val_size'])
    train_size = math.ceil(root['dataset']['pool_size'] * spec['fraction'] / 100)
    train_size = min(train_size, max_samples) if max_samples is not None else train_size
    train_eval_cap = root['training']['train_eval_max_samples']
    train_eval_max_samples = train_size if train_eval_cap is None else min(train_size, train_eval_cap)

    return {
        'data_root': root['paths']['data_root'],
        'train_split': 'train',
        'valid_split': 'valid',
        'train_transform': train_transform,
        'eval_transform': eval_transform,
        'fraction': spec['fraction'],
        'val_fraction': val_fraction,
        'seed': spec['seed'],
        'max_samples': max_samples,
        'train_eval_max_samples': train_eval_max_samples,
        'batch_size': spec.get('batch_size') or root['training']['batch_size'],
    }


def _training_values(
    root: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, str]:
    return {
        'lr': str(spec['lr']),
        'wd': str(spec['wd']),
        'betas': json.dumps(root['training']['betas']),
        'eps': str(root['training']['eps']),
        'device': 'cuda',
        'max_epochs': str(spec['max_epochs']),
        'grad_clip': str(root['training']['grad_clip']),
    }


def _path_values(
    root: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    run_name = spec['experiment_id']
    log_dir = Path(root['paths']['logs_root']) / run_name
    dirname = Path(root['paths']['checkpoints_root']) / run_name
    loader_path = spec.get('loader_path')

    return {
        'log_dir': str(log_dir),
        'dirname': str(dirname),
        'loader_path': loader_path,
    }


def _render_values(
    root: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    values = _data_values(
        root,
        spec,
    )
    values.update(
        _training_values(
            root,
            spec,
        )
    )
    values['profile'] = root['training'].get(
        'profile',
        False,
    )
    values.update(
        _path_values(
            root,
            spec,
        )
    )
    values.update(
        _model_values(
            root,
            spec,
        )
    )

    return values


def _render_config(
    root: dict[str, Any],
    spec: dict[str, Any],
    template_text: str,
) -> str:
    environment = Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    environment.filters['yaml_literal'] = _yaml_literal
    environment.filters['yaml_block'] = _yaml_block

    return environment.from_string(template_text).render(
        **_render_values(
            root,
            spec,
        )
    )


def _spec(
    *,
    root: dict[str, Any],
    experiment_id: str,
    stage: str,
    model_name: str,
    fraction: int,
    seed: int,
    max_epochs: int | None = None,
    max_samples: int | None = None,
    batch_size: int | None = None,
    pretrained: bool | None = None,
    loader_path: str | None = None,
) -> dict[str, Any]:
    model = root['models'][model_name]
    regime_name = model['regime']
    regime = root['regimes'][regime_name]

    return {
        'experiment_id': experiment_id,
        'stage': stage,
        'model': model_name,
        'regime': regime_name,
        'fraction': fraction,
        'seed': seed,
        'lr': regime['lr'],
        'wd': regime['wd'],
        'max_epochs': max_epochs if max_epochs is not None else regime['max_epochs'],
        'max_samples': max_samples,
        'batch_size': batch_size,
        'pretrained': pretrained,
        'loader_path': loader_path,
    }


def _smoke_specs(root: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    models = (
        'resnet34_pretrained',
        'resnet34_scratch',
        'vit_s8_pretrained',
        'vit_s8_scratch',
    )

    for model_name in models:
        specs.append(
            _spec(
                root=root,
                experiment_id=f'smoke__{model_name}',
                stage='smoke',
                model_name=model_name,
                fraction=100,
                seed=0,
                max_epochs=2,
                max_samples=16,
                batch_size=16,
                pretrained=False,
            ),
        )

    return specs


def _main_specs(root: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    full_fraction = root['training']['full_fraction']
    lower_seeds = root['training']['lower_fraction_seeds']
    full_seeds = root['training']['full_fraction_seeds']

    for model_name in root['models']:
        for fraction in root['dataset']['fractions']:
            seeds = full_seeds if fraction == full_fraction else lower_seeds

            for seed in seeds:
                specs.append(
                    _spec(
                        root=root,
                        experiment_id=f'main__{model_name}__p{fraction}__s{seed}',
                        stage='main',
                        model_name=model_name,
                        fraction=fraction,
                        seed=seed,
                    ),
                )

    return specs


def _generate_stage(
    root: dict[str, Any],
    stage: str,
    generated_root: Path,
) -> None:
    specs = {
        'smoke': _smoke_specs,
        'main': _main_specs,
    }[stage](root)
    stage_dir = generated_root / stage
    stage_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    template_text = TEMPLATE_PATH.read_text()

    for spec in specs:
        rendered = _render_config(
            root,
            spec,
            template_text,
        )
        config_path = stage_dir / f'{spec["experiment_id"]}.yml'
        config_path.write_text(rendered)

    print(f'{stage}: wrote {len(specs)} configs')


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate flame configs from the root config.')
    parser.add_argument(
        '--root',
        type=Path,
        default=ROOT / 'configs' / 'experiments' / 'root.yml',
    )
    parser.add_argument(
        '--stages',
        default=None,
        help='comma-separated stages',
    )
    args = parser.parse_args()

    with args.root.open() as file:
        root = yaml.safe_load(file)

    generated_root = ROOT / root['paths']['generated_root']
    stages = args.stages.split(',') if args.stages else root['stages']['enabled']

    for stage in stages:
        _generate_stage(
            root,
            stage,
            generated_root,
        )


if __name__ == '__main__':
    main()
