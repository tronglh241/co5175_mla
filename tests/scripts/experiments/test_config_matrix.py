from __future__ import annotations

from pathlib import Path

import yaml
from yacs.config import CfgNode

from scripts.experiments.config_matrix import (
    TEMPLATE_PATH,
    _main_specs,
    _render_config,
    _smoke_specs,
)


ROOT = Path(__file__).resolve().parents[3]
ROOT_CONFIG = ROOT / 'configs' / 'experiments' / 'root.yml'
SMOKE_DIR = ROOT / 'configs' / 'generated' / 'smoke'


def _root() -> dict:
    with ROOT_CONFIG.open() as file:
        return yaml.safe_load(file)


def test_smoke_specs() -> None:
    specs = _smoke_specs(_root())

    assert len(specs) == 4
    assert {spec['model'] for spec in specs} == {
        'resnet34_pretrained',
        'resnet34_scratch',
        'vit_s8_pretrained',
        'vit_s8_scratch',
    }
    assert all(spec['max_epochs'] == 2 for spec in specs)
    assert all(spec['max_samples'] == 16 for spec in specs)
    assert all(spec['batch_size'] == 16 for spec in specs)
    assert all(spec['pretrained'] is False for spec in specs)


def test_main_specs() -> None:
    specs = _main_specs(_root())

    assert len(specs) == 35
    assert {spec['model'] for spec in specs} == {
        'baseline_logistic',
        'resnet34_pretrained',
        'vit_s8_pretrained',
        'resnet34_scratch',
        'vit_s8_scratch',
    }
    assert all(spec['stage'] == 'main' for spec in specs)
    assert all(spec['max_epochs'] == 200 for spec in specs)

    full_fraction = [spec for spec in specs if spec['fraction'] == 100]
    lower_fraction = [spec for spec in specs if spec['fraction'] < 100]

    assert {spec['seed'] for spec in full_fraction} == {0, 1, 2}
    assert {spec['seed'] for spec in lower_fraction} == {0}


def test_rendered_smoke_config() -> None:
    root = _root()
    root['training']['profile'] = False
    spec = _smoke_specs(root)[0]
    rendered = _render_config(
        root,
        spec,
        TEMPLATE_PATH.read_text(),
    )
    config = yaml.safe_load(rendered)

    assert '{{' not in rendered
    assert '}}' not in rendered
    assert 'transform: |-' in rendered
    assert '\\n' not in rendered
    assert config['engine']['kwargs']['max_epochs'] == 2
    assert 'max_iters' not in config['engine']['kwargs']
    assert 'epoch_length' not in config['engine']['kwargs']
    assert config['data']['train']['kwargs']['batch_size'] == 16
    assert config['data']['train']['kwargs']['shuffle'] is True
    assert config['data']['train']['kwargs']['num_workers'] == 2
    assert config['data']['valid']['kwargs']['num_workers'] == 2
    assert 'profiler' not in config
    assert 'test' not in config['data']
    assert config['data']['train']['kwargs']['dataset']['kwargs']['max_samples'] == 16
    train_transform = config['data']['train']['kwargs']['dataset']['kwargs']['transform']
    assert '\n' in train_transform
    assert config['lr_scheduler']['name'] == 'ReduceLROnPlateauScheduler'
    assert config['lr_scheduler']['kwargs']['patience'] == 10
    assert config['lr_scheduler']['kwargs']['factor'] == 0.1
    assert config['early_stopping']['kwargs']['patience'] == 20
    assert config['early_stopping']['kwargs']['score_name'] == "'loss'"
    assert config['seed']['kwargs']['deterministic'] is True
    assert config['logging']['progress_bar']['kwargs']['trainer'] == 'engine'
    assert 'logs/' in config['logging']['tensorboard']['kwargs']['log_dir']


def test_rendered_profile_config() -> None:
    root = _root()
    root['training']['profile'] = True
    spec = _smoke_specs(root)[0]
    rendered = _render_config(
        root,
        spec,
        TEMPLATE_PATH.read_text(),
    )
    config = yaml.safe_load(rendered)

    assert config['profiler']['module'] == 'handlers.profiler'
    assert config['profiler']['name'] == 'Profiler'
    assert config['profiler']['kwargs']['active'] == 10
    assert config['profiler']['kwargs']['repeat'] == 1
    assert 'logs/' in config['profiler']['kwargs']['log_dir']


def test_rendered_baseline_config() -> None:
    root = _root()
    spec = next(spec for spec in _main_specs(root) if spec['model'] == 'baseline_logistic' and spec['fraction'] == 10)
    config = yaml.safe_load(
        _render_config(
            root,
            spec,
            TEMPLATE_PATH.read_text(),
        )
    )

    assert 'pretrained' not in config['model']['kwargs']
    assert config['model']['kwargs']['num_classes'] == 100
    assert config['engine']['kwargs']['max_epochs'] == 200
    transform = config['data']['train']['kwargs']['dataset']['kwargs']['transform']
    assert 'Resize' not in transform
    assert 'Normalize((0.5072, 0.4867, 0.4412)' in transform


def test_rendered_vit_config() -> None:
    root = _root()
    spec = next(spec for spec in _main_specs(root) if spec['model'] == 'vit_s8_pretrained' and spec['fraction'] == 100)
    config = yaml.safe_load(
        _render_config(
            root,
            spec,
            TEMPLATE_PATH.read_text(),
        )
    )

    assert config['model']['kwargs']['patch_size'] == 8
    assert config['model']['kwargs']['img_size'] == 32
    assert config['model']['kwargs']['pretrained'] is True
    eval_transform = config['data']['valid']['kwargs']['dataset']['kwargs']['transform']
    assert 'Resize(32' in eval_transform


def test_smoke_files_parse() -> None:
    paths = sorted(SMOKE_DIR.glob('smoke__*.yml'))

    assert len(paths) == 4

    for path in paths:
        with path.open() as file:
            config = CfgNode.load_cfg(file)

        assert config.engine.kwargs.max_epochs == 2
        assert 'max_iters' not in config.engine.kwargs
        assert 'epoch_length' not in config.engine.kwargs
        assert config.engine.module == 'handlers.trainer'
        assert config.seed.kwargs.deterministic is True


def test_null_train_eval_cap_uses_full_train_size() -> None:
    root = _root()
    root['training']['train_eval_max_samples'] = None
    spec = next(spec for spec in _main_specs(root) if spec['model'] == 'resnet34_scratch' and spec['fraction'] == 1)
    config = yaml.safe_load(
        _render_config(
            root,
            spec,
            TEMPLATE_PATH.read_text(),
        )
    )

    assert config['data']['train_eval']['kwargs']['dataset']['kwargs']['max_samples'] == 450
