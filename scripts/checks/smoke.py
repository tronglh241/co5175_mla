import sys
from pathlib import Path

import torch
from flame.cli.run import simple_run
from flame.keyword import Keyword
from yacs.config import CfgNode


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.tensorboard.extract import load_scalars


CONFIG_DIR = ROOT / 'configs' / 'generated' / 'smoke'
LOGS_ROOT = ROOT / 'logs'
CHECKPOINTS_ROOT = ROOT / 'checkpoints'


def _run(
    path: Path,
    loader_path: Path | None = None,
) -> None:
    with path.open() as file:
        config = CfgNode.load_cfg(file)

    config[Keyword.CONFIG] = str(path)

    if loader_path is not None:
        config.checkpoint.loader.kwargs.path = repr(str(loader_path))

    simple_run(config)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _latest(
    root: Path,
    pattern: str,
) -> Path | None:
    files = sorted(
        root.glob(pattern),
        key=lambda path: path.stat().st_mtime,
    )

    return files[-1] if files else None


def _check_run(
    config_path: Path,
) -> None:
    experiment_id = config_path.stem
    checkpoint = _latest(
        CHECKPOINTS_ROOT / experiment_id,
        '*/backup_*.pt',
    )

    if checkpoint is None or checkpoint.stat().st_size == 0:
        raise RuntimeError(f'{experiment_id}: missing or empty checkpoint')

    event_file = _latest(
        LOGS_ROOT / experiment_id,
        '*/events.out.tfevents.*',
    )

    if event_file is None:
        raise RuntimeError(f'{experiment_id}: missing TensorBoard event file')

    scalars = load_scalars(event_file.parent)
    tags = {tag for tag, _ in scalars}

    for required in (
        'training/loss',
        'evaluation/train/loss',
        'evaluation/train/accuracy',
        'evaluation/valid/loss',
        'evaluation/valid/accuracy',
    ):
        if required not in tags:
            raise RuntimeError(f'{experiment_id}: missing {required} scalar')

    _run(
        config_path,
        loader_path=checkpoint,
    )
    print(f'{experiment_id}: ok')


def main() -> None:
    paths = sorted(CONFIG_DIR.glob('smoke__*.yml'))

    if not paths:
        raise RuntimeError(f'no smoke configs under: {CONFIG_DIR}')

    for path in paths:
        _run(path)
        _check_run(path)


if __name__ == '__main__':
    main()
