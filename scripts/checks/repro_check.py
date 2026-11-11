import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.experiments.config_matrix import TEMPLATE_PATH, _render_config, _spec
from scripts.tensorboard.compare import compare_scalars
from scripts.tensorboard.extract import load_scalars


ROOT_CONFIG = ROOT / 'configs' / 'experiments' / 'root.yml'
REPRO_DIR = ROOT / 'configs' / 'generated' / 'repro'
LOG_ROOT = ROOT / 'logs'
CHECKPOINT_ROOT = ROOT / 'checkpoints'
EXPERIMENT_ID = 'repro__resnet34_scratch'
MAX_EPOCHS = 20
MAX_SAMPLES = 512
BATCH_SIZE = 64
TIMING_TAG = 'training/epoch_time'


def _load_root() -> dict[str, Any]:
    with ROOT_CONFIG.open() as file:
        return yaml.safe_load(file)


def _build_repro_config(
    root: dict[str, Any],
) -> dict[str, Any]:
    spec = _spec(
        root=root,
        experiment_id=EXPERIMENT_ID,
        stage='repro',
        model_name='resnet34_scratch',
        fraction=100,
        seed=0,
        max_epochs=MAX_EPOCHS,
        max_samples=MAX_SAMPLES,
        batch_size=BATCH_SIZE,
    )
    rendered = _render_config(
        root,
        spec,
        TEMPLATE_PATH.read_text(),
    )
    config = yaml.safe_load(rendered)
    config['checkpoint']['backup']['kwargs']['n_saved'] = MAX_EPOCHS
    config.pop('early_stopping', None)

    return config


def _write_config(
    config: dict[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
        )
    )


def _latest_dir(
    root: Path,
    pattern: str,
) -> Path:
    candidates = [path.parent for path in root.glob(pattern) if path.is_file()]

    if not candidates:
        raise RuntimeError(f'no matches for {pattern} under {root}')

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def _run(
    config_path: Path,
) -> tuple[Path, Path]:
    subprocess.run(
        [
            'flame',
            'run',
            str(config_path),
        ],
        check=True,
    )
    log_dir = _latest_dir(
        LOG_ROOT / EXPERIMENT_ID,
        '*/events.out.tfevents.*',
    )
    checkpoint_dir = _latest_dir(
        CHECKPOINT_ROOT / EXPERIMENT_ID,
        '*/backup_checkpoint_*.pt',
    )

    return log_dir, checkpoint_dir


def _make_resume_config(
    config_path: Path,
    checkpoint_path: Path,
) -> Path:
    with config_path.open() as file:
        config = yaml.safe_load(file)

    config['checkpoint']['loader']['kwargs']['path'] = repr(str(checkpoint_path))
    resume_path = REPRO_DIR / 'resume10.yml'
    _write_config(
        config,
        resume_path,
    )

    return resume_path


def _compare(
    reference_dir: Path,
    candidate_dir: Path,
    candidate_subset: bool,
) -> list[str]:
    reference = load_scalars(reference_dir)
    candidate = load_scalars(candidate_dir)
    ignored = {key for key in reference if key[0] == TIMING_TAG}
    ignored.update(key for key in candidate if key[0] == TIMING_TAG)

    return compare_scalars(
        reference,
        candidate,
        set(),
        0.0,
        candidate_subset,
        ignored,
    )


def _print_mismatches(
    label: str,
    mismatches: list[str],
) -> None:
    if not mismatches:
        print(f'{label}: match')
        return

    print(f'{label}: mismatch')

    for mismatch in mismatches:
        print(mismatch)


def main() -> None:
    root = _load_root()
    repro_config_path = REPRO_DIR / 'repro.yml'
    config = _build_repro_config(root)
    _write_config(
        config,
        repro_config_path,
    )

    log_a, checkpoint_a = _run(repro_config_path)
    backups = list(checkpoint_a.glob('backup_checkpoint_*.pt'))

    if len(backups) != MAX_EPOCHS:
        raise RuntimeError(f'expected {MAX_EPOCHS} backups, got {len(backups)}')

    log_b, _ = _run(repro_config_path)
    full_mismatches = _compare(
        log_a,
        log_b,
        candidate_subset=False,
    )
    _print_mismatches(
        'full rerun',
        full_mismatches,
    )

    checkpoint_10 = checkpoint_a / 'backup_checkpoint_10.pt'

    if not checkpoint_10.is_file():
        raise RuntimeError(f'missing {checkpoint_10}')

    resume_config_path = _make_resume_config(
        repro_config_path,
        checkpoint_10,
    )
    log_resume, _ = _run(resume_config_path)
    resume_mismatches = _compare(
        log_a,
        log_resume,
        candidate_subset=True,
    )
    _print_mismatches(
        'resume from epoch 10',
        resume_mismatches,
    )

    if full_mismatches or resume_mismatches:
        raise SystemExit(1)

    print('reproducibility check: PASS')


if __name__ == '__main__':
    main()
