import argparse
import csv
import re
import statistics
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from yacs.config import CfgNode


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.analysis.utils import build_test_loader, load_checkpoint


EXPERIMENT_PATTERN = re.compile(r'^main__(?P<model>.+)__p(?P<fraction>\d+)__s(?P<seed>\d+)$')


def _parse_experiment_id(
    experiment_id: str,
    suffix: str = '',
) -> tuple[str, int, int]:
    base_id = experiment_id.removesuffix(suffix)
    match = EXPERIMENT_PATTERN.match(base_id)

    if match is None:
        raise ValueError(f'invalid experiment id: {experiment_id}')

    return (
        match.group('model'),
        int(match.group('fraction')),
        int(match.group('seed')),
    )


def _config_paths(
    configs: Path,
    suffix: str,
) -> list[Path]:
    candidates = sorted(configs.glob(f'main__*{suffix}.yml'))

    return [
        path
        for path in candidates
        if EXPERIMENT_PATTERN.fullmatch(
            path.stem.removesuffix(suffix),
        )
    ]


def _latest_dir(
    root: Path,
) -> Path:
    candidates = [path for path in root.iterdir() if path.is_dir()]

    if not candidates:
        raise FileNotFoundError(f'no checkpoint run directories under: {root}')

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def _best_checkpoint(
    run_dir: Path,
) -> Path:
    candidates = list(run_dir.glob('best_model_*.pt'))

    if not candidates:
        raise FileNotFoundError(f'no best checkpoint under: {run_dir}')

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def _load_model(
    config: CfgNode,
    checkpoint_path: Path,
    device: str,
) -> torch.nn.Module:
    model_config = config['model']
    module = import_module(model_config['module'])
    model_class = getattr(
        module,
        model_config['name'],
    )
    model = model_class(
        **dict(model_config['kwargs']),
    )
    load_checkpoint(
        model,
        checkpoint_path,
    )

    return model.to(device).eval()


def _accuracy(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: str,
) -> float:
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    return 100.0 * correct / total


def _evaluate(
    config_path: Path,
    checkpoints_root: Path,
    device: str,
    batch_size: int | None,
    suffix: str = '',
) -> dict[str, Any]:
    experiment_id = config_path.stem
    model_name, fraction, seed = _parse_experiment_id(
        experiment_id,
        suffix,
    )
    run_dir = _latest_dir(checkpoints_root / experiment_id)
    checkpoint_path = _best_checkpoint(run_dir)

    with config_path.open() as file:
        config = CfgNode.load_cfg(file)

    model = _load_model(
        config,
        checkpoint_path,
        device,
    )
    loader = build_test_loader(
        config,
        batch_size=batch_size,
        shuffle=False,
    )
    accuracy = _accuracy(
        model,
        loader,
        device,
    )

    return {
        'experiment_id': experiment_id,
        'model': model_name,
        'fraction': fraction,
        'seed': seed,
        'checkpoint': str(checkpoint_path),
        'test_accuracy': accuracy,
    }


def _read_csv(
    path: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open(
        'r',
        newline='',
    ) as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    'experiment_id': row['experiment_id'],
                    'model': row['model'],
                    'fraction': int(row['fraction']),
                    'seed': int(row['seed']),
                    'checkpoint': row['checkpoint'],
                    'test_accuracy': float(row['test_accuracy']),
                }
            )

    return rows


def _write_csv(
    rows: list[dict[str, Any]],
    output: Path,
) -> None:
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    fields = [
        'experiment_id',
        'model',
        'fraction',
        'seed',
        'checkpoint',
        'test_accuracy',
    ]

    with output.open(
        'w',
        newline='',
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, int], tuple[float, float]]:
    groups: dict[tuple[str, int], list[float]] = {}

    for row in rows:
        key = (row['model'], row['fraction'])
        groups.setdefault(
            key,
            [],
        ).append(row['test_accuracy'])

    aggregated: dict[tuple[str, int], tuple[float, float]] = {}

    for key, values in groups.items():
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregated[key] = (mean, std)

    return aggregated


def _print_aggregate(
    rows: list[dict[str, Any]],
) -> None:
    for (model_name, fraction), (mean, std) in sorted(_aggregate(rows).items()):
        print(f'{model_name} p{fraction}: {mean:.2f} +/- {std:.2f}')


def _plot(
    rows: list[dict[str, Any]],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    aggregated = _aggregate(rows)
    models = sorted({model for model, _ in aggregated})
    fractions = sorted({fraction for _, fraction in aggregated})
    figure, axis = plt.subplots()

    for model_name in models:
        model_fractions = [fraction for fraction in fractions if (model_name, fraction) in aggregated]
        means = [aggregated[(model_name, fraction)][0] for fraction in model_fractions]
        axis.plot(
            model_fractions,
            means,
            marker='o',
            label=model_name,
        )

    axis.set_xticks(fractions)
    axis.set_xticklabels([str(fraction) for fraction in fractions])
    axis.set_xlabel('Tỉ lệ dữ liệu (%)')
    axis.set_ylabel('Độ chính xác tập kiểm tra (%)')
    axis.set_title('Độ chính xác tập kiểm tra theo tỉ lệ dữ liệu')
    axis.grid(
        True,
        which='both',
        alpha=0.3,
    )
    axis.legend()
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output,
        dpi=150,
        bbox_inches='tight',
    )
    plt.close(figure)
    print(f'wrote {output}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate test accuracy for generated main experiments.')
    parser.add_argument(
        '--config',
        type=Path,
        default=None,
        help='evaluate a single config',
    )
    parser.add_argument(
        '--configs',
        type=Path,
        default=ROOT / 'configs' / 'generated' / 'main',
        help='directory containing main configs',
    )
    parser.add_argument(
        '--suffix',
        default='',
        help='only evaluate configs ending with this suffix (e.g. __noaug)',
    )
    parser.add_argument(
        '--checkpoints',
        type=Path,
        default=ROOT / 'checkpoints',
        help='checkpoint root',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='output CSV path',
    )
    parser.add_argument(
        '--device',
        default='cuda',
        help='device to evaluate on',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='override batch size',
    )
    parser.add_argument(
        '--plot',
        type=Path,
        default=None,
        help='output plot path',
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='skip plotting',
    )
    parser.add_argument(
        '--from-csv',
        type=Path,
        default=None,
        help='plot an existing CSV without re-running evaluation',
    )
    args = parser.parse_args()

    output = args.output or ROOT / 'results' / f'test_accuracy{args.suffix}.csv'

    if args.from_csv is not None:
        rows = _read_csv(args.from_csv)
    else:
        if args.config is not None:
            config_paths = [args.config]
        else:
            config_paths = _config_paths(
                args.configs,
                args.suffix,
            )

        rows = []

        for config_path in config_paths:
            row = _evaluate(
                config_path,
                args.checkpoints,
                args.device,
                args.batch_size,
                args.suffix,
            )
            rows.append(row)
            print(f'{row["model"]} p{row["fraction"]} s{row["seed"]}: {row["test_accuracy"]:.2f}')

        _write_csv(
            rows,
            output,
        )

    _print_aggregate(rows)

    if not args.no_plot:
        plot_path = args.plot or output.with_suffix('.pdf')
        _plot(
            rows,
            plot_path,
        )


if __name__ == '__main__':
    main()
