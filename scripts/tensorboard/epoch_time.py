import argparse
import csv
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.tensorboard.extract import find_run_dirs, load_scalars


def average_epoch_time(
    run_dir: Path,
) -> tuple[int, float]:
    all_scalars = load_scalars(run_dir)
    times = [value for (tag, step), (wall_time, value) in all_scalars.items() if tag == 'training/epoch_time']
    if not times:
        return 0, 0.0

    avg = sum(times) / len(times)
    return len(times), avg


def main() -> None:
    parser = argparse.ArgumentParser(description='Report average epoch time per TensorBoard run.')
    parser.add_argument(
        '--logdir',
        default='logs',
        help='parent folder to walk for event files',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='write results to CSV (default: print only)',
    )
    args = parser.parse_args()

    root = Path(args.logdir)
    if not root.is_dir():
        parser.error(f'--logdir is not a directory: {root}')

    runs = find_run_dirs(root)
    if not runs:
        parser.error(f'no TensorBoard event files under: {root}')

    rows: list[dict[str, Any]] = []

    for run_dir in runs:
        experiment_id = run_dir.parent.name
        num_epochs, avg_time = average_epoch_time(run_dir)
        rows.append(
            {
                'experiment_id': experiment_id,
                'run_dir': str(run_dir),
                'num_epochs': num_epochs,
                'avg_epoch_time_seconds': round(avg_time, 4),
            }
        )

    rows.sort(
        key=lambda row: (
            row['experiment_id'],
            row['run_dir'],
        )
    )

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        with args.output.open(
            'w',
            newline='',
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    'experiment_id',
                    'run_dir',
                    'num_epochs',
                    'avg_epoch_time_seconds',
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {args.output}')

    for row in rows:
        print(
            f'{row["experiment_id"]} | {row["run_dir"].split("/")[-1]} | '
            f'epochs={row["num_epochs"]} | avg_epoch_time={row["avg_epoch_time_seconds"]:.4f}s'
        )


if __name__ == '__main__':
    main()
