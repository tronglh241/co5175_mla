from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing import event_accumulator


ScalarPoint = tuple[float, float]
ScalarMap = dict[tuple[str, int], ScalarPoint]
COMBINED_FIELDS = ['run', 'tag', 'step', 'wall_time', 'value']


def find_run_dirs(root: Path) -> list[Path]:
    if any(path.is_file() and path.name.startswith('events.out.tfevents') for path in root.iterdir()):
        return [root]

    runs: list[Path] = []
    seen: set[Path] = set()

    for path in sorted(root.rglob('events.out.tfevents*')):
        if path.is_file() and path.parent not in seen:
            seen.add(path.parent)
            runs.append(path.parent)

    return runs


def load_scalars(
    run_dir: Path,
    tags: set[str] | None = None,
) -> ScalarMap:
    accumulator = event_accumulator.EventAccumulator(
        str(run_dir),
        size_guidance={'scalars': 0},
    )
    accumulator.Reload()
    scalar_tags = accumulator.Tags()['scalars']

    if tags is not None:
        unknown = sorted(tags - set(scalar_tags))

        if unknown:
            raise ValueError(f'run {run_dir}: unknown tags: {unknown}')

        scalar_tags = [tag for tag in scalar_tags if tag in tags]

    latest: ScalarMap = {}

    for tag in scalar_tags:
        for event in accumulator.Scalars(tag):
            key = (tag, event.step)

            if key not in latest or event.wall_time > latest[key][0]:
                latest[key] = (event.wall_time, event.value)

    return latest


def extract_run(
    run_dir: Path,
    filename: str,
    tags: set[str] | None,
) -> Path:
    scalars = load_scalars(
        run_dir,
        tags,
    )
    rows = [(tag, step, wall_time, value) for (tag, step), (wall_time, value) in scalars.items()]
    rows.sort(key=lambda row: (row[0], row[1]))
    output = run_dir / filename

    with output.open(
        'w',
        newline='',
    ) as file:
        writer = csv.writer(file)
        writer.writerow(['tag', 'step', 'wall_time', 'value'])
        writer.writerows(rows)

    return output


def _write_combined(
    output: Path,
    runs: list[Path],
) -> None:
    rows: list[dict[str, Any]] = []

    for run_dir in runs:
        for (tag, step), (wall_time, value) in load_scalars(run_dir).items():
            rows.append(
                {
                    'run': str(run_dir),
                    'tag': tag,
                    'step': step,
                    'wall_time': wall_time,
                    'value': value,
                }
            )

    rows.sort(
        key=lambda row: (
            row['run'],
            row['tag'],
            row['step'],
        )
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        'w',
        newline='',
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=COMBINED_FIELDS,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f'wrote combined CSV to {output}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Extract TensorBoard scalars to per-run CSVs.')
    parser.add_argument(
        '--logdir',
        default='logs',
        help='run folder or parent folder to walk',
    )
    parser.add_argument(
        '--tags',
        default=None,
        help='comma-separated scalar tags (default: all)',
    )
    parser.add_argument(
        '--filename',
        default='metrics.csv',
        help='csv name written into each run folder',
    )
    parser.add_argument(
        '--combined-output',
        type=Path,
        default=None,
        help='write one CSV across all runs',
    )
    args = parser.parse_args()

    if Path(args.filename).name != args.filename:
        parser.error('--filename must be a bare file name, not a path')

    root = Path(args.logdir)

    if not root.is_dir():
        parser.error(f'--logdir is not a directory: {root}')

    tags = {tag.strip() for tag in args.tags.split(',') if tag.strip()} if args.tags else None
    runs = find_run_dirs(root)

    if not runs:
        parser.error(f'no TensorBoard event files under: {root}')

    if args.combined_output is not None:
        _write_combined(
            args.combined_output,
            runs,
        )

    for run_dir in runs:
        output = extract_run(
            run_dir,
            args.filename,
            tags,
        )
        print(f'wrote {output}')


if __name__ == '__main__':
    main()
