import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.tensorboard.extract import ScalarMap, load_scalars


def _relative_difference(
    reference: float,
    candidate: float,
) -> float:
    if reference == 0:
        return abs(candidate)

    return abs(candidate - reference) / abs(reference)


def _max_noisy_difference(
    reference: ScalarMap,
    candidate: ScalarMap,
    noisy_tags: set[str],
    ignore_steps: set[tuple[str, int]],
) -> float:
    differences = [
        _relative_difference(
            reference[key][1],
            candidate[key][1],
        )
        for key in set(reference) & set(candidate)
        if key[0] in noisy_tags and key not in ignore_steps
    ]
    return max(
        differences,
        default=0.0,
    )


def compare_scalars(
    reference: ScalarMap,
    candidate: ScalarMap,
    noisy_tags: set[str],
    rtol: float,
    candidate_subset: bool = False,
    ignore_steps: set[tuple[str, int]] | None = None,
) -> list[str]:
    mismatches: list[str] = []
    ignored = ignore_steps or set()
    reference_keys = {key for key in reference if key not in ignored}
    candidate_keys = {key for key in candidate if key not in ignored}
    missing_keys = set() if candidate_subset else reference_keys - candidate_keys
    unexpected_keys = candidate_keys - reference_keys

    for key in sorted(missing_keys):
        mismatches.append(f'missing in candidate: {key}')

    for key in sorted(unexpected_keys):
        mismatches.append(f'unexpected in candidate: {key}')

    for key in sorted(reference_keys & candidate_keys):
        tag, step = key
        expected = reference[key][1]
        actual = candidate[key][1]

        if tag in noisy_tags:
            if (
                _relative_difference(
                    expected,
                    actual,
                )
                > rtol
            ):
                mismatches.append(f'{tag} step {step}: expected {expected}, got {actual}')
        elif expected != actual:
            mismatches.append(f'{tag} step {step}: expected {expected}, got {actual}')

    return mismatches


def _parse_ignore_steps(value: str) -> set[tuple[str, int]]:
    ignored: set[tuple[str, int]] = set()

    for item in value.split(','):
        if not item.strip():
            continue

        tag, step = item.strip().rsplit(
            ':',
            1,
        )

        if not tag or not step.isdigit():
            raise ValueError(f'invalid tag:step pair: {item}')

        ignored.add((tag, int(step)))

    return ignored


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare scalar values from two TensorBoard runs.')
    parser.add_argument(
        'reference',
        type=Path,
        help='reference run directory',
    )
    parser.add_argument(
        'candidate',
        type=Path,
        help='candidate run directory',
    )
    parser.add_argument(
        '--noisy-tags',
        default='training/epoch_time',
        help='comma-separated tolerant tags',
    )
    parser.add_argument(
        '--rtol',
        type=float,
        default=0.5,
        help='relative tolerance for noisy tags',
    )
    parser.add_argument(
        '--candidate-subset',
        action='store_true',
        help='ignore reference steps missing from the candidate',
    )
    parser.add_argument(
        '--ignore-steps',
        default='',
        help='comma-separated tag:step pairs to ignore, e.g. training/epoch_time:11',
    )
    args = parser.parse_args()

    if not args.reference.is_dir() or not args.candidate.is_dir():
        parser.error('both runs must be existing directories')

    try:
        ignore_steps = _parse_ignore_steps(args.ignore_steps)
    except ValueError as exc:
        parser.error(str(exc))

    noisy_tags = {tag.strip() for tag in args.noisy_tags.split(',') if tag.strip()}
    reference = load_scalars(args.reference)
    candidate = load_scalars(args.candidate)
    mismatches = compare_scalars(
        reference,
        candidate,
        noisy_tags,
        args.rtol,
        args.candidate_subset,
        ignore_steps,
    )
    max_noisy_difference = _max_noisy_difference(
        reference,
        candidate,
        noisy_tags,
        ignore_steps,
    )
    print(f'max noisy relative difference: {max_noisy_difference:.6f}')

    if mismatches:
        for mismatch in mismatches:
            print(mismatch)

        raise SystemExit(1)

    print('scalars match')


if __name__ == '__main__':
    main()
