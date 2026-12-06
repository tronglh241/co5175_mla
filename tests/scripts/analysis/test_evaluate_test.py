from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.analysis.evaluate_test import (
    _aggregate,
    _best_checkpoint,
    _config_paths,
    _parse_experiment_id,
    _read_csv,
)
from scripts.analysis.utils import parse_string


def test_parse_experiment_id() -> None:
    model, fraction, seed = _parse_experiment_id('main__vit_s8_scratch__p10__s0')

    assert model == 'vit_s8_scratch'
    assert fraction == 10
    assert seed == 0


def test_parse_experiment_id_with_suffix() -> None:
    model, fraction, seed = _parse_experiment_id(
        'main__resnet34_scratch__p100__s2__noaug',
        '__noaug',
    )

    assert model == 'resnet34_scratch'
    assert fraction == 100
    assert seed == 2


def test_config_paths_filters_suffix(
    tmp_path: Path,
) -> None:
    (tmp_path / 'main__resnet34_scratch__p100__s0.yml').write_text('')
    (tmp_path / 'main__resnet34_scratch__p100__s0__noaug.yml').write_text('')
    (tmp_path / 'main__resnet34_scratch__p100__s0__other.yml').write_text('')

    assert _config_paths(tmp_path, '') == [tmp_path / 'main__resnet34_scratch__p100__s0.yml']
    assert _config_paths(tmp_path, '__noaug') == [tmp_path / 'main__resnet34_scratch__p100__s0__noaug.yml']


def test_parse_string() -> None:
    assert parse_string('"data/"') == 'data/'
    assert parse_string('transforms.Compose([])') == 'transforms.Compose([])'


def test_aggregate_groups_by_model_and_fraction() -> None:
    rows = [
        {'model': 'a', 'fraction': 1, 'test_accuracy': 10.0},
        {'model': 'a', 'fraction': 1, 'test_accuracy': 20.0},
        {'model': 'a', 'fraction': 10, 'test_accuracy': 30.0},
        {'model': 'b', 'fraction': 1, 'test_accuracy': 40.0},
    ]

    aggregated = _aggregate(rows)

    assert aggregated[('a', 1)][0] == pytest.approx(15.0)
    assert aggregated[('a', 1)][1] == pytest.approx(7.0710678)
    assert aggregated[('a', 10)] == (30.0, 0.0)
    assert aggregated[('b', 1)] == (40.0, 0.0)


def test_read_csv(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'accuracy.csv'
    path.write_text(
        'experiment_id,model,fraction,seed,checkpoint,test_accuracy\n'
        'main__vit_s8_scratch__p10__s0,vit_s8_scratch,10,0,checkpoint.pt,25.5\n'
    )

    rows = _read_csv(path)

    assert rows[0]['model'] == 'vit_s8_scratch'
    assert rows[0]['fraction'] == 10
    assert rows[0]['seed'] == 0
    assert rows[0]['test_accuracy'] == 25.5


def test_best_checkpoint_raises_without_best(
    tmp_path: Path,
) -> None:
    (tmp_path / 'backup_checkpoint_10.pt').write_text('backup')

    with pytest.raises(FileNotFoundError):
        _best_checkpoint(tmp_path)


def test_best_checkpoint_selects_latest(
    tmp_path: Path,
) -> None:
    older = tmp_path / 'best_model_1.pt'
    newer = tmp_path / 'best_model_2.pt'
    older.write_text('older')
    newer.write_text('newer')
    os.utime(
        older,
        (1, 1),
    )
    os.utime(
        newer,
        (2, 2),
    )

    assert _best_checkpoint(tmp_path) == newer
