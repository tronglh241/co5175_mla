from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import flame.handlers.checkpoint as flame_checkpoint
import pytest
import torch
from flame.handlers import BackupCheckpoint as FlameBackupCheckpoint
from ignite.engine import Events
from yacs.config import CfgNode

from handlers.checkpoint import BackupCheckpoint, BestCheckpoint, CheckpointLoader


CONFIG_ROOT = Path(__file__).resolve().parents[2] / 'configs'


class Clock:
    def __init__(
        self,
        moments: list[datetime],
    ) -> None:
        self._moments: Iterator[datetime] = iter(moments)

    def now(self) -> datetime:
        return next(self._moments)


def _build_handlers(
    tmp_path: Path,
    moments: list[datetime],
    monkeypatch: pytest.MonkeyPatch,
    with_backup: bool,
) -> tuple[BestCheckpoint, FlameBackupCheckpoint]:
    monkeypatch.setattr(
        flame_checkpoint,
        'datetime',
        Clock(moments),
    )
    engine = Mock()
    backup = FlameBackupCheckpoint(
        engine=engine,
        event=Events.EPOCH_COMPLETED,
        modules=['model'],
        dirname=str(tmp_path),
    )
    best = BestCheckpoint(
        engine=engine,
        event=Events.EPOCH_COMPLETED,
        modules=['model'],
        dirname=str(tmp_path),
        score_name='accuracy',
        mode='max',
        backup_checkpoint=backup if with_backup else None,
    )
    return best, backup


def _build_backup(
    tmp_path: Path,
    source: Path,
) -> BackupCheckpoint:
    loader = CheckpointLoader(path=str(source))
    return BackupCheckpoint(
        engine=Mock(),
        event=Events.EPOCH_COMPLETED,
        modules=['model'],
        dirname=str(tmp_path / 'new'),
        loader=loader,
    )


def test_best_checkpoint_reuses_backup_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moments = [
        datetime(
            2026,
            1,
            1,
            0,
            0,
            0,
        ),
        datetime(
            2026,
            1,
            1,
            0,
            0,
            1,
        ),
    ]
    best, backup = _build_handlers(
        tmp_path,
        moments,
        monkeypatch,
        with_backup=True,
    )

    assert best.checkpointer.save_handler.dirname == backup.checkpointer.save_handler.dirname
    assert best.checkpointer.save_handler.dirname.name == '260101000000'


def test_best_checkpoint_keeps_own_folder_without_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moments = [
        datetime(
            2026,
            1,
            1,
            0,
            0,
            0,
        ),
        datetime(
            2026,
            1,
            1,
            0,
            0,
            1,
        ),
    ]
    best, backup = _build_handlers(
        tmp_path,
        moments,
        monkeypatch,
        with_backup=False,
    )

    assert best.checkpointer.save_handler.dirname.name == '260101000001'
    assert best.checkpointer.save_handler.dirname != backup.checkpointer.save_handler.dirname


def test_best_checkpoint_removes_unused_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moments = [
        datetime(
            2026,
            1,
            1,
            0,
            0,
            0,
        ),
        datetime(
            2026,
            1,
            1,
            0,
            0,
            1,
        ),
    ]
    _build_handlers(
        tmp_path,
        moments,
        monkeypatch,
        with_backup=True,
    )

    assert (tmp_path / '260101000000').is_dir()
    assert not (tmp_path / '260101000001').exists()


def test_checkpoint_loader_exposes_path(tmp_path: Path) -> None:
    source = tmp_path / 'backup_checkpoint_5.pt'
    torch.save(
        {'model': {}},
        source,
    )

    loader = CheckpointLoader(path=str(source))

    assert loader.path == str(source)


def test_backup_checkpoint_copies_real_file(tmp_path: Path) -> None:
    source_dir = tmp_path / 'old'
    source_dir.mkdir()
    source = source_dir / 'backup_checkpoint_5.pt'
    torch.save(
        {'model': {'weight': 1}},
        source,
    )
    backup = _build_backup(
        tmp_path,
        source,
    )

    backup.load_state_dict({'_saved': [(5, source.name)]})
    target = Path(backup.checkpointer.save_handler.dirname) / source.name

    assert target.read_bytes() == source.read_bytes()
    assert target.stat().st_size > 0


def test_backup_checkpoint_touches_when_source_missing(tmp_path: Path) -> None:
    source_dir = tmp_path / 'old'
    source_dir.mkdir()
    source = source_dir / 'backup_checkpoint_5.pt'
    torch.save(
        {'model': {}},
        source,
    )
    backup = _build_backup(
        tmp_path,
        source,
    )

    backup.load_state_dict({'_saved': [(5, 'backup_checkpoint_9.pt')]})
    target = Path(backup.checkpointer.save_handler.dirname) / 'backup_checkpoint_9.pt'

    assert target.exists()
    assert target.stat().st_size == 0


def test_train_config_uses_custom_checkpoint_handlers() -> None:
    with (CONFIG_ROOT / 'generated' / 'main' / 'main__resnet34_scratch__p100__s0.yml').open() as file:
        config = CfgNode.load_cfg(file)

    keys = list(config.checkpoint)

    assert keys.index('loader') < keys.index('backup') < keys.index('best')
    assert config.checkpoint.loader.module == 'handlers.checkpoint'
    assert config.checkpoint.backup.module == 'handlers.checkpoint'
    assert config.checkpoint.backup.kwargs.loader == 'checkpoint.loader'
    assert config.checkpoint.best.module == 'handlers.checkpoint'
    assert config.checkpoint.best.kwargs.backup_checkpoint == 'checkpoint.backup'
