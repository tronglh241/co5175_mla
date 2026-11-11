import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from flame.handlers import BackupCheckpoint as FlameBackupCheckpoint
from flame.handlers import BestCheckpoint as FlameBestCheckpoint
from flame.handlers import CheckpointLoader as FlameCheckpointLoader
from ignite.engine import Engine


def _copy_saved_state(
    state_dict: Mapping[str, Any],
    target_dir: Path,
    source_dir: Path | None,
) -> None:
    for _, filename in state_dict['_saved']:
        target = target_dir / filename
        source = source_dir / filename if source_dir is not None else None

        if source is not None and source.is_file() and source.resolve() != target.resolve():
            shutil.copy2(
                source,
                target,
            )
        elif not target.exists():
            target.touch()


class CheckpointLoader(FlameCheckpointLoader):
    def __init__(
        self,
        path: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault(
            'weights_only',
            False,
        )
        super().__init__(
            path=path,
            **kwargs,
        )
        self.path = path


class BackupCheckpoint(FlameBackupCheckpoint):
    def __init__(
        self,
        engine: Engine,
        event: Any,
        modules: list[str],
        dirname: str,
        n_saved: int = 1,
        global_step_transform: Callable[[Engine, Any], int] | None = None,
        loader: CheckpointLoader | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            engine=engine,
            event=event,
            modules=modules,
            dirname=dirname,
            n_saved=n_saved,
            global_step_transform=global_step_transform,
            **kwargs,
        )
        self.loader = loader

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
    ) -> None:
        target_dir = Path(self.checkpointer.save_handler.dirname)
        source_dir = Path(self.loader.path).parent if self.loader and self.loader.path else None
        _copy_saved_state(
            state_dict,
            target_dir,
            source_dir,
        )
        self.checkpointer.load_state_dict(state_dict)


class BestCheckpoint(FlameBestCheckpoint):
    def __init__(
        self,
        engine: Engine,
        event: Any,
        modules: list[str],
        dirname: str,
        score_name: str,
        mode: str,
        n_saved: int = 1,
        global_step_transform: Callable[[Engine, Any], int] | None = None,
        backup_checkpoint: FlameBackupCheckpoint | None = None,
        **kwargs: Any,
    ) -> None:
        if backup_checkpoint is not None:
            kwargs.setdefault(
                'require_empty',
                False,
            )

        super().__init__(
            engine=engine,
            event=event,
            modules=modules,
            dirname=dirname,
            score_name=score_name,
            mode=mode,
            n_saved=n_saved,
            global_step_transform=global_step_transform,
            **kwargs,
        )
        self.backup_checkpoint = backup_checkpoint

        if backup_checkpoint is None:
            return

        created_dir = Path(self.checkpointer.save_handler.dirname)
        backup_dir = Path(backup_checkpoint.checkpointer.save_handler.dirname)
        self.checkpointer.save_handler.dirname = backup_dir

        if created_dir != backup_dir and created_dir.is_dir():
            try:
                created_dir.rmdir()
            except OSError:
                pass

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
    ) -> None:
        target_dir = Path(self.checkpointer.save_handler.dirname)
        loader = getattr(
            self.backup_checkpoint,
            'loader',
            None,
        )
        source_dir = Path(loader.path).parent if loader and loader.path else None
        _copy_saved_state(
            state_dict,
            target_dir,
            source_dir,
        )
        self.checkpointer.load_state_dict(state_dict)
