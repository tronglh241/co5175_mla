import time
from pathlib import Path
from unittest.mock import Mock

from ignite.engine import Engine, Events
from ignite.handlers import Timer
from yacs.config import CfgNode

from handlers.timer import TimerScalarHandler


CONFIG_ROOT = Path(__file__).resolve().parents[2] / 'configs'


def test_timer_scalar_handler_writes_epoch_time() -> None:
    engine = Mock()
    engine.state.epoch = 7
    logger = Mock()
    timer = Mock()
    timer.value.return_value = 1.25

    handler = TimerScalarHandler(
        timer=timer,
        tag='training/epoch_time',
    )
    handler(
        engine,
        logger,
        Events.EPOCH_COMPLETED,
    )

    logger.writer.add_scalar.assert_called_once_with(
        'training/epoch_time',
        1.25,
        7,
    )


def test_timer_pause_excludes_later_epoch_completed_handlers() -> None:
    engine = Engine(lambda engine, batch: None)
    timer = Timer()
    timer.attach(
        engine,
        start=Events.EPOCH_STARTED,
        pause=Events.EPOCH_COMPLETED,
    )
    observed: list[float] = []

    def slow_handler(engine: Engine) -> None:
        time.sleep(0.2)

    def capture(engine: Engine) -> None:
        observed.append(timer.value())

    engine.add_event_handler(
        Events.EPOCH_COMPLETED,
        slow_handler,
    )
    engine.add_event_handler(
        Events.EPOCH_COMPLETED,
        capture,
    )
    engine.run(
        [0],
        max_epochs=1,
    )

    assert observed[0] < 0.1


def test_train_configs_attach_timer_before_evaluators() -> None:
    checked = 0

    for path in sorted((CONFIG_ROOT / 'generated' / 'main').glob('main__*.yml')):
        with path.open() as file:
            config = CfgNode.load_cfg(file)

        if 'timer' not in config or 'evaluators' not in config:
            continue

        keys = list(config.keys())
        assert keys.index('timer') < keys.index('evaluators'), path.name
        checked += 1

    assert checked > 0
