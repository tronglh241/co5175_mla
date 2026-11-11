from ignite.engine import Engine, Events
from ignite.handlers import TensorboardLogger, Timer


class TimerScalarHandler:
    def __init__(
        self,
        timer: Timer,
        tag: str = 'training/epoch_time',
    ) -> None:
        self.timer = timer
        self.tag = tag

    def __call__(
        self,
        engine: Engine,
        logger: TensorboardLogger,
        _event_name: str | Events,
    ) -> None:
        logger.writer.add_scalar(
            self.tag,
            self.timer.value(),
            engine.state.epoch,
        )
