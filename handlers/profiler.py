from pathlib import Path
from typing import Any

import torch
from flame.handlers import Handler
from ignite.engine import Events


class Profiler(Handler):
    def __init__(
        self,
        log_dir: str,
        wait: int = 1,
        warmup: int = 1,
        active: int = 10,
        repeat: int = 1,
        record_shapes: bool = True,
        profile_memory: bool = True,
        with_stack: bool = False,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        activities = [torch.profiler.ProfilerActivity.CPU]

        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        self.profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=wait,
                warmup=warmup,
                active=active,
                repeat=repeat,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                str(self.log_dir),
            ),
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
        )
        actions: list[dict[str, Any]] = [
            {
                'event': Events.STARTED,
                'func': self.start,
            },
            {
                'event': Events.ITERATION_COMPLETED,
                'func': self.step,
            },
            {
                'event': Events.COMPLETED,
                'func': self.stop,
            },
        ]
        super().__init__(actions=actions)

    def start(self) -> None:
        self.profiler.start()

    def step(self) -> None:
        self.profiler.step()

    def stop(self) -> None:
        self.profiler.stop()
        sort_by = 'cuda_time_total' if torch.cuda.is_available() else 'cpu_time_total'
        table = self.profiler.key_averages().table(
            sort_by=sort_by,
            row_limit=30,
        )
        (self.log_dir / 'profiler.txt').write_text(table)
        print(table)
