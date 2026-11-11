import os
import random

import numpy as np
import torch
from flame.handlers import Handler


def _set_seed(
    seed: int,
    deterministic: bool,
) -> None:
    if deterministic:
        os.environ.setdefault(
            'CUBLAS_WORKSPACE_CONFIG',
            ':4096:8',
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)

    if deterministic:
        torch.backends.cudnn.benchmark = False


class Seed(Handler):
    def __init__(
        self,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        _set_seed(
            seed,
            deterministic,
        )
        super().__init__(actions=[])
