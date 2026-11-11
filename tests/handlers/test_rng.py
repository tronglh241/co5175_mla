import random

import numpy as np
import torch

from handlers.rng import RNGState


def test_rng_state_restores_random_numpy_and_torch() -> None:
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    rng = RNGState()
    state = rng.state_dict()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())

    random.seed(9)
    np.random.seed(10)
    torch.manual_seed(11)
    rng.load_state_dict(state)

    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    assert torch.rand(1).item() == expected[2]
