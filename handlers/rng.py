import random
from typing import Any

import numpy as np
import torch


class RNGState:
    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            'random': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
        }

        if torch.cuda.is_available():
            state['cuda'] = torch.cuda.get_rng_state_all()

        return state

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
    ) -> None:
        random.setstate(state_dict['random'])
        np.random.set_state(state_dict['numpy'])
        torch.set_rng_state(state_dict['torch'])

        if 'cuda' in state_dict and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state_dict['cuda'])
