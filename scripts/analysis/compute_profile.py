import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

from scripts.analysis.utils import load_context


BATCH_SIZE = 1


def _profile(
    model: torch.nn.Module,
    input_size: int,
    device: str,
) -> dict[str, int]:
    model.eval()
    x = torch.randn(
        BATCH_SIZE,
        3,
        input_size,
        input_size,
        device=device,
    )
    params = sum(parameter.numel() for parameter in model.parameters())

    with FlopCounterMode(display=False) as counter:
        with torch.no_grad():
            model(x)

    return {
        'params': params,
        'flops': counter.get_total_flops(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Profile model parameters and FLOPs.')
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
    )
    parser.add_argument(
        '--input-size',
        type=int,
        default=224,
    )
    parser.add_argument(
        '--device',
        default='cuda',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    context = load_context(args.config)
    model = context['model']
    model.to(args.device)

    result = {
        'config': str(args.config),
        'device': args.device,
        'batch_size': BATCH_SIZE,
        'input_size': args.input_size,
        **_profile(
            model,
            args.input_size,
            args.device,
        ),
    }

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.output.write_text(
            json.dumps(
                result,
                indent=2,
            )
        )

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
