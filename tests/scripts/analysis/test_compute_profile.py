import torch

from scripts.analysis.compute_profile import _profile


def test_profile_runs_at_batch_one() -> None:
    result = _profile(
        model=torch.nn.Identity(),
        input_size=8,
        device='cpu',
    )

    assert result['params'] == 0
    assert result['flops'] == 0


def test_profile_counts_params_and_flops() -> None:
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(
            3 * 8 * 8,
            2,
        ),
    )
    result = _profile(
        model=model,
        input_size=8,
        device='cpu',
    )

    assert result['params'] == 386
    assert result['flops'] > 0


class RecordingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.batch_size: int | None = None

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        self.batch_size = x.shape[0]
        return x


def test_profile_uses_batch_size_one() -> None:
    model = RecordingModel()
    _profile(
        model=model,
        input_size=8,
        device='cpu',
    )

    assert model.batch_size == 1
