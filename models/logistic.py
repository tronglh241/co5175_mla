from torch import Tensor, nn


class LogisticRegression(nn.Module):
    def __init__(
        self,
        in_features: int = 3072,
        num_classes: int = 100,
    ) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features,
                num_classes,
            ),
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        return self.model(x)
