from torch import Tensor, nn
from torchvision.models import ResNet34_Weights, resnet34


class ResNet34(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        pretrained: bool = False,
    ) -> None:
        super().__init__()

        if pretrained:
            self.model = resnet34(
                weights=ResNet34_Weights.IMAGENET1K_V1,
            )
            self.model.fc = nn.Linear(
                self.model.fc.in_features,
                num_classes,
            )
        else:
            self.model = resnet34(
                num_classes=num_classes,
            )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        return self.model(x)
