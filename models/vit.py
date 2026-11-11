import timm
from torch import Tensor, nn


class SmallViT(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        patch_size: int = 16,
        pretrained: bool = False,
        img_size: int = 224,
    ) -> None:
        super().__init__()

        if patch_size not in (8, 16):
            raise ValueError('patch_size must be 8 or 16')

        model_name = f'vit_small_patch{patch_size}_224'

        if pretrained:
            if patch_size == 8:
                model_name += '.dino'
            else:
                model_name += '.augreg_in1k'

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            img_size=img_size,
            dynamic_img_size=pretrained,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        return self.model(x)
