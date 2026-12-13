"""A public segmenter (torchvision DeepLabV3, 20 Pascal VOC classes) for the demo; not a segmenter of the paper."""
import torch
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101


class DeepLab(torch.nn.Module):
    def __init__(self):
        super().__init__()
        weights = DeepLabV3_ResNet101_Weights.DEFAULT
        self.net, self.classes = deeplabv3_resnet101(weights=weights), weights.meta["categories"]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        return self.net((image - self.mean) / self.std)["out"]
