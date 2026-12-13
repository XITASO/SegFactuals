"""Explained segmenters.

SegFactuals explain any differentiable module f with f(image) -> logits,
where image is (1, 3, H, W) in [0, 1] and logits are (1, C, h, w) at any resolution.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class DinoV2Segmenter(nn.Module):
    """The segmenter of the main experiments: DINOv2 ViT-B with patch size 16 and a linear head."""

    def __init__(self, num_classes, image_size=1024, patch_size=16):
        super().__init__()
        self.encoder = timm.create_model("vit_base_patch14_dinov2", img_size=image_size, patch_size=patch_size,
                                         num_classes=0, pretrained=False)
        self.encoder.set_grad_checkpointing()
        self.head = nn.Linear(self.encoder.embed_dim, num_classes)
        self.grid, self.image_size = image_size // patch_size, image_size
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        image = F.interpolate(image, (self.image_size,) * 2, mode="bilinear", align_corners=False)
        tokens = self.encoder.forward_features((image - self.pixel_mean) / self.pixel_std)
        logits = self.head(tokens[:, self.encoder.num_prefix_tokens:]).transpose(1, 2)
        return logits.unflatten(2, (self.grid, self.grid))


def scene_logits(segmenter, image):
    """Logits (C, H, W) at the resolution of the image (3, H, W)."""
    logits = segmenter(image[None]).float()
    return F.interpolate(logits, image.shape[-2:], mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def predict(segmenter, image):
    """Class map (H, W) of an image (3, H, W)."""
    return scene_logits(segmenter, image).argmax(0).cpu().numpy()
