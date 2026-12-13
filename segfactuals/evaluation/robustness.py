"""Robustness: mean coverage after four transformations of the full image (Supp. G)."""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from ..explainer import to_tensor
from ..segmenter import predict
from .metrics import coverage

TRANSFORMATIONS = ("jpeg", "blur", "rescale", "vae")


def transform(image, name, vae=None):
    """JPEG quality 75, Gaussian blur (1 px), half resolution and back, or a round trip through the FLUX VAE."""
    if name == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        return Image.open(buffer).convert("RGB")
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(1))
    if name == "rescale":
        half = image.resize((image.width // 2, image.height // 2), Image.BICUBIC)
        return half.resize(image.size, Image.BICUBIC)
    return vae_round_trip(image, vae)


@torch.no_grad()
def vae_round_trip(image, vae):
    device = next(vae.parameters()).device
    x = to_tensor(image, device)[None].to(vae.dtype)
    height, width = x.shape[-2:]
    x = F.pad(x, (0, -width % 8, 0, -height % 8), mode="reflect")
    decoded = vae.decode(vae.encode(x * 2 - 1).latent_dist.mode()).sample
    rgb = (decoded.float() / 2 + 0.5).clamp(0, 1)[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


def robustness(segmenter, image, obj, target, vae):
    """Coverage after each transformation and their mean."""
    device = next(segmenter.parameters()).device
    scores = {name: coverage(predict(segmenter, to_tensor(transform(image, name, vae), device)), obj, target)
              for name in TRANSFORMATIONS}
    return float(np.mean(list(scores.values()))), scores
