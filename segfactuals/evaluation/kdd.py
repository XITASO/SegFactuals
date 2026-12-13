"""Kernel DINOv2 distance between generated and real object crops (Sec. 5.3, Supp. C). The paper reports it x 10^5."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def kdd_box(region):
    """Box (x0, y0, x1, y1) around the editable region, enlarged by 10% per side."""
    ys, xs = np.nonzero(region)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    px, py = math.ceil(0.1 * (x1 - x0)), math.ceil(0.1 * (y1 - y0))
    height, width = region.shape
    return max(0, x0 - px), max(0, y0 - py), min(width, x1 + px), min(height, y1 + py)


class DinoV2Features:
    """L2-normalised CLS features of DINOv2-L/14 on crops resized to 224 x 224."""

    def __init__(self, device="cuda", net=None):
        net = net if net is not None else torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
        self.net, self.device = net.to(device).float().eval(), device
        self.preprocess = transforms.Compose([transforms.ToTensor(),
                                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def __call__(self, images, boxes=None, batch_size=16):
        """images: PIL images, boxes: one crop per image (crop KDD), or None for full frames (full KDD)."""
        images = [im.convert("RGB") if box is None else im.convert("RGB").crop(box)
                  for im, box in zip(images, boxes if boxes is not None else [None] * len(images))]
        batch = [self.preprocess(im.resize((224, 224), Image.BICUBIC)) for im in images]
        out = [self.net.forward_features(torch.stack(batch[i:i + batch_size]).to(self.device))["x_norm_clstoken"]
               for i in range(0, len(batch), batch_size)]
        return F.normalize(torch.cat(out), dim=1).cpu().numpy()


def _kernel(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return (x @ y.T / x.shape[1] + 1) ** 3


def _off_diagonal_mean(k):
    n = len(k)
    return (k.sum() - np.trace(k)) / (n * (n - 1))


def kdd(features, reference):
    """Unbiased squared MMD with a cubic polynomial kernel; can be negative."""
    return float(_off_diagonal_mean(_kernel(features, features)) + _off_diagonal_mean(_kernel(reference, reference))
                 - 2 * _kernel(features, reference).mean())


def kdd_bootstrap(features, reference, resamples):
    """KDD of every row of object indices in resamples (B, n), with a fixed reference. Use the same resamples for two
    methods to get an interval for their difference; absolute values are biased upwards by duplicates."""
    xx, xy = _kernel(features, features), _kernel(features, reference).mean(1)
    n = len(xx)
    counts = np.stack([np.bincount(r, minlength=n) for r in resamples]).astype(np.float64)
    within = ((counts @ xx * counts).sum(1) - counts @ np.diag(xx)) / (n * (n - 1))
    return within + _off_diagonal_mean(_kernel(reference, reference)) - 2 * counts @ xy / n
