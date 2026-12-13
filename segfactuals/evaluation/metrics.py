"""Validity and similarity (Sec. 5.1 and 5.2, Supp. C).

Predictions are class maps (H, W), obj is the object O, region the editable region D, both (H, W) bool.
Transfer is the coverage of the prediction of an independent segmenter.
"""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def coverage(after, obj, target):
    """Fraction of the object predicted as the target class."""
    return float((after[obj] == target).mean())


def counterfactual_iou(before, after, obj, source, target, region=None):
    """IoU_cf (Eq. 8): source pixels of the object against the pixels that newly become the target class."""
    flipped = (after == target) & (before != target)
    if region is not None:
        flipped &= region
    wanted = obj & (before == source)
    return float((wanted & flipped).sum() / max(1, (wanted | flipped).sum()))


def local_counterfactual_iou(before, after, obj, source, target, region):
    """IoU_lcf (Eq. 9): the same within the editable region."""
    return counterfactual_iou(before, after, obj, source, target, region)


def ssim(original, counterfactual, region):
    """SSIM (Gaussian window 11x11, sigma 1.5) averaged over the window centres in the region; uint8 RGB images."""
    a, b = (np.asarray(x, dtype=np.float64).transpose(2, 0, 1) / 255 for x in (original, counterfactual))
    blur = lambda x: gaussian_filter(x, sigma=(0, 1.5, 1.5), truncate=3.5, mode="reflect")
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    values = ((2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean(0)
    centres = np.zeros_like(region)
    centres[5:-5, 5:-5] = region[5:-5, 5:-5]
    return float(values[centres].mean())


class LPIPS:
    """Calibrated AlexNet LPIPS, spatially resolved and averaged over the region."""

    def __init__(self, device="cuda"):
        import lpips
        self.net, self.device = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval(), device

    @torch.no_grad()
    def __call__(self, original, counterfactual, region):
        ys, xs = np.nonzero(region)
        y0, y1 = _bounds(ys.min(), ys.max(), region.shape[0])
        x0, x1 = _bounds(xs.min(), xs.max(), region.shape[1])
        crops = [torch.from_numpy(np.asarray(x, dtype=np.float32)[y0:y1, x0:x1] / 255).permute(2, 0, 1)[None] * 2 - 1
                 for x in (original, counterfactual)]
        distance = self.net(*(c.to(self.device) for c in crops))[0, 0].cpu().numpy()
        return float(distance[region[y0:y1, x0:x1]].mean())


def _bounds(low, high, limit, margin=32, minimum=64):
    low, high = max(0, int(low) - margin), min(limit, int(high) + margin + 1)
    if high - low < minimum:
        low = max(0, min(low, limit - minimum))
        high = min(limit, low + minimum)
    return low, high
