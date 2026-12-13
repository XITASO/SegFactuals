"""Guidance losses (Sec. 4.4)."""
import math

import torch


def validity_loss(logits, obj, target, fraction=0.5):
    """Negative log of the mean target probability over the most responsive half of the object (Eq. 4).

    logits: (C, H, W), obj: (H, W) bool.
    """
    log_prob = logits.float().log_softmax(0)[target][obj]
    k = math.ceil(fraction * log_prob.numel())
    return math.log(k) - log_prob.topk(k).values.logsumexp(0)


def similarity_loss(image, reference, region, eps=1e-3):
    """Charbonnier distance to the original inside the editable region (Eq. 5).

    image, reference: (3, H, W) in [0, 1], region: (H, W) bool.
    """
    return ((image - reference).square() + eps ** 2).sqrt()[:, region].mean()
