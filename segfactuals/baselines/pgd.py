"""PGD on the pixels of the editable region, with the validity loss of SegFactuals (Supp. A)."""
import numpy as np
import torch
from PIL import Image

from ..explainer import Counterfactual, to_tensor
from ..geometry import context_crop, editable_region, feather
from ..losses import validity_loss
from ..segmenter import predict, scene_logits


def pgd(segmenter, image, obj, target, object_classes=(), budget=8, steps=100, pooling=0.5, feather_radius=6, seed=0):
    """Changes every pixel by at most budget/255, with step size budget/4/255 and a random start."""
    device, epsilon = next(segmenter.parameters()).device, budget / 255
    segmenter = segmenter.eval().requires_grad_(False)
    image = image.convert("RGB")
    scene = to_tensor(image, device)
    before = predict(segmenter, scene)
    region = editable_region(obj, before, object_classes)
    x0, y0, x1, y1 = context_crop(obj)
    crop_obj = torch.from_numpy(obj[y0:y1, x0:x1]).to(device)
    mask = torch.from_numpy(region).to(device)
    alpha = torch.from_numpy(feather(region, feather_radius)).to(device)

    delta = torch.empty_like(scene).uniform_(-epsilon, epsilon, generator=torch.Generator(device).manual_seed(seed)) * mask
    history = []
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        logits = scene_logits(segmenter, (scene + alpha * delta).clamp(0, 1))[:, y0:y1, x0:x1]
        loss = validity_loss(logits, crop_obj, target, pooling)
        gradient, = torch.autograd.grad(loss, delta)
        delta = (delta - epsilon / 4 * gradient.sign()).clamp(-epsilon, epsilon) * mask
        history.append({"validity": float(loss)})

    result = (scene + alpha * delta).clamp(0, 1).detach().permute(1, 2, 0).cpu().numpy()
    result = Image.fromarray((result * 255).round().astype(np.uint8))
    after = predict(segmenter, to_tensor(result, device))
    return Counterfactual(result, region, before, after, float((after[obj] == target).mean()), history)
