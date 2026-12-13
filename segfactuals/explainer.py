"""SegFactuals: what would have to change for the segmenter to assign this object to the target class?"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .geometry import context_crop, editable_region, feather, select_bucket
from .guidance import VelocityGuidance
from .losses import similarity_loss, validity_loss
from .segmenter import predict, scene_logits


@dataclass
class Counterfactual:
    image: Image.Image        # counterfactual, identical to the original outside the region
    region: np.ndarray        # editable region D
    before: np.ndarray        # prediction on the original
    after: np.ndarray         # prediction on the counterfactual
    coverage: float           # fraction of the object predicted as the target class
    history: list             # losses per guided step


def to_tensor(image, device):
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1).to(device)


class SegFactuals:
    """
    inpainter:       frozen generative prior (segfactuals.Inpainter)
    segmenter:       differentiable segmenter f, see segfactuals/segmenter.py
    object_classes:  classes whose neighbouring objects must not change
    eta:             correction strength
    sim_weight:      weight of the similarity term
    """

    def __init__(self, inpainter, segmenter, object_classes=(), eta=0.5, sim_weight=0.1, strength=0.8, steps=24,
                 distilled_guidance=10.0, sigma_min=0.15, pooling=0.5, feather_radius=6):
        self.inpainter, self.segmenter = inpainter, segmenter.eval().requires_grad_(False)
        self.object_classes = object_classes
        self.eta, self.sim_weight, self.sigma_min, self.pooling = eta, sim_weight, sigma_min, pooling
        self.sampler = dict(strength=strength, num_inference_steps=steps, guidance_scale=distilled_guidance)
        self.feather_radius = feather_radius

    def __call__(self, image, obj, target, prompt="", seed=0):
        """image: PIL image, obj: (H, W) bool mask of the object O, target: class index t, prompt: "" is prompt-free."""
        device, pipe = self.inpainter.device, self.inpainter.pipe
        text = self.inpainter.encode(prompt)
        image = image.convert("RGB")
        scene = to_tensor(image, device)

        # 1. Editable region D and context crop.
        before = predict(self.segmenter, scene)
        region = editable_region(obj, before, self.object_classes)
        x0, y0, x1, y1 = box = context_crop(obj)
        crop, crop_region = scene[:, y0:y1, x0:x1], region[y0:y1, x0:x1]
        crop_obj = torch.from_numpy(obj[y0:y1, x0:x1]).to(device)
        alpha = torch.from_numpy(feather(crop_region, self.feather_radius)).to(device)

        # 2. The same at the resolution of the generator and of its latents.
        size = select_bucket(*crop.shape[-2:])
        resize = lambda x, s, mode: F.interpolate(x[None], s, mode=mode, **({} if mode == "nearest" else {"align_corners": False}))[0]
        mask = resize(torch.from_numpy(crop_region).float()[None].to(device), size, "nearest")
        reference = resize(crop, size, "bilinear")
        latent = resize(mask, (size[0] // 8, size[1] // 8), "nearest")[None].expand(1, 16, -1, -1)
        latent_mask = pipe._pack_latents(latent, 1, 16, *latent.shape[-2:])

        # 3. Losses on the decoded clean estimate, composited into the full scene.
        def loss_fn(estimate):
            native = resize(estimate[0], crop.shape[-2:], "bilinear")
            edited = scene.clone()
            edited[:, y0:y1, x0:x1] = crop + alpha * (native - crop)
            logits = scene_logits(self.segmenter, edited)[:, y0:y1, x0:x1]
            return (validity_loss(logits, crop_obj, target, self.pooling),
                    similarity_loss(estimate[0], reference, mask[0] > 0))

        # 4. Guided sampling, starting from the partially noised original.
        height, width = size
        with VelocityGuidance(pipe, loss_fn, latent_mask, size, self.eta, self.sim_weight, self.sigma_min) as guidance:
            generated = pipe(image=image.crop(box).resize((width, height), Image.LANCZOS),
                             mask_image=Image.fromarray((mask[0].cpu().numpy() * 255).astype(np.uint8)),
                             height=height, width=width, max_sequence_length=256,
                             generator=torch.Generator(device).manual_seed(seed), **text, **self.sampler).images[0]

        # 5. Composite into the original scene; pixels outside D stay identical.
        result, weight = np.array(image), alpha.cpu().numpy()[..., None]
        original = result[y0:y1, x0:x1].astype(np.float32)
        generated = np.asarray(generated.resize((x1 - x0, y1 - y0), Image.LANCZOS), dtype=np.float32)
        result[y0:y1, x0:x1] = (original + weight * (generated - original)).round().clip(0, 255)
        result = Image.fromarray(result)
        after = predict(self.segmenter, to_tensor(result, device))
        return Counterfactual(result, region, before, after, float((after[obj] == target).mean()), guidance.history)
