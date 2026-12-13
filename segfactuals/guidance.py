"""Velocity correction from normalised gradients (Sec. 4.3 and 4.4)."""
import torch


def rms(x, mask):
    return ((x * mask).square().sum() / mask.sum()).sqrt()


def correction(velocity, gradient, mask, weight):
    """Gradient on the editable region, rescaled to the magnitude of the velocity (Eq. 7)."""
    return weight * rms(velocity, mask) / rms(gradient, mask).clamp_min(1e-12) * mask * gradient


class VelocityGuidance:
    """Context manager that adds the correction to every velocity the generator predicts.

    loss_fn maps the decoded clean estimate, (1, 3, H, W) in [0, 1], to (validity, similarity).
    """

    def __init__(self, pipe, loss_fn, mask, size, eta, sim_weight, sigma_min):
        self.pipe, self.loss_fn, self.mask, self.size = pipe, loss_fn, mask, size
        self.eta, self.sim_weight, self.sigma_min = eta, sim_weight, sigma_min
        self.history = []

    def __enter__(self):
        self.handle = self.pipe.transformer.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def _sigma(self):
        scheduler = self.pipe.scheduler
        index = scheduler.step_index if scheduler.step_index is not None else scheduler.begin_index or 0
        return float(scheduler.sigmas[index])

    def _decode(self, latents):
        vae = self.pipe.vae
        latents = self.pipe._unpack_latents(latents, *self.size, self.pipe.vae_scale_factor)
        latents = latents / vae.config.scaling_factor + vae.config.shift_factor
        return (vae.decode(latents.to(vae.dtype), return_dict=False)[0].float() / 2 + 0.5).clamp(0, 1)

    def _hook(self, transformer, args, kwargs, output):
        velocity, sigma = output[0].float(), self._sigma()
        if self.eta == 0 or sigma < self.sigma_min:
            return output
        hidden = kwargs["hidden_states"]          # noisy latent, followed by the inpainting condition
        channels = velocity.shape[-1]
        with torch.enable_grad():
            z = hidden[..., :channels].detach().float().requires_grad_(True)
            inputs = dict(kwargs, hidden_states=torch.cat([z.to(hidden.dtype), hidden[..., channels:].detach()], -1))
            # .forward() skips this hook; the gradient includes the denoiser (Eq. 2).
            clean = z - sigma * transformer.forward(*args, **inputs)[0].float()
            validity, similarity = self.loss_fn(self._decode(clean))
            g_val, = torch.autograd.grad(validity, z, retain_graph=True)
            g_sim, = torch.autograd.grad(similarity, z)
        update = correction(velocity, g_val, self.mask, 1.0) + correction(velocity, g_sim, self.mask, self.sim_weight)
        self.history.append({"sigma": sigma, "validity": float(validity), "similarity": float(similarity)})
        return ((velocity + self.eta * update).to(output[0].dtype), *output[1:])
