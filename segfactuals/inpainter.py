"""The frozen generative prior: FLUX.1 Fill [dev]."""
import torch
from diffusers import FluxFillPipeline


class _Pipeline(FluxFillPipeline):
    @property
    def _execution_device(self):   # the text encoders stay on the CPU
        return self.transformer.device


class Inpainter:
    def __init__(self, model="black-forest-labs/FLUX.1-Fill-dev", device="cuda"):
        self.pipe = _Pipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
        for module in (self.pipe.transformer, self.pipe.vae, self.pipe.text_encoder, self.pipe.text_encoder_2):
            module.requires_grad_(False).eval()
        self.pipe.transformer.enable_gradient_checkpointing()
        self.device, self.cache = torch.device(device), {}

    @torch.no_grad()
    def encode(self, prompt):
        """Text embeddings of a prompt; the text encoders only visit the GPU."""
        if prompt not in self.cache:
            encoders = (self.pipe.text_encoder, self.pipe.text_encoder_2)
            self.pipe.transformer.cpu(), [e.to(self.device) for e in encoders]
            embeds, pooled, _ = self.pipe.encode_prompt(prompt, device=self.device, max_sequence_length=256)
            [e.cpu() for e in encoders]
            torch.cuda.empty_cache()
            self.cache[prompt] = {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled}
        self.pipe.transformer.to(self.device), self.pipe.vae.to(self.device)
        return self.cache[prompt]
