"""AV split noise: separate noise seeds for the video and the audio part of an audio+video latent (LTX 2.x)."""
import torch

import comfy.nested_tensor
import comfy.sample


class AVSplitNoise:
    """NOISE for SamplerCustomAdvanced. A nested latent (video, audio) gets its two parts from their own seeds."""

    def __init__(self, video_seed, audio_seed):
        self.seed = video_seed  # also seeds the sampler's own noise (ancestral samplers)
        self.audio_seed = audio_seed

    @staticmethod
    def _part(tensor, seed, noise_inds):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return comfy.sample.prepare_noise_inner(tensor, generator, noise_inds)

    def generate_noise(self, input_latent):
        latent = input_latent["samples"]
        inds = input_latent["batch_index"] if "batch_index" in input_latent else None
        if not latent.is_nested:
            return comfy.sample.prepare_noise(latent, self.seed, inds)
        parts = latent.unbind()  # LTXVConcatAVLatent: [video, audio]
        seeds = [self.seed] + [self.audio_seed] * (len(parts) - 1)
        return comfy.nested_tensor.NestedTensor([self._part(t, s, inds) for t, s in zip(parts, seeds)])


class AVSplitNoiseNode:
    @classmethod
    def INPUT_TYPES(cls):
        seed = {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}
        return {"required": {"video_seed": ("INT", seed), "audio_seed": ("INT", seed)}}

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "get_noise"
    CATEGORY = "sampling/custom_sampling/noise"

    def get_noise(self, video_seed, audio_seed):
        return (AVSplitNoise(video_seed, audio_seed),)


NODE_CLASS_MAPPINGS = {"AVSplitNoise": AVSplitNoiseNode}
NODE_DISPLAY_NAME_MAPPINGS = {"AVSplitNoise": "AV Split Noise (video seed / audio seed)"}
