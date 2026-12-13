# ComfyUI-AV-SplitNoise

`AV Split Noise` gives the video part and the audio part of an audio+video latent (LTX 2.x, `LTXVConcatAVLatent`) their own
noise seed. Use it with `SamplerCustomAdvanced` (noise input): a random video seed and a fixed audio seed keep the starting
noise of the audio the same while the video changes.

With an ancestral sampler (`euler_ancestral...`) every step adds new noise from the video seed, so also the audio changes;
use a non-ancestral sampler (`euler`, `euler_cfg_pp`) when the audio should follow its fixed seed.
