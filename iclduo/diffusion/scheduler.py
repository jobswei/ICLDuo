import torch
from typing_extensions import Literal
from .flow_unipc_multistep_scheduler import FlowUniPCMultistepScheduler


class WanUniPCScheduler(FlowUniPCMultistepScheduler):
    """UniPC solver exposing the FlowMatchScheduler interface used by the
    Wan pipelines (set_timesteps with shift/denoising_strength kwargs and
    timestep-indexed step). Inference-only: grid-mode training helpers like
    add_noise/training_weight are not supported."""

    def set_timesteps(self,
                      num_inference_steps=100,
                      denoising_strength=1.0,
                      shift=None,
                      sigma_min=None,
                      **kwargs):
        if denoising_strength != 1.0:
            raise ValueError('WanUniPCScheduler only supports full denoising.')
        super().set_timesteps(num_inference_steps, shift=shift)

    def step(self, model_output, timestep, sample, **kwargs):
        index = int(
            torch.argmin((self.timesteps.to(sample.device).float() -
                          timestep.to(sample.device).float()).abs()).item())
        return super().step(model_output, timestep, sample, index, return_dict=False)[0]


class FlowMatchScheduler:

    def __init__(self, template: Literal['Wan', 'WAN_4DIT'] = 'Wan'):
        self.set_timesteps_fn = {
            'Wan': FlowMatchScheduler.set_timesteps_wan,
            'WAN_4DIT': FlowMatchScheduler.set_timesteps_wan_4dit
        }[template]
        self.num_train_timesteps = 1000

    @staticmethod
    def set_timesteps_wan(num_inference_steps=100,
                          denoising_strength=1.0,
                          shift=None,
                          sigma_min=None):
        sigma_min = 0.0 if sigma_min is None else sigma_min
        sigma_max = 1.0
        shift = 5 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return (sigmas, timesteps)

    @staticmethod
    def set_timesteps_wan_4dit(num_inference_steps=100,
                               denoising_strength=1.0,
                               shift=None,
                               sigma_min=None):
        shift = 1.0 if shift is None else shift
        sigma_min = 0.1 if sigma_min is None else sigma_min
        sigma_max = 1.0
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps)
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return (sigmas, timesteps)

    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, **kwargs):
        self.sigmas, self.timesteps = self.set_timesteps_fn(
            num_inference_steps=num_inference_steps,
            denoising_strength=denoising_strength,
            **kwargs)

    def step(self, model_output, timestep, sample, to_final=False, **kwargs):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_ = 0
        else:
            sigma_ = self.sigmas[timestep_id + 1]
        prev_sample = sample + model_output * (sigma_ - sigma)
        return prev_sample
