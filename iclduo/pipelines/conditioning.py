from __future__ import annotations
from typing import Any
import numpy as np
import torch
import einops
from einops import rearrange, repeat


class ConditioningUnit:

    def __init__(self,
                 seperate_cfg: bool = False,
                 take_over: bool = False,
                 input_params: tuple[str, ...] | None = None,
                 output_params: tuple[str, ...] | None = None,
                 input_params_posi: dict[str, str] | None = None,
                 input_params_nega: dict[str, str] | None = None,
                 onload_model_names: tuple[str, ...] | None = None):
        self.seperate_cfg = seperate_cfg
        self.take_over = take_over
        self.input_params = input_params
        self.output_params = output_params
        self.input_params_posi = input_params_posi
        self.input_params_nega = input_params_nega
        self.onload_model_names = onload_model_names

    def fetch_input_params(self) -> list[str]:
        params = list(self.input_params or ())
        params.extend((self.input_params_posi or {}).values())
        params.extend((self.input_params_nega or {}).values())
        return sorted(set(params))

    def fetch_output_params(self) -> list[str]:
        return list(self.output_params or ())

    def process(self, pipe, **kwargs) -> dict:
        return {}

    def post_process(self, pipe, **kwargs) -> dict:
        return {}


class ConditioningRunner:

    def __init__(self):
        pass

    @staticmethod
    def _resolve_onload_modules(unit: ConditioningUnit,
                                pipe: Any) -> list[torch.nn.Module]:
        modules: list[torch.nn.Module] = []
        names = unit.onload_model_names or ()
        special_encoders = getattr(pipe, 'special_encoders', None)
        for name in names:
            module = getattr(pipe, name, None)
            if module is None and special_encoders is not None:
                if isinstance(special_encoders, dict) and name in special_encoders:
                    module = special_encoders[name]
                elif hasattr(special_encoders, name):
                    module = getattr(special_encoders, name)
            if module is None or not isinstance(module, torch.nn.Module):
                continue
            modules.append(module)
        unique_modules: list[torch.nn.Module] = []
        seen_ids: set[int] = set()
        for module in modules:
            module_id = id(module)
            if module_id in seen_ids:
                continue
            seen_ids.add(module_id)
            unique_modules.append(module)
        return unique_modules

    def _onload_modules(self, unit: ConditioningUnit, pipe: Any):
        if not getattr(pipe, 'offload_models', False):
            return []
        modules = self._resolve_onload_modules(unit, pipe)
        for module in modules:
            module.to(pipe.device)
        return modules

    @staticmethod
    def _offload_modules(modules: list[torch.nn.Module]):
        for module in modules:
            module.to('cpu')

    def __call__(self, unit: ConditioningUnit, pipe: Any, inputs_shared: dict,
                 inputs_posi: dict, inputs_nega: dict) -> tuple[dict, dict, dict]:
        onload_modules = self._onload_modules(unit, pipe)
        try:
            if unit.take_over:
                inputs_shared, inputs_posi, inputs_nega = unit.process(
                    pipe,
                    inputs_shared=inputs_shared,
                    inputs_posi=inputs_posi,
                    inputs_nega=inputs_nega)
            elif unit.seperate_cfg:
                processor_inputs = {
                    name: inputs_posi.get(name_)
                    for name, name_ in unit.input_params_posi.items()
                }
                if unit.input_params is not None:
                    for name in unit.input_params:
                        processor_inputs[name] = inputs_shared.get(name)
                processor_outputs = unit.process(pipe, **processor_inputs)
                inputs_posi.update(processor_outputs)
                if inputs_shared['cfg_scale'] != 1:
                    processor_inputs = {
                        name: inputs_nega.get(name_)
                        for name, name_ in unit.input_params_nega.items()
                    }
                    if unit.input_params is not None:
                        for name in unit.input_params:
                            processor_inputs[name] = inputs_shared.get(name)
                    processor_outputs = unit.process(pipe, **processor_inputs)
                    inputs_nega.update(processor_outputs)
                else:
                    inputs_nega.update(processor_outputs)
            else:
                processor_inputs = {
                    name: inputs_shared.get(name)
                    for name in unit.input_params
                }
                processor_outputs = unit.process(pipe, **processor_inputs)
                inputs_shared.update(processor_outputs)
        finally:
            self._offload_modules(onload_modules)
        return (inputs_shared, inputs_posi, inputs_nega)


class NoiseInitializer(ConditioningUnit):

    def __init__(self):
        super().__init__(input_params=('height', 'width', 'num_frames', 'num_views',
                                       'batch_size_per_device'),
                         output_params=('noise', ))

    def process(self,
                pipe: Any,
                height: int,
                width: int,
                num_frames: int,
                num_views: int = 1,
                batch_size_per_device: int | None = None) -> dict:
        if batch_size_per_device is None:
            batch_size_per_device = 1
        latent_frames = (num_frames - 1) // 4 + 1
        dummy_video = torch.zeros(
            (batch_size_per_device, num_views, 1, height, width, 3))
        dummy_video = pipe.packing_multi_view(dummy_video)
        b, _, h, w, _ = dummy_video.shape
        noise_shape = (pipe.vae.model.z_dim, latent_frames,
                       h // pipe.vae.upsampling_factor, w // pipe.vae.upsampling_factor)
        noise_shape = (b, *noise_shape)
        dummy_latents = torch.empty(noise_shape)
        noise_shape = pipe.merge_multi_view_latents(dummy_latents,
                                                    batch_size_per_device,
                                                    num_views).shape
        noise = pipe.generate_noise(noise_shape)
        return {'latents': noise}


class PromptEmbedder(ConditioningUnit):

    def __init__(self):
        super().__init__(seperate_cfg=True,
                         input_params_posi={
                             'prompt': 'prompt',
                             'positive': 'positive'
                         },
                         input_params_nega={
                             'prompt': 'negative_prompt',
                             'positive': 'positive'
                         },
                         output_params=('context', ),
                         onload_model_names=('text_encoder', ))

    def encode_prompt(self, pipe: Any, prompt: str) -> torch.Tensor:
        ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(pipe.device)
        mask = mask.to(pipe.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = pipe.text_encoder(ids, mask)
        for i, seq_len in enumerate(seq_lens):
            prompt_emb[:, seq_len:] = 0
        return prompt_emb

    def process(self, pipe: Any, prompt: str | list[str] | torch.Tensor | None,
                positive: bool) -> dict:
        if prompt is None:
            return {}
        if isinstance(prompt, torch.Tensor):
            prompt_emb = prompt.to(dtype=pipe.torch_dtype, device=pipe.device)
            if prompt_emb.dim() == 2:
                prompt_emb = prompt_emb.unsqueeze(0)
            return {'context': prompt_emb}
        if pipe.text_encoder is None:
            prompt_name = 'prompt' if positive else 'negative_prompt'
            raise RuntimeError(
                f'text_encoder is None but {prompt_name} is a string. Please provide precomputed text embeddings via dataset.text_embedding_root or set inference.negative_prompt to a .pt embedding file, or disable skip_text_encoder in model config.'
            )
        if pipe.offload_models:
            pipe.text_encoder.to(pipe.device)
        if isinstance(prompt, list):
            embeddings = [self.encode_prompt(pipe, p) for p in prompt]
            prompt_emb = torch.cat(embeddings, dim=0)
        else:
            prompt_emb = self.encode_prompt(pipe, prompt)
        if pipe.offload_models:
            pipe.text_encoder.to('cpu')
        return {'context': prompt_emb}


class InputVideoEmbedder(ConditioningUnit):

    def __init__(self):
        super().__init__(input_params=('input_video', 'noise', 'tiled', 'tile_size',
                                       'tile_stride', 'verbose', 'input_latents'),
                         output_params=('latents', 'input_latents'),
                         onload_model_names=('vae', ))

    def process(self,
                pipe: Any,
                input_video: torch.Tensor | None,
                tiled: bool,
                tile_size: tuple[int, int],
                tile_stride: tuple[int, int],
                verbose: bool,
                noise: torch.Tensor | None = None,
                input_latents: torch.Tensor | None = None) -> dict:
        if input_video is None:
            return {}
        if input_latents is not None:
            batch_size, num_views = input_video.shape[:2]
            if input_latents.ndim == 6 and input_latents.shape[0] == batch_size and (
                    input_latents.shape[1] == num_views):
                input_latents = rearrange(input_latents, 'b v c t h w -> (b v) c t h w')
            elif input_latents.ndim == 6 and input_latents.shape[0] == batch_size and (
                    input_latents.shape[1] == 1) and (pipe.view_packing_mode
                                                      != 'batch'):
                input_latents = input_latents[:, 0]
            input_latents = input_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        else:
            batch_size, num_views = input_video.shape[:2]
            packed_video = pipe.packing_multi_view(input_video)
            packed_video = pipe.preprocess_video(packed_video)
            input_latents = pipe.vae.encode(packed_video,
                                            device=pipe.device,
                                            tiled=tiled,
                                            tile_size=tile_size,
                                            tile_stride=tile_stride,
                                            verbose=verbose).to(dtype=pipe.torch_dtype,
                                                                device=pipe.device)
            input_latents = pipe.merge_multi_view_latents(input_latents, batch_size,
                                                          num_views)
        return {'input_latents': input_latents}


class ImageEmbedderVAE(ConditioningUnit):

    def __init__(self):
        super().__init__(input_params=('input_image', 'num_frames',
                                       'fuse_vae_embedding_in_latents', 'tiled',
                                       'tile_size', 'tile_stride', 'verbose',
                                       'first_frame_latents', 'y'),
                         output_params=('y', 'fuse_vae_embedding_in_latents',
                                        'first_frame_latents'),
                         onload_model_names=('vae', ))

    def process(self,
                pipe: Any,
                input_image: torch.Tensor | None,
                num_frames: int,
                fuse_vae_embedding_in_latents: bool,
                tiled: bool,
                tile_size: tuple[int, int],
                tile_stride: tuple[int, int],
                verbose: bool,
                first_frame_latents: torch.Tensor | None = None,
                y: torch.Tensor | None = None) -> dict:
        if input_image is None:
            return {}
        assert input_image.ndim == 5
        outputs = {}
        if fuse_vae_embedding_in_latents:
            if first_frame_latents is not None:
                batch_size, num_views = input_image.shape[:2]
                if first_frame_latents.ndim == 6 and first_frame_latents.shape[
                        0] == batch_size and (first_frame_latents.shape[1]
                                              == num_views):
                    first_frame_latents = rearrange(first_frame_latents,
                                                    'b v c t h w -> (b v) c t h w')
                elif first_frame_latents.ndim == 6 and first_frame_latents.shape[
                        0] == batch_size and (first_frame_latents.shape[1]
                                              == 1) and (pipe.view_packing_mode
                                                         != 'batch'):
                    first_frame_latents = first_frame_latents[:, 0]
                first_frame_latents = first_frame_latents.to(dtype=pipe.torch_dtype,
                                                             device=pipe.device)
            else:
                batch_size, num_views = input_image.shape[:2]
                image = pipe.packing_multi_view(input_image)
                image = pipe.preprocess_image(image)
                vae_input = repeat(image, 'b c h w -> b c t h w',
                                   t=1).to(dtype=pipe.torch_dtype, device=pipe.device)
                first_frame_latents = pipe.vae.encode(vae_input,
                                                      device=pipe.device,
                                                      tiled=tiled,
                                                      tile_size=tile_size,
                                                      tile_stride=tile_stride,
                                                      verbose=verbose)
                first_frame_latents = pipe.merge_multi_view_latents(
                    first_frame_latents, batch_size, num_views)
            outputs.update({
                'fuse_vae_embedding_in_latents': True,
                'first_frame_latents': first_frame_latents
            })
        if pipe.dit.require_vae_embedding:
            if y is not None:
                batch_size, num_views = input_image.shape[:2]
                if y.ndim == 6 and y.shape[0] == batch_size and (y.shape[1]
                                                                 == num_views):
                    y = rearrange(y, 'b v c t h w -> (b v) c t h w')
                elif y.ndim == 6 and y.shape[0] == batch_size and (
                        y.shape[1] == 1) and (pipe.view_packing_mode == 'width'):
                    y = y[:, 0]
                y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            else:
                image = pipe.packing_multi_view(input_image)
                image = pipe.preprocess_image(image)
                vae_input = repeat(image, 'b c h w -> b c t h w',
                                   t=1).to(dtype=pipe.torch_dtype, device=pipe.device)
                b, _, _, h, w = vae_input.shape
                latent_h = h // pipe.vae.upsampling_factor
                latent_w = w // pipe.vae.upsampling_factor
                msk = torch.ones(b, num_frames, latent_h, latent_w, device=pipe.device)
                msk[:, 1:] = 0
                vae_input = torch.concat([
                    vae_input,
                    torch.zeros(b,
                                3,
                                num_frames - 1,
                                h,
                                w,
                                device=image.device,
                                dtype=vae_input.dtype)
                ],
                                         dim=2)
                msk = torch.concat([
                    torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
                ],
                                   dim=1)
                msk = msk.view(b, msk.shape[1] // 4, 4, latent_h, latent_w)
                msk = msk.transpose(1, 2)
                y = pipe.vae.encode(vae_input,
                                    device=pipe.device,
                                    tiled=tiled,
                                    tile_size=tile_size,
                                    tile_stride=tile_stride,
                                    verbose=verbose)
                y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
                y = torch.concat([msk, y], dim=1)
                y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            outputs['y'] = y
        return outputs


class ImageEmbedderFused(ConditioningUnit):

    def __init__(self):
        super().__init__(input_params=('latents', 'first_frame_latents',
                                       'fuse_vae_embedding_in_latents'),
                         output_params=('latents', 'fuse_vae_embedding_in_latents'))

    def process(self,
                pipe: Any,
                latents: torch.Tensor | None,
                first_frame_latents: torch.Tensor | None,
                fuse_vae_embedding_in_latents: bool = False) -> dict:
        if latents is None or first_frame_latents is None or (
                not fuse_vae_embedding_in_latents):
            return {}
        latents = latents.clone()
        latents[:, :, 0:1] = first_frame_latents.to(latents)
        return {'latents': latents, 'fuse_vae_embedding_in_latents': True}


class DemoVAEEncoder(ConditioningUnit):

    def __init__(self, main_view_only: bool = False) -> None:
        super().__init__(input_params=('icl_video', 'icl_latents', 'icl_padding_mask',
                                       'tiled', 'tile_size', 'tile_stride', 'verbose'),
                         output_params=('icl_latents', 'icl_padding_mask',
                                        'icl_pixel_padding_mask'),
                         onload_model_names=('vae', ))
        self.main_view_only = main_view_only

    def process(self,
                pipe: Any,
                icl_video: torch.Tensor | None = None,
                icl_latents: torch.Tensor | None = None,
                icl_padding_mask: torch.Tensor | None = None,
                tiled: bool = True,
                tile_size: tuple[int, int] = (30, 52),
                tile_stride: tuple[int, int] = (15, 26),
                verbose: bool = True) -> dict:
        if icl_video is not None:
            batch_size, num_views = icl_video.shape[:2]
            packed_video = icl_video[:,
                                     0] if self.main_view_only else pipe.packing_multi_view(
                                         icl_video)
            pixel_frames = packed_video.shape[1]
            padding_frames = (1 - pixel_frames) % pipe.time_division_factor
            if padding_frames:
                tail = packed_video[:, -1:].expand(-1, padding_frames, -1, -1, -1)
                packed_video = torch.cat([packed_video, tail], dim=1)
                if icl_padding_mask is None:
                    icl_padding_mask = torch.zeros(batch_size,
                                                   pixel_frames,
                                                   dtype=torch.bool,
                                                   device=packed_video.device)
                icl_padding_mask = torch.cat([
                    icl_padding_mask,
                    torch.ones(batch_size,
                               padding_frames,
                               dtype=torch.bool,
                               device=icl_padding_mask.device)
                ],
                                             dim=1)
            packed_video = pipe.preprocess_video(packed_video)
            with torch.no_grad():
                icl_latents = pipe.vae.encode(packed_video,
                                              device=pipe.device,
                                              tiled=tiled,
                                              tile_size=tile_size,
                                              tile_stride=tile_stride,
                                              verbose=verbose)
            icl_latents = icl_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
            if not self.main_view_only:
                icl_latents = pipe.merge_multi_view_latents(icl_latents, batch_size,
                                                            num_views)
        if icl_latents is None:
            return {'icl_latents': None}
        icl_pixel_padding_mask = icl_padding_mask
        if icl_padding_mask is not None:
            pixel_frames = icl_padding_mask.shape[1]
            latent_frames = icl_latents.shape[2]
            if pixel_frames != latent_frames:
                valid_pixel_frames = (~icl_padding_mask).sum(dim=1)
                frame_offset = pipe.time_division_factor - 1
                valid_latent_frames = ((valid_pixel_frames - 1 + frame_offset) //
                                       pipe.time_division_factor + 1).clamp(min=1)
                latent_indices = torch.arange(latent_frames, device=icl_latents.device)
                converted = torch.ones((icl_padding_mask.shape[0], latent_frames),
                                       dtype=torch.bool,
                                       device=icl_latents.device)
                converted[latent_indices[None, :] < valid_latent_frames.to(
                    icl_latents.device)[:, None]] = False
                icl_padding_mask = converted
        return {
            'icl_latents': icl_latents,
            'icl_padding_mask': icl_padding_mask,
            'icl_pixel_padding_mask': icl_pixel_padding_mask
        }


class DemoDinoEncoder(ConditioningUnit):

    def __init__(self,
                 max_frames: int | None = 40,
                 frame_batch_size: int | None = None) -> None:
        if max_frames is not None and max_frames < 1:
            raise ValueError('DINO max_frames must be positive or None')
        if frame_batch_size is not None and frame_batch_size < 1:
            raise ValueError('DINO frame_batch_size must be positive or None')
        super().__init__(input_params=('icl_video', 'icl_pixel_padding_mask',
                                       'icl_padding_mask', 'icl_dino_tokens',
                                       'icl_dino_padding_mask',
                                       'icl_dino_time_indices'),
                         output_params=('icl_dino_tokens', 'icl_dino_padding_mask',
                                        'icl_dino_time_indices'),
                         onload_model_names=('dino_encoder', ))
        self.max_frames = max_frames
        self.frame_batch_size = frame_batch_size

    def _subsample_indices(self, valid_frames: int) -> torch.Tensor:
        if self.max_frames is not None and valid_frames > self.max_frames:
            return torch.from_numpy(
                np.linspace(0, valid_frames - 1, self.max_frames, dtype=int))
        return torch.arange(valid_frames)

    def _encode_frames(self, pipe, frames: torch.Tensor) -> torch.Tensor:
        if self.frame_batch_size is None:
            return pipe.dino_encoder(frames.to(pipe.device))
        return torch.cat([
            pipe.dino_encoder(frame_batch.to(pipe.device))
            for frame_batch in frames.split(self.frame_batch_size)
        ])

    def _process_per_sample(self, pipe: 'Any', icl_video: torch.Tensor,
                            valid_counts: list[int]) -> dict:
        batch_size = icl_video.shape[0]
        main_view = icl_video[:, 0]
        tokens_per_sample = []
        indices_per_sample = []
        for sample_index, valid in enumerate(valid_counts):
            indices = self._subsample_indices(int(valid))
            tokens = self._encode_frames(pipe, main_view[sample_index, indices])
            tokens_per_sample.append(tokens)
            indices_per_sample.append(indices)
        max_count = max((len(indices) for indices in indices_per_sample))
        tokens_per_frame, dim = tokens_per_sample[0].shape[1:]
        device = tokens_per_sample[0].device
        tokens = tokens_per_sample[0].new_zeros(
            (batch_size, max_count * tokens_per_frame, dim))
        dino_mask = torch.ones((batch_size, max_count), dtype=torch.bool, device=device)
        time_indices = torch.zeros((batch_size, max_count), dtype=torch.long)
        for sample_index, (sample_tokens, indices) in enumerate(
                zip(tokens_per_sample, indices_per_sample)):
            count = len(indices)
            tokens[sample_index, :count * tokens_per_frame] = einops.rearrange(
                sample_tokens, 'f n d -> (f n) d')
            dino_mask[sample_index, :count] = False
            time_indices[sample_index, :count] = torch.div(indices,
                                                           4,
                                                           rounding_mode='floor')
        return {
            'icl_dino_tokens': tokens,
            'icl_dino_padding_mask': dino_mask,
            'icl_dino_time_indices': time_indices
        }

    def process(self,
                pipe: 'Any',
                icl_video: torch.Tensor | None = None,
                icl_pixel_padding_mask: torch.Tensor | None = None,
                icl_padding_mask: torch.Tensor | None = None,
                icl_dino_tokens: torch.Tensor | None = None,
                icl_dino_padding_mask: torch.Tensor | None = None,
                icl_dino_time_indices: torch.Tensor | None = None) -> dict:
        if icl_dino_tokens is not None:
            return {
                'icl_dino_tokens': icl_dino_tokens.to(pipe.device),
                'icl_dino_padding_mask': icl_dino_padding_mask,
                'icl_dino_time_indices': icl_dino_time_indices
            }
        empty = {
            'icl_dino_tokens': None,
            'icl_dino_padding_mask': None,
            'icl_dino_time_indices': None
        }
        if icl_video is None or pipe.dino_encoder is None:
            return empty
        batch_size, _, num_pixel_frames = icl_video.shape[:3]
        if icl_pixel_padding_mask is None:
            icl_pixel_padding_mask = icl_padding_mask
        if icl_pixel_padding_mask is None:
            valid_counts = [num_pixel_frames] * batch_size
        else:
            valid_counts = (~icl_pixel_padding_mask).sum(dim=1).cpu().tolist()
        if len(set(valid_counts)) > 1:
            return self._process_per_sample(pipe, icl_video, valid_counts)
        dino_indices = self._subsample_indices(valid_counts[0])
        main_view = icl_video[:, 0][:, dino_indices]
        frames = einops.rearrange(main_view, 'b f h w c -> (b f) h w c')
        tokens = self._encode_frames(pipe, frames)
        tokens = einops.rearrange(tokens, '(b f) n d -> b (f n) d', b=batch_size)
        dino_mask = None
        if icl_pixel_padding_mask is not None:
            dino_mask = icl_pixel_padding_mask[:,
                                               dino_indices.to(icl_pixel_padding_mask.
                                                               device)]
        return {
            'icl_dino_tokens': tokens,
            'icl_dino_padding_mask': dino_mask,
            'icl_dino_time_indices': torch.div(dino_indices, 4, rounding_mode='floor')
        }
