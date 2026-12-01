from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
import decord
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from torch import nn
from tqdm.auto import tqdm
from ..configuration import load_stage_config
from ..core.loader.file import load_state_dict
from ..data.normalize import NormStatsDict
from ..diffusion.scheduler import FlowMatchScheduler, WanUniPCScheduler
from ..models.deva_action_dit import DeVAActionModel
from ..models.dino_encoder import DinoV2Encoder
from ..models.wan_video_text_encoder import HuggingfaceTokenizer
from ..models.wan_video_transfer_dit import WanVideoTransferDiT, WanICLDinoDiT
from ..typing import ActionOrState
from ..utils.data import load_prompt_embedding
from ..utils.data.action import split_action
from ..utils.data.video import resize_video
from ..utils.model_loader import load_components
from .conditioning import ConditioningRunner, NoiseInitializer, PromptEmbedder, InputVideoEmbedder, ImageEmbedderVAE, ImageEmbedderFused, DemoVAEEncoder, DemoDinoEncoder
from .forward import model_fn_wan_video_transfer, model_fn_wan2_2_4dit_icl


class ICLDuoPipeline(nn.Module):
    """One inference implementation for the brain and action stages.

    The public policy is the action-stage instance. Its private brain instance
    uses the same class to generate the robot demonstration once per episode.
    """

    def __init__(self,
                 config: dict[str, Any],
                 stage: Literal['brain', 'act'],
                 device: str | torch.device = 'cuda',
                 torch_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.stage = stage
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.device_type = self.device.type
        model_cfg = SimpleNamespace(**config['model'])
        self.policy_inference_cfg = SimpleNamespace(**config['inference'])
        self.offload_models = model_cfg.offload_models
        self.view_packing_mode = model_cfg.view_packing_mode
        self.height = self.policy_inference_cfg.height
        self.width = self.policy_inference_cfg.width
        self.text_conditioning_enabled = stage == 'brain' and (
            not model_cfg.skip_text_encoder)
        init_device = 'cpu' if self.offload_models else self.device
        paths = [Path(path) for path in model_cfg.pretrained_paths]
        if not self.text_conditioning_enabled:
            paths = [
                path for path in paths if 't5' not in str(path).lower()
                and 'text_encoder' not in str(path).lower()
            ]
        components = load_components(paths, torch_dtype, init_device)
        dit = components['wan_video_dit']
        self.vae = components['wan_video_vae']
        self.text_encoder = components.get('wan_video_text_encoder')
        self.tokenizer = HuggingfaceTokenizer(
            name=Path(model_cfg.tokenizer_path), seq_len=512,
            clean='whitespace') if self.text_conditioning_enabled else None
        self.dino_encoder = DinoV2Encoder(Path(
            model_cfg.dino_checkpoint_path)).to(init_device)
        self.height_division_factor = self.vae.upsampling_factor * 2
        self.width_division_factor = self.vae.upsampling_factor * 2
        self.time_division_factor = 4
        self.time_division_remainder = 1
        self.unit_runner = ConditioningRunner()
        self.post_units = []
        self.units = [NoiseInitializer(), PromptEmbedder(), InputVideoEmbedder()]
        self.action_model = None
        self.scheduler = FlowMatchScheduler('Wan')
        self.prompt = ''
        self.prompt_embedding = None
        self.empty_prompt_embedding = None
        self.num_views = 0
        self._policy_step = 0
        self._demo_path: Path | None = None
        self._robot_video: torch.Tensor | None = None
        self._demo_video: torch.Tensor | None = None
        self._first_observation: dict[str, Any] | None = None
        self.brain: ICLDuoPipeline | None = None
        if stage == 'brain':
            self.dit = WanVideoTransferDiT.from_dit(
                dit,
                fusion_mode='projector',
                dino_enabled=True,
                dino_spatial_pool=model_cfg.dino_spatial_pool).to(device=init_device,
                                                                  dtype=torch_dtype)
            self.units.append(DemoVAEEncoder())
            self.in_iteration_models = ('dit', )
            self.model_fn = model_fn_wan_video_transfer
            if model_cfg.empty_prompt_embedding_path is not None:
                self.empty_prompt_embedding = torch.load(Path(
                    model_cfg.empty_prompt_embedding_path),
                                                         map_location='cpu')
        else:
            self.dit = WanICLDinoDiT.from_dit(
                dit,
                dino_spatial_pool=model_cfg.dino_spatial_pool).to(device=init_device,
                                                                  dtype=torch_dtype)
            self.action_model = DeVAActionModel(
                action_dim=model_cfg.action_dim,
                action_masks=model_cfg.action_masks,
                video_hidden_size=int(dit.dim),
                text_input_dim=int(dit.text_embedding[0].in_features),
                action_hidden_size=model_cfg.action_hidden_size,
                action_output_dim=model_cfg.action_output_dim,
                action_num_layers=model_cfg.action_num_layers,
                action_num_attention_heads=model_cfg.action_num_attention_heads,
                action_attention_head_dim=model_cfg.action_attention_head_dim,
                action_cross_attention_dim=model_cfg.action_cross_attention_dim,
                action_dropout=model_cfg.action_dropout,
                num_future_tokens=model_cfg.action_num_future_tokens,
                max_sequence_length=model_cfg.action_max_sequence_length,
                ignore_context_attention_mask=True,
                explicit_swish=True).to(device=init_device, dtype=torch_dtype)
            self.action_dim = model_cfg.action_dim
            self.action_horizon = model_cfg.action_horizon
            self.action_mask = model_cfg.action_mask
            self.action_tap_layers = list(model_cfg.action_tap_layers)
            self.used_action_channel_ids = list(range(len(
                self.action_mask))) if self.action_model.action_masks else list(
                    model_cfg.used_action_channel_ids)
            self.norm_method = model_cfg.norm_method
            self.norm_symmetric_dims = model_cfg.norm_symmetric_dims
            self.action_stats = self.load_norm_stats(Path(model_cfg.norm_stats_or_path),
                                                     'action')
            self.state_mask = ''
            self.in_iteration_models = ('dit', 'action_model')
            self.model_fn = model_fn_wan2_2_4dit_icl
            if model_cfg.scheduler_template == 'wan_4dit':
                self.scheduler = WanUniPCScheduler(
                ) if self.policy_inference_cfg.sampler == 'unipc' else FlowMatchScheduler(
                    'WAN_4DIT')
        self.units.extend([
            DemoDinoEncoder(max_frames=model_cfg.dino_max_frames,
                            frame_batch_size=model_cfg.dino_frame_batch_size),
            ImageEmbedderVAE(),
            ImageEmbedderFused()
        ])
        checkpoint_path = Path(model_cfg.pretrained_state_dict)
        self.load_pretrained_state_dict(checkpoint_path)
        self.requires_grad_(False).eval()

    @classmethod
    def from_configs(cls,
                     brain_config_path: Path,
                     act_config_path: Path,
                     device: str = 'cuda',
                     brain_device: str | None = None,
                     torch_dtype: torch.dtype = torch.bfloat16) -> ICLDuoPipeline:
        brain_cfg = load_stage_config(brain_config_path, 'brain')
        act_cfg = load_stage_config(act_config_path, 'act')
        policy = cls(act_cfg, 'act', device, torch_dtype)
        policy.brain = cls(brain_cfg, 'brain', brain_device or device, torch_dtype)
        return policy

    def load_pretrained_state_dict(self, checkpoint_path: Path) -> None:
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / 'model.safetensors'
        state_dict = load_state_dict(checkpoint_path, torch_dtype=self.torch_dtype)
        state_dict = {
            key.removeprefix('pipe.'): value
            for key, value in state_dict.items()
        }
        target = self.state_dict()
        prefixes = ('dit.', 'action_model.') if self.stage == 'act' else ('dit.', )
        missing = [
            key for key in target if key.startswith(prefixes) and key not in state_dict
        ]
        unexpected = [key for key in state_dict if key not in target]
        mismatched = [
            key for key in state_dict
            if key in target and state_dict[key].shape != target[key].shape
        ]
        if missing or unexpected or mismatched:
            raise ValueError(
                f'Incompatible {self.stage} checkpoint: missing={missing[:8]}, unexpected={unexpected[:8]}, mismatched={mismatched[:8]}'
            )
        self.load_state_dict(state_dict, strict=False)

    def reset(self, prompt: str = '', num_views: int = 0) -> None:
        self.prompt = prompt
        self.prompt_embedding = None
        self.num_views = num_views
        self._policy_step = 0
        self._first_observation = None
        self._robot_video = None
        self._demo_video = None

    def set_demo_video(self, demo_path: Path) -> None:
        if not demo_path.is_file():
            raise FileNotFoundError(demo_path)
        self._demo_path = demo_path
        self.reset()

    @torch.inference_mode()
    def infer(self,
              observations: np.ndarray | torch.Tensor,
              prompt: str = '') -> dict[str, Any]:
        if self.brain is None:
            raise RuntimeError('Create the policy with from_configs().')
        if self._demo_path is None:
            raise RuntimeError('Set a human demonstration before inference.')
        images = self._latest_observation(observations)
        if self._first_observation is None:
            self._first_observation = {'observations': images.clone()}
            self.num_views = int(images.shape[0])
            self.prompt = prompt
        if self._robot_video is None:
            brain_cfg = self.brain.policy_inference_cfg
            reader = decord.VideoReader(str(self._demo_path))
            indices = torch.linspace(0, len(reader) - 1, brain_cfg.num_frames).long()
            demo = torch.from_numpy(
                reader.get_batch(indices.tolist()).asnumpy().copy())[None]
            demo = resize_video(demo, brain_cfg.height, brain_cfg.width)[:, None]
            first_image = self._resize_observations(
                self._first_observation['observations'][:1], brain_cfg.height,
                brain_cfg.width)[None]
            robot_video, _ = self.brain.generate_video(
                prompt=None,
                negative_prompt=brain_cfg.negative_prompt,
                input_image=first_image,
                icl_video=demo,
                height=brain_cfg.height,
                width=brain_cfg.width,
                num_frames=brain_cfg.num_frames,
                cfg_scale=brain_cfg.cfg_scale,
                num_inference_steps=brain_cfg.num_inference_steps,
                sigma_shift=brain_cfg.sigma_shift,
                seed=brain_cfg.seed,
                tiled=brain_cfg.tiled,
                tile_size=brain_cfg.tile_size,
                tile_stride=brain_cfg.tile_stride,
                verbose=False)
            self._robot_video = torch.from_numpy(robot_video)
            demo_count = min(
                self.policy_inference_cfg.demo_max_frames,
                (robot_video.shape[2] + self.policy_inference_cfg.demo_frame_stride - 1)
                // self.policy_inference_cfg.demo_frame_stride)
            indices = torch.linspace(0, robot_video.shape[2] - 1, demo_count).long()
            self._demo_video = self._robot_video[:, :, indices]
        actions, _ = self._infer_actions(self.prompt,
                                         self._first_observation,
                                         {'observations': images},
                                         verbose=False)
        return {'actions': actions}

    def _resolve_prompt(self, prompt: Any, batch_size: int) -> Any:
        if not self.text_conditioning_enabled:
            return None
        if isinstance(prompt, str) and prompt == self.prompt and (self.prompt_embedding
                                                                  is not None):
            return self.prompt_embedding
        return prompt

    def build_inputs(self,
                     prompt: Any = None,
                     negative_prompt: Any = None,
                     **kwargs: Any) -> tuple[dict, dict, dict]:
        if self.stage == 'brain' and prompt is None:
            prompt = '' if self.text_encoder is not None else self.empty_prompt_embedding
        if self.stage == 'act':
            prompt = None
            negative_prompt = None
            if kwargs.get('icl_video') is None:
                kwargs['icl_video'] = self._demo_video
        shared, positive, negative = self._build_video_inputs(
            prompt=prompt, negative_prompt=negative_prompt, **kwargs)
        if self.stage == 'act':
            shared['action_tap_layers'] = self.action_tap_layers
            if self.action_model.action_masks:
                shared['action_masks'] = [self.action_mask] * shared.get(
                    'batch_size_per_device', 1)
        return (shared, positive, negative)

    def check_resize_height_width(self, height, width, num_frames=None):
        if height % self.height_division_factor != 0:
            height = (height + self.height_division_factor -
                      1) // self.height_division_factor * self.height_division_factor
            print(
                f'height % {self.height_division_factor} != 0. We round it up to {height}.'
            )
        if width % self.width_division_factor != 0:
            width = (width + self.width_division_factor -
                     1) // self.width_division_factor * self.width_division_factor
            print(
                f'width % {self.width_division_factor} != 0. We round it up to {width}.'
            )
        if num_frames is None:
            return (height, width)
        else:
            if num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames = (
                    num_frames + self.time_division_factor - 1
                ) // self.time_division_factor * self.time_division_factor + self.time_division_remainder
                print(
                    f'num_frames % {self.time_division_factor} != {self.time_division_remainder}. We round it up to {num_frames}.'
                )
            return (height, width, num_frames)

    def preprocess_image(self,
                         image,
                         torch_dtype=None,
                         device=None,
                         pattern='B C H W',
                         min_value=-1,
                         max_value=1):
        del pattern
        dtype = torch_dtype or self.torch_dtype
        target_device = device or self.device
        if not isinstance(image, torch.Tensor):
            raise TypeError(
                f'preprocess_image expects torch.Tensor, got {type(image).__name__}.')
        image = image.to(dtype=dtype, device=target_device)
        if image.dim() < 3:
            raise ValueError(
                f'Tensor image must have at least 3 dims, got {tuple(image.shape)}.')
        if image.shape[-1] not in (1, 3):
            raise ValueError(
                f'Tensor image must be channel-last with trailing channel dimension 1 or 3, got {tuple(image.shape)}.'
            )
        if image.max() <= 1:
            image = image * 255.0
        image = image * ((max_value - min_value) / 255) + min_value
        return rearrange(image, '... h w c -> ... c h w')

    def preprocess_video(self,
                         video: torch.Tensor | list[torch.Tensor],
                         torch_dtype=None,
                         device=None,
                         pattern='B C T H W',
                         min_value=-1,
                         max_value=1):
        dtype = torch_dtype or self.torch_dtype
        target_device = device or self.device
        if not isinstance(video, (torch.Tensor, list)):
            raise TypeError(
                f'preprocess_video expects torch.Tensor or list of torch.Tensor, got {type(video).__name__}.'
            )
        if isinstance(video, list):
            return [
                self.preprocess_video(v, torch_dtype, device, pattern, min_value,
                                      max_value) for v in video
            ]
        video = video.to(dtype=dtype, device=target_device)
        if video.dim() == 6:
            if pattern != 'B C T H W':
                raise ValueError(
                    f'Unsupported tensor video pattern override: {pattern}.')
            video = rearrange(video, 'b v t h w c -> (b v) c t h w')
        elif video.dim() == 5:
            if pattern != 'B C T H W':
                raise ValueError(
                    f'Unsupported tensor video pattern override: {pattern}.')
            video = rearrange(video, 'bv t h w c -> bv c t h w')
        else:
            raise ValueError(
                f'Tensor video must have shape (B, V, T, H, W, C) or (BV, T, H, W, C), got {tuple(video.shape)}.'
            )
        if video.max() <= 1:
            video = video * 255.0
        return video * ((max_value - min_value) / 255) + min_value

    def generate_noise(self,
                       shape,
                       seed=None,
                       rand_device='cpu',
                       rand_torch_dtype=torch.float32,
                       device=None,
                       torch_dtype=None):
        generator = None if seed is None else torch.Generator(rand_device).manual_seed(
            seed)
        noise = torch.randn(shape,
                            generator=generator,
                            device=rand_device,
                            dtype=rand_torch_dtype)
        noise = noise.to(dtype=torch_dtype or self.torch_dtype,
                         device=device or self.device)
        return noise

    def packing_multi_view(self, video: torch.Tensor) -> torch.Tensor:
        squeeze_time = False
        if video.dim() == 5:
            video = video[:, :, None]
            squeeze_time = True
        elif video.dim() != 6:
            raise ValueError(
                f'Wan-WM packing_multi_view expects shape (B, V, H, W, C) or (B, V, T, H, W, C), got {tuple(video.shape)}.'
            )
        if self.view_packing_mode in {'batch', 'width_after_vae'}:
            packed = rearrange(video, 'b v t h w c -> (b v) t h w c')
        elif self.view_packing_mode == 'width':
            packed = rearrange(video, 'b v t h w c -> b t h (v w) c')
        elif self.view_packing_mode == 'tshape_before_vae':
            if video.shape[1] != 3:
                raise ValueError('tshape_before_vae requires exactly 3 views.')
            height, width = video.shape[-3:-1]
            if height % 2 or width % 2:
                raise ValueError('tshape_before_vae requires even height and width.')
            video_high = video[:, 0]
            video_left = resize_video(video[:, 1], height // 2, width // 2)
            video_right = resize_video(video[:, 2], height // 2, width // 2)
            wrists = torch.cat([video_left, video_right], dim=-2)
            packed = torch.cat([wrists, video_high], dim=-3)
        else:
            raise ValueError(f'Unsupported view_packing_mode: {self.view_packing_mode}')
        if squeeze_time:
            return packed[:, 0]
        return packed

    def unpacking_multi_view(self, video: torch.Tensor, num_views: int) -> torch.Tensor:
        squeeze_batch = False
        if video.dim() == 4:
            video = video[None]
            squeeze_batch = True
        elif video.dim() != 5:
            raise ValueError(
                f'Wan-WM unpacking_multi_view expects shape (T, H, W, C) or (B, T, H, W, C), got {tuple(video.shape)}.'
            )
        if self.view_packing_mode == 'tshape_before_vae':
            total_height = video.shape[2]
            total_width = video.shape[3]
            if total_height % 3 or total_width % 2:
                raise ValueError(
                    f'tshape_before_vae unpacking requires height divisible by 3 and width divisible by 2, got {total_height}x{total_width}.'
                )
            wrist_height = total_height // 3
            wrist_width = total_width // 2
            height_view = video[:, :, wrist_height:]
            wrist_view = video[:, :, :wrist_height]
            wrist_left, wrist_right = torch.split(wrist_view, wrist_width, dim=3)
            wrist_left = resize_video(wrist_left, height_view.shape[2],
                                      height_view.shape[3])
            wrist_right = resize_video(wrist_right, height_view.shape[2],
                                       height_view.shape[3])
            unpacked = torch.stack([height_view, wrist_left, wrist_right], dim=1)
            return unpacked[0] if squeeze_batch else unpacked
        if self.view_packing_mode == 'width':
            packed_width = video.shape[3]
            unpacked = torch.stack(list(
                torch.split(video, packed_width // num_views, dim=3)),
                                   dim=1)
        elif self.view_packing_mode in {'batch', 'width_after_vae'}:
            unpacked = rearrange(video, '(b v) t h w c -> b v t h w c', v=num_views)
        else:
            raise ValueError(f'Unsupported view_packing_mode: {self.view_packing_mode}')
        if squeeze_batch:
            return unpacked[0]
        return unpacked

    def merge_multi_view_latents(self, latents: torch.Tensor, batch_size: int,
                                 num_views: int) -> torch.Tensor:
        if self.view_packing_mode != 'width_after_vae':
            return latents
        latents = rearrange(latents,
                            '(b v) c t h w -> b v c t h w',
                            b=batch_size,
                            v=num_views)
        return torch.cat(list(latents.unbind(1)), dim=-1)

    def split_multi_view_latents(self, latents: torch.Tensor,
                                 num_views: int) -> torch.Tensor:
        if self.view_packing_mode != 'width_after_vae':
            return latents
        packed_width = latents.shape[-1]
        if packed_width % num_views != 0:
            raise ValueError(
                f'Latent width is not divisible by num_views for width_after_vae: {packed_width} vs {num_views}.'
            )
        return rearrange(latents, 'b c t h (v w) -> (b v) c t h w', v=num_views)

    def vae_output_to_video(self,
                            vae_output,
                            pattern='B C T H W',
                            min_value=-1,
                            max_value=1,
                            num_views: int = 1):
        if pattern != 'B T H W C':
            vae_output = rearrange(vae_output, f'{pattern} -> B T H W C')
        if self.view_packing_mode in {'width', 'tshape_before_vae'}:
            vae_output = self.unpacking_multi_view(vae_output, num_views)
        elif self.view_packing_mode in {'batch', 'width_after_vae'}:
            vae_output = rearrange(vae_output,
                                   '(b v) t h w c -> b v t h w c',
                                   v=num_views)
        else:
            raise ValueError(f'Unsupported view_packing_mode: {self.view_packing_mode}')
        video = ((vae_output - min_value) * (255 / (max_value - min_value))).clamp(
            0, 255)
        return video.to(device='cpu', dtype=torch.uint8)

    def load_norm_stats(self, norm_stats_or_path: dict | Path | None,
                        group: Literal['action', 'state']) -> NormStatsDict | None:
        if norm_stats_or_path is None:
            return
        if isinstance(norm_stats_or_path, dict):
            norm_stats = norm_stats_or_path.get(group, None)
            if norm_stats is None:
                return
            return NormStatsDict.from_dict(norm_stats)
        return NormStatsDict.from_json_flexible(norm_stats_or_path, group)

    def denormalize_action(self, action: torch.Tensor) -> ActionOrState:
        action_array = action.float().cpu().numpy()
        action: ActionOrState = split_action(action_array, self.action_mask)
        if self.action_stats is not None:
            action = self.action_stats.denorm(action,
                                              method=self.norm_method,
                                              symmetric_dims=self.norm_symmetric_dims)
        return action

    def build_action_channel_mask(
            self,
            action_dim: int,
            *,
            device: str | torch.device | None = None) -> torch.Tensor:
        mask = torch.zeros(action_dim, dtype=torch.bool, device=device)
        if self.used_action_channel_ids:
            mask[self.used_action_channel_ids] = True
        return mask

    @staticmethod
    def _latest_observation(source: Any) -> torch.Tensor:
        tensor = source.detach().cpu() if isinstance(
            source, torch.Tensor) else torch.from_numpy(np.asarray(source))
        if tensor.ndim == 5:
            if tensor.shape[1] == 0:
                raise ValueError('Wan2.2 observation history cannot be empty.')
            tensor = tensor[:, -1]
        if tensor.ndim != 4 or tensor.shape[-1] != 3:
            raise ValueError(
                f'Wan2.2 observations must have shape (V,H,W,3) or (V,T,H,W,3), got {tuple(tensor.shape)}.'
            )
        return tensor

    @staticmethod
    def _resize_observations(observations: torch.Tensor, height: int,
                             width: int) -> torch.Tensor:
        if observations.shape[1:3] == (height, width):
            return observations
        source_dtype = observations.dtype
        resized = F.interpolate(rearrange(observations.float(), 'v h w c -> v c h w'),
                                size=(height, width),
                                mode='bilinear',
                                align_corners=False)
        resized = rearrange(resized, 'v c h w -> v h w c')
        if source_dtype == torch.uint8:
            resized = resized.round().clamp(0, 255)
        return resized.to(dtype=source_dtype)

    @torch.no_grad()
    def _infer_single_chunk(self,
                            prompt: str | torch.Tensor | None,
                            input_image: torch.Tensor,
                            negative_prompt: str | torch.Tensor | None = None,
                            height: int = 128,
                            width: int = 128,
                            num_frames: int = 25,
                            cfg_scale: float = 1.0,
                            num_inference_steps: int = 5,
                            denoising_strength: float = 1.0,
                            seed: int | None = None,
                            rand_device: str = 'cpu',
                            sigma_shift: float | None = None,
                            sigma_min: float | None = None,
                            tiled: bool = True,
                            tile_size: tuple[int, int] = (30, 52),
                            tile_stride: tuple[int, int] = (15, 26),
                            verbose: bool = True,
                            icl_video: torch.Tensor | None = None,
                            **_: Any) -> tuple[np.ndarray, dict[str, Any]]:
        del negative_prompt
        if cfg_scale != 1.0:
            raise ValueError(
                'Wan2.2 4DiT rollout currently requires cfg_scale=1.0 (conditional-only guidance).'
            )
        if input_image is None:
            raise ValueError('Wan2.2 4DiT policy inference requires input_image.')
        if input_image.ndim != 5 or input_image.shape[-1] != 3:
            raise ValueError(
                f'Wan2.2 4DiT policy input_image must have shape (B,V,H,W,3), got {tuple(input_image.shape)}.'
            )
        batch_size, num_views = input_image.shape[:2]
        if batch_size != 1:
            raise ValueError('Wan2.2 4DiT policy inference supports batch size one.')
        if num_views > 1 and self.view_packing_mode == 'batch':
            raise ValueError('Wan2.2 4DiT policy views must be spatially packed.')
        prompt = load_prompt_embedding(
            prompt) if self.text_conditioning_enabled else None
        self.dit.eval()
        self.action_model.eval()
        self.vae.eval()
        scheduler_kwargs: dict[str, Any] = {}
        if sigma_shift is not None:
            scheduler_kwargs['shift'] = sigma_shift
        if sigma_min is not None:
            scheduler_kwargs['sigma_min'] = sigma_min
        self.scheduler.set_timesteps(num_inference_steps,
                                     denoising_strength=denoising_strength,
                                     **scheduler_kwargs)
        sigmas = self.scheduler.sigmas
        inputs_shared, inputs_posi, _ = self.build_inputs(prompt=self._resolve_prompt(
            prompt, batch_size),
                                                          negative_prompt=None,
                                                          input_image=input_image,
                                                          height=height,
                                                          width=width,
                                                          num_frames=num_frames,
                                                          num_views=num_views,
                                                          cfg_scale=1.0,
                                                          sigma_shift=sigma_shift,
                                                          tiled=tiled,
                                                          tile_size=tile_size,
                                                          tile_stride=tile_stride,
                                                          seed=seed,
                                                          rand_device=rand_device,
                                                          verbose=verbose,
                                                          icl_video=icl_video)
        if self.text_conditioning_enabled and 'context' not in inputs_posi:
            raise ValueError('Wan2.2 4DiT inference requires prompt embeddings.')
        if isinstance(prompt, str) and self.prompt_embedding is None:
            self.prompt = prompt
            self.prompt_embedding = inputs_posi.get('context')
        models = {
            name: getattr(self, name).to(self.device)
            for name in self.in_iteration_models
        }
        action_channel_mask = self.build_action_channel_mask(self.action_dim,
                                                             device=self.device)[None,
                                                                                 None]
        action_latents = torch.randn(batch_size,
                                     self.action_horizon,
                                     self.action_dim,
                                     device=self.device,
                                     dtype=torch.float32) * action_channel_mask
        try:
            for index, timestep in enumerate(
                    tqdm(self.scheduler.timesteps,
                         disable=not verbose,
                         desc='Wan2.2 4DiT')):
                timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype,
                                                    device=self.device)
                video_velocity, action_velocity = self.model_fn(
                    **models,
                    **inputs_shared,
                    **inputs_posi,
                    action_latents=action_latents,
                    timestep=timestep)
                inputs_shared['latents'] = self.scheduler.step(
                    video_velocity, self.scheduler.timesteps[index],
                    inputs_shared['latents'])
                if inputs_shared['fuse_vae_embedding_in_latents']:
                    inputs_shared['latents'][:, :,
                                             0:1] = inputs_shared['first_frame_latents']
                sigma = sigmas[index].to(device=self.device, dtype=torch.float32)
                sigma_next = sigmas[index + 1].to(
                    device=self.device, dtype=torch.float32) if index + 1 < len(
                        sigmas) else torch.zeros_like(sigma)
                action_latents = (action_latents + (sigma_next - sigma) *
                                  action_velocity.float()) * action_channel_mask
        finally:
            if self.offload_models:
                for name in self.in_iteration_models:
                    getattr(self, name).to('cpu')
        for unit in self.post_units:
            inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared,
                                                   inputs_posi, {})
        self.vae.to(self.device)
        decode_latents = self.split_multi_view_latents(inputs_shared['latents'],
                                                       num_views)
        video = self.vae.decode(decode_latents,
                                device=self.device,
                                tiled=tiled,
                                tile_size=tile_size,
                                tile_stride=tile_stride,
                                verbose=verbose)
        if self.offload_models:
            self.vae.to('cpu')
        video = self.vae_output_to_video(video, num_views=num_views)
        selected_actions = action_latents[..., self.used_action_channel_ids]
        decoded_actions = self.denormalize_action(selected_actions)
        extra_outputs = {
            'actions': {
                key: np.asarray(value, dtype=np.float32)[0]
                for key, value in decoded_actions.items()
            },
            'action_latents': action_latents.detach().cpu(),
            'sigmas': sigmas.detach().cpu()
        }
        return (video.numpy(), extra_outputs)

    @torch.no_grad()
    def _infer_actions(self,
                       prompt: str,
                       first_observation: dict[str, Any],
                       observation: dict[str, Any] | None,
                       verbose: bool = True) -> tuple[ActionOrState, dict[str, Any]]:
        source = (observation or {}).get('observations')
        if source is None:
            source = first_observation.get('observations')
        if source is None:
            raise KeyError('Wan2.2 4DiT observations must contain `observations`.')
        cfg = self.policy_inference_cfg
        if cfg is None:
            raise RuntimeError('Wan2.2 4DiT policy inference config is missing.')
        input_image = self._latest_observation(source)
        num_views = int(input_image.shape[0])
        if self.num_views == 0:
            self.reset(prompt, num_views)
        elif self.num_views != num_views:
            raise ValueError(
                f'Wan2.2 4DiT view count changed from {self.num_views} to {num_views}.')
        input_image = self._resize_observations(input_image, cfg.height, cfg.width)
        self.prompt = prompt or self.prompt
        video, extra_outputs = self._infer_single_chunk(
            prompt=self._resolve_prompt(prompt, 1),
            input_image=input_image.unsqueeze(0),
            height=cfg.height,
            width=cfg.width,
            num_frames=cfg.num_frames,
            cfg_scale=cfg.cfg_scale,
            num_inference_steps=cfg.num_inference_steps,
            sigma_shift=cfg.sigma_shift,
            sigma_min=cfg.sigma_min,
            tiled=cfg.tiled,
            tile_size=cfg.tile_size,
            tile_stride=cfg.tile_stride,
            seed=cfg.seed,
            verbose=verbose)
        actions: ActionOrState = {}
        for key, value in extra_outputs['actions'].items():
            action = np.asarray(value, dtype=np.float32)[:cfg.action_execution_horizon]
            if action.ndim == 2:
                action = rearrange(action, 't c -> t 1 c')
            elif action.ndim != 3:
                raise ValueError(
                    f'Wan2.2 4DiT policy actions must have shape (T,C) or (T,N,C), got {action.shape}.'
                )
            actions[key] = action.copy()
        policy_outputs = dict(extra_outputs)
        policy_outputs['video_segment'] = torch.from_numpy(
            rearrange(video[0], 'v t h w c -> t h (v w) c').copy())
        policy_outputs['policy_step'] = self._policy_step
        self._policy_step += 1
        return (actions, policy_outputs)

    def _build_video_inputs(self,
                            prompt: str | torch.Tensor,
                            negative_prompt: str | torch.Tensor | None = '',
                            input_image: torch.Tensor | None = None,
                            end_image: Image.Image | None = None,
                            input_video: torch.Tensor | None = None,
                            actions: torch.Tensor | None = None,
                            denoising_strength: float | None = 1.0,
                            seed: int | None = None,
                            rand_device: str | None = 'cpu',
                            height: int | None = 480,
                            width: int | None = 832,
                            num_frames: int = 81,
                            num_views: int = 1,
                            cfg_scale: float | None = 5.0,
                            sigma_shift: float | None = 5.0,
                            tiled: bool | None = True,
                            tile_size: tuple[int, int] | None = (30, 52),
                            tile_stride: tuple[int, int] | None = (15, 26),
                            max_timestep_boundary: float | None = None,
                            min_timestep_boundary: float | None = None,
                            verbose: bool = True,
                            **extra) -> tuple[dict, dict, dict]:
        inputs_posi = {'prompt': prompt, 'actions': actions}
        inputs_nega = {'negative_prompt': negative_prompt}
        inputs_shared = {
            'input_image': input_image,
            'end_image': end_image,
            'input_video': input_video,
            'fuse_vae_embedding_in_latents': self.dit.fuse_vae_embedding_in_latents,
            'denoising_strength': denoising_strength,
            'seed': seed,
            'rand_device': rand_device,
            'height': height,
            'width': width,
            'num_frames': num_frames,
            'num_views': num_views,
            'cfg_scale': cfg_scale,
            'sigma_shift': sigma_shift,
            'tiled': tiled,
            'tile_size': tile_size,
            'tile_stride': tile_stride,
            'max_timestep_boundary': max_timestep_boundary,
            'min_timestep_boundary': min_timestep_boundary,
            'verbose': verbose,
            **extra
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(
                unit, self, inputs_shared, inputs_posi, inputs_nega)
        return (inputs_shared, inputs_posi, inputs_nega)

    @torch.no_grad()
    def generate_video(
            self,
            prompt: str | torch.Tensor | Path,
            negative_prompt: str | torch.Tensor | None = '',
            input_image: torch.Tensor | None = None,
            end_image: Image.Image | None = None,
            input_video: torch.Tensor | None = None,
            actions: torch.Tensor | None = None,
            denoising_strength: float | None = 1.0,
            seed: int | None = None,
            rand_device: str | None = 'cpu',
            height: int | None = 480,
            width: int | None = 832,
            num_frames: int = 81,
            cfg_scale: float | None = 5.0,
            num_inference_steps: int | None = 50,
            sigma_shift: float | None = 5.0,
            tiled: bool | None = True,
            tile_size: tuple[int, int] | None = (30, 52),
            tile_stride: tuple[int, int] | None = (15, 26),
            output_type: str | None = 'quantized',
            max_timestep_boundary: float | None = None,
            min_timestep_boundary: float | None = None,
            verbose: bool = True,
            *,
            icl_video: torch.Tensor | None = None) -> tuple[np.ndarray, None]:
        prompt = load_prompt_embedding(prompt)
        self.scheduler.set_timesteps(num_inference_steps,
                                     denoising_strength=denoising_strength,
                                     shift=sigma_shift)
        if input_image is not None:
            num_views = input_image.shape[1]
        elif input_video is not None:
            num_views = input_video.shape[1]
        else:
            num_views = 1
        inputs_shared, inputs_posi, inputs_nega = self.build_inputs(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image=input_image,
            end_image=end_image,
            input_video=input_video,
            actions=actions,
            denoising_strength=denoising_strength,
            seed=seed,
            rand_device=rand_device,
            height=height,
            width=width,
            num_frames=num_frames,
            num_views=num_views,
            cfg_scale=cfg_scale,
            sigma_shift=sigma_shift,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_timestep_boundary=max_timestep_boundary,
            min_timestep_boundary=min_timestep_boundary,
            verbose=verbose,
            icl_video=icl_video)
        models = {
            name: getattr(self, name).to(self.device)
            for name in self.in_iteration_models
        }
        for progress_id, timestep in enumerate(
                tqdm(self.scheduler.timesteps, disable=not verbose)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype,
                                                device=self.device)
            noise_pred_posi = self.model_fn(**models,
                                            **inputs_shared,
                                            **inputs_posi,
                                            timestep=timestep)
            if cfg_scale != 1.0:
                noise_pred_nega = self.model_fn(**models,
                                                **inputs_shared,
                                                **inputs_nega,
                                                timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi -
                                                            noise_pred_nega)
            else:
                noise_pred = noise_pred_posi
            inputs_shared['latents'] = self.scheduler.step(
                noise_pred, self.scheduler.timesteps[progress_id],
                inputs_shared['latents'])
            if inputs_shared['fuse_vae_embedding_in_latents']:
                inputs_shared['latents'][:, :,
                                         0:1] = inputs_shared['first_frame_latents']
        if self.offload_models:
            models = {
                name: getattr(self, name).to('cpu')
                for name in self.in_iteration_models
            }
        for unit in self.post_units:
            inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared,
                                                   inputs_posi, inputs_nega)
        self.vae.to(self.device)
        decode_latents = self.split_multi_view_latents(inputs_shared['latents'],
                                                       num_views)
        video = self.vae.decode(decode_latents,
                                device=self.device,
                                tiled=tiled,
                                tile_size=tile_size,
                                tile_stride=tile_stride,
                                verbose=verbose)
        if self.offload_models:
            self.vae.to('cpu')
        if output_type == 'quantized':
            video = self.vae_output_to_video(video, num_views=num_views)
            return (video.numpy(), None)
        return (video.unsqueeze(0).numpy(), None)
