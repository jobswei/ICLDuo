from __future__ import annotations
from typing import Literal
import einops
import torch
import torch.nn.functional
from .wan_video_dit import RMSNorm, WanModel, flash_attention, rope_apply

DINO_TOKEN_DIM = 768
DINO_GRID_H = 16
DINO_GRID_W = 20
ATTN3_EVERY = 4


class SourceCrossAttention(torch.nn.Module):
    """Cross attention from main tokens to demo tokens."""

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-06):
        super().__init__()
        self.q = torch.nn.Linear(dim, dim)
        self.k = torch.nn.Linear(dim, dim)
        self.v = torch.nn.Linear(dim, dim)
        self.o = torch.nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.num_heads = num_heads

    def forward(self,
                x: torch.Tensor,
                source: torch.Tensor,
                x_freqs: torch.Tensor,
                source_freqs: torch.Tensor,
                source_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(source))
        v = self.v(source)
        q = rope_apply(q, x_freqs, self.num_heads)
        k = rope_apply(k, source_freqs, self.num_heads)
        return self.o(
            flash_attention(q, k, v, num_heads=self.num_heads, attn_mask=source_mask))


class WanVideoTransferDiT(WanModel):
    """WanModel with selectable demo-fusion mode.

    - adapter: zero-init 1x1 Conv3d residual fusion (adapter output added to
      the noisy latents).
    - projector: 1x1 Conv3d over channel-concatenated [noisy, demo, mask]
      replacing the noisy latents outright; identity-initialized on noisy
      channels and zero-initialized on demo/mask channels, so initialization
      matches the base model while demo channels receive immediate gradients
      through the pretrained patch embedding.
    - prefix: clean demo latents precede target latents in the temporal sequence.
    """

    def __init__(self,
                 *args,
                 fusion_mode: Literal['adapter', 'projector', 'prefix'] = 'adapter',
                 dino_enabled: bool = False,
                 dino_spatial_pool: int = 2,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.fusion_mode = fusion_mode
        self.dino_spatial_pool = dino_spatial_pool
        self.dino_grid = (DINO_GRID_H // dino_spatial_pool,
                          DINO_GRID_W // dino_spatial_pool)
        self._build_fusion_module()
        self.dino_enabled = dino_enabled
        if dino_enabled:
            self._build_dino_modules()

    def pool_dino_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, F*H*W, D) raw DINO patch tokens -> spatially pooled."""
        if self.dino_spatial_pool == 1:
            return tokens
        batch, _, dim = tokens.shape
        num_frames = tokens.shape[1] // (DINO_GRID_H * DINO_GRID_W)
        pooled = einops.rearrange(tokens,
                                  'b (f h w) d -> (b f) d h w',
                                  f=num_frames,
                                  h=DINO_GRID_H,
                                  w=DINO_GRID_W)
        pooled = torch.nn.functional.avg_pool2d(pooled,
                                                kernel_size=self.dino_spatial_pool,
                                                stride=self.dino_spatial_pool)
        return einops.rearrange(pooled, '(b f) d h w -> b (f h w) d', b=batch)

    def _build_fusion_module(self) -> None:
        if self.fusion_mode == 'prefix':
            return
        latent_channels = self.out_dim
        in_channels = self.in_dim + latent_channels + 1
        hidden_channels = min(64, self.in_dim)
        parameter = next(self.parameters())
        if self.fusion_mode == 'adapter':
            self.source_channel_adapter = torch.nn.Sequential(
                torch.nn.Conv3d(in_channels,
                                hidden_channels,
                                kernel_size=1,
                                dtype=parameter.dtype,
                                device=parameter.device), torch.nn.SiLU(),
                torch.nn.Conv3d(hidden_channels,
                                self.in_dim,
                                kernel_size=1,
                                dtype=parameter.dtype,
                                device=parameter.device))
            torch.nn.init.zeros_(self.source_channel_adapter[-1].weight)
            torch.nn.init.zeros_(self.source_channel_adapter[-1].bias)
        elif self.fusion_mode == 'projector':
            self.input_projector = torch.nn.Conv3d(in_channels,
                                                   self.in_dim,
                                                   kernel_size=1,
                                                   dtype=parameter.dtype,
                                                   device=parameter.device)
            with torch.no_grad():
                self.input_projector.weight.zero_()
                eye = torch.eye(self.in_dim,
                                dtype=parameter.dtype,
                                device=parameter.device)
                self.input_projector.weight[:, :self.in_dim, 0, 0, 0] = eye
                self.input_projector.bias.zero_()
        else:
            raise ValueError(f'Unsupported fusion_mode: {self.fusion_mode}')

    @classmethod
    def from_dit(cls,
                 dit: WanModel,
                 fusion_mode: Literal['adapter', 'projector', 'prefix'] = 'adapter',
                 dino_enabled: bool = False,
                 dino_spatial_pool: int = 2) -> 'WanVideoTransferDiT':
        wrapper = cls.__new__(cls)
        torch.nn.Module.__init__(wrapper)
        wrapper.__dict__.update(dit.__dict__)
        wrapper.fusion_mode = fusion_mode
        wrapper.dino_spatial_pool = dino_spatial_pool
        wrapper.dino_grid = (DINO_GRID_H // dino_spatial_pool,
                             DINO_GRID_W // dino_spatial_pool)
        wrapper._build_fusion_module()
        wrapper.dino_enabled = dino_enabled
        if dino_enabled:
            wrapper._build_dino_modules()
        return wrapper

    def _build_dino_modules(self) -> None:
        parameter = next(self.parameters())
        dim = self.dim
        self.dino_projector = torch.nn.Sequential(torch.nn.Linear(DINO_TOKEN_DIM, dim),
                                                  torch.nn.GELU(),
                                                  torch.nn.Linear(dim, dim)).to(
                                                      device=parameter.device,
                                                      dtype=parameter.dtype)
        self._build_source_attention_modules()

    def _build_source_attention_modules(self) -> None:
        parameter = next(self.parameters())
        dim = self.dim
        self.attn3_sparse_indices = [
            index for index in range(len(self.blocks)) if (index + 1) % ATTN3_EVERY == 0
        ]
        self.attn3_norms = torch.nn.ModuleList()
        self.attn3_attns = torch.nn.ModuleList()
        for index in self.attn3_sparse_indices:
            block = self.blocks[index]
            attn = SourceCrossAttention(dim, num_heads=self.num_heads)
            with torch.no_grad():
                attn.q.weight.copy_(block.cross_attn.q.weight)
                attn.k.weight.copy_(block.cross_attn.k.weight)
                attn.v.weight.copy_(block.cross_attn.v.weight)
                attn.o.weight.zero_()
                attn.o.bias.zero_()
            self.attn3_norms.append(
                RMSNorm(dim).to(device=parameter.device, dtype=parameter.dtype))
            self.attn3_attns.append(
                attn.to(device=parameter.device, dtype=parameter.dtype))

    def build_source_freqs(self, time_indices: torch.Tensor,
                           device: torch.device) -> torch.Tensor:
        patch_h, patch_w = (self.patch_size[1], self.patch_size[2])
        freqs_device = self.freqs[0].device
        time_indices = time_indices.to(freqs_device)
        grid_h, grid_w = self.dino_grid
        patch_grid_h = DINO_GRID_H // patch_h
        patch_grid_w = DINO_GRID_W // patch_w
        height_indices = torch.arange(grid_h,
                                      device=freqs_device) * patch_grid_h // grid_h
        width_indices = torch.arange(grid_w,
                                     device=freqs_device) * patch_grid_w // grid_w
        shared = time_indices.ndim == 1
        if shared:
            time_indices = time_indices[None]
        batch_size, num_frames = time_indices.shape
        time_freqs = self.freqs[0][time_indices]
        height_freqs = self.freqs[1][height_indices]
        width_freqs = self.freqs[2][width_indices]
        freqs = torch.cat([
            time_freqs[:, :, None, None, :].expand(
                batch_size, num_frames, grid_h, grid_w,
                -1), height_freqs[None, None, :, None, :].expand(
                    batch_size, num_frames, grid_h, grid_w,
                    -1), width_freqs[None, None, None, :, :].expand(
                        batch_size, num_frames, grid_h, grid_w, -1)
        ],
                          dim=-1)
        freqs = freqs.reshape(batch_size, num_frames * grid_h * grid_w, 1, -1)
        if shared:
            freqs = freqs[0]
        return freqs.to(device)

    def fuse_demo_latents(self,
                          hidden_states: torch.Tensor,
                          icl_latents: torch.Tensor,
                          icl_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if icl_latents.shape[2] != hidden_states.shape[2]:
            icl_latents = torch.nn.functional.interpolate(icl_latents,
                                                          size=(hidden_states.shape[2],
                                                                icl_latents.shape[3],
                                                                icl_latents.shape[4]),
                                                          mode='nearest-exact')
            if icl_padding_mask is not None:
                icl_padding_mask = torch.nn.functional.interpolate(
                    icl_padding_mask[:, None].float(),
                    size=hidden_states.shape[2],
                    mode='nearest-exact')[:, 0].bool()
        if icl_latents.shape[-1] > hidden_states.shape[-1]:
            raise ValueError(
                f'ICL demo latents must not be wider than the main latents, got {icl_latents.shape[-1]} > {hidden_states.shape[-1]}'
            )
        view_region_mask = None
        if icl_latents.shape[-1] < hidden_states.shape[-1]:
            view_region_mask = torch.ones((1, 1, 1, 1, hidden_states.shape[-1]),
                                          dtype=hidden_states.dtype,
                                          device=hidden_states.device)
            view_region_mask[..., icl_latents.shape[-1]:] = 0.0
            icl_latents = torch.nn.functional.pad(
                icl_latents, (0, hidden_states.shape[-1] - icl_latents.shape[-1]))
        if icl_padding_mask is None:
            icl_padding_mask = torch.zeros(
                (hidden_states.shape[0], icl_latents.shape[2]),
                dtype=torch.bool,
                device=hidden_states.device)
        source_valid_mask = (~icl_padding_mask).to(hidden_states.dtype)
        source_valid_mask = source_valid_mask[:, None, :, None, None]
        if view_region_mask is not None:
            source_valid_mask = source_valid_mask * view_region_mask
        icl_latents = icl_latents * source_valid_mask
        fusion_input = torch.cat([
            hidden_states, icl_latents,
            source_valid_mask.expand(hidden_states.shape[0], 1, hidden_states.shape[2],
                                     hidden_states.shape[3], hidden_states.shape[4])
        ],
                                 dim=1)
        if self.fusion_mode == 'projector':
            return self.input_projector(fusion_input)
        source_output = self.source_channel_adapter(fusion_input)
        source_output = source_output * source_valid_mask.to(dtype=source_output.dtype)
        return hidden_states + source_output


class WanICLDinoDiT(WanVideoTransferDiT):
    """WanVideoTransferDiT with only the DINO demo cross-attention.

    The demo-latent fusion modules are not built: this wrapper is meant for
    the plain video-trunk input path (VA), where the demo only conditions
    the DiT through DINO cross-attention.
    """

    @classmethod
    def from_dit(cls, dit: WanModel, dino_spatial_pool: int = 2) -> 'WanICLDinoDiT':
        wrapper = cls.__new__(cls)
        torch.nn.Module.__init__(wrapper)
        wrapper.__dict__.update(dit.__dict__)
        wrapper.fusion_mode = 'adapter'
        wrapper.dino_spatial_pool = dino_spatial_pool
        wrapper.dino_grid = (DINO_GRID_H // dino_spatial_pool,
                             DINO_GRID_W // dino_spatial_pool)
        wrapper.dino_enabled = True
        wrapper._build_dino_modules()
        return wrapper
