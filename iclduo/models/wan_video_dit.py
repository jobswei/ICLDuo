import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Literal, Tuple, Optional
from einops import rearrange
from ..core.device.npu_compatible_device import IS_NPU_AVAILABLE
from .modules import CrossViewAttention
from .npu_attention import additive_mask, chunked_attention
from .wan_video_camera_controller import SimpleAdapter
try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False
try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False
if FLASH_ATTN_3_AVAILABLE:
    _flash_varlen_func = flash_attn_interface.flash_attn_varlen_func
elif FLASH_ATTN_2_AVAILABLE:
    _flash_varlen_func = flash_attn.flash_attn_varlen_func
else:
    _flash_varlen_func = None
try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False


def _flash_attention_varlen(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                            num_heads: int, key_mask: torch.Tensor) -> torch.Tensor:
    """Pack valid keys for cross-attention with full-length queries."""
    batch_size, query_length = query.shape[:2]
    key_lengths = key_mask.sum(dim=1, dtype=torch.int32)
    key_indices = torch.nonzero(rearrange(key_mask, 'b s -> (b s)'), as_tuple=True)[0]
    query = rearrange(query, 'b s (h d) -> (b s) h d', h=num_heads)
    key = rearrange(key, 'b s (h d) -> (b s) h d', h=num_heads)
    value = rearrange(value, 'b s (h d) -> (b s) h d', h=num_heads)
    key = key.index_select(0, key_indices)
    value = value.index_select(0, key_indices)
    if key.shape[0] == 0:
        output = query * 0 + (key.sum() + value.sum()) * 0
        return rearrange(output, '(b s) h d -> b s (h d)', b=batch_size)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * query_length,
                                query_length,
                                dtype=torch.int32,
                                device=query.device)
    cu_seqlens_k = F.pad(key_lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
    output = _flash_varlen_func(query, key, value, cu_seqlens_q, cu_seqlens_k,
                                query_length, int(key_lengths.max()))
    if isinstance(output, tuple):
        output = output[0]
    return rearrange(output, '(b s) h d -> b s (h d)', b=batch_size)


def flash_attention(q: torch.Tensor,
                    k: torch.Tensor,
                    v: torch.Tensor,
                    num_heads: int,
                    compatibility_mode=False,
                    attn_mask: torch.Tensor | None = None):
    force_torch_attention = os.environ.get('DIFFSYNTH_ATTENTION_IMPLEMENTATION',
                                           '').lower() == 'torch'
    if attn_mask is not None and attn_mask.dtype == torch.bool and (attn_mask.shape in {
        (q.shape[0], 1, k.shape[1]), (q.shape[0], 1, 1, k.shape[1])
    }) and q.is_cuda and (q.dtype in {
            torch.float16, torch.bfloat16
    }) and (_flash_varlen_func
            is not None) and (not compatibility_mode) and (not force_torch_attention):
        key_mask = attn_mask[:, 0] if attn_mask.ndim == 3 else attn_mask[:, 0, 0]
        return _flash_attention_varlen(q, k, v, num_heads, key_mask)
    if attn_mask is not None:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        if attn_mask.dim() == 2:
            attn_mask = attn_mask[None, None]
        elif attn_mask.dim() == 3:
            attn_mask = attn_mask[:, None]
        if IS_NPU_AVAILABLE:
            if attn_mask.dtype == torch.bool:
                attn_mask = additive_mask(attn_mask, q.dtype)
            x = chunked_attention(q, k, v, attn_mask)
        else:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    elif compatibility_mode or force_torch_attention:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b s n d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b s n d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b s n d', n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, 'b s n d -> b s (n d)', n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b s n d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b s n d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b s n d', n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, 'b s n d -> b s (n d)', n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    else:
        q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
        k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
        v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000, -torch.arange(dim // 2, dtype=torch.float64,
                                 device=position.device).div(dim // 2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return (f_freqs_cis, h_freqs_cis, w_freqs_cis)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    freqs = 1.0 / theta**(torch.arange(0, dim, 2)[:dim // 2].double() / dim)
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, 'b s (n d) -> b s n d', n=num_heads)
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-05):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def _project_qkv(
            self, x: torch.Tensor,
            freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        return (q, k, v)

    def _run_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       **attn_kwargs) -> torch.Tensor:
        attn_mask = attn_kwargs.get('attn_mask')
        if attn_mask is not None:
            return flash_attention(q, k, v, self.num_heads, attn_mask=attn_mask)
        return self.attn(q, k, v)

    def _merge_attention_output(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        del q
        return x

    def forward(self, x, freqs, **attn_kwargs):
        q, k, v = self._project_qkv(x, freqs)
        x = self._run_attention(q, k, v, **attn_kwargs)
        x = self._merge_attention_output(x, q)
        return self.o(x)


class CrossAttention(nn.Module):

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 eps: float = 1e-06,
                 has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def _project_query(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_q(self.q(x))

    def _project_key_value(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.norm_k(self.k(y)), self.v(y))

    def _merge_attention_output(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        del q
        return x

    def _run_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       **attn_kwargs) -> torch.Tensor:
        del attn_kwargs
        return self.attn(q, k, v)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self._project_query(x)
        k, v = self._project_key_value(ctx)
        x = self._run_attention(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = self._run_attention(q, k_img, v_img)
            x = x + y
        x = self._merge_attention_output(x, q)
        return self.o(x)


class GateModule(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):

    def __init__(self,
                 has_image_input: bool,
                 dim: int,
                 num_heads: int,
                 ffn_dim: int,
                 eps: float = 1e-06,
                 cross_view_attn_type: Literal['none', 'vanilla'] = 'none',
                 cross_view_attn_dim: Literal['hw', 'thw'] = 'thw',
                 cross_view_attn_t_range: float = 1.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim,
                                         num_heads,
                                         eps,
                                         has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
                                 nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()
        self.cross_view_attn_type = cross_view_attn_type
        if cross_view_attn_type == 'vanilla':
            self.cross_view_attn = CrossViewAttention(
                dim,
                num_heads,
                eps=eps,
                attn_dim=cross_view_attn_dim,
                t_attn_range=cross_view_attn_t_range)
            self.gate_csa = nn.Parameter(torch.zeros(1, 1, dim))

    def _modulation_chunks(self, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        chunks = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) +
                  t_mod).chunk(6, dim=chunk_dim)
        if not has_seq:
            return chunks
        return tuple((chunk.squeeze(2) for chunk in chunks))

    def _run_self_attention(self, x: torch.Tensor, freqs: torch.Tensor,
                            **block_kwargs) -> torch.Tensor:
        return self.self_attn(x,
                              freqs,
                              attn_mask=block_kwargs.get('self_attention_mask'))

    def _run_cross_view_attention(self,
                                  x: torch.Tensor,
                                  input_x: torch.Tensor,
                                  freqs: torch.Tensor,
                                  *,
                                  num_frames: int | None = None,
                                  batch_size: int = 1,
                                  **block_kwargs) -> torch.Tensor:
        del block_kwargs
        if self.cross_view_attn_type != 'vanilla':
            return x
        x_csa = self.cross_view_attn(input_x,
                                     freqs,
                                     batch_size=batch_size,
                                     num_frames=num_frames)
        return self.gate(x, self.gate_csa, x_csa)

    def forward(self,
                x,
                context,
                t_mod,
                freqs,
                num_frames: int | None = None,
                batch_size: int = 1,
                **block_kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._modulation_chunks(
            t_mod)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x_msa = self._run_self_attention(input_x, freqs, **block_kwargs)
        x = self.gate(x, gate_msa, x_msa)
        x = self._run_cross_view_attention(x,
                                           input_x,
                                           freqs,
                                           num_frames=num_frames,
                                           batch_size=batch_size,
                                           **block_kwargs)
        if context is not None:
            x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class MLP(torch.nn.Module):

    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim),
                                        nn.GELU(), nn.Linear(in_dim, out_dim),
                                        nn.LayerNorm(out_dim))
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):

    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int],
                 eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype,
                                                            device=t_mod.device) +
                            t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) +
                            t_mod).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class WanModel(torch.nn.Module):
    _keep_in_fp32_param_names = ('head.modulation', 'time_embedding')
    _keep_in_fp32_param_suffixes = ('.modulation', '.norm1.weight', '.norm1.bias',
                                    '.norm2.weight', '.norm2.bias', '.norm3.weight',
                                    '.norm3.bias')

    def __init__(self,
                 dim: int,
                 in_dim: int,
                 ffn_dim: int,
                 out_dim: int,
                 text_dim: int,
                 freq_dim: int,
                 eps: float,
                 patch_size: Tuple[int, int, int],
                 num_heads: int,
                 num_layers: int,
                 has_image_input: bool,
                 has_image_pos_emb: bool = False,
                 has_ref_conv: bool = False,
                 add_control_adapter: bool = False,
                 in_dim_control_adapter: int = 24,
                 seperated_timestep: bool = False,
                 require_vae_embedding: bool = True,
                 require_clip_embedding: bool = True,
                 fuse_vae_embedding_in_latents: bool = False,
                 cross_view_attn_type: Literal['none', 'vanilla'] = 'none',
                 cross_view_attn_dim: Literal['hw', 'thw'] = 'thw',
                 cross_view_attn_t_range: float = 1.0):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.patch_embedding = nn.Conv3d(in_dim,
                                         dim,
                                         kernel_size=patch_size,
                                         stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim),
                                            nn.GELU(approximate='tanh'),
                                            nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(),
                                            nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input,
                     dim,
                     num_heads,
                     ffn_dim,
                     eps,
                     cross_view_attn_type=cross_view_attn_type,
                     cross_view_attn_dim=cross_view_attn_dim,
                     cross_view_attn_t_range=cross_view_attn_t_range)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)
        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter,
                                                 dim,
                                                 kernel_size=patch_size[1:],
                                                 stride=patch_size[1:])
        else:
            self.control_adapter = None

    def patchify(self,
                 x: torch.Tensor,
                 control_camera_latents_input: Optional[torch.Tensor] = None):
        x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(x,
                         'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
                         f=grid_size[0],
                         h=grid_size[1],
                         w=grid_size[2],
                         x=self.patch_size[0],
                         y=self.patch_size[1],
                         z=self.patch_size[2])

    @classmethod
    def should_keep_fp32_param(cls, name: str) -> bool:
        if any((name == prefix or name.startswith(f'{prefix}.')
                for prefix in cls._keep_in_fp32_param_names)):
            return True
        return any(
            (name.endswith(suffix) for suffix in cls._keep_in_fp32_param_suffixes))

    def cast_runtime_dtype(self, dtype: torch.dtype) -> 'WanModel':
        if dtype == torch.float32:
            return self
        for name, param in self.named_parameters():
            if param is not None and param.is_floating_point() and (
                    not self.should_keep_fp32_param(name)):
                param.data = param.data.to(dtype=dtype)
        for name, buffer in self.named_buffers():
            if buffer is not None and buffer.is_floating_point() and (
                    not self.should_keep_fp32_param(name)):
                module = self
                parts = name.split('.')
                for part in parts[:-1]:
                    module = getattr(module, part)
                module._buffers[parts[-1]] = buffer.to(dtype=dtype)
        return self

    def get_grid_size(self, latents: torch.Tensor) -> tuple[int, int, int]:
        return (latents.shape[-3] // self.patch_size[0],
                latents.shape[-2] // self.patch_size[1],
                latents.shape[-1] // self.patch_size[2])

    def embed_latents(self, latents: torch.Tensor) -> torch.Tensor:
        weight = self.patch_embedding.weight.reshape(
            self.patch_embedding.weight.shape[0], -1)
        hidden_states = rearrange(latents,
                                  'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                                  p1=self.patch_size[0],
                                  p2=self.patch_size[1],
                                  p3=self.patch_size[2])
        return F.linear(hidden_states, weight, self.patch_embedding.bias)

    def embed_context(self,
                      context: torch.Tensor,
                      flatten_batch: bool = False) -> torch.Tensor:
        context = self.text_embedding(context)
        if flatten_batch:
            context = context.flatten(0, 1)[None]
        return context

    def expand_video_timesteps(self, timesteps: torch.Tensor,
                               tokens_per_frame: int) -> torch.Tensor:
        return timesteps[:, :,
                         None].expand(-1, -1,
                                      tokens_per_frame).reshape(timesteps.shape[0], -1)

    def token_time_embeddings(
        self,
        timesteps: torch.Tensor,
        dtype: torch.dtype,
        embedding_module: nn.Module | None = None,
        projection_module: nn.Module | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if embedding_module is None:
            embedding_module = self.time_embedding
        if projection_module is None:
            projection_module = self.time_projection
        target_dtype = embedding_module[0].weight.dtype
        t_freq = sinusoidal_embedding_1d(self.freq_dim, timesteps.flatten()).to(
            device=timesteps.device,
            dtype=target_dtype if target_dtype != torch.int8 else dtype)
        time_emb = embedding_module(t_freq).to(dtype=dtype).view(*timesteps.shape, -1)
        t_mod = projection_module(time_emb).view(*timesteps.shape, 6, self.dim)
        return (time_emb, t_mod)

    def time_embed(self, timesteps: torch.Tensor, height: int, width: int,
                   dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(0)
        timestep = self.expand_video_timesteps(
            timesteps, height // self.patch_size[1] * (width // self.patch_size[2]))
        return self.token_time_embeddings(timestep, dtype)

    def build_video_freqs(self, grid_size: tuple[int, int, int],
                          device: torch.device) -> torch.Tensor:
        f, h, w = grid_size
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(
                f, h, w, -1), self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                          dim=-1).reshape(f * h * w, 1, -1)
        return freqs.to(device)

    def modulate_output(self, hidden_states: torch.Tensor,
                        temb: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.head.modulation.unsqueeze(0).to(device=temb.device) +
                        temb.unsqueeze(2)).chunk(2, dim=2)
        return (self.head.norm(hidden_states.float()) * (1 + scale.squeeze(2)) +
                shift.squeeze(2)).type_as(hidden_states)

    def run_blocks(self, x: torch.Tensor, context: torch.Tensor, t_mod: torch.Tensor,
                   freqs: torch.Tensor, **block_kwargs) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, context, t_mod, freqs, **block_kwargs)
        return x

    def decode_latents(self,
                       x: torch.Tensor,
                       t: torch.Tensor,
                       output_shape: torch.Size,
                       batch_size: int | None = None) -> torch.Tensor:
        x = self.head(x, t)
        if batch_size is not None:
            x = rearrange(x, '1 (b l) c -> b l c', b=batch_size)
        return self.unpatchify(
            x, (output_shape[-3] // self.patch_size[0], output_shape[-2] //
                self.patch_size[1], output_shape[-1] // self.patch_size[2]))

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                num_views: int = 1,
                **kwargs):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        if num_views <= 0:
            raise ValueError(f'num_views must be positive, got {num_views}')
        if x.shape[0] % num_views != 0:
            raise ValueError(
                f'Input batch {x.shape[0]} is not divisible by num_views={num_views}')
        batch_size = x.shape[0] // num_views
        x, (f, h, w) = self.patchify(x)
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(
                f, h, w, -1), self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                          dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        for block in self.blocks:
            x = block(x, context, t_mod, freqs, f, batch_size)
        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
