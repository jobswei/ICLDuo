import math
from typing import Literal
import torch
from torch import Tensor, nn
from einops import rearrange
from ...core.attention import attention_forward
from ..general_modules import RMSNorm


def _flash_attention(q: Tensor, k: Tensor, v: Tensor, num_heads: int) -> Tensor:
    return attention_forward(q,
                             k,
                             v,
                             q_pattern='b s (n d)',
                             k_pattern='b s (n d)',
                             v_pattern='b s (n d)',
                             out_pattern='b s (n d)',
                             dims={'n': num_heads})


def _rope_apply(x: Tensor, freqs: Tensor, num_heads: int) -> Tensor:
    x = rearrange(x, 'b s (n d) -> b s n d', n=num_heads)
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class CrossViewAttention(nn.Module):

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 hidden_dim: int | None = None,
                 eps: float = 1e-06,
                 attn_dim: Literal['hw', 'thw'] = 'thw',
                 t_attn_range: float = 1.0):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if hidden_dim is None:
            hidden_dim = dim
        self.q = nn.Linear(dim, hidden_dim)
        self.k = nn.Linear(dim, hidden_dim)
        self.v = nn.Linear(dim, hidden_dim)
        self.o = nn.Linear(hidden_dim, dim)
        self.norm_q = RMSNorm(hidden_dim, eps=eps)
        self.norm_k = RMSNorm(hidden_dim, eps=eps)
        self.attn_dim = attn_dim
        if not 0 < t_attn_range <= 1:
            raise ValueError(f't_attn_range must be in (0, 1], got {t_attn_range}')
        self.t_attn_range = t_attn_range

    def _get_temporal_window(self, t_idx: int, num_frames: int) -> tuple[int, int]:
        if self.t_attn_range >= 1:
            return (0, num_frames)
        window_size = max(1, math.ceil(self.t_attn_range * num_frames))
        left = (window_size - 1) // 2
        right = window_size - 1 - left
        start = max(0, t_idx - left)
        end = min(num_frames, t_idx + right + 1)
        missing = window_size - (end - start)
        if missing > 0:
            extend_left = min(start, missing)
            start -= extend_left
            missing -= extend_left
            end = min(num_frames, end + missing)
        return (start, end)

    def _get_temporal_window_size(self, num_frames: int) -> int:
        if self.t_attn_range >= 1:
            return num_frames
        return max(1, math.ceil(self.t_attn_range * num_frames))

    def _build_temporal_window_indices(self, num_frames: int,
                                       device: torch.device) -> Tensor:
        window_size = self._get_temporal_window_size(num_frames)
        starts = torch.empty(num_frames, dtype=torch.long, device=device)
        for t_idx in range(num_frames):
            start, _ = self._get_temporal_window(t_idx, num_frames)
            starts[t_idx] = start
        return starts[:, None] + torch.arange(window_size, device=device)[None]

    def _get_local_attn_chunk_size(self, batch_size: int, num_views: int,
                                   window_size: int, hw: int, hidden_dim: int) -> int:
        max_kv_elements = 1 << 24
        denom = batch_size * num_views * max(
            1, num_views - 1) * window_size * hw * hidden_dim
        return max(1, max_kv_elements // max(1, denom))

    def _cross_view_attention(self,
                              q: Tensor,
                              k: Tensor,
                              val: Tensor,
                              batch_size: int,
                              num_frames: int | None = None) -> Tensor:
        _, v, thw, _ = q.shape
        if self.attn_dim == 'thw':
            other_idx = [[j for j in range(v) if j != i] for i in range(v)]
            if self.t_attn_range >= 1:
                k_others = rearrange(k[:, other_idx],
                                     'b v vo thw d -> (b v) (vo thw) d')
                v_others = rearrange(val[:, other_idx],
                                     'b v vo thw d -> (b v) (vo thw) d')
                q_flat = rearrange(q, 'b v thw d -> (b v) thw d')
                out = _flash_attention(q_flat, k_others, v_others, self.num_heads)
                out = rearrange(out, '(b v) thw d -> b v thw d', b=batch_size, v=v)
            else:
                if num_frames is None:
                    raise ValueError(
                        "num_frames is required when t_attn_range < 1 and attn_dim='thw'"
                    )
                if thw % num_frames != 0:
                    raise ValueError(
                        f'Sequence length {thw} is not divisible by num_frames={num_frames}'
                    )
                hw = thw // num_frames
                window_indices = self._build_temporal_window_indices(
                    num_frames, q.device)
                window_size = window_indices.shape[1]
                if window_size >= num_frames:
                    k_others = rearrange(k[:, other_idx],
                                         'b v vo thw d -> (b v) (vo thw) d')
                    v_others = rearrange(val[:, other_idx],
                                         'b v vo thw d -> (b v) (vo thw) d')
                    q_flat = rearrange(q, 'b v thw d -> (b v) thw d')
                    out = _flash_attention(q_flat, k_others, v_others, self.num_heads)
                    out = rearrange(out, '(b v) thw d -> b v thw d', b=batch_size, v=v)
                else:
                    q = rearrange(q, 'b v (t hw) d -> b v t hw d', t=num_frames)
                    k = rearrange(k, 'b v (t hw) d -> b v t hw d', t=num_frames)
                    val = rearrange(val, 'b v (t hw) d -> b v t hw d', t=num_frames)
                    k_others = k[:, other_idx]
                    v_others = val[:, other_idx]
                    chunk_size = min(
                        num_frames,
                        self._get_local_attn_chunk_size(batch_size=batch_size,
                                                        num_views=v,
                                                        window_size=window_size,
                                                        hw=hw,
                                                        hidden_dim=q.shape[-1]))
                    out_chunks = []
                    for chunk_start in range(0, num_frames, chunk_size):
                        chunk_end = min(num_frames, chunk_start + chunk_size)
                        q_chunk = rearrange(q[:, :, chunk_start:chunk_end],
                                            'b v c hw d -> (b v c) hw d')
                        window_chunk = window_indices[chunk_start:chunk_end]
                        k_chunk = k_others[:, :, :, window_chunk]
                        v_chunk = v_others[:, :, :, window_chunk]
                        k_chunk = rearrange(k_chunk,
                                            'b v vo c w hw d -> (b v c) (vo w hw) d')
                        v_chunk = rearrange(v_chunk,
                                            'b v vo c w hw d -> (b v c) (vo w hw) d')
                        out_chunk = _flash_attention(q_chunk, k_chunk, v_chunk,
                                                     self.num_heads)
                        out_chunks.append(
                            rearrange(out_chunk,
                                      '(b v c) hw d -> b v c hw d',
                                      b=batch_size,
                                      v=v,
                                      c=chunk_end - chunk_start))
                    out = rearrange(torch.cat(out_chunks, dim=2),
                                    'b v t hw d -> b v (t hw) d')
        elif self.attn_dim == 'hw':
            if num_frames is None:
                raise ValueError("num_frames is required when attn_dim='hw'")
            if thw % num_frames != 0:
                raise ValueError(
                    f'Sequence length {thw} is not divisible by num_frames={num_frames}'
                )
            t = num_frames
            q = rearrange(q, 'b v (t hw) d -> b v t hw d', t=t)
            k = rearrange(k, 'b v (t hw) d -> b v t hw d', t=t)
            val = rearrange(val, 'b v (t hw) d -> b v t hw d', t=t)
            other_idx = [[j for j in range(v) if j != i] for i in range(v)]
            k_others = rearrange(k[:, other_idx], 'b v vo t hw d -> (b v t) (vo hw) d')
            v_others = rearrange(val[:, other_idx],
                                 'b v vo t hw d -> (b v t) (vo hw) d')
            q_flat = rearrange(q, 'b v t hw d -> (b v t) hw d')
            out = _flash_attention(q_flat, k_others, v_others, self.num_heads)
            out = rearrange(out, '(b v t) hw d -> b v (t hw) d', b=batch_size, v=v, t=t)
        else:
            raise ValueError(f'Unsupported attn_dim: {self.attn_dim}')
        return out

    def forward(self,
                x: Tensor,
                freqs: Tensor | None = None,
                batch_size: int = 1,
                num_frames: int | None = None):
        bv, thw, _ = x.shape
        if batch_size <= 0:
            raise ValueError(f'batch_size must be positive, got {batch_size}')
        if bv % batch_size != 0:
            raise ValueError(
                f'Input batch {bv} is not divisible by batch_size={batch_size}')
        v = bv // batch_size
        if v <= 1:
            return x.new_zeros(x.shape)
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        val = self.v(x)
        if freqs is not None:
            q = _rope_apply(q, freqs, self.num_heads)
            k = _rope_apply(k, freqs, self.num_heads)
        q = rearrange(q, '(b v) thw d -> b v thw d', b=batch_size, v=v)
        k = rearrange(k, '(b v) thw d -> b v thw d', b=batch_size, v=v)
        val = rearrange(val, '(b v) thw d -> b v thw d', b=batch_size, v=v)
        out = self._cross_view_attention(q,
                                         k,
                                         val,
                                         batch_size=batch_size,
                                         num_frames=num_frames)
        out = rearrange(out, 'b v thw d -> (b v) thw d')
        return self.o(out)
