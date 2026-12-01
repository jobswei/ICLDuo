from __future__ import annotations
import torch
from torch.utils.checkpoint import checkpoint


def chunked_attention(query: torch.Tensor,
                      key: torch.Tensor,
                      value: torch.Tensor,
                      attn_mask: torch.Tensor,
                      chunk: int = 512) -> torch.Tensor:
    """Chunked masked attention over (b, h, s, d) tensors.

    On NPU, masked SDPA falls back to the math path, whose materialized (and
    backward-saved) scores can exceed HBM for long sequences. Each query
    chunk is recomputed in backward via checkpointing, so only chunk-sized
    intermediates are kept. ``attn_mask`` is an additive float mask
    broadcastable to the chunk scores."""
    scale = query.shape[-1]**(-0.5)

    def attend(q_chunk: torch.Tensor, mask_chunk: torch.Tensor | None) -> torch.Tensor:
        scores = q_chunk @ key.transpose(-1, -2) * scale
        if mask_chunk is not None:
            scores = scores.float() + mask_chunk.float()
        weights = scores.softmax(dim=-1).to(value.dtype)
        return torch.matmul(weights, value)

    outputs = []
    for start in range(0, query.shape[-2], chunk):
        q_chunk = query[:, :, start:start + chunk, :]
        mask_chunk = attn_mask
        if attn_mask.shape[-2] > 1:
            mask_chunk = attn_mask[:, :, start:start + chunk, :]
        if torch.is_grad_enabled() and q_chunk.requires_grad:
            outputs.append(checkpoint(attend, q_chunk, mask_chunk, use_reentrant=False))
        else:
            outputs.append(attend(q_chunk, mask_chunk))
    return torch.cat(outputs, dim=-2)


def additive_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a boolean keep-mask to the equivalent additive float mask."""
    return torch.zeros(mask.shape, dtype=dtype,
                       device=mask.device).masked_fill_(~mask,
                                                        torch.finfo(dtype).min)
