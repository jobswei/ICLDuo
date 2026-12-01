import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from ...typing import ArrayLike


def resize_video(video: ArrayLike,
                 height: int,
                 width: int,
                 method: str = 'bilinear') -> ArrayLike:
    if video.shape[-3:-1] == (height, width):
        return video
    np_input = False
    if isinstance(video, np.ndarray):
        video = torch.from_numpy(video)
        np_input = True
    batch, frames, _, _, _ = video.shape
    input_dtype = video.dtype
    restore_integer_dtype = not torch.is_floating_point(video)
    video = rearrange(video, 'b t h w c -> (b t) c h w')
    if restore_integer_dtype:
        video = video.float()
    video = F.interpolate(video, size=(height, width), mode=method, align_corners=False)
    if restore_integer_dtype:
        if input_dtype == torch.bool:
            video = video >= 0.5
        else:
            dtype_info = torch.iinfo(input_dtype)
            video = video.round().clamp(dtype_info.min, dtype_info.max).to(input_dtype)
    video = rearrange(video, '(b t) c h w -> b t h w c', b=batch, t=frames)
    if np_input:
        video = video.detach().cpu().numpy()
    return video
