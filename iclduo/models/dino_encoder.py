from __future__ import annotations
from pathlib import Path
import torch
from transformers import Dinov2WithRegistersModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV2Encoder(torch.nn.Module):
    """Frozen DINOv2 (with registers) patch-token extractor.

    Takes demo frames (N, H, W, C) uint8, resizes to (dino_height, dino_width),
    and returns patch tokens (N, num_patches, 768) with CLS/register tokens
    dropped. num_patches = (dino_height // 14) * (dino_width // 14).
    """

    def __init__(self,
                 checkpoint_path: str | Path,
                 dino_height: int = 224,
                 dino_width: int = 280,
                 torch_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        if dino_height % 14 or dino_width % 14:
            raise ValueError('dino dims must be multiples of 14')
        self.dino_height = dino_height
        self.dino_width = dino_width
        self.model = Dinov2WithRegistersModel.from_pretrained(
            checkpoint_path, torch_dtype=torch_dtype).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer('image_mean',
                             torch.tensor(IMAGENET_MEAN)[None, :, None, None],
                             persistent=False)
        self.register_buffer('image_std',
                             torch.tensor(IMAGENET_STD)[None, :, None, None],
                             persistent=False)

    @property
    def num_patches(self) -> int:
        return self.dino_height // 14 * (self.dino_width // 14)

    @property
    def token_dim(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def num_register_tokens(self) -> int:
        return int(self.model.config.num_register_tokens)

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dtype != torch.uint8:
            raise TypeError('frames must be uint8 (N, H, W, C)')
        images = frames.permute(0, 3, 1, 2).to(device=self.image_mean.device,
                                               dtype=torch.float32) / 255.0
        images = torch.nn.functional.interpolate(images,
                                                 size=(self.dino_height,
                                                       self.dino_width),
                                                 mode='bilinear',
                                                 align_corners=False)
        images = (images - self.image_mean) / self.image_std
        outputs = self.model(pixel_values=images.to(self.model.dtype))
        patch_tokens = outputs.last_hidden_state[:, 1 + self.num_register_tokens:]
        return patch_tokens
