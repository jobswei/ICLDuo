from pathlib import Path
import torch
from ..io import coerce_path_if_like_path

_PROMPT_EMBEDDING_SUFFIXES = {'.pt', '.pth', '.bin', '.ckpt', '.safetensors'}


def load_prompt_embedding(prompt: str | Path | None) -> torch.Tensor | str | None:
    if prompt is None:
        return None
    if isinstance(prompt, Path):
        return torch.load(prompt, map_location='cpu', weights_only=False)
    if len(prompt) > 4096:
        return prompt
    prompt_path = coerce_path_if_like_path(prompt,
                                           known_suffixes=_PROMPT_EMBEDDING_SUFFIXES,
                                           allow_bare_filename=True)
    if prompt_path is None:
        return prompt
    try:
        path_exists = prompt_path.is_file()
    except OSError:
        return prompt
    if not path_exists:
        return prompt
    return torch.load(prompt_path, map_location='cpu', weights_only=False)
