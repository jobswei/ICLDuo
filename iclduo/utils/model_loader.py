from __future__ import annotations
import glob
import importlib
from pathlib import Path
import torch
from ..configs.model_configs import MODEL_CONFIGS
from ..core.loader.file import hash_model_file
from ..core.loader.model import load_model


def resolve_class(name: str) -> type:
    module_name, class_name = name.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), class_name)


def load_components(paths: list[Path], torch_dtype: torch.dtype,
                    device: str | torch.device) -> dict[str, torch.nn.Module]:
    models = {}
    for pattern_path in paths:
        matches = sorted((Path(path) for path in glob.glob(str(pattern_path))))
        if not matches:
            raise FileNotFoundError(pattern_path)
        model_path = matches if len(matches) > 1 else matches[0]
        model_hash = hash_model_file(model_path)
        specs = [spec for spec in MODEL_CONFIGS if spec['model_hash'] == model_hash]
        if not specs:
            raise ValueError(f'Unknown Wan checkpoint format: {pattern_path}')
        for spec in specs:
            converter = spec.get('state_dict_converter')
            models[spec['model_name']] = load_model(
                resolve_class(spec['model_class']),
                model_path,
                config=spec.get('extra_kwargs', {}),
                torch_dtype=torch_dtype,
                device=device,
                state_dict_converter=resolve_class(converter) if converter else None,
                use_disk_map=True)
    return models
