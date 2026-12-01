from __future__ import annotations
from pathlib import Path
from typing import Any, Literal
import yaml


def load_stage_config(path: Path, stage: Literal['brain', 'act']) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    if config['model']['stage'] != stage:
        raise ValueError(f'Expected {stage} configuration: {path}')
    model_defaults = {
        'offload_models': False,
        'skip_text_encoder': False,
        'dino_max_frames': 40,
        'dino_frame_batch_size': None,
        'dino_spatial_pool': 2,
        'empty_prompt_embedding_path': None,
        'scheduler_template': 'wan'
    }
    inference_defaults = {
        'height': 256,
        'width': 320,
        'num_frames': 121,
        'cfg_scale': 5.0,
        'num_inference_steps': 50,
        'sigma_shift': 5.0,
        'sigma_min': None,
        'tiled': True,
        'tile_size': [30, 52],
        'tile_stride': [15, 26],
        'seed': config.get('seed', 0),
        'sampler': 'euler',
        'negative_prompt': None,
        'demo_frame_stride': 2,
        'demo_max_frames': 81
    }
    config['model'] = {**model_defaults, **config['model']}
    config['inference'] = {**inference_defaults, **config['inference']}
    if (config['inference']['num_frames'] - 1) % 4:
        raise ValueError('num_frames must have the form 4k + 1')
    return config
