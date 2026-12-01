from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from ..pipelines.iclduo import ICLDuoPipeline
from ..utils.data.action import concate_action
from .websocket_policy_server import WebsocketPolicyServer


class OpenPiPolicyService:
    def __init__(self, pipeline: ICLDuoPipeline, camera_keys: list[str]) -> None:
        if len(camera_keys) != 3 or len(set(camera_keys)) != 3:
            raise ValueError('Provide three unique camera names in head, left, right order.')
        self.pipeline = pipeline
        self.camera_keys = camera_keys
        self.action_dim = len(pipeline.action_mask)
        self.metadata = {
            'server_name': 'ICLDuo',
            'policy': 'ICLDuo',
            'action_mode': 'qpos',
            'action_dim': self.action_dim,
            'chunk_size': pipeline.policy_inference_cfg.action_execution_horizon,
            'camera_keys': camera_keys,
            'supports_rtc': False,
            'supports_reset': True,
            'supports_set_human_demo': True,
        }

    def reset(self) -> None:
        self.pipeline.reset()

    def set_human_demo(self, demo_path: Path) -> dict[str, Any]:
        demo_path = demo_path.expanduser().resolve()
        self.pipeline.set_demo_video(demo_path)
        self.metadata['human_demo'] = str(demo_path)
        return dict(self.metadata)

    @torch.inference_mode()
    def infer(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        if observation.get('prev_action') is not None or observation.get('rtc_params') is not None:
            raise ValueError('ICLDuo uses OpenPI without RTC conditioning.')
        state = np.asarray(observation['state'], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f'Expected a finite state vector of length {self.action_dim}.')
        prompt = observation.get('prompt') or ''
        if not isinstance(prompt, str):
            raise TypeError('prompt must be a string.')
        frames = []
        for camera_key in self.camera_keys:
            image = np.asarray(observation['images'][camera_key])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f'{camera_key} must be an HWC uint8 RGB image.')
            image = Image.fromarray(image).resize(
                (self.pipeline.width, self.pipeline.height), Image.Resampling.BILINEAR,
            )
            frames.append(np.asarray(image))
        prediction = self.pipeline.infer(np.stack(frames), prompt=prompt)
        actions = np.asarray(
            concate_action(prediction['actions'], self.pipeline.action_mask), dtype=np.float32,
        )
        if actions.ndim == 3 and actions.shape[1] == 1:
            actions = rearrange(actions, 't 1 c -> t c')
        if actions.ndim != 2 or actions.shape[-1] != self.action_dim or not np.isfinite(actions).all():
            raise ValueError(f'Invalid action chunk: {actions.shape}.')
        return {'actions': np.ascontiguousarray(actions)}


def main() -> None:
    parser = argparse.ArgumentParser(description='ICLDuo OpenPI server')
    parser.add_argument('--brain-config', type=Path, default=Path('configs/brain.yaml'))
    parser.add_argument('--act-config', type=Path, default=Path('configs/act.yaml'))
    parser.add_argument('--human-demo', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--brain-device')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--camera-keys', nargs=3, default=['head', 'hand_left', 'hand_right'])
    args = parser.parse_args()
    pipeline = ICLDuoPipeline.from_configs(
        args.brain_config, args.act_config, device=args.device,
        brain_device=args.brain_device, torch_dtype=torch.bfloat16,
    )
    service = OpenPiPolicyService(pipeline, args.camera_keys)
    if args.human_demo is not None:
        service.set_human_demo(args.human_demo)
    WebsocketPolicyServer(service, args.host, args.port, service.metadata).serve_forever()


if __name__ == '__main__':
    main()
