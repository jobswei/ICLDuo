from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from websockets.sync.client import connect

from iclduo.policy.msgpack_numpy import Packer, unpackb


def main() -> None:
    parser = argparse.ArgumentParser(description='Send one real OpenPI request to ICLDuo.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--observation', type=Path, default=Path('examples/observation.npz'))
    parser.add_argument('--output', type=Path, default=Path('outputs/actions.npy'))
    parser.add_argument('--reset', action='store_true')
    args = parser.parse_args()
    with np.load(args.observation, allow_pickle=False) as data:
        observation = {
            'images': {name: data[name] for name in ['head', 'hand_left', 'hand_right']},
            'state': data['state'],
            'prompt': '',
        }
    packer = Packer()
    with connect(f'ws://{args.host}:{args.port}', compression=None, max_size=None) as socket:
        print('Metadata:', unpackb(socket.recv()), flush=True)
        if args.reset:
            socket.send(packer.pack({'kind': 'reset'}))
            print('Reset:', unpackb(socket.recv()), flush=True)
        start = time.monotonic()
        socket.send(packer.pack(observation))
        response = socket.recv()
        if isinstance(response, str):
            raise RuntimeError(response)
        result = unpackb(response)
        actions = result['actions']
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError(f'Invalid YAM action response: {actions.shape}')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, actions)
        print('Actions:', actions.shape, actions.dtype, flush=True)
        print('Latency seconds:', round(time.monotonic() - start, 3), flush=True)
        print('Saved:', args.output, flush=True)


if __name__ == '__main__':
    main()
