# ICLDuo

Standalone inference for the YAM dual-system policy. The brain converts a human demonstration and the first head-camera image into an 81-frame robot demonstration. The action model caches that demonstration and predicts joint action chunks from the current head and wrist images.

Both stages use the final 10,000-step YAM sort ICL checkpoints in [JobsWei/xuduo](https://huggingface.co/JobsWei/xuduo). Training used all 55 paired episodes; the bundled example is a training sample. The inference code and OpenPI transport are extracted from the existing VAM implementations. VAM itself, training code, datasets, DeepSpeed, and third-party source trees are not required.

## Install

Use Python 3.11 and a CUDA GPU supporting BF16. The package was checked on an A100 80 GB. The brain can use a second GPU with `--brain-device cuda:1`.

```bash
conda create -n iclduo python=3.11 -y
conda activate iclduo
cd ICLDuo
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

FlashAttention is optional; the model retains its PyTorch attention fallback.

## Weights

```bash
python scripts/download_models.py
```

This downloads only the two final checkpoints, their configurations and statistics, and the Wan2.2-5B / DINOv2 components required by the existing loader. The two trained weights total approximately 22.3 GB; the complete assets occupy approximately 57 GB. Downloads are resumable and the trained checkpoint hashes are verified. `HF_TOKEN` or the Hugging Face login cache supplies credentials when needed.

An optional mirror can be selected explicitly:

```bash
python scripts/download_models.py --endpoint https://hf-mirror.com
```

On the original machine, assets can be reused without downloading:

```bash
python scripts/download_models.py --local-root /path/to/VAM
```

`checkpoints/` contains real files or hard links, so copying it transfers the assets without depending on paths outside this repository. It is excluded from Git and from the small source archive.

## Start the OpenPI server

```bash
bash scripts/serve_policy.sh \
  --human-demo examples/human_demo.mp4 \
  --device cuda:0 \
  --host 0.0.0.0 --port 8000
```

Use your own server-side demonstration video in place of the example. The server sends metadata immediately after connecting. Camera names default to `head`, `hand_left`, `hand_right`; use `--camera-keys HEAD LEFT RIGHT` to match a client while retaining that view order. `/healthz` returns HTTP 200 after the model is ready.

## OpenPI request and response

The standard `openpi_client.websocket_client_policy.WebsocketClientPolicy` is supported. Send an unwrapped observation dictionary using NumPy-aware MessagePack:

```python
observation = {
    "images": {
        "head": head_rgb,
        "hand_left": left_wrist_rgb,
        "hand_right": right_wrist_rgb,
    },
    "state": qpos,
    "prompt": "",
}
result = client.infer(observation)
actions = result["actions"]
```

Images are HWC `uint8` RGB. `state` is a finite `float32[14]` vector. The response contains absolute joint targets as `float32[16, 14]`, with layout `[left joints (6), left gripper, right joints (6), right gripper]`. Joints are in radians; native gripper commands use 0 for closed and 1 for open. Training actions are at 30 Hz. This server uses the standard OpenPI protocol without RTC conditioning.

The first request generates the robot demonstration. Later requests reuse it. Reset between episodes by sending `{"kind": "reset"}` over the WebSocket. To select another server-side human video without reloading weights, send `{"kind": "set_human_demo", "payload": {"human_demo": "/absolute/path/demo.mp4"}}`. The reply confirms the operation. A `{"kind": "shutdown"}` message stops the server.

Run the included client against a running server:

```bash
python scripts/smoke_client.py --host 127.0.0.1 --port 8000
```

The example files allow this check without the training dataset. The resulting action array is saved to `outputs/actions.npy`.

## Files

- `iclduo/pipelines/iclduo.py`: dual-system inference and episode cache.
- `iclduo/models/`: the required neural network computations.
- `iclduo/policy/`: OpenPI adapter, MessagePack codec, and WebSocket transport.
- `configs/brain.yaml`, `configs/act.yaml`: independent inference settings and relative asset paths.
- `scripts/download_models.py`, `scripts/serve_policy.sh`, `scripts/smoke_client.py`: asset preparation, serving, and a client check.

The source archive omits checkpoints and generated outputs. On another machine, extract it, install the package, run the download command, and start the server. Alternatively, copy this whole directory including `checkpoints/` to reuse the locally prepared assets.
