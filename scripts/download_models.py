from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


REPO_ID = 'JobsWei/xuduo'
REVISION = 'cf4068099550f5d2b3e74d0d356fc400a3eeecad'
EXPERIMENTS = {
    'brain': 'human2robot_posttrain_wan5b_projector_dino_yam_sort_icl',
    'act': 'wan2_2_4dit_yam_sort_icl_robot_demo_pt100k_80f',
}


def materialize(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file():
        if target_path.stat().st_size != source_path.stat().st_size:
            raise FileExistsError(f'Existing file has a different size: {target_path}')
        return
    try:
        target_path.hardlink_to(source_path.resolve())
    except OSError:
        shutil.copy2(source_path, target_path)


def main() -> None:
    parser = argparse.ArgumentParser(description='Prepare ICLDuo inference assets.')
    parser.add_argument('--local-root', type=Path, help='Reuse an existing VAM checkout.')
    parser.add_argument('--endpoint', help='Optional Hugging Face endpoint or mirror.')
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parents[1]
    checkpoints_dir = root_dir / 'checkpoints'
    local_root = args.local_root.expanduser().resolve() if args.local_root else None
    for stage, experiment in EXPERIMENTS.items():
        for filename in ['model.safetensors', 'config.yaml', 'norm_stats.json', 'SHA256SUMS']:
            relative_path = f'{experiment}/checkpoint-10000/{filename}'
            if local_root is None:
                source_path = Path(hf_hub_download(
                    REPO_ID, filename=relative_path, revision=REVISION, endpoint=args.endpoint,
                ))
            else:
                source_dir = local_root / 'work_dirs/uploads/yam_sort_icl_20261201'
                source_path = source_dir / relative_path
            materialize(source_path, checkpoints_dir / stage / filename)
        expected_hash = (checkpoints_dir / stage / 'SHA256SUMS').read_text().split()[0]
        with (checkpoints_dir / stage / 'model.safetensors').open('rb') as stream:
            actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f'{stage} checkpoint checksum mismatch.')
        print(f'{stage}: final checkpoint verified.', flush=True)
    if local_root is not None:
        base_dir = local_root / 'work_dirs/Checkpoints'
        source_dirs = {
            'Wan2.2-TI2V-5B': base_dir / 'Wan2.2-TI2V-5B',
            'dinov2-with-registers-base': base_dir / 'dinov2-with-registers-base',
        }
        for name, source_dir in source_dirs.items():
            for source_path in source_dir.rglob('*'):
                if source_path.is_file() and '.cache' not in source_path.parts:
                    if name.startswith('Wan') and not (
                        source_path.name.startswith('diffusion_pytorch_model')
                        or source_path.name in ['Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth']
                        or 'google' in source_path.parts
                    ):
                        continue
                    materialize(source_path, checkpoints_dir / name / source_path.relative_to(source_dir))
    else:
        snapshot_download(
            'Wan-AI/Wan2.2-TI2V-5B',
            local_dir=checkpoints_dir / 'Wan2.2-TI2V-5B',
            allow_patterns=[
                'diffusion_pytorch_model*.safetensors', 'Wan2.2_VAE.pth',
                'models_t5_umt5-xxl-enc-bf16.pth', 'google/umt5-xxl/*',
            ],
            endpoint=args.endpoint,
        )
        snapshot_download(
            'facebook/dinov2-with-registers-base',
            local_dir=checkpoints_dir / 'dinov2-with-registers-base',
            allow_patterns=['*.json', '*.safetensors'], endpoint=args.endpoint,
        )
    (checkpoints_dir / 'source.json').write_text(json.dumps({
        'repo_id': REPO_ID, 'revision': REVISION, 'steps': 10000,
    }, indent=2))
    print('ICLDuo assets are ready.', flush=True)


if __name__ == '__main__':
    main()
