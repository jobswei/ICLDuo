from collections.abc import Iterable
import numpy as np
import torch
from ...typing import ActionMaskValue, ArrayLike

_ROT_DIMS = {'euler': 3, 'quat': 4, 'mat': 9}
_FIELD_VARIANTS = {
    'eef_euler': 'euler',
    'eef_quat': 'quat',
    'eef_mat': 'mat',
    'delta_eef_euler_first_action': 'euler',
    'delta_eef_euler_first_state': 'euler',
    'delta_eef_euler_step_action': 'euler',
    'delta_eef_euler_step_state': 'euler',
    'delta_eef_quat_first_action': 'quat',
    'delta_eef_quat_first_state': 'quat',
    'delta_eef_quat_step_action': 'quat',
    'delta_eef_quat_step_state': 'quat',
    'delta_eef_mat_first_action': 'mat',
    'delta_eef_mat_first_state': 'mat',
    'delta_eef_mat_step_action': 'mat',
    'delta_eef_mat_step_state': 'mat'
}


def _iter_mask_segments(mask: str) -> Iterable[tuple[str, int]]:
    mask = mask or ''
    if not mask:
        return
    current = mask[0]
    count = 1
    for token in mask[1:]:
        if token == current:
            count += 1
            continue
        yield (current, count)
        current = token
        count = 1
    yield (current, count)


def _validate_mask_segment(field: str, count: int, mask: str) -> None:
    variant = _FIELD_VARIANTS.get(field)
    if variant is None:
        return
    pose_dim = 3 + _ROT_DIMS[variant]
    if count % pose_dim != 0:
        raise ValueError(
            f'Mask `{mask}` gives field `{field}` a segment of {count} channels, which is not divisible by per-arm pose dim {pose_dim}.'
        )


def _mask_dim(mask: str) -> int:
    return sum((count for _, count in _iter_mask_segments(mask)))


def split_action(action: ArrayLike, mask: str) -> dict[str, ArrayLike]:
    mask = mask or ''
    if mask == '':
        return {'default': action}
    expected_dim = _mask_dim(mask)
    actual_dim = action.shape[-1]
    if actual_dim != expected_dim:
        raise ValueError(
            f'Action dim {actual_dim} does not match mask `{mask}` dim {expected_dim}.')
    grouped: dict[str, list[ArrayLike]] = {}
    start = 0
    for token, count in _iter_mask_segments(mask):
        end = start + count
        field = ActionMaskValue(token).field
        _validate_mask_segment(field, count, mask)
        grouped.setdefault(field, []).append(action[..., start:end])
        start = end
    result: dict[str, ArrayLike] = {}
    for field, parts in grouped.items():
        if len(parts) == 1:
            result[field] = parts[0]
        elif isinstance(action, torch.Tensor):
            result[field] = torch.cat(parts, dim=-1)
        else:
            result[field] = np.concatenate(parts, axis=-1).astype(np.float32,
                                                                  copy=False)
    return result


def concate_action(
    action: dict[str, ArrayLike],
    mask: str,
) -> ArrayLike:
    if not action:
        raise ValueError("Action dict is empty.")
    mask = mask or ""
    if mask == "":
        value = action.get("default")
        if value is None:
            raise ValueError("Empty action mask requires `default` field.")
        return value

    first = next(iter(action.values()))
    offsets = {mask_value.field: 0 for mask_value in ActionMaskValue}
    parts: list[ArrayLike] = []
    for token, count in _iter_mask_segments(mask):
        field = ActionMaskValue(token).field
        _validate_mask_segment(field, count, mask)
        value = action.get(field)
        if value is None:
            raise ValueError(f"Action dict missing required field `{field}`.")
        start = offsets[field]
        end = start + count
        if value.shape[-1] < end:
            raise ValueError(
                f"Action field `{field}` needs channels [{start}:{end}] for mask `{mask}`, "
                f"but only has dim {value.shape[-1]}.")
        parts.append(value[..., start:end])
        offsets[field] = end

    if isinstance(first, torch.Tensor):
        return torch.cat(parts, dim=-1)
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
