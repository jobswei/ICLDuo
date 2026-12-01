import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
import numpy as np
import torch
from ..typing import ArrayDictLike, ArrayLike
from ..utils.io import load_json

_STAT_KEY_ALIASES = {
    'eef': 'eef_euler',
    'delta_eef': 'delta_eef_euler_step_state',
    'delta_joint': 'delta_joint_step_state'
}


def _canonical_stat_key(key: str) -> str:
    return _STAT_KEY_ALIASES.get(key, key)


def _match_backend(stat: np.ndarray, x: ArrayLike) -> ArrayLike:
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(stat, device=x.device, dtype=x.dtype)
    return stat.astype(x.dtype, copy=False) if isinstance(x, np.ndarray) else stat


def _resolve_symmetric_indices(symmetric_dims: int | Sequence[int],
                               dim: int) -> np.ndarray:
    if isinstance(symmetric_dims, int):
        if symmetric_dims < 0:
            raise ValueError('symmetric_dims must be non-negative.')
        return np.arange(min(symmetric_dims, dim), dtype=np.int64)
    indices = np.asarray(list(symmetric_dims), dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= dim):
        raise ValueError(f'symmetric_dims contains an index outside action dim {dim}.')
    return indices


def _local_symmetric_indices(symmetric_dims: int | Sequence[int] | None, start: int,
                             end: int, total_dim: int) -> list[int] | None:
    if symmetric_dims is None:
        return None
    indices = _resolve_symmetric_indices(symmetric_dims, total_dim)
    selected = indices[(indices >= start) & (indices < end)]
    return (selected - start).tolist()


@dataclasses.dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray
    q01: np.ndarray | None = None
    q99: np.ndarray | None = None
    min: np.ndarray | None = None
    max: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float32)
        self.std = np.asarray(self.std, dtype=np.float32)
        self.q01 = np.asarray(self.q01,
                              dtype=np.float32) if self.q01 is not None else None
        self.q99 = np.asarray(self.q99,
                              dtype=np.float32) if self.q99 is not None else None
        self.min = np.asarray(self.min,
                              dtype=np.float32) if self.min is not None else None
        self.max = np.asarray(self.max,
                              dtype=np.float32) if self.max is not None else None

    @staticmethod
    def from_dict(data: Mapping[str, object]) -> 'NormStats':
        return NormStats(mean=np.asarray(data['mean'], dtype=np.float32),
                         std=np.asarray(data['std'], dtype=np.float32),
                         q01=np.asarray(data['q01'], dtype=np.float32)
                         if data.get('q01') is not None else None,
                         q99=np.asarray(data['q99'], dtype=np.float32)
                         if data.get('q99') is not None else None,
                         min=np.asarray(data['min'], dtype=np.float32)
                         if data.get('min') is not None else None,
                         max=np.asarray(data['max'], dtype=np.float32)
                         if data.get('max') is not None else None)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[-1])

    def denorm(self,
               x: ArrayLike,
               method: str = 'gaussian',
               symmetric_dims: int | Sequence[int] | None = None) -> ArrayLike:
        dim = x.shape[-1]
        if method == 'gaussian':
            mean = _match_backend(self.mean[..., :dim], x)
            std = _match_backend(self.std[..., :dim], x)
            return x * (std + 1e-06) + mean
        if method == 'quantiles':
            if self.q01 is None or self.q99 is None:
                raise ValueError('quantiles normalization requires q01 and q99.')
            stat_dim = self.q01.shape[-1]
            if stat_dim < dim:
                head = self.denorm(x[..., :stat_dim], method=method)
                if isinstance(x, torch.Tensor):
                    return torch.cat([head, x[..., stat_dim:]], dim=-1)
                return np.concatenate([head, x[..., stat_dim:]], axis=-1)
            q01 = _match_backend(self.q01[..., :dim], x)
            q99 = _match_backend(self.q99[..., :dim], x)
            return (x + 1.0) / 2.0 * (q99 - q01 + 1e-06) + q01
        if method in {'minmax', 'minmax_symmetric'}:
            if method == 'minmax_symmetric' and symmetric_dims is None:
                raise ValueError(
                    'minmax_symmetric normalization requires symmetric_dims.')
            if self.min is None or self.max is None:
                raise ValueError(
                    'minmax normalization requires min and max statistics.')
            stat_dim = self.min.shape[-1]
            if stat_dim < dim:
                head = self.denorm(x[..., :stat_dim],
                                   method=method,
                                   symmetric_dims=symmetric_dims)
                if isinstance(x, torch.Tensor):
                    return torch.cat([head, x[..., stat_dim:]], dim=-1)
                return np.concatenate([head, x[..., stat_dim:]], axis=-1)
            low, high = self._minmax_bounds(
                dim,
                symmetric_dims=symmetric_dims if method == 'minmax_symmetric' else None)
            low = _match_backend(low, x)
            high = _match_backend(high, x)
            return (x + 1.0) / 2.0 * (high - low + 1e-06) + low
        raise NotImplementedError(f'Unsupported norm method: {method}')

    def _minmax_bounds(
            self, dim: int, symmetric_dims: int | Sequence[int] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.min is None or self.max is None:
            raise ValueError('minmax normalization requires min and max statistics.')
        low = self.min[..., :dim].copy()
        high = self.max[..., :dim].copy()
        if symmetric_dims is None:
            return (low, high)
        indices = _resolve_symmetric_indices(symmetric_dims, dim)
        bound = np.maximum(np.abs(low[..., indices]), np.abs(high[..., indices]))
        low[..., indices] = -bound
        high[..., indices] = bound
        return (low, high)


@dataclasses.dataclass
class NormStatsDict:
    stats: dict[str, NormStats]

    def __post_init__(self) -> None:
        self.stats = {key: value for key, value in self.stats.items()}

    @staticmethod
    def from_dict(data: Mapping[str, object]) -> 'NormStatsDict':
        return NormStatsDict({
            key: NormStats.from_dict(value)
            for key, value in data.items()
            if isinstance(value, Mapping) and 'mean' in value
        })

    @staticmethod
    def from_json_flexible(path: Path, group: str | None = None) -> 'NormStatsDict':
        data = load_json(path)
        if group is not None:
            group_payload = data.get(group)
            if isinstance(group_payload, Mapping):
                if 'mean' in group_payload and 'std' in group_payload:
                    return NormStatsDict(
                        {'default': NormStats.from_dict(group_payload)})
                return NormStatsDict.from_dict(group_payload)
        if 'mean' in data and 'std' in data:
            return NormStatsDict({'default': NormStats.from_dict(data)})
        if group is not None:
            named_group_payload = data.get(group)
            if isinstance(named_group_payload, Mapping):
                return NormStatsDict.from_dict(named_group_payload)
            return NormStatsDict({})
        return NormStatsDict.from_dict(data)

    def __bool__(self) -> bool:
        return bool(self.stats)

    def _get_stats_for_key(self, key: str) -> NormStats | None:
        if key in self.stats:
            return self.stats[key]
        canonical_key = _canonical_stat_key(key)
        if canonical_key in self.stats:
            return self.stats[canonical_key]
        for stat_key, stats in self.stats.items():
            if _canonical_stat_key(stat_key) == canonical_key:
                return stats
        return self.stats.get('default')

    def _get_grouped_offset(self, key: str) -> int | None:
        canonical_key = _canonical_stat_key(key)
        start = 0
        for stat_key, stats in self.stats.items():
            if stat_key == 'default':
                continue
            if _canonical_stat_key(stat_key) == canonical_key:
                return start
            start += stats.dim
        return None

    def _apply_numpy(self, x: np.ndarray, method: str, op: str,
                     symmetric_dims: int | Sequence[int] | None) -> np.ndarray:
        if not self.stats:
            return x.astype(np.float32, copy=False)
        default_stats = self.stats.get('default')
        if default_stats is not None and default_stats.dim >= x.shape[-1]:
            fn = default_stats.norm if op == 'norm' else default_stats.denorm
            return np.asarray(fn(x, method=method, symmetric_dims=symmetric_dims),
                              dtype=np.float32)
        parts = []
        start = 0
        stats_values = [stats for key, stats in self.stats.items() if key != 'default'
                        ] or list(self.stats.values())
        total_dim = x.shape[-1]
        for stats in stats_values:
            dim = stats.dim
            end = start + dim
            chunk = x[..., start:end]
            fn = stats.norm if op == 'norm' else stats.denorm
            local_symmetric_dims = _local_symmetric_indices(symmetric_dims, start,
                                                            min(end, total_dim),
                                                            total_dim)
            parts.append(fn(chunk, method=method, symmetric_dims=local_symmetric_dims))
            start = end
        tail = x[..., start:]
        if tail.shape[-1] > 0:
            parts.append(tail.astype(np.float32, copy=False))
        return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)

    def _apply_torch(self, x: torch.Tensor, method: str, op: str,
                     symmetric_dims: int | Sequence[int] | None) -> torch.Tensor:
        if not self.stats:
            return x
        default_stats = self.stats.get('default')
        if default_stats is not None and default_stats.dim >= x.shape[-1]:
            fn = default_stats.norm if op == 'norm' else default_stats.denorm
            return fn(x, method=method, symmetric_dims=symmetric_dims)
        parts = []
        start = 0
        stats_values = [stats for key, stats in self.stats.items() if key != 'default'
                        ] or list(self.stats.values())
        total_dim = x.shape[-1]
        for stats in stats_values:
            dim = stats.dim
            end = start + dim
            chunk = x[..., start:end]
            fn = stats.norm if op == 'norm' else stats.denorm
            local_symmetric_dims = _local_symmetric_indices(symmetric_dims, start,
                                                            min(end, total_dim),
                                                            total_dim)
            parts.append(fn(chunk, method=method, symmetric_dims=local_symmetric_dims))
            start = end
        tail = x[..., start:]
        if tail.shape[-1] > 0:
            parts.append(tail)
        return torch.cat(parts, dim=-1)

    def _apply_mapping(
            self, x: ArrayDictLike, method: str, op: str,
            symmetric_dims: int | Sequence[int] | None) -> dict[str, ArrayLike]:
        result: dict[str, ArrayLike] = {}
        grouped_stats = [stats for key, stats in self.stats.items() if key != 'default']
        total_dim = sum((stats.dim for stats in grouped_stats))
        if not grouped_stats:
            grouped_values = [value for key, value in x.items() if key != 'default']
            total_dim = sum((value.shape[-1] for value in grouped_values))
            if not grouped_values:
                total_dim = sum((value.shape[-1] for value in x.values()))
        fallback_start = 0
        for key, value in x.items():
            stats = self._get_stats_for_key(key)
            stats_offset = self._get_grouped_offset(key)
            if key == 'default':
                field_start = 0
            elif stats_offset is not None:
                field_start = stats_offset
            else:
                field_start = fallback_start
            field_end = field_start + value.shape[-1]
            if stats is None:
                if isinstance(value, torch.Tensor):
                    result[key] = value
                else:
                    result[key] = np.asarray(value, dtype=np.float32)
                if key != 'default':
                    fallback_start += value.shape[-1]
                continue
            fn = stats.norm if op == 'norm' else stats.denorm
            local_symmetric_dims = _local_symmetric_indices(symmetric_dims, field_start,
                                                            field_end, total_dim)
            result[key] = fn(value, method=method, symmetric_dims=local_symmetric_dims)
            if key != 'default':
                fallback_start += value.shape[-1]
        return result

    def denorm(
        self,
        x: ArrayLike | ArrayDictLike,
        method: str = 'gaussian',
        symmetric_dims: int | Sequence[int] | None = None
    ) -> ArrayLike | dict[str, ArrayLike]:
        if isinstance(x, Mapping):
            return self._apply_mapping(x,
                                       method=method,
                                       op='denorm',
                                       symmetric_dims=symmetric_dims)
        if isinstance(x, torch.Tensor):
            return self._apply_torch(x,
                                     method=method,
                                     op='denorm',
                                     symmetric_dims=symmetric_dims)
        return self._apply_numpy(np.asarray(x, dtype=np.float32),
                                 method=method,
                                 op='denorm',
                                 symmetric_dims=symmetric_dims)
