from .file import load_state_dict
import torch
from ...logger import rank0_logger as logger


def _filter_state_dict_for_model(model, state_dict):
    model_state = model.state_dict()
    filtered_state = {}
    skipped_shape_keys = []
    unexpected_keys = []
    for key, value in state_dict.items():
        if key not in model_state:
            unexpected_keys.append(key)
            continue
        if model_state[key].shape != value.shape:
            skipped_shape_keys.append(key)
            continue
        filtered_state[key] = value
    missing_keys = [key for key in model_state.keys() if key not in filtered_state]
    return (filtered_state, missing_keys, skipped_shape_keys, unexpected_keys)


def _materialize_missing_meta_params(model, missing_keys, torch_dtype, device):
    for key in missing_keys:
        parts = key.split('.')
        module = model
        for part in parts[:-1]:
            module = getattr(module, part)
        param_name = parts[-1]
        param = getattr(module, param_name)
        if param.is_meta:
            new_param = torch.nn.Parameter(
                torch.empty(param.shape, dtype=torch_dtype, device=device))
            if 'weight' in param_name and new_param.dim() >= 2:
                torch.nn.init.xavier_uniform_(new_param)
            else:
                torch.nn.init.zeros_(new_param)
            setattr(module, param_name, new_param)


def load_model(model_class,
               path,
               config=None,
               torch_dtype=torch.bfloat16,
               device='cpu',
               state_dict_converter=None,
               use_disk_map=False,
               extra_kwargs=None):
    from .initialization import skip_model_initialization
    from .disk_map import DiskMap
    config = {} if config is None else config
    with skip_model_initialization():
        model = model_class(**config)
    if use_disk_map:
        state_dict = DiskMap(path,
                             device,
                             torch_dtype=torch_dtype,
                             state_dict_converter=state_dict_converter)
    else:
        state_dict = load_state_dict(path, torch_dtype, device)
    if state_dict_converter is not None and (not use_disk_map):
        state_dict = state_dict_converter(state_dict)
    else:
        state_dict = {i: state_dict[i] for i in state_dict}
    filtered_state_dict, filtered_missing_keys, skipped_shape_keys, filtered_unexpected_keys = _filter_state_dict_for_model(
        model, state_dict)
    total_error_key_count = len(filtered_missing_keys) + len(
        filtered_unexpected_keys) + len(skipped_shape_keys)
    if total_error_key_count:
        logger.warning(f'Total error keys while loading model: {total_error_key_count}')
    if filtered_missing_keys:
        logger.warning(f'Missing keys: {len(filtered_missing_keys)}')
    if filtered_unexpected_keys:
        logger.warning(f'Unexpected keys: {len(filtered_unexpected_keys)}')
    if skipped_shape_keys:
        logger.warning(f'Shape mismatch keys: {len(skipped_shape_keys)}')
    load_result = model.load_state_dict(filtered_state_dict, assign=True, strict=False)
    _materialize_missing_meta_params(model, load_result.missing_keys, torch_dtype,
                                     device)
    model = model.to(dtype=torch_dtype, device=device)
    if hasattr(model, 'eval'):
        model = model.eval()
    return model
