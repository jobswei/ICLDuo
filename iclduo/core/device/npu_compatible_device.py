import importlib
import torch


def is_torch_npu_available():
    return importlib.util.find_spec('torch_npu') is not None


IS_NPU_AVAILABLE = False
if is_torch_npu_available():
    import torch_npu
    IS_NPU_AVAILABLE = torch.npu.is_available()
if IS_NPU_AVAILABLE:
    torch.npu.config.allow_internal_format = False
