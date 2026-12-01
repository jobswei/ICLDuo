from collections.abc import Mapping
from enum import Enum
from typing import TypedDict
import numpy as np
import numpy.typing as npt
import torch

ArrayLike = np.ndarray | torch.Tensor
ArrayDictLike = Mapping[str, ArrayLike]


class ActionMaskValue(str, Enum):
    EEF_EULER = '1'
    DELTA_EEF_EULER_STEP_STATE = '2'
    JOINT = '3'
    DELTA_JOINT_STEP_STATE = '4'
    GRIPPER = '5'
    EEF_QUAT = '6'
    EEF_MAT = '7'
    DELTA_EEF_QUAT_STEP_STATE = '8'
    DELTA_EEF_MAT_STEP_STATE = '9'
    DELTA_EEF_EULER_FIRST_ACTION = 'a'
    DELTA_EEF_EULER_FIRST_STATE = 'b'
    DELTA_EEF_EULER_STEP_ACTION = 'c'
    DELTA_EEF_QUAT_FIRST_ACTION = 'd'
    DELTA_EEF_QUAT_FIRST_STATE = 'e'
    DELTA_EEF_QUAT_STEP_ACTION = 'f'
    DELTA_EEF_MAT_FIRST_ACTION = 'g'
    DELTA_EEF_MAT_FIRST_STATE = 'h'
    DELTA_EEF_MAT_STEP_ACTION = 'i'
    DELTA_JOINT_FIRST_ACTION = 'j'
    DELTA_JOINT_FIRST_STATE = 'k'
    DELTA_JOINT_STEP_ACTION = 'l'
    EEF = '1'
    DELTA_EEF = '2'
    DELTA_JOINT = '4'

    @property
    def field(self) -> str:
        return {
            ActionMaskValue.EEF_EULER: 'eef_euler',
            ActionMaskValue.DELTA_EEF_EULER_FIRST_ACTION:
            'delta_eef_euler_first_action',
            ActionMaskValue.DELTA_EEF_EULER_FIRST_STATE: 'delta_eef_euler_first_state',
            ActionMaskValue.DELTA_EEF_EULER_STEP_ACTION: 'delta_eef_euler_step_action',
            ActionMaskValue.DELTA_EEF_EULER_STEP_STATE: 'delta_eef_euler_step_state',
            ActionMaskValue.JOINT: 'joint',
            ActionMaskValue.DELTA_JOINT_FIRST_ACTION: 'delta_joint_first_action',
            ActionMaskValue.DELTA_JOINT_FIRST_STATE: 'delta_joint_first_state',
            ActionMaskValue.DELTA_JOINT_STEP_ACTION: 'delta_joint_step_action',
            ActionMaskValue.DELTA_JOINT_STEP_STATE: 'delta_joint_step_state',
            ActionMaskValue.GRIPPER: 'gripper',
            ActionMaskValue.EEF_QUAT: 'eef_quat',
            ActionMaskValue.EEF_MAT: 'eef_mat',
            ActionMaskValue.DELTA_EEF_QUAT_FIRST_ACTION: 'delta_eef_quat_first_action',
            ActionMaskValue.DELTA_EEF_QUAT_FIRST_STATE: 'delta_eef_quat_first_state',
            ActionMaskValue.DELTA_EEF_QUAT_STEP_ACTION: 'delta_eef_quat_step_action',
            ActionMaskValue.DELTA_EEF_QUAT_STEP_STATE: 'delta_eef_quat_step_state',
            ActionMaskValue.DELTA_EEF_MAT_FIRST_ACTION: 'delta_eef_mat_first_action',
            ActionMaskValue.DELTA_EEF_MAT_FIRST_STATE: 'delta_eef_mat_first_state',
            ActionMaskValue.DELTA_EEF_MAT_STEP_ACTION: 'delta_eef_mat_step_action',
            ActionMaskValue.DELTA_EEF_MAT_STEP_STATE: 'delta_eef_mat_step_state'
        }[self]


class ActionOrState(TypedDict, total=False):
    default: npt.NDArray[np.float32]
    eef_euler: npt.NDArray[np.float32]
    eef_quat: npt.NDArray[np.float32]
    eef_mat: npt.NDArray[np.float32]
    delta_eef_euler_first_action: npt.NDArray[np.float32]
    delta_eef_euler_first_state: npt.NDArray[np.float32]
    delta_eef_euler_step_action: npt.NDArray[np.float32]
    delta_eef_euler_step_state: npt.NDArray[np.float32]
    delta_eef_quat_first_action: npt.NDArray[np.float32]
    delta_eef_quat_first_state: npt.NDArray[np.float32]
    delta_eef_quat_step_action: npt.NDArray[np.float32]
    delta_eef_quat_step_state: npt.NDArray[np.float32]
    delta_eef_mat_first_action: npt.NDArray[np.float32]
    delta_eef_mat_first_state: npt.NDArray[np.float32]
    delta_eef_mat_step_action: npt.NDArray[np.float32]
    delta_eef_mat_step_state: npt.NDArray[np.float32]
    joint: npt.NDArray[np.float32]
    delta_joint_first_action: npt.NDArray[np.float32]
    delta_joint_first_state: npt.NDArray[np.float32]
    delta_joint_step_action: npt.NDArray[np.float32]
    delta_joint_step_state: npt.NDArray[np.float32]
    gripper: npt.NDArray[np.float32]
    eef: npt.NDArray[np.float32]
    delta_eef: npt.NDArray[np.float32]
    delta_joint: npt.NDArray[np.float32]
