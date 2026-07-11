"""对接相对状态观测模块 — RL env 观测空间原型。"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.linalg as la

from docking_common import state_name


# Gym 友好的固定顺序观测键（不含字符串元数据）
OBS_VECTOR_KEYS = (
    "rel_pos_x",
    "rel_pos_y",
    "rel_pos_z",
    "rel_vel_x",
    "rel_vel_y",
    "rel_vel_z",
    "distance",
    "speed",
    "axial_distance",
    "axial_speed",
    "radial_distance",
    "radial_speed",
    "port_state_id",
)


def _port_state_id(sc, port) -> int:
    """将 DockingPortState 映射为稳定整数，便于向量化。"""
    order = (
        sc.DockingPortState.ready,
        sc.DockingPortState.docked,
        sc.DockingPortState.docking,
        sc.DockingPortState.undocking,
        sc.DockingPortState.shielded,
        sc.DockingPortState.moving,
    )
    st = port.state
    for i, s in enumerate(order):
        if st == s:
            return i
    return -1


def decompose_axial_radial(
    displacement: np.ndarray, velocity: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    在目标对接口参考系下分解轴向/径向距离与速度。

    约定（与官方 DockingGuidance 一致）：
      - Y 轴 = 目标对接口朝向（对接轴）
      - 径向 = XZ 平面
      - axial_speed > 0 表示沿轴正在接近（closing）
      - radial_speed > 0 表示径向正在靠近（closing；与官方 DockingGuidance 一致）
    """
    axial_displacement = np.copy(displacement)
    axial_displacement[0] = 0.0
    axial_displacement[2] = 0.0
    axial_distance = float(axial_displacement[1])

    axial_velocity = np.copy(velocity)
    axial_velocity[0] = 0.0
    axial_velocity[2] = 0.0
    axial_speed = float(axial_velocity[1])
    if axial_distance > 0:
        axial_speed *= -1.0

    radial_displacement = np.copy(displacement)
    radial_displacement[1] = 0.0
    radial_distance = float(la.norm(radial_displacement))

    radial_velocity = np.copy(velocity)
    radial_velocity[1] = 0.0
    radial_speed = float(la.norm(radial_velocity))
    if np.dot(radial_velocity, radial_displacement) > 0:
        radial_speed *= -1.0

    return axial_distance, axial_speed, radial_distance, radial_speed


def read_observation(
    sc,
    current_port: Optional[Any] = None,
    target_port: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    读取 chase 对接口相对 target 对接口的结构化观测。

    返回 dict，包含向量字段 + 元数据。若端口不可用，ok=False 并带 reason。
    """
    if current_port is None:
        vessel = sc.active_vessel
        current_port = vessel.parts.controlling.docking_port if vessel else None
    if target_port is None:
        target_port = sc.target_docking_port

    if current_port is None:
        return {"ok": False, "reason": "未从对接口控制（controlling.docking_port is None）"}
    if target_port is None:
        return {"ok": False, "reason": "未设置目标对接口（target_docking_port is None）"}

    # 相对位置/速度：当前端口在目标端口参考系中
    ref = target_port.reference_frame
    displacement = np.array(current_port.position(ref), dtype=np.float64)
    velocity = np.array(current_port.part.velocity(ref), dtype=np.float64)
    distance = float(la.norm(displacement))
    speed = float(la.norm(velocity))
    axial_distance, axial_speed, radial_distance, radial_speed = decompose_axial_radial(
        displacement, velocity
    )

    chase_vessel = current_port.part.vessel
    target_vessel = target_port.part.vessel

    obs: Dict[str, Any] = {
        "ok": True,
        "reason": "",
        "ut": float(sc.ut),
        "chase_vessel": chase_vessel.name,
        "chase_port": current_port.part.title,
        "target_vessel": target_vessel.name,
        "target_port": target_port.part.title,
        "port_state": state_name(sc, current_port),
        "port_state_id": _port_state_id(sc, current_port),
        "target_port_state": state_name(sc, target_port),
        "rel_pos": displacement,
        "rel_vel": velocity,
        "rel_pos_x": float(displacement[0]),
        "rel_pos_y": float(displacement[1]),
        "rel_pos_z": float(displacement[2]),
        "rel_vel_x": float(velocity[0]),
        "rel_vel_y": float(velocity[1]),
        "rel_vel_z": float(velocity[2]),
        "distance": distance,
        "speed": speed,
        "axial_distance": axial_distance,
        "axial_speed": axial_speed,
        "radial_distance": radial_distance,
        "radial_speed": radial_speed,
    }
    return obs


def observation_to_vector(obs: Dict[str, Any]) -> Optional[np.ndarray]:
    """将观测 dict 转为 float32 向量，便于接 Gym Box。失败返回 None。"""
    if not obs.get("ok"):
        return None
    return np.array([float(obs[k]) for k in OBS_VECTOR_KEYS], dtype=np.float32)


def observation_space_spec() -> Dict[str, Any]:
    """描述观测向量规格（文档/Gym 注册用）。"""
    return {
        "keys": OBS_VECTOR_KEYS,
        "shape": (len(OBS_VECTOR_KEYS),),
        "dtype": "float32",
        "note": (
            "相对量均在 target_docking_port.reference_frame 下；"
            "Y=对接轴，XZ=径向平面。"
        ),
    }
