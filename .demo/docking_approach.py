"""简单对接接近控制器（非 RL）：姿态对齐 -> 径向归零 -> 轴向逼近。"""
from __future__ import annotations

import time
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np

from docking_common import DockingSetupError, open_shield_if_needed, resolve_ports, state_name
from docking_obs import read_observation


class ApproachPhase(Enum):
    ALIGN = "align"
    RADIAL = "radial"
    APPROACH = "approach"
    FINAL = "final"
    DOCKED = "docked"
    FAILED = "failed"


def _clip(x: float, limit: float) -> float:
    if x > limit:
        return limit
    if x < -limit:
        return -limit
    return x


class ApproachController:
    """
    启发式 / PD 接近控制器。

    阶段：
      1. ALIGN   — autopilot 指向目标端口（对接口面对面）
      2. RADIAL  — RCS 归零径向偏移
      3. APPROACH— 限速轴向逼近
      4. FINAL   — 近距离慢速贴靠，等待 docked
    """

    def __init__(
        self,
        sc,
        current_port,
        target_port,
        *,
        max_speed: float = 1.5,
        final_speed: float = 0.25,
        radial_tol: float = 0.35,
        align_timeout: float = 90.0,
        phase_timeout: float = 180.0,
        total_timeout: float = 600.0,
        kp_pos: float = 0.25,
        kd_vel: float = 0.8,
        control_gain: float = 2.0,
        dt: float = 0.1,
    ):
        self.sc = sc
        self.current_port = current_port
        self.target_port = target_port
        self.vessel = current_port.part.vessel
        self.max_speed = max_speed
        self.final_speed = final_speed
        self.radial_tol = radial_tol
        self.align_timeout = align_timeout
        self.phase_timeout = phase_timeout
        self.total_timeout = total_timeout
        self.kp_pos = kp_pos
        self.kd_vel = kd_vel
        self.control_gain = control_gain
        self.dt = dt
        self.phase = ApproachPhase.ALIGN
        self._phase_t0 = time.time()
        self._t0 = time.time()
        self.message = ""

    def _set_phase(self, phase: ApproachPhase, msg: str = "") -> None:
        self.phase = phase
        self._phase_t0 = time.time()
        self.message = msg
        print(f"[phase -> {phase.value}] {msg}")

    def _zero_translation(self) -> None:
        c = self.vessel.control
        c.forward = 0.0
        c.right = 0.0
        c.up = 0.0

    def _engage_align(self) -> None:
        """使追逐对接口朝向目标对接口（面对面：指向目标 RF 的 -Y）。"""
        ap = self.vessel.auto_pilot
        ap.reference_frame = self.target_port.reference_frame
        ap.target_direction = (0.0, -1.0, 0.0)
        ap.target_roll = float("nan")
        ap.engage()
        self.vessel.control.sas = False
        self.vessel.control.rcs = True

    def _alignment_error(self) -> float:
        """追逐端口朝向与目标 -Y 的夹角（度）。"""
        # 当前端口方向在目标 RF 中
        direction = np.array(
            self.current_port.direction(self.target_port.reference_frame),
            dtype=np.float64,
        )
        target_dir = np.array([0.0, -1.0, 0.0])
        n = np.linalg.norm(direction)
        if n < 1e-9:
            return 180.0
        direction /= n
        cosang = float(np.clip(np.dot(direction, target_dir), -1.0, 1.0))
        return float(np.degrees(np.arccos(cosang)))

    def _desired_velocity(self, obs: dict) -> np.ndarray:
        """目标 RF 下期望速度：PD 位置 + 分阶段限速。"""
        pos = np.array(
            [obs["rel_pos_x"], obs["rel_pos_y"], obs["rel_pos_z"]], dtype=np.float64
        )
        # 位置误差驱动：向原点收敛
        v_cmd = -self.kp_pos * pos

        if self.phase == ApproachPhase.RADIAL:
            # 径向阶段：只消 X/Z，Y 保持接近 0 相对速度
            v_cmd[1] = -0.05 * pos[1]  # 轻微保持轴向
            speed_cap = min(self.max_speed, 1.0)
        elif self.phase == ApproachPhase.APPROACH:
            speed_cap = self.max_speed
            # 径向未清干净时优先压径向
            if abs(obs["radial_distance"]) > self.radial_tol * 2:
                v_cmd[1] *= 0.2
        elif self.phase == ApproachPhase.FINAL:
            speed_cap = self.final_speed
        else:
            speed_cap = 0.0
            v_cmd[:] = 0.0

        speed = float(np.linalg.norm(v_cmd))
        if speed > speed_cap and speed > 1e-9:
            v_cmd *= speed_cap / speed
        return v_cmd

    def _apply_rcs(self, obs: dict, v_cmd: np.ndarray) -> None:
        """将目标 RF 速度误差变换到飞船 RF，映射为 forward/right/up。"""
        vel = np.array(
            [obs["rel_vel_x"], obs["rel_vel_y"], obs["rel_vel_z"]], dtype=np.float64
        )
        vel_err = v_cmd - vel
        # 阻尼
        vel_err = vel_err - self.kd_vel * 0.0  # kd 已含在 v_cmd-vel 中；保留接口

        # 方向变换：目标 RF -> 飞船 RF
        vx, vy, vz = self.sc.transform_direction(
            tuple(float(x) for x in vel_err),
            self.target_port.reference_frame,
            self.vessel.reference_frame,
        )
        # 飞船 RF: x=right, y=forward, z=bottom；control.up 对应 -z
        c = self.vessel.control
        c.right = _clip(self.control_gain * vx, 1.0)
        c.forward = _clip(self.control_gain * vy, 1.0)
        c.up = _clip(self.control_gain * (-vz), 1.0)

    def step(self) -> ApproachPhase:
        """执行一步控制，返回当前阶段。"""
        now = time.time()
        if now - self._t0 > self.total_timeout:
            self._zero_translation()
            self.vessel.auto_pilot.disengage()
            self._set_phase(ApproachPhase.FAILED, "总超时")
            return self.phase

        # 刷新端口引用（对接过程中对象可能变化）
        try:
            self.current_port = self.vessel.parts.controlling.docking_port or self.current_port
            self.target_port = self.sc.target_docking_port or self.target_port
        except Exception:
            pass

        obs = read_observation(self.sc, self.current_port, self.target_port)
        if not obs.get("ok"):
            self._zero_translation()
            self._set_phase(ApproachPhase.FAILED, obs.get("reason", "观测失败"))
            return self.phase

        if obs["port_state"] == "docked" or obs["port_state_id"] == 1:
            self._zero_translation()
            try:
                self.vessel.auto_pilot.disengage()
            except Exception:
                pass
            self._set_phase(ApproachPhase.DOCKED, "对接成功")
            return self.phase

        if self.phase == ApproachPhase.ALIGN:
            if now - self._phase_t0 > self.align_timeout:
                self._set_phase(ApproachPhase.FAILED, "姿态对齐超时")
                self._zero_translation()
                self.vessel.auto_pilot.disengage()
                return self.phase
            err_deg = self._alignment_error()
            self._zero_translation()
            if err_deg < 8.0:
                self._set_phase(
                    ApproachPhase.RADIAL,
                    f"姿态对齐完成 (err={err_deg:.1f} deg)，开始径向归零",
                )
            return self.phase

        if now - self._phase_t0 > self.phase_timeout:
            self._zero_translation()
            self.vessel.auto_pilot.disengage()
            self._set_phase(ApproachPhase.FAILED, f"{self.phase.value} 阶段超时")
            return self.phase

        # 保持姿态
        try:
            self.vessel.auto_pilot.reference_frame = self.target_port.reference_frame
            self.vessel.auto_pilot.target_direction = (0.0, -1.0, 0.0)
        except Exception:
            pass

        v_cmd = self._desired_velocity(obs)
        self._apply_rcs(obs, v_cmd)

        if self.phase == ApproachPhase.RADIAL:
            if obs["radial_distance"] < self.radial_tol and abs(obs["radial_speed"]) < 0.15:
                self._set_phase(
                    ApproachPhase.APPROACH,
                    f"径向已归零 ({obs['radial_distance']:.2f} m)，开始轴向逼近",
                )
        elif self.phase == ApproachPhase.APPROACH:
            if obs["distance"] < 5.0 and obs["radial_distance"] < self.radial_tol:
                self._set_phase(ApproachPhase.FINAL, "进入最终贴靠")
            # 径向漂移过大则退回
            elif obs["radial_distance"] > self.radial_tol * 3:
                self._set_phase(ApproachPhase.RADIAL, "径向漂移过大，重新归零")
        elif self.phase == ApproachPhase.FINAL:
            if obs["port_state"] == "docking":
                self.message = "正在捕获对接..."
            # 若距离仍大且径向差，退回
            if obs["radial_distance"] > self.radial_tol * 2 and obs["distance"] > 1.5:
                self._set_phase(ApproachPhase.RADIAL, "最终段径向偏移，重新归零")

        return self.phase

    def run(
        self,
        on_step: Optional[Callable[[dict, "ApproachController"], None]] = None,
    ) -> ApproachPhase:
        open_shield_if_needed(self.current_port)
        open_shield_if_needed(self.target_port)
        self.vessel.control.rcs = True
        self.vessel.control.throttle = 0.0
        self._engage_align()
        self._set_phase(ApproachPhase.ALIGN, "开始姿态对齐（指向目标对接口）")

        try:
            while self.phase not in (ApproachPhase.DOCKED, ApproachPhase.FAILED):
                phase = self.step()
                obs = read_observation(self.sc, self.current_port, self.target_port)
                if on_step is not None:
                    on_step(obs, self)
                else:
                    if obs.get("ok"):
                        print(
                            f"  [{phase.value:8}] dist={obs['distance']:+7.2f} "
                            f"axial={obs['axial_distance']:+7.2f} "
                            f"radial={obs['radial_distance']:+7.2f} "
                            f"spd={obs['speed']:5.2f} state={obs['port_state']}"
                        )
                time.sleep(self.dt)
        finally:
            self._zero_translation()
            try:
                self.vessel.auto_pilot.disengage()
            except Exception:
                pass

        return self.phase


def run_approach(
    conn,
    *,
    auto_setup: bool = True,
    max_speed: float = 1.5,
    total_timeout: float = 600.0,
    hud_callback: Optional[Callable] = None,
) -> ApproachPhase:
    """入口：解析端口并运行接近控制器。"""
    sc = conn.space_center
    current, target = resolve_ports(sc, auto_setup=auto_setup, verbose=True)
    print(
        f"追逐: {current.part.vessel.name} / {current.part.title} "
        f"[{state_name(sc, current)}]"
    )
    print(
        f"目标: {target.part.vessel.name} / {target.part.title} "
        f"[{state_name(sc, target)}]"
    )

    # 安全检查：相对距离过大时警告（地面预发射场景无意义）
    obs = read_observation(sc, current, target)
    if obs.get("ok") and obs["distance"] > 2000:
        print(
            f"警告: 相对距离 {obs['distance']:.0f} m 很大，"
            "接近控制器适合近距离对接（建议 < 200 m）。继续尝试..."
        )

    ctrl = ApproachController(
        sc,
        current,
        target,
        max_speed=max_speed,
        total_timeout=total_timeout,
    )
    return ctrl.run(on_step=hud_callback)
