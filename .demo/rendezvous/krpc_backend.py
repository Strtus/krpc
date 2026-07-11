"""kRPC bridge: read docking relative state and apply translation controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from .pd_controller import PDApproachController
from .relative_nav import RelativeState, compute_relative_state


@dataclass
class KrpcDockingHandles:
    conn: Any
    vessel: Any
    chaser_port: Any
    target_port: Any


class KrpcUnavailable(RuntimeError):
    pass


def connect(name: str = "Rendezvous Demo"):
    try:
        import krpc
    except ImportError as exc:
        raise KrpcUnavailable("krpc package not installed") from exc
    try:
        return krpc.connect(name=name)
    except (ConnectionRefusedError, OSError) as exc:
        raise KrpcUnavailable(f"cannot connect to kRPC: {exc}") from exc


def _pick_chaser_port(vessel) -> Optional[Any]:
    ports = list(vessel.parts.docking_ports)
    if not ports:
        return None
    controlling = vessel.parts.controlling
    if controlling is not None and controlling.docking_port is not None:
        return controlling.docking_port
    for p in ports:
        try:
            if "ready" in str(p.state).lower():
                return p
        except Exception:
            continue
    return ports[0]


def _pick_target_port(sc, chaser_vessel) -> Optional[Any]:
    if sc.target_docking_port is not None:
        return sc.target_docking_port
    for v in sc.vessels:
        if v == chaser_vessel:
            continue
        ports = list(v.parts.docking_ports)
        if ports:
            return ports[0]
    return None


def acquire_handles(conn=None, auto_set_target: bool = True) -> KrpcDockingHandles:
    conn = conn or connect()
    sc = conn.space_center
    try:
        vessel = sc.active_vessel
    except Exception as exc:
        vessels = list(sc.vessels)
        if not vessels:
            raise KrpcUnavailable("no vessels in game") from exc
        sc.active_vessel = vessels[-1]
        vessel = sc.active_vessel

    chaser_port = _pick_chaser_port(vessel)
    if chaser_port is None:
        raise KrpcUnavailable(
            f"active vessel '{vessel.name}' has no docking port"
        )

    try:
        chaser_port.part.control_from_here()
    except Exception:
        pass

    target_port = _pick_target_port(sc, vessel)
    if target_port is None:
        raise KrpcUnavailable(
            "no target docking port found. Set a target port in-game, "
            "or put a second vessel with a docking port nearby."
        )

    if auto_set_target:
        try:
            sc.target_docking_port = target_port
        except Exception:
            pass

    return KrpcDockingHandles(
        conn=conn,
        vessel=vessel,
        chaser_port=chaser_port,
        target_port=target_port,
    )


def read_relative_state(handles: KrpcDockingHandles) -> RelativeState:
    target_rf = handles.target_port.reference_frame
    pos = handles.chaser_port.position(target_rf)
    vel = handles.chaser_port.part.velocity(target_rf)
    name = str(handles.chaser_port.state).lower()
    docked = name.endswith("docked")
    docking = ("docking" in name) and not docked
    return compute_relative_state(pos, vel, docked=docked, docking=docking)


def vessel_basis_in_target_frame(
    handles: KrpcDockingHandles,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (forward, right, up) of the vessel in the target docking frame.

    Vessel reference frame (kRPC):
      x = right, y = forward, z = out the bottom => up = -z
    """
    sc = handles.conn.space_center
    vrf = handles.vessel.reference_frame
    trf = handles.target_port.reference_frame
    right = np.asarray(sc.transform_direction((1, 0, 0), vrf, trf), dtype=np.float64)
    forward = np.asarray(sc.transform_direction((0, 1, 0), vrf, trf), dtype=np.float64)
    up = np.asarray(sc.transform_direction((0, 0, -1), vrf, trf), dtype=np.float64)
    return forward, right, up


def enable_rcs(handles: KrpcDockingHandles) -> None:
    ctrl = handles.vessel.control
    ctrl.rcs = True
    ctrl.sas = True
    try:
        handles.vessel.auto_pilot.engage()
        # Point chaser docking axis toward target port (-Y of target frame).
        trf = handles.target_port.reference_frame
        handles.vessel.auto_pilot.reference_frame = trf
        handles.vessel.auto_pilot.target_direction = (0, -1, 0)
    except Exception:
        pass


def apply_translation(
    handles: KrpcDockingHandles,
    forward: float,
    right: float,
    up: float,
) -> None:
    ctrl = handles.vessel.control
    ctrl.forward = float(forward)
    ctrl.right = float(right)
    ctrl.up = float(up)


def zero_translation(handles: KrpcDockingHandles) -> None:
    apply_translation(handles, 0.0, 0.0, 0.0)


def draw_relative_vectors(handles: KrpcDockingHandles, state: RelativeState):
    """Draw distance line and axial/radial cues in the target frame."""
    drawing = handles.conn.drawing
    # Clear previous by creating short-lived lines each call is OK for demo;
    # callers should keep references if they want to update.
    trf = handles.target_port.reference_frame
    origin = (0.0, 0.0, 0.0)
    pos = tuple(float(x) for x in state.position)
    line = drawing.add_line(origin, pos, trf)
    line.color = (1.0, 0.2, 0.2)
    line.thickness = 0.1
    axis = drawing.add_direction((0, 1, 0), trf, length=max(2.0, abs(state.axial_distance)))
    axis.color = (0.2, 1.0, 0.2)
    return [line, axis]


def run_pd_approach_krpc(
    duration: float = 120.0,
    dt: float = 0.25,
    accel_scale: float = 0.5,
) -> dict:
    """Closed-loop PD approach using live kRPC controls."""
    import time

    handles = acquire_handles()
    controller = PDApproachController(hold_distance=10.0)
    enable_rcs(handles)

    t0 = time.time()
    steps = 0
    success = False
    drawings = []
    try:
        while time.time() - t0 < duration:
            state = read_relative_state(handles)
            if state.docked:
                success = True
                break

            acc = controller.acceleration(state)
            forward_b, right_b, up_b = vessel_basis_in_target_frame(handles)
            fwd, right, up = controller.control_inputs_from_acceleration(
                acc,
                vessel_forward=forward_b,
                vessel_right=right_b,
                vessel_up=up_b,
                accel_scale=accel_scale,
            )
            apply_translation(handles, fwd, right, up)

            # Refresh drawing occasionally.
            if steps % 4 == 0:
                for obj in drawings:
                    try:
                        obj.remove()
                    except Exception:
                        pass
                drawings = draw_relative_vectors(handles, state)

            des = controller.desired_position(state)
            print(
                f"t={time.time()-t0:6.1f}s d={state.distance:6.2f} "
                f"ax={state.axial_distance:+6.2f} rad={state.radial_distance:5.2f} "
                f"cmd=({fwd:+.2f},{right:+.2f},{up:+.2f}) y*={des[1]:.2f}",
                flush=True,
            )
            steps += 1
            time.sleep(dt)
    finally:
        zero_translation(handles)
        try:
            handles.vessel.auto_pilot.disengage()
        except Exception:
            pass
        for obj in drawings:
            try:
                obj.remove()
            except Exception:
                pass

    return {
        "success": success,
        "steps": steps,
        "elapsed": time.time() - t0,
        "chaser": handles.vessel.name,
        "target_vessel": handles.target_port.part.vessel.name,
    }
