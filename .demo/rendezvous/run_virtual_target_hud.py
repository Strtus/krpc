#!/usr/bin/env python
"""Live HUD against a body-fixed virtual docking target (no second vessel needed).

Creates a target reference frame ~hold_distance meters in front of the active
vessel's docking port, fixed in the celestial-body frame so it does not move
with the chaser. Useful to validate the observation pipeline in KSP.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.hud import render_hud
from rendezvous.krpc_backend import KrpcUnavailable, connect
from rendezvous.relative_nav import compute_relative_state


def _quat_from_look(forward: np.ndarray, up_hint: np.ndarray) -> tuple:
    """Build a crude rotation quaternion (x,y,z,w) with +Y along forward."""
    f = forward / (np.linalg.norm(forward) + 1e-12)
    up = up_hint - f * np.dot(up_hint, f)
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 0.0, 1.0])
        up = up - f * np.dot(up, f)
    up = up / (np.linalg.norm(up) + 1e-12)
    r = np.cross(up, f)  # roughly +X
    r = r / (np.linalg.norm(r) + 1e-12)
    # Rotation matrix columns = X,Y,Z in parent frame.
    # Y = forward (docking axis), X = right, Z = down = -up
    x, y, z = r, f, -up
    m = np.column_stack([x, y, z])
    # matrix -> quaternion
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    else:
        if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
    return (float(qx), float(qy), float(qz), float(qw))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hold-distance", type=float, default=15.0)
    parser.add_argument("--hz", type=float, default=4.0)
    parser.add_argument("--duration", type=float, default=20.0)
    args = parser.parse_args()

    try:
        conn = connect(name="Virtual Target HUD")
    except KrpcUnavailable as exc:
        print(exc)
        return 2

    sc = conn.space_center
    vessel = sc.active_vessel
    ports = list(vessel.parts.docking_ports)
    if not ports:
        print("活动船没有对接端口")
        return 1
    port = ports[0]
    try:
        port.part.control_from_here()
    except Exception:
        pass

    body_rf = vessel.orbit.body.reference_frame
    create_relative = sc.ReferenceFrame.create_relative

    # Snapshot target pose once so it stays fixed in the body frame.
    port_pos = np.asarray(port.position(body_rf), dtype=np.float64)
    port_dir = np.asarray(port.direction(body_rf), dtype=np.float64)
    port_dir = port_dir / (np.linalg.norm(port_dir) + 1e-12)
    # Place target ahead of the chaser port; face it back toward the chaser so
    # the chaser sits on the docking axis at roughly +Y (in front of target).
    target_pos = port_pos + port_dir * args.hold_distance
    target_forward = -port_dir
    up_hint = np.asarray(
        sc.transform_direction((1, 0, 0), vessel.surface_reference_frame, body_rf),
        dtype=np.float64,
    )
    rot = _quat_from_look(target_forward, up_hint)
    target_rf = create_relative(body_rf, tuple(target_pos), rot)

    # Visual markers.
    drawing = conn.drawing
    axis = drawing.add_direction((0, 1, 0), target_rf, length=args.hold_distance)
    axis.color = (0.2, 1.0, 0.2)
    marker = drawing.add_line((0, 0, 0), (0, 0.5, 0), target_rf)
    marker.color = (1.0, 1.0, 0.2)
    marker.thickness = 0.2

    print(
        f"virtual target {args.hold_distance:.1f}m ahead of {port.part.title} "
        f"on {vessel.name}"
    )
    period = 1.0 / args.hz
    t0 = time.time()
    try:
        while time.time() - t0 < args.duration:
            pos = port.position(target_rf)
            vel = port.part.velocity(target_rf)
            state = compute_relative_state(pos, vel)
            line = drawing.add_line((0, 0, 0), tuple(float(x) for x in state.position), target_rf)
            line.color = (1.0, 0.3, 0.3)
            line.thickness = 0.08
            render_hud(
                state,
                title="Virtual Target Docking HUD",
                extra_lines=[
                    f"chaser : {vessel.name}",
                    f"note   : body-fixed virtual target (no second ship)",
                    f"t      : {time.time()-t0:5.1f}s / {args.duration:.0f}s",
                ],
            )
            time.sleep(period)
            try:
                line.remove()
            except Exception:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        for obj in (axis, marker):
            try:
                obj.remove()
            except Exception:
                pass
        conn.close()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
