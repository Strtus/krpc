#!/usr/bin/env python
"""Try to launch the bundled dual-port craft and undock into a docking pair."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.krpc_backend import KrpcUnavailable, connect


CRAFT = "PartsDockingPortPreAttachedTo"


def _reconnect(retries: int = 30):
    last = None
    for i in range(retries):
        try:
            return connect(name=f"Setup Undock {i}")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1)
    raise KrpcUnavailable(f"reconnect failed: {last}")


def main() -> int:
    try:
        conn = connect(name="Setup Undock")
    except KrpcUnavailable as exc:
        print(exc)
        return 2

    sc = conn.space_center
    launchables = list(sc.launchable_vessels("VAB"))
    print("VAB crafts:", launchables)

    if CRAFT not in launchables:
        # Game may need a space-center refresh to see newly copied crafts.
        print(f"找不到 {CRAFT}，尝试 load_space_center 刷新...")
        try:
            sc.load_space_center()
        except Exception as exc:
            print("load_space_center failed:", exc)
        try:
            conn.close()
        except Exception:
            pass
        time.sleep(3)
        conn = _reconnect()
        sc = conn.space_center
        launchables = list(sc.launchable_vessels("VAB"))
        print("VAB crafts after refresh:", launchables)

    if CRAFT not in launchables:
        print(
            f"仍找不到 {CRAFT}。已拷到存档 Ships/VAB，"
            "请手动回航天中心后重跑本脚本。"
        )
        conn.close()
        return 1

    print(f"Launching {CRAFT} (scene switch may drop connection)...")
    err = {"e": None}

    def _launch():
        try:
            # Explicit crew=[] — some client builds reject recover-only kwargs.
            conn.space_center.launch_vessel(
                "VAB", CRAFT, "LaunchPad", True, [], ""
            )
            err["e"] = "DONE"
        except Exception as exc:  # noqa: BLE001
            err["e"] = exc

    t = threading.Thread(target=_launch, daemon=True)
    t.start()
    t.join(25)
    if t.is_alive():
        print(
            "launch RPC still pending (常见于发射台占用/生涯限制)。\n"
            "请手动从 VAB 发射 PartsDockingPortPreAttachedTo，然后重跑本脚本只做 undock。"
        )
    elif err["e"] not in (None, "DONE"):
        print("launch error:", err["e"])

    time.sleep(3)
    try:
        conn.close()
    except Exception:
        pass

    conn = _reconnect()
    sc = conn.space_center
    vessel = sc.active_vessel
    ports = list(vessel.parts.docking_ports)
    print(f"active={vessel.name} ports={len(ports)}")
    for p in ports:
        print(f"  {p.part.title}: {p.state}")

    undocked = False
    for p in ports:
        try:
            st = str(p.state).lower()
            if "docked" in st:
                print(f"Undocking {p.part.title} ...")
                other = p.undock()
                print(f"undocked -> {getattr(other, 'name', other)}")
                undocked = True
                break
        except Exception as exc:
            print(f"undock failed on {p.part.title}: {exc}")

    time.sleep(2)
    print("vessels after:")
    for v in sc.vessels:
        print(
            f"  {v.name!r} ports={len(v.parts.docking_ports)} sit={v.situation}"
        )

    conn.close()
    if undocked:
        print("OK: 现在可以运行 run_krpc_hud.py / run_krpc_approach.py")
        return 0

    print("未检测到已对接端口，可能该 craft 当前未处于 docked 状态。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
