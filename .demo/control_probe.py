"""kRPC 能力探测 — 展示读遥测与轻度控制（不点火发射）。"""
import sys
import time

import krpc


def ensure_active_vessel(sc):
    try:
        return sc.active_vessel
    except Exception:
        vessels = list(sc.vessels)
        if not vessels:
            return None
        sc.active_vessel = vessels[-1]
        time.sleep(3)
        return sc.active_vessel


def main() -> None:
    try:
        conn = krpc.connect(name="Capability Probe")
    except (ConnectionRefusedError, OSError) as exc:
        print(f"连接失败: {exc}")
        sys.exit(1)

    sc = conn.space_center
    print("=== kRPC 能做什么 ===\n")

    print("[0] 天体系统（无需飞船）")
    print(f"    天体数量: {len(sc.bodies)}")
    kerbin = sc.bodies["Kerbin"]
    print(f"    Kerbin 半径: {kerbin.equatorial_radius/1000:.0f} km")
    print(f"    Kerbin 表面重力: {kerbin.surface_gravity:.2f} m/s^2")
    print(f"    Kerbin 卫星: {[b.name for b in kerbin.satellites]}")
    print(f"    可发射船(VAB): {sc.launchable_vessels('VAB')}")

    vessel = ensure_active_vessel(sc)
    if vessel is None:
        print("\n没有活动飞船，跳过飞船相关演示。")
        conn.close()
        return

    print("\n[1] 读取飞船信息")
    print(f"    名称: {vessel.name}")
    print(f"    质量: {vessel.mass:.1f} kg")
    print(f"    干重: {vessel.dry_mass:.1f} kg")
    print(f"    可用推力: {vessel.available_thrust:.0f} N")
    print(f"    最大推力: {vessel.max_thrust:.0f} N")
    print(f"    状态: {vessel.situation}")

    print("\n[2] 读取轨道/飞行状态")
    print(f"    天体: {vessel.orbit.body.name}")
    print(f"    半长轴: {vessel.orbit.semi_major_axis:.1f} m")
    print(f"    偏心率: {vessel.orbit.eccentricity:.4f}")
    print(f"    倾角: {vessel.orbit.inclination * 57.2958:.2f} deg")
    print(f"    远点高度: {vessel.orbit.apoapsis_altitude:.1f} m")
    print(f"    近点高度: {vessel.orbit.periapsis_altitude:.1f} m")

    print("\n[3] 资源")
    for name in ("LiquidFuel", "Oxidizer", "MonoPropellant", "ElectricCharge", "SolidFuel"):
        amount = vessel.resources.amount(name)
        maximum = vessel.resources.max(name)
        if maximum > 0:
            print(f"    {name}: {amount:.1f} / {maximum:.1f}")

    print("\n[4] 可控能力（演示：短暂点亮 SAS，不点火）")
    ctrl = vessel.control
    prev_sas = ctrl.sas
    ctrl.sas = True
    print(f"    SAS 已设为 True（原值 {prev_sas}）")
    time.sleep(0.5)
    ctrl.sas = prev_sas
    print(f"    SAS 已恢复为 {prev_sas}")
    print(f"    当前油门: {ctrl.throttle}")
    print(f"    当前分级: {ctrl.current_stage}")

    print("\n[5] 零件/模块概览")
    print(f"    零件数: {len(vessel.parts.all)}")
    print(f"    引擎数: {len(vessel.parts.engines)}")
    print(f"    降落伞数: {len(vessel.parts.parachutes)}")

    print("\n可用服务:", [s.name for s in conn.krpc.get_services().services])
    print("\n结论: 可用外部 Python 脚本读遥测、控油门/姿态/分级、做自动驾驶与任务脚本。")
    conn.close()


if __name__ == "__main__":
    main()
