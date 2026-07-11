"""kRPC 遥测 Demo — 连续读取当前飞船飞行数据约 15 秒。"""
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
    print("正在连接 kRPC...")
    try:
        conn = krpc.connect(name="Telemetry Demo")
    except (ConnectionRefusedError, OSError) as exc:
        print(f"连接失败: {exc}")
        print("请先启动 KSP，加载存档，并在游戏内 Start server。")
        sys.exit(1)

    vessel = ensure_active_vessel(conn.space_center)
    if vessel is None:
        print("没有飞船可供遥测。")
        sys.exit(1)

    print(f"飞船: {vessel.name}")
    print("-" * 72)
    print(
        f"{'t(s)':>5} {'alt(m)':>12} {'apo(m)':>12} {'spd':>8} {'vert':>8} {'throttle':>8}"
    )
    print("-" * 72)

    t0 = time.time()
    for _ in range(15):
        f = vessel.flight()
        o = vessel.orbit
        t = time.time() - t0
        print(
            f"{t:5.1f} {f.mean_altitude:12.1f} {o.apoapsis_altitude:12.1f} "
            f"{f.speed:8.1f} {f.vertical_speed:8.1f} {vessel.control.throttle:8.2f}"
        )
        time.sleep(1)

    print("-" * 72)
    print("遥测 demo 结束。")
    conn.close()


if __name__ == "__main__":
    main()
