"""kRPC Hello World — 连接 KSP 并打印当前飞船名称。"""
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
    print("正在连接 kRPC 服务器 (localhost:50000)...")
    for attempt in range(1, 31):
        try:
            conn = krpc.connect(name="Hello World Demo")
            break
        except (ConnectionRefusedError, OSError) as exc:
            print(f"  第 {attempt}/30 次失败: {exc}")
            if attempt == 30:
                print(
                    "\n连接失败。请确认：\n"
                    "  1. KSP 已启动并加载存档\n"
                    "  2. 游戏内 kRPC 窗口已点击 Start server（图标变绿）\n"
                    "  3. 协议为 Protobuf over TCP，端口默认 50000/50001"
                )
                sys.exit(1)
            time.sleep(2)

    sc = conn.space_center
    print(f"kRPC 版本: {conn.krpc.get_status().version}")
    print(f"游戏时间 UT: {sc.ut:.1f} s")

    vessel = ensure_active_vessel(sc)
    if vessel is None:
        print("当前没有飞船。请在发射台/跑道放一艘，或从 VAB 发射。")
        conn.close()
        sys.exit(1)

    print(f"当前飞船: {vessel.name}")
    print(f"类型: {vessel.type}")
    print(f"状态: {vessel.situation}")
    print(f"所处天体: {vessel.orbit.body.name}")

    flight = vessel.flight()
    print(f"海拔高度: {flight.mean_altitude:.1f} m")
    print(f"表面速度: {flight.speed:.1f} m/s")
    print("Hello World 成功!")
    conn.close()


if __name__ == "__main__":
    main()
