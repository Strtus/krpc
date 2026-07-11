"""对接 demo 公共逻辑：连接、端口发现、自动布置前置。"""
from __future__ import annotations

import sys
import time
from typing import Any, Optional, Tuple

import krpc


class DockingSetupError(RuntimeError):
    """缺少对接前置条件（双船、对接口、目标等）。"""


def connect(name: str = "Docking Demo", retries: int = 15, delay: float = 2.0):
    """连接本地 kRPC（默认 50000）。"""
    last: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            return krpc.connect(name=name)
        except (ConnectionRefusedError, OSError) as exc:
            last = exc
            print(f"  连接失败 ({attempt}/{retries}): {exc}")
            if attempt < retries:
                time.sleep(delay)
    raise DockingSetupError(
        f"无法连接 kRPC: {last}\n"
        "请确认 KSP 已启动、存档已加载，且 kRPC 服务器在 50000 端口运行。"
    ) from last


def ensure_active_vessel(sc) -> Any:
    try:
        return sc.active_vessel
    except Exception:
        vessels = list(sc.vessels)
        if not vessels:
            return None
        sc.active_vessel = vessels[-1]
        time.sleep(2)
        try:
            return sc.active_vessel
        except Exception:
            return None


def list_dockable_vessels(sc) -> list:
    """返回 [(vessel, [ready/shielded/moving ports...]), ...]。"""
    result = []
    for vessel in sc.vessels:
        ports = []
        for port in vessel.parts.docking_ports:
            try:
                state = port.state
            except Exception:
                continue
            # docked/undocking 的端口不可用作 chase/target 起点（除非刚分离）
            if state in (
                sc.DockingPortState.ready,
                sc.DockingPortState.shielded,
                sc.DockingPortState.moving,
            ):
                ports.append(port)
        if ports:
            result.append((vessel, ports))
    return result


def open_shield_if_needed(port) -> None:
    """打开对接口护罩（若有）。"""
    try:
        if port.has_shield and port.shielded:
            port.shielded = False
            time.sleep(0.5)
    except Exception as exc:
        print(f"  警告: 无法打开护罩: {exc}")


def control_from_port(vessel, port) -> None:
    """从指定对接口控制飞船（等价于游戏内 Control From Here）。"""
    vessel.parts.controlling = port.part
    time.sleep(0.2)


def pick_port(ports, sc=None, prefer_ready: bool = True):
    """优先选 ready，否则第一个。"""
    if not ports:
        return None
    if prefer_ready and sc is not None:
        for p in ports:
            try:
                if p.state == sc.DockingPortState.ready:
                    return p
            except Exception:
                pass
    elif prefer_ready:
        for p in ports:
            try:
                if "ready" in str(p.state).lower():
                    return p
            except Exception:
                pass
    return ports[0]


def try_auto_setup(sc, verbose: bool = True) -> Tuple[Any, Any]:
    """
    尽量自动布置 chase / target 对接口。

    返回 (current_port, target_port)。
    若无法可靠布置则抛 DockingSetupError（含明确前置条件说明）。
    """
    dockable = list_dockable_vessels(sc)
    if verbose:
        print(f"带可用对接口的飞船数: {len(dockable)}")
        for v, ports in dockable:
            print(f"  - {v.name}: {len(ports)} 个端口")

    # 已有目标 + 正在从对接口控制
    active = ensure_active_vessel(sc)
    if active is not None:
        current = active.parts.controlling.docking_port
        target = sc.target_docking_port
        if current is not None and target is not None:
            if current.part.vessel != target.part.vessel:
                open_shield_if_needed(current)
                open_shield_if_needed(target)
                if verbose:
                    print("复用已有: controlling docking port + target_docking_port")
                return current, target

    if len(dockable) < 2:
        raise DockingSetupError(
            "自动布置失败：需要至少两艘带对接端口的飞船。\n"
            "前置条件：\n"
            "  1. 场景中有两艘（或以上）带 Docking Port 的船\n"
            "  2. 将其中一艘设为追逐船（active），并从对接口 Control From Here\n"
            "  3. 将另一艘的对接口设为 Target\n"
            "当前可用带端口飞船数: "
            f"{len(dockable)}"
        )

    # 选两艘不同船：优先 active 为 chase
    chase_vessel = None
    chase_ports = None
    if active is not None:
        for v, ports in dockable:
            if v == active:
                chase_vessel, chase_ports = v, ports
                break
    if chase_vessel is None:
        chase_vessel, chase_ports = dockable[0]

    target_vessel = None
    target_ports = None
    for v, ports in dockable:
        if v != chase_vessel:
            target_vessel, target_ports = v, ports
            break
    if target_vessel is None:
        raise DockingSetupError("找不到与追逐船不同的目标船。")

    current = pick_port(chase_ports, sc)
    target = pick_port(target_ports, sc)
    if current is None or target is None:
        raise DockingSetupError("无法选取对接口。")

    open_shield_if_needed(current)
    open_shield_if_needed(target)

    if sc.active_vessel is None or sc.active_vessel != chase_vessel:
        if verbose:
            print(f"切换 active vessel -> {chase_vessel.name}")
        sc.active_vessel = chase_vessel
        time.sleep(2)

    control_from_port(chase_vessel, current)
    sc.target_docking_port = target
    time.sleep(0.3)

    # 校验
    current2 = chase_vessel.parts.controlling.docking_port
    target2 = sc.target_docking_port
    if current2 is None or target2 is None:
        raise DockingSetupError(
            "自动设置 controlling / target 后仍无法读取对接口，请手动设置。"
        )
    if verbose:
        print(f"追逐船: {chase_vessel.name} / {current2.part.title}")
        print(f"目标船: {target_vessel.name} / {target2.part.title}")
    return current2, target2


def resolve_ports(sc, auto_setup: bool = True, verbose: bool = True) -> Tuple[Any, Any]:
    """获取 (current_port, target_port)，可选自动布置。"""
    active = ensure_active_vessel(sc)
    if active is None:
        raise DockingSetupError("当前没有活动飞船。请先进入飞行场景并放置/切换飞船。")

    current = active.parts.controlling.docking_port
    target = sc.target_docking_port
    if current is not None and target is not None:
        if current.part.vessel == target.part.vessel:
            raise DockingSetupError(
                "当前对接口与目标对接口属于同一艘船。请选择另一艘船的对接口为目标。"
            )
        return current, target

    if not auto_setup:
        missing = []
        if current is None:
            missing.append("未从对接口控制（请对 Docking Port 执行 Control From Here）")
        if target is None:
            missing.append("未设置目标对接口（target_docking_port）")
        raise DockingSetupError(
            "缺少对接目标/控制端口。\n  - " + "\n  - ".join(missing) + "\n"
            "提示: 使用 --auto-setup 尝试自动布置（需两艘带对接口的船）。"
        )

    return try_auto_setup(sc, verbose=verbose)


def state_name(sc, port) -> str:
    """DockingPortState -> 可读字符串。"""
    st = port.state
    mapping = {
        sc.DockingPortState.ready: "ready",
        sc.DockingPortState.docked: "docked",
        sc.DockingPortState.docking: "docking",
        sc.DockingPortState.undocking: "undocking",
        sc.DockingPortState.shielded: "shielded",
        sc.DockingPortState.moving: "moving",
    }
    return mapping.get(st, str(st))


def die(msg: str, code: int = 1) -> None:
    # 使用 stdout，避免 Windows 控制台 stderr 代码页导致中文乱码
    print(msg)
    sys.exit(code)
