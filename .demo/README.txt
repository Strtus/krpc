# kRPC 本地 Demo 说明

## 已完成的环境

1. 安装了 kRPC 0.5.4 服务器模组到:
   `D:\Program Files (x86)\Steam\steamapps\common\Kerbal Space Program\GameData\kRPC`
2. 启用了自动开服 / 自动接受客户端 (`PluginData\settings.cfg`)
3. 安装了 Python 客户端: `pip install krpc` (0.5.4)

## 脚本

| 脚本 | 作用 |
|------|------|
| `hello_world.py` | 连接游戏并打印当前飞船名 |
| `control_probe.py` | 展示可读/可控能力（天体、资源、SAS 等） |
| `telemetry_demo.py` | 连续 15 秒读遥测 |
| `SubOrbitalFlight.py` | 官方亚轨道飞行教程（需对应火箭） |
| `SubOrbitalFlight.craft` | 教程用火箭（可拷到存档 Ships 目录） |

## 运行

1. 启动 KSP，加载任意存档（已配置自动 Start server）
2. 在发射台放一艘船，或让脚本自动切入已有飞船
3. 运行:

```bat
python F:\Workbench\05_Projects\0_Research\krpc-main\.demo\hello_world.py
python F:\Workbench\05_Projects\0_Research\krpc-main\.demo\control_probe.py
python F:\Workbench\05_Projects\0_Research\krpc-main\.demo\telemetry_demo.py
```
