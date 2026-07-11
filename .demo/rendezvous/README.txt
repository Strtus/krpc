Rendezvous / Docking Demo (RL prototype)
========================================

目录: .demo/rendezvous/

已实现
------
1. relative_nav.py   对接轴系相对状态 (轴向/径向分解) + RL 奖励
2. mock_dynamics.py  离线双积分器仿真
3. env.py            Gym 风格接口 reset/step，观测 [x,y,z,vx,vy,vz]
4. pd_controller.py  两阶段 PD 接近控制器 (对齐 -> 轴向逼近)
5. hud.py            终端相对导航 HUD
6. krpc_backend.py   kRPC 实机读写与 RCS 映射

怎么跑
------
# 离线完整对接 (不需要 KSP) — 推荐先跑这个
python .demo/rendezvous/run_mock_approach.py
python .demo/rendezvous/self_check.py
python .demo/rendezvous/run_demo.py

# PPO 训练 (残差强化学习: PD + PPO)
python .demo/rendezvous/train_ppo.py --residual --timesteps 150000
python .demo/rendezvous/eval_ppo.py --run-dir .demo/rendezvous/runs/ppo_residual

# 实机: 用虚拟目标验证观测管线 (只需当前船有对接口)
python .demo/rendezvous/run_virtual_target_hud.py --duration 20

# 实机: 双船对接 HUD / PD (需要第二艘带对接口的船并设为目标)
python .demo/rendezvous/run_krpc_hud.py
python .demo/rendezvous/run_krpc_approach.py

PPO 结果摘要 (本机, residual, 150k steps)
-----------------------------------------
- 学习曲线: runs/ppo_residual/learning_curve.png
- PD baseline: success 100%, mean return ~144
- PPO best_model: success 100%, mean return ~192
- PPO final: success ~58% (训练后期有震荡，请优先用 best/)
- 窗口最高成功率约 85%
