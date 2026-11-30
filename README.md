# llm-td3-truck
强化学习做辅助驾驶横向控制，增加大模型训练
本项目是《大模型实训》结课作业的完整实现，包含仿真环境（ROS 2 + VTD）中的横向控制策略、
多目标 TD3 算法核心、以及一个把大语言模型接入训练闭环的监督层。
核心思路
强化学习做横向控制的瓶颈不在算法，而在奖励设计：跟踪精度、转向平滑、超调抑制三者互相冲突，
标量化权重只能靠人工试错，且直道与弯道的最优权重不同。本项目让大模型承担"训练教练"：
窗口统计(2000 步) → 大模型诊断 → 偏好权重 / 噪声缩放 / 速率约束 → 在线注入 TD3 → 策略更新
大模型不产生转向指令，只产生"如何训练"的决策。100 Hz 实时回路完全由确定性网络承担，
大模型的延迟与不确定性被限制在 20 s 级的监督周期内。
目录结构
src/control/td3_core.py                多目标 TD3（Actor、三组双 Critic、经验回放、断点续训）
src/control/llm_supervisor.py          大模型监督层（提示词、输出校验、三级降级、决策日志）
src/control/td3_train_node.py          ROS 2 训练节点（100 Hz 控制回路 + 监督层注入）
src/control/vtd_reset.py               VTD 场景复位管理（跑飞检测、复位握手）
src/control/rl_filters.py              中值滤波与一阶低通滤波
src/analyse/llm_replay_experiment.py   基于历史检查点的大模型诊断回放实验
src/analyse/make_report_figs.py        训练曲线 / 评估 / 权重轨迹绘图
src/analyse/make_arch_fig.py           系统架构图
src/analyse/analyze_training.py        训练统计的批量分析
src/analyse/fix_llm_csv.py             决策日志字段回填工具
src/msgs/                              训练节点依赖的 3 个 ROS 2 消息包
run_llm_node.sh                        启动脚本（含链路体检）
config/llm_cache.jsonl                 大模型决策缓存（离线复现）
config/llm_replay.jsonl                回放实验的 7 个检查点诊断记录
logs/                                  决策日志示例（llm_trace_*.jsonl、llm_decisions_*.csv）
figs/                                  报告插图
大模型实训报告.docx                      课程报告全文
说明：本项目只开源强化学习算法、大模型监督层与实验分析部分。参考轨迹由内部规划器
（planner_node，未开源）提供，仿真场景为 VTD 工程文件（未开源）；src/msgs/ 仅保留
训练节点直接引用的 planner_msgs、veh_mpc_msgs、mpc_msgs 三个消息包，
用于说明数据接口。模型权重（*.pt）体积较大，未纳入版本管理。
环境
- ROS 2 Jazzy + VTD（TruckSim 牵引车-半挂车模型）
- Python 3.12，PyTorch 2.x
- 依赖：rclpy、torch、numpy、pandas、matplotlib
