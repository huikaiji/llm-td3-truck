#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改日期：2026年10月27日
TD3 在线训练主节点 —— 从零学习版（无前馈）
==========================================
新增功能：
  1. Session 管理（版本号区分不同训练批次）
  2. 直道/弯道分类统计（曲率阈值 0.005）
  3. 多层次达标率（0.15m / 0.3m / 混合）
"""
import os
import time
import datetime
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node

from planner_msgs.msg import Trajectory
from veh_mpc_msgs.msg import VehicleMsg
from mpc_msgs.msg import Mpc

from td3_core import TD3Agent
from vtd_reset import VtdResetManager, ResetConfig
from rl_filters import MedianFilter, LowPassFilter
from llm_supervisor import LLMSupervisor


class MOTD3FromScratchNode(Node):
    def __init__(self):
        super().__init__("mo_td3_from_scratch")
        self._node_start_time = time.time()
        self.eval_mode = os.environ.get("TD3_EVAL_MODE", "0") == "1"
        self.model_dir = os.environ.get("TD3_MODEL_DIR",
            "/home/zdjs/rl/src1.4/mode_fixed_v1")

        # 路径
        self.save_path = f"{self.model_dir}/mo_actor_online.pt"
        self.ckpt_path = f"{self.model_dir}/td3_checkpoint.pt"
        self.best_model_path = f"{self.model_dir}/mo_actor_best.pt"
        self.best_ckpt_path = f"{self.model_dir}/best_checkpoint.pt"
        self.best_rate_file = f"{self.model_dir}/best_rate.txt"
        self.stats_file = f"{self.model_dir}/training_stats.csv"
        self.session_file = f"{self.model_dir}/session_version.txt"
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self.reset_reason = "未知"

        # Session 管理
        if self.eval_mode:
            self.stats_file = self.stats_file.replace(".csv", "_eval.csv")
        self.session_version = "eval" if self.eval_mode else self._init_session()

        # 读取历史最优
        if os.path.exists(self.best_rate_file):
            with open(self.best_rate_file, 'r') as f:
                self.best_ok_rate = float(f.read().strip()) / 100.0
            self.get_logger().info(f"♻️ 历史最优达标率: {self.best_ok_rate*100:.1f}%")
        else:
            self.best_ok_rate = 0.0

        # TD3 智能体
        self.agent = TD3Agent(state_dim=9, action_dim=1,
                              seed=int(os.environ.get("TD3_SEED", "0")),
                              training_enabled=not self.eval_mode)

        loaded = False
        if self.eval_mode:
            actor_path = os.environ.get("TD3_EVAL_ACTOR")
            if not actor_path or not self.agent.load_actor(actor_path):
                raise RuntimeError("评估必须指定并成功加载 TD3_EVAL_ACTOR")
            loaded = True

        # 1. 优先加载完整 ckpt，失败必须 raise
        if not loaded and os.path.exists(self.ckpt_path):
            if self.agent.load_checkpoint(self.ckpt_path):
                self.get_logger().info(
                    f"♻️ [完整状态续训] train_step={self.agent.train_step}, "
                    f"buffer={len(self.agent.buffer)}")
                loaded = True
            else:
                self.get_logger().error(
                    f"❌ ckpt 加载失败: {self.ckpt_path}，拒绝启动，避免随机初始化覆盖好 ckpt")
                raise RuntimeError("checkpoint load failed")

        # Actor 权重用于冻结评估；仅有 Actor 不属于完整续训。
        if not loaded and os.path.exists(self.save_path):
            raise RuntimeError("只有 Actor 文件，不能恢复训练；请恢复完整 checkpoint 或使用新目录")

        # 3. 都没有，随机初始化
        if not loaded:
            self.get_logger().warn("🎲 全随机初始化（首次训练或 ckpt/actor 均不存在）")

        # 滤波 & 常量
        self.yawrate_filter = MedianFilter(window_size=5)
        self.lpf_steer = LowPassFilter(cutoff_freq=2.5)
        self.steer_offset = 0
        self.max_steer_deg = 30
        self.max_steer_rate = 0.2
        self.traj_ds = 0.5
        self.preview_times = [0.0, 1.0, 2.0]

        # ===== LLM 监督层（大模型训练教练）=====
        self.llm = LLMSupervisor(
            model_dir=self.model_dir,
            enabled=os.environ.get("LLM_SUPERVISE", "1") != "0",
            interval_steps=int(os.environ.get("LLM_INTERVAL", "2000")),
            apply_changes=not self.eval_mode,
        )
        self.llm_noise_scale = 1.0          # 大模型下发的探索噪声缩放
        self._w_abs_ey = []                 # 窗口内 |e_y|
        self._w_dsteer = []                 # 窗口内 |Δsteer|
        self._w_total = 0
        self._w_curve = 0
        self._w_runaway = 0
        self._w_reasons = deque(maxlen=5)
        self.get_logger().info(
            f"🤖 LLM 监督层已启用 | backend={self.llm.backend} | "
            f"interval={self.llm.interval_steps}步 | "
            f"apply={'否(评估冻结)' if self.eval_mode else '是'}")

        # MPC 风格滤波状态
        self.last_ey = 0.0
        self.filter_ey = 0.0
        self.ey_filter_alpha = 0.1
        self.yawrate_flag = False
        self._vx_mem = 0.1

        # 上一拍
        self.prev_state = None
        self.prev_action = None
        self.prev_final_steer = None
        self.prev_prev_final_steer = None

        # ⭐ 精细化统计
        self.episode_step = 0
        self._ep_straight_ok_015 = 0
        self._ep_straight_total = 0
        self._ep_curve_ok_030 = 0
        self._ep_curve_total = 0
        self._ep_all_ok_015 = 0
        self._ep_all_ok_030 = 0
        self._ep_all_total = 0
        self._ep_ey_list = []
        self._ep_steer_list = []
        self._ep_reward_list = []
        self.CURVE_THRESH = 0.001
        self._last_episode_max_step = 0 

        # 数据缓存
        self.veh_data = None
        self.traj_data = None
        self.topic_timeout_sec = 2.0
        self._last_veh_time = 0.0
        self._last_traj_time = 0.0
        self._veh_ok = True
        self._traj_ok = True
        self._last_check_time = 0.0
        self._check_interval = 1.0

        # 自动重置
        self.auto_reset_enabled = True
        self._runaway_warned = False

        # VTD 重置管理器
        self.reset_cfg = ResetConfig(
            ey_thresh=3.0, epsi_thresh=0.6, yawrate_thresh=None,
            speed_thresh=None, stuck_v_thresh=0.05, stuck_frames=300,
            max_episode_steps=0, warmup_frames=200, max_retry=3,
        )
        self.reset_mgr = VtdResetManager(
            config=self.reset_cfg,
            on_reset_done=self._on_reset_done,
            on_reset_start=self._on_reset_start,
            logger=self.get_logger(),
        )

        # ROS
        qos = rclpy.qos.QoSProfile(depth=1)
        self.create_subscription(VehicleMsg, "/veh_R2A/mpc", self.veh_cb, qos)
        self.create_subscription(Trajectory, "/planner/trajectory", self.traj_cb, qos)
        self.pub_mpc = self.create_publisher(Mpc, "mpc_cmd", qos)
        self.create_timer(0.01, self.training_loop)

        self.get_logger().info(f"🚀 Session {self.session_version} 启动")

    def _init_session(self):
        """Session 版本管理"""
        current_time = datetime.datetime.now()
        version = 1
        
        if os.path.exists(self.session_file):
            try:
                with open(self.session_file, 'r') as f:
                    content = f.read().strip()
                    if content.startswith('v'):
                        version = int(content[1:])
            except Exception:
                pass
        
        if os.path.exists(self.stats_file):
            try:
                import pandas as pd
                df = pd.read_csv(self.stats_file)
                if len(df) > 0 and 'Time' in df.columns:
                    last_time_str = df.iloc[-1]['Time']
                    last_time = datetime.datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")
                    time_gap = (current_time - last_time).total_seconds()
                    
                    if time_gap < 600:
                        self.get_logger().info(f"♻️ 续训（距上次 {time_gap/60:.1f} 分钟）")
                    else:
                        version += 1
                        self.get_logger().info(f"🆕 新批次（距上次 {time_gap/3600:.1f} 小时）")
            except Exception as e:
                self.get_logger().warn(f"Session 检测失败: {e}")
                version += 1
        else:
            self.get_logger().info("🆕 首次训练")
        
        version_str = f"v{version}"
        with open(self.session_file, 'w') as f:
            f.write(version_str)
        return version_str

    def _get_adaptive_noise(self):
        """双层噪声衰减"""
        if self.agent.train_step < 50000:
            base_noise = 0.15
        elif self.agent.train_step < 200000:
            base_noise = 0.08
        else:
            base_noise = 0.03
        
        # ⭐ 改进：基于历史最远距离调整
        if self._last_episode_max_step < 50000:
            history_factor = 1.0   # 还没跑过半圈：保持探索
        elif self._last_episode_max_step < 100000:
            history_factor = 0.8   # 曾经跑过半圈：略微保守
        elif self._last_episode_max_step < 150000:
            history_factor = 0.6   # 曾经跑过大半圈：更保守
        else:
            history_factor = 0.5   # 曾经接近完整圈：高度保守
    
        # Episode 层（当前回合的微调）
        # 超过 10 万步后，噪声逐步降到 0.7
        if self.episode_step > 100000:
            progress = min(1.0, (self.episode_step - 100000) / 100000)
            current_factor = max(0.7, 1.0 - progress * 0.3)
        else:
            current_factor = 1.0
                
        noise = max(0.05, 0.15 * (0.99995 ** self.agent.train_step))
        noise *= self.llm_noise_scale          # ⭐ 大模型下发的噪声缩放
        self.current_noise_std = noise
        return noise

    # ==================== LLM 监督层 ====================
    def _llm_accumulate(self, ey, final_steer, is_curve):
        """累积一个窗口的统计量，供大模型诊断。"""
        self._w_abs_ey.append(abs(ey))
        if self.prev_final_steer is not None:
            self._w_dsteer.append(abs(final_steer - self.prev_final_steer))
        self._w_total += 1
        if is_curve:
            self._w_curve += 1

    def _llm_summary(self):
        step = self.agent.train_step
        if self.eval_mode:
            # 评估模式下 train_step 恒为 0，阶段应据“策略成熟度”判定
            stage = "late"
        else:
            stage = "early" if step < 300_000 else ("mid" if step < 1_000_000 else "late")
        return LLMSupervisor.make_summary(
            stage=stage,
            train_step=step if not self.eval_mode else self.episode_step,
            episode=self.reset_mgr.episode,
            window_steps=self._w_total,
            mean_abs_ey=float(np.mean(self._w_abs_ey)) if self._w_abs_ey else 0.0,
            max_abs_ey=float(np.max(self._w_abs_ey)) if self._w_abs_ey else 0.0,
            curve_ratio=(self._w_curve / self._w_total) if self._w_total else 0.0,
            steer_jerk_rms=float(np.sqrt(np.mean(np.square(self._w_dsteer))))
                            if self._w_dsteer else 0.0,
            runaway=self._w_runaway,
            reasons=list(self._w_reasons),
            w_now=self.agent.reward_weights,
            noise_now=self.current_noise_std if hasattr(self, "current_noise_std") else 0.15,
        )

    def _llm_tick(self):
        """到窗口边界就提交诊断，并回收上一个窗口的决策。"""
        # 1. 收回决策
        dec = self.llm.poll()
        if dec is not None:
            w_old = self.agent.reward_weights
            w_new = dec["weights"]
            if dec["applied"]:
                self.agent.reward_weights = w_new
                self.llm_noise_scale = dec["noise_scale"]
                self.max_steer_rate = dec["max_steer_rate_deg"]
            s = dec.get("_summary", {})
            self.get_logger().info(
                f'🤖 [LLM] step={dec["train_step"]} | {dec["backend"]} | '
                f'{dec["latency_ms"]:.0f}ms | 置信度 {dec["confidence"]:.2f}\n'
                f'   窗口: 平均|ey|={s.get("mean_abs_ey_m", 0):.3f}m '
                f'最大={s.get("max_abs_ey_m", 0):.2f}m '
                f'弯道占比={s.get("curve_ratio", 0):.0%} '
                f'转角抖动={s.get("steer_jerk_rms_deg", 0):.3f}° '
                f'重置={s.get("runaway_in_window", 0)}次\n'
                f'   诊断: {dec["diagnosis"]}\n'
                f'   权重: err {w_new[0]:.2f}/smh {w_new[1]:.2f}/ovs {w_new[2]:.2f} '
                f'(原 {w_old[0]:.2f}/{w_old[1]:.2f}/{w_old[2]:.2f})'
                f'  噪声×{dec["noise_scale"]:.2f}  速率 {dec["max_steer_rate_deg"]:.2f}°/拍\n'
                f'   动作: {" | ".join(dec["actions"])}')

        # 2. 提交新窗口
        if self._w_total >= self.llm.interval_steps and self.llm.submit(
                self._llm_summary(), self.agent.train_step, self.reset_mgr.episode):
            self._w_abs_ey.clear()
            self._w_dsteer.clear()
            self._w_total = 0
            self._w_curve = 0
            self._w_runaway = 0

    def veh_cb(self, msg):
        self.veh_data = msg
        self._last_veh_time = time.time()

    def traj_cb(self, msg):
        self.traj_data = msg
        self._last_traj_time = time.time()

    def _on_reset_start(self, reason):
        try:
            msg = Mpc()
            msg.steering_angle_rqst = 0.0
            self.pub_mpc.publish(msg)
        except Exception:
            pass
        self.veh_data = None
        self.traj_data = None

    def _on_reset_done(self, episode):
        """⭐ 统计写入"""
        if self.reset_reason != "未知":
            self._w_reasons.append(self.reset_reason)
        if self._ep_all_total > 0:
            # ========== 计算各类达标率 ==========
            straight_rate = (self._ep_straight_ok_015 / self._ep_straight_total * 100 
                            if self._ep_straight_total > 0 else 0.0)
            curve_rate = (self._ep_curve_ok_030 / self._ep_curve_total * 100 
                        if self._ep_curve_total > 0 else 0.0)
            all_015_rate = self._ep_all_ok_015 / self._ep_all_total * 100
            all_030_rate = self._ep_all_ok_030 / self._ep_all_total * 100
            
            # ⭐ 混合评分：直道按 0.15m + 弯道按 0.3m
            mixed_ok = self._ep_straight_ok_015 + self._ep_curve_ok_030
            mixed_total = self._ep_straight_total + self._ep_curve_total
            mixed_rate = mixed_ok / mixed_total * 100 if mixed_total > 0 else 0.0
            
            # ========== 其他统计 ==========
            avg_ey = np.mean(np.abs(self._ep_ey_list)) if self._ep_ey_list else 0.0
            max_ey = np.max(np.abs(self._ep_ey_list)) if self._ep_ey_list else 0.0
            avg_steer = np.mean(np.abs(self._ep_steer_list)) if self._ep_steer_list else 0.0
            avg_reward = np.mean(self._ep_reward_list) if self._ep_reward_list else 0.0
            
            noise_std = self._get_adaptive_noise()
            
            # ========== 写入 CSV ==========
            import csv
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            file_exists = os.path.isfile(self.stats_file)
            
            with open(self.stats_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        'Session', 'Time', 'Episode', 'Steps', 'Reason',
                        'Straight_015(%)', 'Curve_030(%)', 'Mixed(%)',
                        'All_015(%)', 'All_030(%)', 'Avg_ey(m)', 'Max_ey(m)',
                        'Avg_Steer(deg)', 'Avg_Reward', 'Total_Steps',
                        'Buffer_Size', 'Noise_Std',
                    ])
                
                writer.writerow([
                    self.session_version, current_time, episode - 1,
                    self.episode_step, self.reset_reason,
                    f"{straight_rate:.1f}", f"{curve_rate:.1f}", f"{mixed_rate:.1f}",
                    f"{all_015_rate:.1f}", f"{all_030_rate:.1f}",
                    f"{avg_ey:.3f}", f"{max_ey:.3f}", f"{avg_steer:.2f}",
                    f"{avg_reward:.2f}", self.agent.train_step,
                    len(self.agent.buffer), f"{noise_std:.4f}",
                ])
            
            self.get_logger().info(
                f'📈 Ep {episode-1} | 步数:{self.episode_step} | {self.reset_reason}\n'
                f'   直道:{straight_rate:.1f}% 弯道:{curve_rate:.1f}% 混合:{mixed_rate:.1f}%\n'
                f'   🤖 LLM 累计决策 {self.llm.n_calls} 次（兜底 {self.llm.n_fallback} 次）'
            )
            
                        # 门槛保留 30000 步（如果你想降到 2.5 万，改成 25000 即可）
            MIN_EPISODE_STEPS = 30000  
            current_best_rate_pct = self.best_ok_rate * 100.0
            
            if (not self.eval_mode and self.episode_step >= MIN_EPISODE_STEPS
                    and mixed_rate > current_best_rate_pct):
                # ✅ 条件都满足：保存新的最优模型
                self.best_ok_rate = mixed_rate / 100.0
                
                # ⭐ 1. 保存 Actor（用于测试）
                self.agent.save_actor(self.best_model_path)
                
                # ⭐ 2. 同步保存 Checkpoint（用于崩溃后原地复活）
                self.agent.save_checkpoint(self.best_ckpt_path)
                
                # 同步更新 best_rate.txt（存混合达标率的百分比）
                with open(self.best_rate_file, 'w') as f:
                    f.write(f"{mixed_rate:.1f}")
                
                # 记录详细元数据
                with open(self.best_rate_file.replace('.txt', '_meta.txt'), 'w') as f:
                    f.write(f"Episode: {episode-1}\n")
                    f.write(f"Episode_Steps: {self.episode_step}\n")
                    f.write(f"Total_Steps: {self.agent.train_step}\n")
                    f.write(f"Mixed_Rate(直道@0.15m+弯道@0.3m): {mixed_rate:.1f}%\n")
                    f.write(f"  ├─ Straight_015%: {straight_rate:.1f}%\n")
                    f.write(f"  ├─ Curve_030%: {curve_rate:.1f}%\n")
                    f.write(f"Reason: {self.reset_reason}\n") # 加上了重置原因
                    f.write(f"Timestamp: {current_time}\n")
                
                self.get_logger().info(
                    f'🏆 保存训练候选模型（尚需冻结评估）(原因:{self.reset_reason})\n'
                    f'   ├─ 单局步数: {self.episode_step} ≥ {MIN_EPISODE_STEPS} ✓\n'
                    f'   └─ 混合评分: {mixed_rate:.1f}% > {current_best_rate_pct:.1f}% ✓\n'
                    f'   📊 直道:{straight_rate:.1f}% | 弯道:{curve_rate:.1f}%'
                )
            
            elif self.episode_step < MIN_EPISODE_STEPS and mixed_rate > current_best_rate_pct:
                # ⚠️ 混合评分足够优，但步数不足
                self.get_logger().info(
                    f'⚠️ 混合评分虽然高 ({mixed_rate:.1f}% > {current_best_rate_pct:.1f}%)\n'
                    f'   但单局只跑了 {self.episode_step} 步 < {MIN_EPISODE_STEPS} 步\n'
                    f'   → 不予保存（需要验证长期稳定性）'
                )

        if self.episode_step > self._last_episode_max_step:
            self._last_episode_max_step = self.episode_step
            self.get_logger().info(f'🚀 新纪录！本局跑了 {self.episode_step} 步')
        
        # 清零
        self.prev_state = None
        self.prev_action = None
        self.prev_final_steer = None
        self.prev_prev_final_steer = None
        self.last_ey = 0.0
        self.filter_ey = 0.0
        self._vx_mem = 0.1
        self.reset_reason = "未知"
        self.episode_step = 0
        self._ep_straight_ok_015 = 0
        self._ep_straight_total = 0
        self._ep_curve_ok_030 = 0
        self._ep_curve_total = 0
        self._ep_all_ok_015 = 0
        self._ep_all_ok_030 = 0
        self._ep_all_total = 0
        self._ep_ey_list = []
        self._ep_steer_list = []
        self._ep_reward_list = []

        if not self.eval_mode and episode % 5 == 0:
            self.agent.save_checkpoint(self.ckpt_path)
            self.agent.save_actor(self.save_path)
            self.get_logger().info(f'💾 已保存')

        self.get_logger().info(f'🚀 Episode {episode} 开始')

    def _has_data(self):
        return (self.veh_data is not None and self.traj_data is not None 
                and len(self.traj_data.trajectory_points) > 0)

    def _extract_state(self):
        if not self._has_data():
            return None
        total_points = len(self.traj_data.trajectory_points)
        if total_points == 0:
            return None

        v_raw = self.veh_data.vehicle_speed
        if v_raw > 0.1:
            self._vx_mem = v_raw
        v_mps = self._vx_mem

        filtered_yawrate = self.yawrate_filter.update(self.veh_data.yawrate)
        p_now = self.traj_data.trajectory_points[0]

        ey = -p_now.y
        d_ey = ey - self.filter_ey
        if abs(d_ey) > self.ey_filter_alpha:
            ey = self.filter_ey + (self.ey_filter_alpha if d_ey > 0 else -self.ey_filter_alpha)
        self.filter_ey = ey

        if self.yawrate_flag:
            epsi = -(p_now.yaw - filtered_yawrate * 0.5 / v_mps)
        else:
            epsi = -p_now.yaw

        del_ey = (ey - self.last_ey) / 0.1
        self.last_ey = ey
        del_epsi = filtered_yawrate - p_now.velocity * (-p_now.curvature)

        kappas = []
        for t in self.preview_times:
            idx = int(round(t * v_mps / self.traj_ds))
            idx = min(idx, total_points - 1)
            kappas.append(float(self.traj_data.trajectory_points[idx].curvature))

        current_curvature = kappas[0]

        KAPPA_SCALE = 0.01
        YAW_RATE_SCALE = 0.5
        state = np.array([
            ey / 2.0, del_ey / 2.0, epsi / np.pi, del_epsi / 2.0,
            v_mps / 30.0, filtered_yawrate / YAW_RATE_SCALE,
            kappas[0] / KAPPA_SCALE, kappas[1] / KAPPA_SCALE, kappas[2] / KAPPA_SCALE,
        ], dtype=np.float32)

        return state, ey, epsi, v_mps, filtered_yawrate, current_curvature

    def _compute_reward(self, ey, epsi, action):
        r_ey = -10.0 * (ey ** 2)
        r_epsi = -2.0 * (epsi ** 2)
        r_err = 1.0 + r_ey + r_epsi             # 去掉常数 1（P0-3）

        r_action = -0.5 * max(0.0, abs(action) - 0.7) ** 2   # P0-6 死区

        r_ovs = 0.0
        if self.prev_state is not None:
            prev_ey = self.prev_state[0] * 2.0
            delta_ey = abs(ey - prev_ey)
            if np.sign(ey) != np.sign(prev_ey) and abs(ey) > 0.05:
                r_ovs -= 5.0 * delta_ey             # 20 → 5（P2-4）
            else:
                r_ovs -= 0.5 * delta_ey             # 2 → 0.5

        return r_err + r_action, r_ovs              # 只返回两路，r_smh 挪到外层

    def _check_topics(self):
        now = time.time()
        if now - self._node_start_time < 3.0:
            return
        if now - self._last_check_time < self._check_interval:
            return
        self._last_check_time = now

        veh_ok = (self._last_veh_time > 0.0) and (now - self._last_veh_time < self.topic_timeout_sec)
        traj_ok = (self._last_traj_time > 0.0) and (now - self._last_traj_time < self.topic_timeout_sec)

        if veh_ok != self._veh_ok:
            self._veh_ok = veh_ok
            if veh_ok:
                self.get_logger().info('✅ [/veh_R2A/mpc] 恢复')
            else:
                self.get_logger().warn('❌ [/veh_R2A/mpc] 超时')

        if traj_ok != self._traj_ok:
            self._traj_ok = traj_ok
            if traj_ok:
                self.get_logger().info('✅ [/planner/trajectory] 恢复')
            else:
                self.get_logger().warn('❌ [/planner/trajectory] 超时')
                
                # 通信异常仅触发异常重置，不授予完赛奖励。
                if not self.reset_mgr.is_resetting() and not self.reset_mgr.is_warmup():
                    self.reset_reason = "轨迹话题超时"
                    self.get_logger().warn('   ↳ 触发重置')
                    self.reset_mgr.trigger("轨迹话题超时")
                    self.veh_data = None
                    self.traj_data = None

    def training_loop(self):
        self._check_topics()

        if self.reset_mgr.is_resetting():
            self.reset_mgr.update(time.time(), self._has_data())
            return

        self._llm_tick()

        if not self._has_data():
            return

        result = self._extract_state()
        if result is None:
            return
        curr_state, ey, epsi, v_mps, filtered_yawrate, current_curvature = result

        if self.auto_reset_enabled:
            is_ra, reason = self.reset_mgr.check_runaway(
                ey, epsi, v_mps, yawrate=filtered_yawrate, step=self.episode_step,
            )
            if is_ra:
                self.reset_reason = reason
                self._w_runaway += 1
                self._w_reasons.append(reason)

                if self.prev_state is not None and self.prev_action is not None:
                    self.agent.store(self.prev_state, self.prev_action,
                                     -50.0, 0.0, 0.0, curr_state, done=True)
                self.reset_mgr.trigger(reason)
                self.reset_mgr.update(time.time(), False)
                return
        else:
            if abs(ey) > self.reset_cfg.ey_thresh:
                if not self._runaway_warned:
                    self.get_logger().warn(f'🚨 跑飞 |ey|={abs(ey):.2f}m')
                    self._runaway_warned = True
                self.prev_state = None
                self.prev_action = None
                self.prev_final_steer = None
                return
            self._runaway_warned = False

        # ⭐ 曲率感知统计（仅6行）
        is_curve = abs(current_curvature) > self.CURVE_THRESH
        self._ep_all_total += 1
        
        if is_curve:
            self._ep_curve_total += 1
            if abs(ey) < 0.3:
                self._ep_curve_ok_030 += 1
        else:
            self._ep_straight_total += 1
            if abs(ey) < 0.15:
                self._ep_straight_ok_015 += 1
        
        if abs(ey) < 0.15:
            self._ep_all_ok_015 += 1
        if abs(ey) < 0.3:
            self._ep_all_ok_030 += 1

        if self.reset_mgr.is_warmup():
            self.reset_mgr.consume_warmup()
            self.episode_step += 1
            msg = Mpc()
            msg.steering_angle_rqst = 0.0
            self.pub_mpc.publish(msg)
            self.prev_state = None
            self.prev_action = None
            self.prev_final_steer = 0.0
            return

        noise_std = self._get_adaptive_noise()
        rl_action = self.agent.select_action(curr_state, add_noise=True, noise_std=noise_std)

        raw_steer = rl_action * self.max_steer_deg

        
        if self.prev_final_steer is not None:
            d = float(np.clip(raw_steer - self.prev_final_steer,
                              -self.max_steer_rate, self.max_steer_rate))
            final_steer = self.prev_final_steer + d
        else:
            final_steer = raw_steer

        if self.prev_state is not None and self.prev_action is not None:
            r_err, r_ovs = self._compute_reward(ey, epsi, self.prev_action)
            # r_smh 用"上上拍 → 上一拍"的实际执行角差分，时间对齐（P0-6）
            if self.prev_prev_final_steer is not None:
                d_steer = self.prev_final_steer - self.prev_prev_final_steer
                r_smh_prev = -2.0 * d_steer ** 2         # 系数 20 → 2
            else:
                r_smh_prev = 0.0

            self.agent.store(self.prev_state, self.prev_action,
                             r_err, r_smh_prev, r_ovs, curr_state, done=False)

            self._ep_ey_list.append(ey)
            self._ep_steer_list.append(final_steer)
            self._ep_reward_list.append(r_err + r_smh_prev + r_ovs)

        self.agent.update(current_curvature, v_mps)

        self._llm_accumulate(ey, final_steer, is_curve)

        if self.agent.train_step % 100 == 0 and self.agent.train_step > 0:
            print(f"📊 Ep{self.reset_mgr.episode} | Step:{self.agent.train_step} | "
                  f"e_y:{ey:5.2f}m | Steer:{final_steer:6.2f}°")

        msg = Mpc()
        msg.steering_angle_rqst = float(final_steer + self.steer_offset)
        self.pub_mpc.publish(msg)

        self.prev_state = curr_state
        self.prev_prev_final_steer = self.prev_final_steer
        self.prev_action = rl_action
        self.prev_final_steer = final_steer
        self.episode_step += 1


def main():
    rclpy.init()
    node = MOTD3FromScratchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()