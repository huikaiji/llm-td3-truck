#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VTD 重置模块
=============
职责：
  1. scpGenerator 通信（SCP 协议）
  2. VtdResetManager 状态机：Stop → Start → 等待数据 → 完成
  3. check_runaway：按阈值判定是否"跑飞"

依赖：仅 os / subprocess / time，无 ROS、无 torch
"""
import os
import subprocess
import time


# ---------------- SCP 配置 ----------------
VTD_SCP_HOST = 'localhost'
VTD_SCP_PORT = 48179
VTD_SCP_TIMEOUT = 5.0
VTD_RESET_WAIT = 15.0
RESET_STOP_HOLD = 0.5           # Stop 之后 Hold 多久再 Start

# ⭐ 已验证可行的 scpGenerator 路径，直接写死
SCPGEN = '/home/zdjs/VIRES/VTD.2025.2/Runtime/Tools/ScpGenerator/scpGenerator'


# ---------------- SCP 发送函数 ----------------
# ---------------- SCP 发送函数 ----------------
def send_scp_command(xml_command,
                     host=VTD_SCP_HOST,
                     port=VTD_SCP_PORT,
                     timeout=VTD_SCP_TIMEOUT,
                     verbose=True):
    """通过 scpGenerator 发送一条 SCP 命令（绝对静音版）。"""
    cmd = [SCPGEN, '-w', '-p', str(port), '-S', host, '-i', xml_command]
    
    env = os.environ.copy()
    try:
        # ⭐ 核心修改：强制把 stdout 和 stderr 丢进黑洞，彻底封杀 VTD 的废话！
        # ⭐ 并且不再检查 returncode，因为 VTD 成功时也会返回 1。
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, 
                       timeout=timeout, env=env)
        return True
    except subprocess.TimeoutExpired:
        print(f'[VTD SCP Error] 超时(>{timeout}s): {xml_command}')
        return False
    except Exception as e:
        print(f'[VTD SCP Error] 调用失败: {e}')
        return False
    
# ---------------- 配置 ----------------
class ResetConfig:
    """所有重置相关阈值集中在这里，方便统一调参。"""

    def __init__(self,
                 auto_reset_enabled=True,   # ⭐ 自动重置总开关
                 ey_thresh=3.0,
                 epsi_thresh=None,
                 yawrate_thresh=None,
                 speed_thresh=None,
                 stuck_v_thresh=0.05,
                 stuck_frames=300,
                 max_episode_steps=0,
                 warmup_frames=5,
                 max_retry=3,
                 ):
        self.auto_reset_enabled = auto_reset_enabled
        self.ey_thresh = ey_thresh
        self.epsi_thresh = epsi_thresh
        self.yawrate_thresh = yawrate_thresh
        self.speed_thresh = speed_thresh
        self.stuck_v_thresh = stuck_v_thresh
        self.stuck_frames = stuck_frames
        self.max_episode_steps = max_episode_steps
        self.warmup_frames = warmup_frames
        self.max_retry = max_retry


# ---------------- 状态机 ----------------
class VtdResetManager:
    """
    VTD 重置状态机。

    主节点使用方式：
        if mgr.is_resetting():
            mgr.update(now, has_data)
        else:
            is_ra, reason = mgr.check_runaway(ey, epsi, v, yawrate, step)
            if is_ra:
                mgr.trigger(reason)

    状态流转：
        running --trigger--> stopping --0.5s--> waiting_data --data--> running
    """

    RUNNING = 'running'
    STOPPING = 'stopping'
    WAITING = 'waiting_data'

    def __init__(self, config: ResetConfig, on_reset_done=None,
                 on_reset_start=None, logger=None):
        self.cfg = config
        self.on_reset_done = on_reset_done
        self.on_reset_start = on_reset_start
        self.logger = logger

        self._state = self.RUNNING
        self._t0 = 0.0
        self._retry = 0
        self._stuck_counter = 0
        self._warmup_left = 0
        self._episode = 0

    # ---------- 查询 ----------
    def is_resetting(self):
        return self._state != self.RUNNING

    def is_warmup(self):
        return self._warmup_left > 0

    @property
    def episode(self):
        return self._episode

    # ---------- 判据 ----------
    def check_runaway(self, ey, epsi, v, yawrate=None, step=0):
        """返回 (is_runaway, reason)。判据全部由 cfg 控制。"""
        # ⭐ 自动重置关闭时，永远不触发
        if not self.cfg.auto_reset_enabled:
            return False, ''

        if abs(ey) > self.cfg.ey_thresh:
            return True, f'|ey|={abs(ey):.2f} > {self.cfg.ey_thresh}'

        if self.cfg.epsi_thresh is not None and abs(epsi) > self.cfg.epsi_thresh:
            return True, f'|epsi|={abs(epsi):.2f} > {self.cfg.epsi_thresh}'

        if (self.cfg.yawrate_thresh is not None and yawrate is not None
                and abs(yawrate) > self.cfg.yawrate_thresh):
            return True, f'|yawrate|={abs(yawrate):.2f}'

        if self.cfg.speed_thresh is not None and v > self.cfg.speed_thresh:
            return True, f'v={v:.1f} > {self.cfg.speed_thresh}'

        if v < self.cfg.stuck_v_thresh:
            self._stuck_counter += 1
            if self._stuck_counter > self.cfg.stuck_frames:
                return True, f'stuck {self._stuck_counter}帧'
        else:
            self._stuck_counter = 0

        if self.cfg.max_episode_steps > 0 and step >= self.cfg.max_episode_steps:
            return True, f'timeout {step}'

        return False, ''

    # ---------- 状态机 ----------
    def trigger(self, reason):
        """外部触发一次重置。"""
        if self._state != self.RUNNING:
            return
        self._log('warn', f'🚨 [跑飞重置] episode={self._episode} | 原因: {reason}')

        if self.on_reset_start:
            try:
                self.on_reset_start(reason)
            except Exception as e:
                self._log('error', f'on_reset_start 回调异常: {e}')

        self._log('info', '   ↳ 发送 VTD Stop 指令...')
        send_scp_command('<SimCtrl><Stop/></SimCtrl>',
                         host=VTD_SCP_HOST, port=VTD_SCP_PORT,
                         timeout=VTD_SCP_TIMEOUT,
                         verbose=False)  # ⭐ 改为 False

        self._state = self.STOPPING
        self._t0 = time.time()
        self._retry = 0

    def update(self, now, has_data):
        """主节点每周期调用，推进状态机。"""
        if self._state == self.STOPPING:
            if now - self._t0 > RESET_STOP_HOLD:
                self._log('info', '   ↳ 发送 VTD Start 指令...')
                send_scp_command('<SimCtrl><Start/></SimCtrl>',
                                 host=VTD_SCP_HOST, port=VTD_SCP_PORT,
                                 timeout=VTD_SCP_TIMEOUT,
                                 verbose=False)  # ⭐ 改为 False
                self._state = self.WAITING
                self._t0 = now
            return

        if self._state == self.WAITING:
            if has_data:
                self._log('info', '   ✅ VTD 数据已恢复，重置完成！')
                self._finish()
                return

            if now - self._t0 > VTD_RESET_WAIT:
                self._retry += 1
                if self._retry >= self.cfg.max_retry:
                    self._log('error', f'   ❌ 重置重试 {self._retry} 次仍失败，强制继续')
                    self._finish()
                else:
                    self._log('warn', f'   ⚠ 等待数据超时，重试 ({self._retry}/{self.cfg.max_retry})...')
                    send_scp_command('<SimCtrl><Stop/></SimCtrl>',
                                     host=VTD_SCP_HOST, port=VTD_SCP_PORT,
                                     timeout=VTD_SCP_TIMEOUT,
                                     verbose=False)  # ⭐ 改为 False
                    self._state = self.STOPPING
                    self._t0 = now

    def _finish(self):
        """重置完成，回到 running 并进入暖机。"""
        self._state = self.RUNNING
        self._t0 = 0.0
        self._retry = 0
        self._stuck_counter = 0
        self._warmup_left = self.cfg.warmup_frames
        self._episode += 1

        if self.on_reset_done:
            try:
                self.on_reset_done(self._episode)
            except Exception as e:
                self._log('error', f'on_reset_done 回调异常: {e}')

    def consume_warmup(self):
        """主节点每周期调一次；返回 True 表示仍处于暖机中。"""
        if self._warmup_left > 0:
            self._warmup_left -= 1
            return True
        return False

    def _log(self, level, msg):
        if self.logger is None:
            print(msg)
            return
        # ⭐ 避坑 ROS 2 Jazzy 的 Logger severity 崩溃 Bug
        # 不论传入的是 warn 还是 error，统一用 info 打印，避免底层频繁切换级别导致 ValueError
        prefix = f"[{level.upper()}] "
        self.logger.info(prefix + msg)