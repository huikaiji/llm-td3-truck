#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD3 算法核心（多目标：err / smh / ovs）
=====================================
状态 9 维: [ey, del_ey, epsi, del_epsi, vx, yaw_rate, κ@0s, κ@1s, κ@2s]
"""
import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class Actor(nn.Module):
    def __init__(self, state_dim=9, action_dim=1, hidden=(256, 128)):    # ⭐ 8→9
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    def __init__(self, state_dim=9, action_dim=1, hidden=(256, 128)):   # ⭐ 8→9
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], 1)

    def forward(self, s, a):
        x = torch.cat([s, a], dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r_err, r_smh, r_ovs, s_next, done):
        self.buf.append((np.array(s, dtype=np.float32, copy=True),
                         a, r_err, r_smh, r_ovs,
                         np.array(s_next, dtype=np.float32, copy=True), done))

    def sample(self, batch_size, recent_limit=200000):
        n = len(self.buf)
        if n == 0:
            return []
        data = list(self.buf)[-recent_limit:] if n > recent_limit else list(self.buf)
        k = min(batch_size, len(data))
        return random.sample(data, k)

    def __len__(self):
        return len(self.buf)


class TD3Agent:
    def __init__(self,
                 state_dim=9,                    # ⭐ 8→9
                 action_dim=1,
                 device=None,
                 lr_actor=1e-4,   # ⭐ 降低学习率，微调
                 lr_critic=2e-4,   # ⭐ 降低学习率，微调
                 gamma=0.99,
                 tau=0.005,
                 policy_noise=0.2,
                 noise_clip=0.5,
                 policy_freq=2,
                 batch_size=128,
                 buffer_capacity=200000,
                 hidden=(256, 128),
                 reward_weights=(0.5, 0.3, 0.2),
                 seed=0,
                 training_enabled=True,
                 ):
        # 在网络初始化、CUDA 上下文建立前设置随机性。
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        weights = np.asarray(reward_weights, dtype=np.float64)
        if (weights.shape != (3,) or not np.isfinite(weights).all()
                or (weights < 0).any() or weights.sum() <= 0):
            raise ValueError("reward_weights 必须为三个有限非负数，且总和大于零")
        self.reward_weights = tuple((weights / weights.sum()).tolist())
        self.training_enabled = bool(training_enabled)
        self.checkpoint_config = dict(
            state_dim=state_dim, action_dim=action_dim, hidden=tuple(hidden),
            gamma=gamma, tau=tau, policy_noise=policy_noise,
            noise_clip=noise_clip, policy_freq=policy_freq,
            batch_size=batch_size, reward_weights=self.reward_weights,
            objective="fixed_weights_shared_target_v1")
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.batch_size = batch_size

        self.actor = Actor(state_dim, action_dim, hidden).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, hidden).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        def _make_critics():
            c1 = Critic(state_dim, action_dim, hidden).to(self.device)
            c2 = Critic(state_dim, action_dim, hidden).to(self.device)
            c1t = Critic(state_dim, action_dim, hidden).to(self.device)
            c2t = Critic(state_dim, action_dim, hidden).to(self.device)
            c1t.load_state_dict(c1.state_dict())
            c2t.load_state_dict(c2.state_dict())
            return c1, c2, c1t, c2t

        (self.c_err_1, self.c_err_2,
         self.c_err_1_t, self.c_err_2_t) = _make_critics()
        (self.c_smh_1, self.c_smh_2,
         self.c_smh_1_t, self.c_smh_2_t) = _make_critics()
        (self.c_ovs_1, self.c_ovs_2,
         self.c_ovs_1_t, self.c_ovs_2_t) = _make_critics()

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = optim.Adam(
            list(self.c_err_1.parameters()) + list(self.c_err_2.parameters()) +
            list(self.c_smh_1.parameters()) + list(self.c_smh_2.parameters()) +
            list(self.c_ovs_1.parameters()) + list(self.c_ovs_2.parameters()),
            lr=lr_critic,
        )

        self.buffer = ReplayBuffer(buffer_capacity)
        self.train_step = 0

    def select_action(self, state, add_noise=False, noise_std=0.002):
        s = torch.FloatTensor(np.asarray(state, dtype=np.float32)) \
                  .unsqueeze(0).to(self.device)
        self.actor.eval()
        with torch.no_grad():
            a = self.actor(s).item()
        self.actor.train()
        if self.training_enabled and add_noise:
            a += np.random.normal(0, noise_std)
        return float(np.clip(a, -1.0, 1.0))

    def store(self, s, a, r_err, r_smh, r_ovs, s_next, done=False):
        if self.training_enabled:
            self.buffer.push(s, a, r_err, r_smh, r_ovs, s_next, done)

    def can_update(self):
        return len(self.buffer) >= self.batch_size

    def update(self, current_curvature, vx):
        if not self.training_enabled or not self.can_update():
            return False

        batch = self.buffer.sample(self.batch_size)
        if len(batch) == 0:
            return False

        s = torch.FloatTensor(np.array([x[0] for x in batch])).to(self.device)
        a = torch.FloatTensor(np.array([x[1] for x in batch])).unsqueeze(1).to(self.device)
        r_err = torch.FloatTensor(np.array([x[2] for x in batch])).unsqueeze(1).to(self.device)
        r_smh = torch.FloatTensor(np.array([x[3] for x in batch])).unsqueeze(1).to(self.device)
        r_ovs = torch.FloatTensor(np.array([x[4] for x in batch])).unsqueeze(1).to(self.device)
        s_n  = torch.FloatTensor(np.array([x[5] for x in batch])).to(self.device)
        done = torch.FloatTensor(np.array([x[6] for x in batch], dtype=np.float32)).unsqueeze(1).to(self.device)
        #print(f"[TD3] batch done 比例: {done.mean().item():.4f}")

        # 权重与当前在线路段无关；保留 update 参数以兼容原节点。
        w_err, w_smh, w_ovs = self.reward_weights

        with torch.no_grad():
            noise = (torch.randn_like(a) * self.policy_noise) \
                .clamp(-self.noise_clip, self.noise_clip)
            next_a = (self.actor_target(s_n) + noise).clamp(-1.0, 1.0)

            q1 = [self.c_err_1_t(s_n, next_a),
                  self.c_smh_1_t(s_n, next_a), self.c_ovs_1_t(s_n, next_a)]
            q2 = [self.c_err_2_t(s_n, next_a),
                  self.c_smh_2_t(s_n, next_a), self.c_ovs_2_t(s_n, next_a)]
            total1 = sum(w * q for w, q in zip(self.reward_weights, q1))
            total2 = sum(w * q for w, q in zip(self.reward_weights, q2))
            # 每条样本按总 Q 选择分支，各分量使用同一个分支。
            pick1 = total1 <= total2
            targets = [r + self.gamma * (1.0 - done) * torch.where(pick1, x, y)
                       for r, x, y in zip((r_err, r_smh, r_ovs), q1, q2)]
            tq_err, tq_smh, tq_ovs = targets

        loss_err = nn.MSELoss()(self.c_err_1(s, a), tq_err) + \
                   nn.MSELoss()(self.c_err_2(s, a), tq_err)
        loss_smh = nn.MSELoss()(self.c_smh_1(s, a), tq_smh) + \
                   nn.MSELoss()(self.c_smh_2(s, a), tq_smh)
        loss_ovs = nn.MSELoss()(self.c_ovs_1(s, a), tq_ovs) + \
                   nn.MSELoss()(self.c_ovs_2(s, a), tq_ovs)
        total_critic_loss = loss_err + loss_smh + loss_ovs

        self.critic_opt.zero_grad()
        total_critic_loss.backward()
        self.critic_opt.step()

        if self.train_step % self.policy_freq == 0:
            pred_a = self.actor(s)
            q_hybrid = (w_err * self.c_err_1(s, pred_a) +
                        w_smh * self.c_smh_1(s, pred_a) +
                        w_ovs * self.c_ovs_1(s, pred_a))
            actor_loss = -q_hybrid.mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            self._soft_update()

        self.train_step += 1
        return True

    @staticmethod
    def _compute_weights(current_curvature, vx):
        # 用平滑的因子代替硬切换
        curv_factor = min(1.0, abs(current_curvature) / 0.01) 
        speed_factor = 1.5 if vx > 80 / 3.6 else 1.0

        # 直道(w_err=0.5, w_smh=0.3, w_ovs=0.2) -> 弯道(w_err=0.7, w_smh=0.1, w_ovs=0.2)
        w_err = 0.5 + 0.2 * curv_factor
        w_smh = 0.3 - 0.2 * curv_factor
        w_ovs = 0.2 * speed_factor

        total = w_err + w_smh + w_ovs
        return w_err / total, w_smh / total, w_ovs / total

    def _soft_update(self):
        tau = self.tau
        for t, p in zip(self.actor_target.parameters(), self.actor.parameters()):
            t.data.copy_(tau * p.data + (1 - tau) * t.data)

        pairs = [
            (self.c_err_1_t, self.c_err_1), (self.c_err_2_t, self.c_err_2),
            (self.c_smh_1_t, self.c_smh_1), (self.c_smh_2_t, self.c_smh_2),
            (self.c_ovs_1_t, self.c_ovs_1), (self.c_ovs_2_t, self.c_ovs_2),
        ]
        for tgt, src in pairs:
            for t, p in zip(tgt.parameters(), src.parameters()):
                t.data.copy_(tau * p.data + (1 - tau) * t.data)

    def save_actor(self, path):
        d = os.path.dirname(path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        torch.save(self.actor.state_dict(), path)

    def load_actor(self, path):
        try:
            state = torch.load(path, map_location=self.device)
            # ⭐ 检查维度，防止旧模型（8 维）误加载到 9 维
            first_key = next(iter(state.keys()))
            first_weight = state[first_key]
            ckpt_in = first_weight.shape[1] if first_weight.dim() == 2 else None
            if ckpt_in is not None and ckpt_in != self.state_dim:
                print(f'[TD3] 模型维度不匹配: ckpt={ckpt_in}, 当前={self.state_dim}，'
                      f'忽略旧模型')
                return False
            self.actor.load_state_dict(state)
            self.actor_target.load_state_dict(self.actor.state_dict())
            return True
        except Exception as e:
            print(f'[TD3] 加载 actor 失败: {e}')
            return False

    def save_checkpoint(self, path):
        """保存完整训练状态（用于完美断点续训）"""
        d = os.path.dirname(path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        checkpoint = {
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'c_err_1': self.c_err_1.state_dict(),
            'c_err_2': self.c_err_2.state_dict(),
            'c_smh_1': self.c_smh_1.state_dict(),
            'c_smh_2': self.c_smh_2.state_dict(),
            'c_ovs_1': self.c_ovs_1.state_dict(),
            'c_ovs_2': self.c_ovs_2.state_dict(),
            'c_err_1_t': self.c_err_1_t.state_dict(),
            'c_err_2_t': self.c_err_2_t.state_dict(),
            'c_smh_1_t': self.c_smh_1_t.state_dict(),
            'c_smh_2_t': self.c_smh_2_t.state_dict(),
            'c_ovs_1_t': self.c_ovs_1_t.state_dict(),
            'c_ovs_2_t': self.c_ovs_2_t.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict(),
            'train_step': self.train_step
        }
        checkpoint['buffer'] = list(self.buffer.buf)
        checkpoint['buffer_capacity'] = self.buffer.buf.maxlen
        checkpoint['rng'] = {
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all(),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
        }
        checkpoint['config'] = self.checkpoint_config
        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        """只加载可信的本版本训练文件；旧文件缺少目标定义，拒绝混用。"""
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint.get('config') != self.checkpoint_config:
                raise ValueError("checkpoint 配置或优化目标不一致；请使用新实验目录")
            rng = checkpoint['rng']
            cuda_states = rng['cuda']
            if cuda_states and (not torch.cuda.is_available()
                                or len(cuda_states) != torch.cuda.device_count()):
                raise ValueError("CUDA 设备数量不同，不能严格恢复随机状态")
            names = ('actor', 'actor_target',
                     'c_err_1', 'c_err_2', 'c_smh_1', 'c_smh_2', 'c_ovs_1', 'c_ovs_2',
                     'c_err_1_t', 'c_err_2_t', 'c_smh_1_t', 'c_smh_2_t', 'c_ovs_1_t', 'c_ovs_2_t',
                     'actor_opt', 'critic_opt')
            for name in names:
                getattr(self, name).load_state_dict(checkpoint[name])
            self.train_step = checkpoint['train_step']
            self.buffer.buf = deque(checkpoint['buffer'],
                                    maxlen=checkpoint['buffer_capacity'])
            # 最后恢复 RNG，避免加载过程消耗随机数。
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'].cpu())
            if cuda_states:
                torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
            return True
        except Exception as exc:
            print(f"[TD3] 加载失败，必须停止启动：{exc}")
            return False

