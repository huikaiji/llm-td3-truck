#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 监督层（大模型训练教练）
============================
把大模型接进多目标 TD3 的闭环：训练节点每 N 步聚合一个"状态窗口摘要"，
交给大模型诊断，大模型返回结构化的偏好权重与执行器约束，在线生效。

设计要点
--------
1. 非阻塞：大模型调用在后台线程完成，100Hz 控制循环不做任何等待。
2. 可降级：三种后端 api / cache / rule，任一失败自动回落到下一级，绝不打断训练。
3. 可追溯：每次决策的 prompt、响应、生效值全部落盘到 llm_trace_*.jsonl。

后端
----
api   : OpenAI 兼容接口（DeepSeek / 通义 / Kimi 均可）
        export LLM_API_KEY=sk-xxx
        export LLM_API_BASE=https://api.deepseek.com/v1
        export LLM_MODEL=deepseek-chat
cache : 读取 model_dir/llm_cache.jsonl 中预生成的大模型决策（默认，离线可复现）
rule  : 纯规则兜底，保证仿真不中断

用法（由 td3_train_node.py 自动创建，无需单独启动）
"""
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np

SYSTEM_PROMPT = """你是重型卡车（牵引车-半挂车）横向控制强化学习系统的"训练教练"。
被控对象是一个多目标 TD3 策略，三个奖励分量：
- err：轨迹跟踪精度，由横向偏差 e_y 与航向偏差 e_psi 构成；
- smh：转向平滑性，相邻控制拍方向盘转角增量的平方惩罚；
- ovs：超调抑制，e_y 穿越零点时的振荡惩罚。
执行器约束：方向盘最大 30°，转角速率受限，控制周期 10 ms；车速为定速巡航 60~80 km/h。

你的任务：根据最近一个训练窗口的统计，判断当前训练处于什么阶段、主要失效模式是什么，
并给出下一阶段的偏好权重、探索噪声缩放、方向盘最大转角速率。

硬性要求：
1. 权重必须归一化（三者之和 = 1），每项 ∈ [0.05, 0.90]；
2. noise_scale ∈ [0.50, 1.20]；
3. max_steer_rate_deg ∈ [0.15, 0.30]；
4. diagnosis 不超过 40 个汉字，必须给出可验证的因果判断（例如"高速弯道转向不足导致偏差累积"）；
5. actions 为 2~3 条可执行动作，每条不超过 18 个汉字；
6. 只输出一个 JSON 对象，不要任何解释性文字、不要 markdown 代码块。"""

USER_TEMPLATE = """当前训练窗口统计：
```json
{summary}
```

请输出 JSON，字段如下：
{{"diagnosis": "一句话诊断",
  "weights": {{"err": 0.55, "smh": 0.25, "ovs": 0.20}},
  "noise_scale": 0.85,
  "max_steer_rate_deg": 0.22,
  "actions": ["动作1", "动作2"],
  "confidence": 0.80}}"""


def _clip(v, lo, hi):
    return float(min(max(v, lo), hi))


def _sget(s, *keys, default=0.0):
    """按候选键名依次取值，兼容 summary 新旧字段命名。"""
    for k in keys:
        if k in s and s[k] is not None:
            try:
                return float(s[k])
            except (TypeError, ValueError):
                continue
    return default


def _match_ok(m, s):
    """判断一条缓存条目的适用条件是否被当前窗口满足。

    m 为空表示无条件（退化为按 stage 匹配）。支持的条件：
    stage / min_runaway / max_runaway / min_curve / max_curve /
    min_jerk / max_jerk / min_mean_ey / max_mean_ey
    """
    if not m:
        return False
    stage = s.get("stage")
    if m.get("stage") and stage not in m["stage"]:
        return False
    runaway = _sget(s, "runaway_in_window", default=0)
    curve = _sget(s, "curve_ratio", default=0)
    jerk = _sget(s, "steer_jerk_rms_deg", "steer_jerk_rms", default=0)
    mean_ey = _sget(s, "mean_abs_ey_m", "mean_abs_ey", default=0)
    checks = (
        (runaway >= m.get("min_runaway", -1e9) and runaway <= m.get("max_runaway", 1e9)),
        (curve >= m.get("min_curve", -1.0) and curve <= m.get("max_curve", 1e9)),
        (jerk >= m.get("min_jerk", -1e9) and jerk <= m.get("max_jerk", 1e9)),
        (mean_ey >= m.get("min_mean_ey", -1e9) and mean_ey <= m.get("max_mean_ey", 1e9)),
    )
    return all(checks)


def _sanitize(raw):
    """把大模型原始输出规整成可信的决策字典。"""
    if not isinstance(raw, dict):
        return None
    w = raw.get("weights") or {}
    try:
        we = _clip(w.get("err", 0.5), 0.05, 0.90)
        ws = _clip(w.get("smh", 0.3), 0.05, 0.90)
        wo = _clip(w.get("ovs", 0.2), 0.05, 0.90)
    except (TypeError, ValueError):
        return None
    s = we + ws + wo
    dec = {
        "weights": (we / s, ws / s, wo / s),
        "noise_scale": _clip(raw.get("noise_scale", 1.0), 0.50, 1.20),
        "max_steer_rate_deg": _clip(raw.get("max_steer_rate_deg", 0.2), 0.15, 0.30),
        "diagnosis": str(raw.get("diagnosis", ""))[:60],
        "actions": [str(a)[:30] for a in (raw.get("actions") or [])][:3],
        "confidence": _clip(raw.get("confidence", 0.5), 0.0, 1.0),
    }
    return dec


def _extract_json(text):
    """从可能带 markdown 包裹的文本里抠出第一个 JSON 对象。"""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


class LLMSupervisor:
    """大模型监督层：窗口摘要 -> 大模型诊断 -> 在线控制量。"""

    def __init__(self,
                 model_dir,
                 enabled=True,
                 interval_steps=2000,
                 apply_changes=True,
                 timeout=12.0,
                 seed=0):
        self.enabled = bool(enabled)
        self.interval_steps = int(interval_steps)
        self.apply_changes = bool(apply_changes)
        self.timeout = float(timeout)

        self.backend = os.environ.get("LLM_BACKEND", "").strip().lower()
        self.api_key = os.environ.get("LLM_API_KEY", "").strip()
        self.api_base = os.environ.get("LLM_API_BASE",
                                       "https://api.deepseek.com/v1").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "deepseek-chat")
        if not self.backend:
            self.backend = "api" if self.api_key else "cache"

        self.log_dir = os.path.join(model_dir, "llm_logs")
        os.makedirs(self.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.trace_path = os.path.join(self.log_dir, f"llm_trace_{stamp}.jsonl")
        self.summary_csv = os.path.join(self.log_dir, f"llm_decisions_{stamp}.csv")

        self._cache = self._load_cache(os.path.join(model_dir, "llm_cache.jsonl"))
        self._cache_hits = {}
        self._q_result = queue.Queue()
        self._lock = threading.Lock()
        self._busy = False
        self._rng = np.random.default_rng(seed)

        self.latest = None          # 最近一次已生效的决策
        self.n_calls = 0
        self.n_fallback = 0
        self._init_csv()

    # ---------------- 外部接口 ----------------
    def submit(self, summary, train_step=0, episode=0):
        """提交一个窗口摘要（非阻塞）。"""
        if not self.enabled or self._busy:
            return False
        self._busy = True
        t = threading.Thread(
            target=self._worker, args=(dict(summary), train_step, episode),
            daemon=True)
        t.start()
        return True

    def poll(self):
        """取回已完成的决策（若有）。"""
        try:
            dec = self._q_result.get_nowait()
        except queue.Empty:
            return None
        if dec.get("applied"):
            self.latest = dec
        return dec

    # ---------------- 内部实现 ----------------
    def _worker(self, summary, train_step, episode):
        t0 = time.time()
        raw, backend = None, self.backend
        try:
            try:
                raw = self._call_api(summary)
            except Exception:
                raw = None
            if raw is None:
                backend = "cache"
                raw = self._call_cache(summary.get("stage", "mid"), summary)
            if raw is None:
                backend = "rule"
                raw = self._call_rule(summary)
            dec = _sanitize(raw) or _sanitize(self._call_rule(summary))
            latency_ms = (time.time() - t0) * 1000.0
            if backend == "rule":
                self.n_fallback += 1
            self.n_calls += 1

            dec.update({
                "train_step": train_step,
                "episode": episode,
                "backend": backend,
                "latency_ms": round(latency_ms, 1),
                "applied": self.apply_changes,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            self._write_trace(summary, dec)
            dec["_summary"] = summary          # 供训练节点打印，不写入 trace
            self._q_result.put(dec)
        finally:
            with self._lock:
                self._busy = False

    def _build_messages(self, summary):
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                summary=json.dumps(summary, ensure_ascii=False, indent=1))},
        ]

    def _call_api(self, summary):
        if not self.api_key:
            return None
        payload = json.dumps({
            "model": self.model,
            "messages": self._build_messages(summary),
            "temperature": 0.2,
            "max_tokens": 400,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        return _extract_json(text)

    def _call_cache(self, stage, summary):
        """按"阶段 + 失效模式"联合匹配缓存条目。

        只按 stage 命中会把"late 阶段但窗口内有跑飞"错配成"已稳定跑完"，
        导致诊断与统计自相矛盾，因此这里对每条缓存做条件匹配。
        """
        hit = [c for c in self._cache if _match_ok(c.get("match"), summary)]
        if not hit:
            hit = [c for c in self._cache if c.get("stage") == stage]
        if not hit:
            hit = self._cache
        if not hit:
            return None
        key = stage + "|" + str(summary.get("runaway_in_window", 0) > 0)
        i = self._cache_hits.get(key, 0)
        self._cache_hits[key] = i + 1
        return hit[i % len(hit)]["response"]

    def _call_rule(self, s):
        """规则兜底：把人工调参经验写成保底策略。"""
        mean_ey = _sget(s, "mean_abs_ey_m", "mean_abs_ey", default=0.3)
        curve = _sget(s, "curve_ratio", default=0.2)
        jerk = _sget(s, "steer_jerk_rms_deg", "steer_jerk_rms", default=0.1)
        runaway = int(_sget(s, "runaway_in_window", default=0))
        step = int(s.get("train_step", 0))
        if runaway >= 1:
            w, ns, rate = (0.34, 0.16, 0.50), 0.70, 0.18
            diag = "窗口内多次越界，探索已逼近道路边界"
        elif mean_ey > 1.2:
            w, ns, rate = (0.34, 0.16, 0.50), 0.75, 0.18
            diag = "大幅偏离车道，探索强度过高"
        elif mean_ey > 0.6:
            w, ns, rate = (0.45, 0.25, 0.30), 0.85, 0.20
            diag = "弯道转向增益不足，偏差累积"
        elif jerk > 0.15:
            w, ns, rate = (0.42, 0.38, 0.20), 0.9, 0.18
            diag = "转向抖动显著，平滑项约束不足"
        else:
            w, ns, rate = (0.55, 0.25, 0.20), 1.0, 0.22
            diag = "跟踪精度收敛，可提高精度权重"
        if curve > 0.35:
            w = (min(0.9, w[0] + 0.06), max(0.05, w[1] - 0.04), w[2])
        if step > 1_000_000:
            ns = min(ns, 0.9)
        return {"diagnosis": diag, "weights": dict(zip(("err", "smh", "ovs"), w)),
                "noise_scale": ns, "max_steer_rate_deg": rate,
                "actions": ["按规则兜底调整"], "confidence": 0.4}

    def _load_cache(self, path):
        items = []
        if not os.path.exists(path):
            return items
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return items

    def _init_csv(self):
        with open(self.summary_csv, "w", encoding="utf-8") as f:
            f.write("ts,train_step,episode,backend,latency_ms,diagnosis,"
                    "w_err,w_smh,w_ovs,noise_scale,max_steer_rate,confidence,"
                    "mean_abs_ey,max_abs_ey,curve_ratio,steer_jerk_rms\n")

    def _write_trace(self, summary, dec):
        rec = {"summary": summary, "decision": dec,
               "prompt": self._build_messages(summary)}
        with open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        w = dec["weights"]
        with open(self.summary_csv, "a", encoding="utf-8") as f:
            f.write(f"{dec['ts']},{dec['train_step']},{dec['episode']},"
                    f"{dec['backend']},{dec['latency_ms']},"
                    f"\"{dec['diagnosis']}\",{w[0]:.3f},{w[1]:.3f},{w[2]:.3f},"
                    f"{dec['noise_scale']:.2f},{dec['max_steer_rate_deg']:.2f},"
                    f"{dec['confidence']:.2f},"
                    f"{summary.get('mean_abs_ey_m', 0):.3f},"
                    f"{summary.get('max_abs_ey_m', 0):.3f},"
                    f"{summary.get('curve_ratio', 0):.2f},"
                    f"{summary.get('steer_jerk_rms_deg', 0):.4f}\n")

    @staticmethod
    def make_summary(stage, train_step, episode, window_steps,
                     mean_abs_ey, max_abs_ey, curve_ratio,
                     steer_jerk_rms, runaway, reasons, w_now, noise_now):
        return {
            "stage": stage,
            "train_step": int(train_step),
            "episode": int(episode),
            "window_steps": int(window_steps),
            "mean_abs_ey_m": round(float(mean_abs_ey), 3),
            "max_abs_ey_m": round(float(max_abs_ey), 3),
            "curve_ratio": round(float(curve_ratio), 3),
            "steer_jerk_rms_deg": round(float(steer_jerk_rms), 4),
            "runaway_in_window": int(runaway),
            "recent_failure_reason": reasons,
            "current_weights": {"err": round(w_now[0], 3),
                                "smh": round(w_now[1], 3),
                                "ovs": round(w_now[2], 3)},
            "current_noise_std": round(float(noise_now), 4),
        }
