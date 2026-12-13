"""
RoboQA Studio - Kinematic & Policy-Readiness Diagnostics Engine

面向具身智能模仿学习（ACT / Diffusion Policy / VLA）的纯确定性物理运动学诊断：
1. 自动推断各关节量纲（radians / degrees / percent），避免角度制真机（如 SO-100 / Dynamixel）被弧度阈值误判；
2. 统一折算到弧度空间计算一阶速度（rad/s）与三阶顿挫度 Jerk（rad/s³），精准揪出物理不可达的速度/顿挫冲击；
3. 计算 Action–State 跟踪残差 RMS 与夹爪高频抖动（Chattering）次数；
4. 给出每个 Episode 的策略可训练性评级（Train-Ready / Needs Repair / High Risk）与 0–100 平滑度指数。
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from backend.core.schemas import KinematicDiagnostics

# 通用机械臂物理安全参考阈值（弧度空间，覆盖主流桌面臂 SO-100 / ALOHA / Franka / UR）
MAX_SAFE_VELOCITY_RAD_S: float = 12.0   # 超过 12 rad/s (~688 deg/s) 视为异常速度冲击
MAX_SAFE_JERK_RAD_S3: float = 3000.0    # 20-50Hz 离散中心差分口径下，超过 3000 rad/s³ 视为剧烈顿挫尖峰
GRIPPER_CHATTER_MIN_STEP_RAD: float = 0.04


def infer_column_unit(values: np.ndarray, col_name: str = "") -> Literal["radians", "degrees", "percent", "unknown"]:
    """
    基于分位数分布与列名，确定性推断单个关节列的物理量纲：
    - 真机舵机（如 SO-100 / Feetech / Dynamixel）常输出角度制 [-180, 180] 或夹爪百分比 [0, 100]；
    - 仿真/标准 ROS 关节通常为弧度制 [-3.14, 3.14]。
    """
    finite = values[np.isfinite(values)]
    if len(finite) < 5:
        return "unknown"

    abs_vals = np.abs(finite)
    # 用 98 分位数抵抗单个极端尖峰（例如弧度序列里混入 1 个 +9.85 rad 尖峰仍应判为 radians）
    p98_abs = float(np.percentile(abs_vals, 98))
    p02 = float(np.percentile(finite, 2))
    p98 = float(np.percentile(finite, 98))
    span = float(p98 - p02)

    low_name = col_name.lower()
    if p98_abs > 10.0 and p98_abs <= 400.0:
        if "grip" in low_name and p02 >= -5.0 and p98 <= 105.0 and span > 5.0:
            return "percent"
        return "degrees"
    return "radians"


def infer_dataframe_joint_units(df: pd.DataFrame, joint_cols: List[str]) -> Tuple[Dict[str, str], Literal["radians", "degrees", "percent", "unknown"]]:
    """推断整张表每列及主导量纲。"""
    col_units: Dict[str, str] = {}
    counts: Dict[str, int] = {"radians": 0, "degrees": 0, "percent": 0}
    for col in joint_cols:
        if col not in df.columns:
            continue
        u = infer_column_unit(df[col].to_numpy(dtype=np.float64), col_name=col)
        col_units[col] = u
        if u in counts:
            counts[u] += 1

    if counts["degrees"] > 0 and counts["degrees"] >= counts["radians"]:
        dominant: Literal["radians", "degrees", "percent", "unknown"] = "degrees"
    elif counts["radians"] > 0:
        dominant = "radians"
    elif counts["percent"] > 0:
        dominant = "percent"
    else:
        dominant = "unknown"
    return col_units, dominant


def _to_radians(arr: np.ndarray, unit: str) -> np.ndarray:
    """将关节数组统一折算到可比拟的弧度标尺，便于跨本体物理诊断。"""
    if unit == "degrees":
        return arr * (math.pi / 180.0)
    if unit == "percent":
        # 将 [0, 100] 百分比夹爪映射至 [0, 1.0] 标尺
        return arr / 100.0
    return arr


def normalize_joint_matrix_to_radians(df: pd.DataFrame, joint_cols: List[str]) -> np.ndarray:
    """将关节表按各列自动推断的物理量纲统一折算到弧度标尺，供空闲帧裁剪等物理阈值共享。"""
    if not joint_cols or df.empty:
        return np.empty((len(df), 0), dtype=np.float64)
    col_units, _ = infer_dataframe_joint_units(df, joint_cols)
    cols_data = [
        _to_radians(df[col].to_numpy(dtype=np.float64), col_units.get(col, "radians"))
        for col in joint_cols
        if col in df.columns
    ]
    if not cols_data:
        return np.empty((len(df), 0), dtype=np.float64)
    return np.column_stack(cols_data)


def analyze_episode_kinematics(
    state_df: Optional[pd.DataFrame],
    action_df: Optional[pd.DataFrame],
    state_unit: str = "seconds",
    action_unit: str = "seconds",
    unresolved_review_count: int = 0,
    has_clock_offset: bool = False,
) -> KinematicDiagnostics:
    """
    计算单个 Episode 的运动学物理指标与策略可训练性评级。
    """
    if state_df is None or action_df is None or state_df.empty or action_df.empty:
        return KinematicDiagnostics(
            joint_unit="unknown",
            smoothness_score=0.0,
            policy_readiness="High Risk",
            summary="Missing state or action trajectory data.",
        )

    joint_cols = [c for c in action_df.columns if c != "timestamp" and c in state_df.columns]
    if not joint_cols:
        joint_cols = [c for c in action_df.columns if c != "timestamp"]
    if not joint_cols:
        return KinematicDiagnostics(
            joint_unit="unknown",
            smoothness_score=0.0,
            policy_readiness="High Risk",
            summary="No numeric joint columns available.",
        )

    col_units, dominant_unit = infer_dataframe_joint_units(state_df, joint_cols)

    s_scale = 1000.0 if state_unit == "milliseconds" else 1.0
    a_scale = 1000.0 if action_unit == "milliseconds" else 1.0
    s_ts = state_df["timestamp"].to_numpy(dtype=np.float64) / s_scale
    a_ts = action_df["timestamp"].to_numpy(dtype=np.float64) / a_scale

    # 按动作流计算速度（dq/dt）与三阶顿挫度（Jerk）
    valid_a = np.isfinite(a_ts)
    a_t = a_ts[valid_a]
    a_work = action_df.loc[valid_a].reset_index(drop=True)
    if len(a_t) > 1:
        order = np.argsort(a_t, kind="mergesort")
        a_t = a_t[order]
        a_work = a_work.iloc[order].reset_index(drop=True)
        _, uniq = np.unique(a_t, return_index=True)
        a_t = a_t[uniq]
        a_work = a_work.iloc[uniq].reset_index(drop=True)

    max_vel = 0.0
    max_jerk = 0.0
    vel_violations = 0
    jerk_spikes = 0
    rms_jerk_list: List[float] = []
    chatter_count = 0

    if len(a_t) >= 4:
        dt = np.diff(a_t)
        valid_dt = np.where(dt > 1e-4, dt, np.nan)

        for col in joint_cols:
            vals = _to_radians(a_work[col].to_numpy(dtype=np.float64), col_units.get(col, "radians"))
            # 速度
            dq = np.diff(vals)
            vel = dq / valid_dt
            fin_v = np.abs(vel[np.isfinite(vel)])
            if len(fin_v) > 0:
                max_vel = max(max_vel, float(np.max(fin_v)))
                vel_violations += int(np.sum(fin_v > MAX_SAFE_VELOCITY_RAD_S))

            # 加速度 & 顿挫度（Jerk）：对旋转关节采用二阶精度中心差分，抑制 30Hz 采样量化噪声放大
            # 夹爪通道允许正常的阶跃开合，其抖动由专属 chattering 指标评估
            if len(vals) >= 5 and "grip" not in col.lower() and np.all(np.isfinite(vals)):
                vel_c = np.gradient(vals, a_t)
                acc_c = np.gradient(vel_c, a_t)
                jerk_c = np.gradient(acc_c, a_t)
                fin_j = np.abs(jerk_c[np.isfinite(jerk_c)])
                if len(fin_j) > 0:
                    max_jerk = max(max_jerk, float(np.max(fin_j)))
                    jerk_spikes += int(np.sum(fin_j > MAX_SAFE_JERK_RAD_S3))
                    rms_jerk_list.append(float(np.sqrt(np.mean(fin_j**2))))
            elif len(vel) >= 3 and "grip" not in col.lower():
                dt2 = valid_dt[1:]
                acc = np.diff(vel) / dt2
                dt3 = dt2[1:]
                jerk = np.diff(acc) / dt3
                fin_j = np.abs(jerk[np.isfinite(jerk)])
                if len(fin_j) > 0:
                    max_jerk = max(max_jerk, float(np.max(fin_j)))
                    jerk_spikes += int(np.sum(fin_j > MAX_SAFE_JERK_RAD_S3))
                    rms_jerk_list.append(float(np.sqrt(np.mean(fin_j**2))))

            # 夹爪高频方向翻转（Chattering）检测
            if "grip" in col.lower() and len(dq) >= 3:
                sig_steps = dq[np.isfinite(dq) & (np.abs(dq) >= GRIPPER_CHATTER_MIN_STEP_RAD)]
                if len(sig_steps) >= 2:
                    sign_flips = np.sum(np.sign(sig_steps[1:]) * np.sign(sig_steps[:-1]) < 0)
                    # 允许正常抓取的开-合-开（<= 4 次翻转），超过视为高频抖动
                    chatter_count += max(0, int(sign_flips) - 4)

    # 计算 Action-State 跟踪残差 RMS（弧度空间）
    valid_s = np.isfinite(s_ts)
    s_t = s_ts[valid_s]
    s_work = state_df.loc[valid_s].reset_index(drop=True)
    if len(s_t) > 1:
        order = np.argsort(s_t, kind="mergesort")
        s_t = s_t[order]
        s_work = s_work.iloc[order].reset_index(drop=True)
        _, uniq = np.unique(s_t, return_index=True)
        s_t = s_t[uniq]
        s_work = s_work.iloc[uniq].reset_index(drop=True)

    sq_err_acc: List[float] = []
    if len(s_t) >= 5 and len(a_t) >= 5:
        t0 = max(float(s_t[0]), float(a_t[0]))
        t1 = min(float(s_t[-1]), float(a_t[-1]))
        if t1 > t0:
            grid = np.linspace(t0, t1, min(150, len(s_t)))
            for col in joint_cols:
                if col not in s_work.columns:
                    continue
                sv = _to_radians(s_work[col].to_numpy(dtype=np.float64), col_units.get(col, "radians"))
                av = _to_radians(a_work[col].to_numpy(dtype=np.float64), col_units.get(col, "radians"))
                sm = np.isfinite(sv)
                am = np.isfinite(av)
                if sm.sum() < 5 or am.sum() < 5:
                    continue
                sg = np.interp(grid, s_t[sm], sv[sm])
                ag = np.interp(grid, a_t[am], av[am])
                sq_err_acc.append(float(np.mean((ag - sg) ** 2)))

    tracking_rms = math.sqrt(float(np.mean(sq_err_acc))) if sq_err_acc else 0.0

    # 综合平滑度指数（0–100）：结合 log-RMS-jerk 与速度越界惩罚
    mean_rms_jerk = float(np.mean(rms_jerk_list)) if rms_jerk_list else 0.0
    # 20-50Hz 遥操正常平滑轨迹 RMS jerk ~ 20..180 rad/s³ -> 90..100 分；含尖峰 > 1500 rad/s³ -> 大幅扣分
    jerk_penalty = max(0.0, (math.log10(max(mean_rms_jerk, 1.0)) - 2.2) * 26.0)
    vel_penalty = min(40.0, vel_violations * 12.0)
    chatter_penalty = min(15.0, chatter_count * 2.5)
    smoothness = round(max(0.0, min(100.0, 100.0 - jerk_penalty - vel_penalty - chatter_penalty)), 1)

    # 策略可训练性评级（ACT / Diffusion Policy 视角）
    reasons: List[str] = []
    if vel_violations > 0:
        reasons.append(f"{vel_violations} velocity shock(s) up to {max_vel:.1f} rad/s")
    if jerk_spikes > 0:
        reasons.append(f"peak jerk {max_jerk:.0f} rad/s³")
    if unresolved_review_count > 0:
        reasons.append(f"{unresolved_review_count} unapproved anomaly(s)")
    if has_clock_offset:
        reasons.append("unsynced clock drift")
    if chatter_count > 0:
        reasons.append(f"{chatter_count} gripper chatter reversals")

    if vel_violations > 0 or unresolved_review_count > 0 or smoothness < 55.0:
        readiness: Literal["Train-Ready", "Needs Repair", "High Risk"] = "High Risk"
        summary = "Unsafe for policy training: " + "; ".join(reasons or [f"low smoothness ({smoothness}/100)"])
    elif has_clock_offset or jerk_spikes > 0 or tracking_rms > 0.15 or smoothness < 78.0:
        readiness = "Needs Repair"
        summary = "Sub-optimal dynamics: " + "; ".join(reasons or [f"tracking RMS {tracking_rms:.3f} rad"])
    else:
        readiness = "Train-Ready"
        summary = f"Smooth kinematics ({smoothness}/100) · tracking RMS {tracking_rms:.3f} rad"

    return KinematicDiagnostics(
        joint_unit=dominant_unit,
        max_velocity_rad_s=round(max_vel, 2),
        max_jerk_rad_s3=round(max_jerk, 1),
        velocity_violation_count=vel_violations,
        jerk_spike_count=jerk_spikes,
        tracking_rms_rad=round(tracking_rms, 4),
        gripper_chatter_count=chatter_count,
        smoothness_score=smoothness,
        policy_readiness=readiness,
        summary=summary,
    )
