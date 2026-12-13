"""
RoboQA Studio - Deterministic Validator & 100-Point Quality Scorer

确定性巡检与 100 分质量评分引擎：
- Video      (20 分)
- Timestamps (20 分)
- State      (20 分)
- Action     (20 分)
- Episodes   (10 分)
- Metadata   (10 分)

严格区分两类问题：
1. safe_auto_fix：文件名规范化、时间戳单位转换、去重/排序、时钟偏移对齐、频率同步、首尾静止帧裁剪。
2. needs_review ：动作/状态尖峰异常值、NaN 缺失值、核心元数据缺失、损坏 episode（严禁静默篡改）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.core.ingest import DatasetBundle, EpisodeData, is_clean_video_filename
from backend.core.kinematics import (
    analyze_episode_kinematics,
    infer_column_unit,
    normalize_joint_matrix_to_radians,
)
from backend.core.schemas import (
    DimensionScore,
    EpisodeIR,
    InspectionReport,
    Issue,
    IssueCategory,
    IssueDimension,
    IssueSeverity,
    QualityScore,
    ReviewAction,
)

# 确定性检测阈值（集中定义，validator / sync / repair 共享同一套口径）
CLOCK_OFFSET_THRESHOLD_S: float = 0.020      # > 20ms 视为显著时钟偏移
IDLE_DISPLACEMENT_THRESHOLD: float = 0.025   # 与首/尾静止姿态欧氏距离阈值（rad）
IDLE_MIN_DURATION_S: float = 0.25            # 单端静止超过 0.25s 判定存在多余空闲帧
IDLE_PAD_FRAMES: int = 2                     # 裁剪后首尾保留的安全过渡帧数
FPS_TOLERANCE: float = 0.5                   # 视频 FPS 与元数据声明 FPS 容差
DURATION_MISMATCH_TOLERANCE_S: float = 0.35  # 视频与状态日志时长差容差


def _normalized_timestamps(df: pd.DataFrame, unit: str) -> np.ndarray:
    """将时间列临时折算为秒用于只读分析（不修改原 DataFrame）。"""
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    if unit == "milliseconds":
        return ts / 1000.0
    return ts


def detect_clock_offset_s(
    state_df: pd.DataFrame,
    action_df: pd.DataFrame,
    state_unit: str = "seconds",
    action_unit: str = "seconds",
    joint_cols: Optional[List[str]] = None,
) -> Tuple[float, str]:
    """
    确定性检测 actions 相对 robot_state 的时钟偏移（单位：秒，正值表示 action 时间戳超前/偏大）。
    策略：
    1. 优先检查起止时间恒定平移量（|start_diff| > 20ms 且 |end_diff - start_diff| < 50ms）；
    2. 同时使用关节轨迹一阶差分互相关验证平移方向与一致性；
    3. 若起止时间一致但波形存在滞后，则使用互相关峰值估计偏移（阈值 > 30ms）。
    """
    s_ts = _normalized_timestamps(state_df, state_unit)
    a_ts = _normalized_timestamps(action_df, action_unit)
    s_fin = s_ts[np.isfinite(s_ts)]
    a_fin = a_ts[np.isfinite(a_ts)]
    if len(s_fin) < 5 or len(a_fin) < 5:
        return 0.0, "insufficient_samples"

    start_diff = float(a_fin[0] - s_fin[0])
    end_diff = float(a_fin[-1] - s_fin[-1])

    # 情形 1：明显的恒定起止时钟偏移（例如 +0.080s）
    if abs(start_diff) > CLOCK_OFFSET_THRESHOLD_S and abs(end_diff - start_diff) < 0.050:
        return round(start_diff, 4), "start_end_constant_shift"

    # 情形 2：起止看似对齐但可能存在波形级延迟，用统一 100Hz 网格互相关检测
    cols = joint_cols or [c for c in state_df.columns if c != "timestamp" and c in action_df.columns]
    if not cols:
        return 0.0, "no_common_joints"

    t0 = max(float(s_fin[0]), float(a_fin[0]))
    t1 = min(float(s_fin[-1]), float(a_fin[-1]))
    if t1 - t0 < 1.0:
        return 0.0, "short_overlap"

    grid_dt = 0.01  # 100Hz 基准网格
    grid = np.arange(t0, t1, grid_dt)
    if len(grid) < 30:
        return 0.0, "short_grid"

    # 仅使用去重、升序、无 NaN 的有效行构造互相关信号
    s_clean = state_df.copy()
    s_clean["_t"] = s_ts
    s_clean = s_clean.dropna(subset=["_t"]).drop_duplicates(subset=["_t"]).sort_values("_t")
    a_clean = action_df.copy()
    a_clean["_t"] = a_ts
    a_clean = a_clean.dropna(subset=["_t"]).drop_duplicates(subset=["_t"]).sort_values("_t")

    max_lag_steps = min(50, len(grid) // 4)  # ±0.5s 搜索窗口
    lags = np.arange(-max_lag_steps, max_lag_steps + 1)
    corr_sum = np.zeros(len(lags), dtype=np.float64)
    valid_dims = 0

    for col in cols:
        sv = s_clean[col].to_numpy(dtype=np.float64)
        av = a_clean[col].to_numpy(dtype=np.float64)
        sm = np.isfinite(sv)
        am = np.isfinite(av)
        if sm.sum() < 10 or am.sum() < 10:
            continue
        # 先截断极端尖峰以免破坏互相关
        med_a = float(np.median(av[am]))
        mad_a = float(np.median(np.abs(av[am] - med_a))) * 1.4826 + 1e-6
        av_clipped = np.clip(av[am], med_a - 6.0 * mad_a, med_a + 6.0 * mad_a)

        sg = np.interp(grid, s_clean["_t"].to_numpy()[sm], sv[sm])
        ag = np.interp(grid, a_clean["_t"].to_numpy()[am], av_clipped)
        ds = np.diff(sg)
        da = np.diff(ag)
        if np.std(ds) < 1e-6 or np.std(da) < 1e-6:
            continue
        ds = (ds - ds.mean()) / (ds.std() + 1e-9)
        da = (da - da.mean()) / (da.std() + 1e-9)

        for li, lag in enumerate(lags):
            if lag == 0:
                corr_sum[li] += float(np.mean(ds * da))
            elif lag > 0:
                corr_sum[li] += float(np.mean(ds[:-lag] * da[lag:]))
            else:
                k = -lag
                corr_sum[li] += float(np.mean(ds[k:] * da[:-k]))
        valid_dims += 1

    if valid_dims == 0:
        return 0.0, "zero_variance"

    corr_avg = corr_sum / valid_dims
    best_idx = int(np.argmax(corr_avg))
    zero_idx = int(np.where(lags == 0)[0][0])
    best_lag_s = float(lags[best_idx] * grid_dt)

    # 仅在互相关显著提升且 lag > 30ms 时才采信纯波形偏移，防止误判控制器自然超前（通常 ~10ms）
    if abs(best_lag_s) > 0.030 and (corr_avg[best_idx] - corr_avg[zero_idx]) > 0.05:
        return round(best_lag_s, 4), "cross_correlation"

    return 0.0, "aligned"


def detect_spike_outliers(
    df: pd.DataFrame,
    joint_cols: List[str],
    unit: str = "seconds",
) -> List[Dict[str, Any]]:
    """
    使用局部滚动中位数残差（Hampel）+ 全局鲁棒 MAD 检测动作/状态尖峰异常值。
    对平滑机器人轨迹零误报，对物理不可达尖峰（如 +9.85 rad）精确命中。
    """
    ts = _normalized_timestamps(df, unit)
    outliers: List[Dict[str, Any]] = []

    for col in joint_cols:
        series = df[col].astype(float)
        arr = series.to_numpy(dtype=np.float64)
        finite_mask = np.isfinite(arr)
        if finite_mask.sum() < 15:
            continue

        finite_vals = arr[finite_mask]
        global_med = float(np.median(finite_vals))
        global_mad = float(np.median(np.abs(finite_vals - global_med))) * 1.4826

        diffs = np.abs(np.diff(finite_vals))
        diff_mad = float(np.median(diffs)) * 1.4826 if len(diffs) > 0 else 0.0

        # 居中滚动中位数（窗口 11，允许 NaN）作为局部期望基准
        rolling_med = series.rolling(window=11, center=True, min_periods=3).median().to_numpy(dtype=np.float64)
        residuals = np.abs(arr - rolling_med)

        # 按自动推断的关节物理量纲（弧度 / 角度 / 百分比）自适应阈值，避免角度制真机（如 SO-100）误报
        col_unit = infer_column_unit(arr, col_name=col)
        if col_unit == "degrees":
            min_local_res = 25.0
            physical_abs_limit = 380.0
            min_phys_res = 15.0
        elif col_unit == "percent":
            min_local_res = 25.0
            physical_abs_limit = 115.0
            min_phys_res = 15.0
        else:
            min_local_res = 0.5
            physical_abs_limit = 6.5  # 常见关节弧度硬物理上界（> 2π）
            min_phys_res = 0.5

        local_thresh = max(min_local_res, 8.0 * global_mad, 20.0 * diff_mad)

        q01, q99 = np.percentile(finite_vals, [1, 99])
        iqr = float(np.percentile(finite_vals, 75) - np.percentile(finite_vals, 25))
        expected_low = round(float(q01 - 0.25 * max(iqr, 0.2)), 3)
        expected_high = round(float(q99 + 0.25 * max(iqr, 0.2)), 3)

        for idx in range(len(arr)):
            val = arr[idx]
            if not np.isfinite(val):
                continue
            res = residuals[idx] if np.isfinite(residuals[idx]) else 0.0
            is_spike = (res > local_thresh) or (abs(val) > physical_abs_limit and res > min_phys_res)
            if is_spike:
                expected_local = float(rolling_med[idx]) if np.isfinite(rolling_med[idx]) else global_med
                outliers.append(
                    {
                        "row_index": int(idx),
                        "timestamp_s": round(float(ts[idx]), 4) if np.isfinite(ts[idx]) else None,
                        "column": col,
                        "observed_value": round(float(val), 4),
                        "expected_local": round(expected_local, 4),
                        "expected_range": [expected_low, expected_high],
                        "residual": round(float(res), 4),
                    }
                )
    return outliers


def detect_idle_bounds(
    timestamps_s: np.ndarray,
    state_values: np.ndarray,
    displacement_threshold: float = IDLE_DISPLACEMENT_THRESHOLD,
    pad_frames: int = IDLE_PAD_FRAMES,
) -> Dict[str, Any]:
    """
    基于与起止静止参考姿态的关节空间欧氏位移，确定性识别首尾静止空闲段。
    返回 [start_idx, end_idx)（end_idx 不含）以及首尾空闲时长与帧数。
    """
    n = len(timestamps_s)
    if n < 10 or state_values.size == 0:
        return {
            "start_idx": 0,
            "end_idx": n,
            "leading_idle_count": 0,
            "trailing_idle_count": 0,
            "leading_idle_s": 0.0,
            "trailing_idle_s": 0.0,
            "has_excess_idle": False,
        }

    # 用前后最多 5 帧的中位数作为起止静止参考姿态（抗单帧底噪）
    ref_k = min(5, max(2, n // 20))
    start_ref = np.nanmedian(state_values[:ref_k], axis=0)
    end_ref = np.nanmedian(state_values[-ref_k:], axis=0)

    dist_from_start = np.linalg.norm(np.nan_to_num(state_values - start_ref, nan=0.0), axis=1)
    dist_from_end = np.linalg.norm(np.nan_to_num(state_values - end_ref, nan=0.0), axis=1)

    # 首个脱离起始姿态的帧
    active_from_start = np.where(dist_from_start > displacement_threshold)[0]
    # 最后一个尚未进入结束静止姿态的帧
    active_before_end = np.where(dist_from_end > displacement_threshold)[0]

    if len(active_from_start) == 0 or len(active_before_end) == 0:
        return {
            "start_idx": 0,
            "end_idx": n,
            "leading_idle_count": 0,
            "trailing_idle_count": 0,
            "leading_idle_s": 0.0,
            "trailing_idle_s": 0.0,
            "has_excess_idle": False,
        }

    first_active = int(active_from_start[0])
    last_active = int(active_before_end[-1])

    if first_active >= last_active:
        return {
            "start_idx": 0,
            "end_idx": n,
            "leading_idle_count": 0,
            "trailing_idle_count": 0,
            "leading_idle_s": 0.0,
            "trailing_idle_s": 0.0,
            "has_excess_idle": False,
        }

    start_idx = max(0, first_active - pad_frames)
    end_idx = min(n, last_active + 1 + pad_frames)

    lead_s = float(max(0.0, timestamps_s[start_idx] - timestamps_s[0]))
    trail_s = float(max(0.0, timestamps_s[-1] - timestamps_s[end_idx - 1]))
    has_excess = (lead_s >= IDLE_MIN_DURATION_S) or (trail_s >= IDLE_MIN_DURATION_S)

    return {
        "start_idx": start_idx,
        "end_idx": end_idx,
        "leading_idle_count": start_idx,
        "trailing_idle_count": n - end_idx,
        "leading_idle_s": round(lead_s, 3),
        "trailing_idle_s": round(trail_s, 3),
        "has_excess_idle": has_excess,
    }


def _is_cell_anomaly_acknowledged(
    bundle: DatasetBundle,
    ep_data: Optional[EpisodeData],
    issue_id: str,
    stream: str,
    col: str,
    kind: str,
    t_val: Optional[float],
    fps: float,
) -> bool:
    """判断单元格级异常（NaN/Spike）是否已获人工 Keep 审批（支持跨 Sync/Trim 后的时间戳匹配）。"""
    if issue_id in bundle.acknowledged_issue_ids:
        return True
    if ep_data is None or not ep_data.acknowledged_anomalies or t_val is None:
        return False
    tol = max(0.06, 2.0 / max(fps, 1.0))
    for rec in ep_data.acknowledged_anomalies:
        if rec.get("stream") == stream and rec.get("column") == col and rec.get("kind") == kind:
            rec_t = rec.get("timestamp_s")
            if rec_t is not None and abs(t_val - float(rec_t)) <= tol:
                return True
    return False


def _grade_from_score(total: float) -> str:
    if total >= 90.0:
        return "A"
    if total >= 75.0:
        return "B"
    if total >= 60.0:
        return "C"
    if total >= 40.0:
        return "D"
    return "F"


def validate_dataset(bundle: DatasetBundle) -> InspectionReport:
    """
    对当前状态的 DatasetBundle（无论是原始态还是修复/同步/裁剪后）运行完整确定性巡检，
    返回 100 分制 QualityScore 以及按 safe_auto_fix / needs_review 分类的 Issues 列表。
    """
    ir = bundle.ir
    issues: List[Issue] = []

    video_deduction = 0.0
    video_notes: List[str] = []

    ts_deduction = 0.0
    ts_notes: List[str] = []

    state_deduction = 0.0
    state_notes: List[str] = []

    action_deduction = 0.0
    action_notes: List[str] = []

    ep_deduction = 0.0
    ep_notes: List[str] = []

    meta_deduction = 0.0
    meta_notes: List[str] = []

    # 用于控制单类扣分上限，防止单维度溢出
    messy_filename_ded = 0.0
    fps_anomaly_ded = 0.0
    dur_mismatch_ded = 0.0
    unit_mismatch_ded = 0.0
    clock_offset_ded = 0.0
    dup_ts_ded = 0.0
    non_mono_ded = 0.0
    unsynced_ded = 0.0
    state_nan_ded = 0.0
    state_outlier_ded = 0.0
    action_nan_ded = 0.0
    action_outlier_ded = 0.0
    idle_ep_ded = 0.0
    failed_ep_ded = 0.0

    # --- 1. 元数据维度（10 分） ---
    if not ir.robot_type:
        issue_id = "review::meta_missing::robot_type"
        ack = issue_id in bundle.acknowledged_issue_ids
        issues.append(
            Issue(
                issue_id=issue_id,
                code="MISSING_ROBOT_TYPE",
                category=IssueCategory.NEEDS_REVIEW,
                dimension=IssueDimension.METADATA,
                severity=IssueSeverity.HIGH,
                episode_id=None,
                title="Missing robot_type metadata",
                description="metadata.json does not specify robot_type (e.g., so100, aloha, franka_panda). Fill before compiling LeRobot v3.",
                auto_fixable=False,
                suggested_actions=[ReviewAction.FILL, ReviewAction.KEEP],
                recommended_action=ReviewAction.FILL,
                details={
                    "field": "robot_type",
                    "default_suggestion": "so100",
                    "metadata_path": ir.root_metadata_path,
                },
                resolved=ack,
                resolution="Kept by human reviewer" if ack else None,
            )
        )
        meta_deduction += 6.0
        meta_notes.append("Missing robot_type (-6)")

    if not ir.task:
        issue_id = "review::meta_missing::task"
        ack = issue_id in bundle.acknowledged_issue_ids
        issues.append(
            Issue(
                issue_id=issue_id,
                code="MISSING_TASK",
                category=IssueCategory.NEEDS_REVIEW,
                dimension=IssueDimension.METADATA,
                severity=IssueSeverity.HIGH,
                episode_id=None,
                title="Missing task description",
                description="metadata.json does not specify a natural-language task instruction for meta/tasks.parquet.",
                auto_fixable=False,
                suggested_actions=[ReviewAction.FILL, ReviewAction.KEEP],
                recommended_action=ReviewAction.FILL,
                details={
                    "field": "task",
                    "default_suggestion": "robot manipulation task",
                    "metadata_path": ir.root_metadata_path,
                },
                resolved=ack,
                resolution="Kept by human reviewer" if ack else None,
            )
        )
        meta_deduction += 4.0
        meta_notes.append("Missing task (-4)")

    # --- 2. 逐 Episode 巡检 ---
    active_episodes = [ep for ep in ir.episodes if not ep.removed_by_user]
    if not active_episodes:
        ep_deduction += 10.0
        ep_notes.append("No active episodes (-10)")

    for ep in active_episodes:
        ep_data: Optional[EpisodeData] = bundle.episodes_data.get(ep.episode_id)

        # 2.1 损坏 Episode 检查
        if ep.is_failed:
            issue_id = f"review::failed_episode::{ep.episode_id}"
            ack = issue_id in bundle.acknowledged_issue_ids
            issues.append(
                Issue(
                    issue_id=issue_id,
                    code="FAILED_EPISODE",
                    category=IssueCategory.NEEDS_REVIEW,
                    dimension=IssueDimension.EPISODES,
                    severity=IssueSeverity.CRITICAL,
                    episode_id=ep.episode_id,
                    title=f"{ep.episode_id}: corrupted or missing files",
                    description=ep.failure_reason or "Episode cannot be decoded",
                    auto_fixable=False,
                    suggested_actions=[ReviewAction.REMOVE, ReviewAction.KEEP],
                    recommended_action=ReviewAction.REMOVE,
                    details={"reason": ep.failure_reason},
                    resolved=ack,
                    resolution="Kept by human reviewer" if ack else None,
                )
            )
            add_ded = min(5.0, 10.0 - failed_ep_ded)
            failed_ep_ded += add_ded
            ep_deduction += add_ded
            ep_notes.append(f"{ep.episode_id} corrupted (-{add_ded:g})")
            continue

        # 2.2 视频维度（20 分）
        vid = ep.video
        if vid is None or not vid.readable:
            video_deduction += 20.0
            video_notes.append(f"{ep.episode_id} unreadable video (-20)")
        else:
            if not ep.filename_normalized and not is_clean_video_filename(vid.original_filename, vid.canonical_filename):
                issues.append(
                    Issue(
                        issue_id=f"safe::filename::{ep.episode_id}",
                        code="MESSY_VIDEO_FILENAME",
                        category=IssueCategory.SAFE_AUTO_FIX,
                        dimension=IssueDimension.VIDEO,
                        severity=IssueSeverity.LOW,
                        episode_id=ep.episode_id,
                        title=f"{ep.episode_id}: non-canonical video filename",
                        description=f"Raw file '{vid.original_filename}' contains spaces, uppercase, or symbols. Will normalize to '{vid.canonical_filename}' on export.",
                        auto_fixable=True,
                        details={
                            "original_filename": vid.original_filename,
                            "canonical_filename": vid.canonical_filename,
                        },
                    )
                )
                add_ded = min(3.0, 6.0 - messy_filename_ded)
                if add_ded > 0:
                    messy_filename_ded += add_ded
                    video_deduction += add_ded
                    video_notes.append(f"{ep.episode_id} messy filename (-{add_ded:g})")

            if vid.fps <= 0 or abs(vid.fps - ir.fps) > FPS_TOLERANCE:
                issues.append(
                    Issue(
                        issue_id=f"safe::fps_mismatch::{ep.episode_id}",
                        code="VIDEO_FPS_MISMATCH",
                        category=IssueCategory.SAFE_AUTO_FIX,
                        dimension=IssueDimension.VIDEO,
                        severity=IssueSeverity.MEDIUM,
                        episode_id=ep.episode_id,
                        title=f"{ep.episode_id}: video FPS mismatch",
                        description=f"Video FPS is {vid.fps}, while dataset target FPS is {ir.fps}.",
                        auto_fixable=True,
                        details={"video_fps": vid.fps, "target_fps": ir.fps},
                    )
                )
                add_ded = min(4.0, 8.0 - fps_anomaly_ded)
                if add_ded > 0:
                    fps_anomaly_ded += add_ded
                    video_deduction += add_ded
                    video_notes.append(f"{ep.episode_id} FPS mismatch (-{add_ded:g})")

        # 决定当前检查所用的数据表：同步后检查 synced_*，同步前检查原始 state_df / action_df
        is_synced = (
            ep.sync_summary.applied
            and ep_data is not None
            and ep_data.synced_state_df is not None
            and ep_data.synced_action_df is not None
        )
        state_df = ep_data.synced_state_df if is_synced else (ep_data.state_df if ep_data else None)
        action_df = ep_data.synced_action_df if is_synced else (ep_data.action_df if ep_data else None)

        if state_df is None or state_df.empty:
            state_deduction += 20.0
            state_notes.append(f"{ep.episode_id} missing state stream (-20)")
            continue
        if action_df is None or action_df.empty:
            action_deduction += 20.0
            action_notes.append(f"{ep.episode_id} missing action stream (-20)")
            continue

        state_unit = "seconds" if (is_synced or ep.timestamps_normalized) else ep.state_info.timestamp_unit
        action_unit = "seconds" if (is_synced or ep.timestamps_normalized) else ep.action_info.timestamp_unit
        state_joints = [c for c in state_df.columns if c != "timestamp"]
        action_joints = [c for c in action_df.columns if c != "timestamp"]

        # 2.3 时间戳维度（20 分）
        if not is_synced:
            # 检查毫秒单位混用
            for sname, unit_val in (("robot_state", state_unit), ("actions", action_unit)):
                if unit_val == "milliseconds":
                    issues.append(
                        Issue(
                            issue_id=f"safe::ts_unit::{ep.episode_id}::{sname}",
                            code="TIMESTAMP_UNIT_MISMATCH",
                            category=IssueCategory.SAFE_AUTO_FIX,
                            dimension=IssueDimension.TIMESTAMPS,
                            severity=IssueSeverity.MEDIUM,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: {sname} timestamps in milliseconds",
                            description=f"Detected millisecond timestamps in {sname} while video timeline is in seconds. Safe to convert to seconds.",
                            auto_fixable=True,
                            details={"stream": sname, "detected_unit": "milliseconds", "target_unit": "seconds"},
                        )
                    )
                    add_ded = min(6.0, 10.0 - unit_mismatch_ded)
                    if add_ded > 0:
                        unit_mismatch_ded += add_ded
                        ts_deduction += add_ded
                        ts_notes.append(f"{ep.episode_id} {sname} ms units (-{add_ded:g})")

            # 检查重复时间戳与非单调时间戳
            for sname, df_cur in (("robot_state", state_df), ("actions", action_df)):
                dup_cnt = int(df_cur["timestamp"].duplicated().sum())
                if dup_cnt > 0:
                    issues.append(
                        Issue(
                            issue_id=f"safe::dup_ts::{ep.episode_id}::{sname}",
                            code="DUPLICATE_TIMESTAMPS",
                            category=IssueCategory.SAFE_AUTO_FIX,
                            dimension=IssueDimension.TIMESTAMPS,
                            severity=IssueSeverity.MEDIUM,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: {dup_cnt} duplicate timestamps in {sname}",
                            description=f"Found {dup_cnt} duplicate timestamp entries in {sname}. Safe to deduplicate deterministically.",
                            auto_fixable=True,
                            details={"stream": sname, "duplicate_count": dup_cnt},
                        )
                    )
                    add_ded = min(3.0, 6.0 - dup_ts_ded)
                    if add_ded > 0:
                        dup_ts_ded += add_ded
                        ts_deduction += add_ded
                        ts_notes.append(f"{ep.episode_id} {sname} duplicate timestamps (-{add_ded:g})")

                ts_vals = df_cur["timestamp"].dropna().to_numpy(dtype=np.float64)
                non_mono = int(np.sum(np.diff(ts_vals) < 0)) if len(ts_vals) > 1 else 0
                if non_mono > 0:
                    issues.append(
                        Issue(
                            issue_id=f"safe::non_mono::{ep.episode_id}::{sname}",
                            code="NON_MONOTONIC_TIMESTAMPS",
                            category=IssueCategory.SAFE_AUTO_FIX,
                            dimension=IssueDimension.TIMESTAMPS,
                            severity=IssueSeverity.MEDIUM,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: non-monotonic timestamps in {sname}",
                            description=f"Found {non_mono} out-of-order timestamp steps in {sname}. Safe to sort chronologically.",
                            auto_fixable=True,
                            details={"stream": sname, "non_monotonic_count": non_mono},
                        )
                    )
                    add_ded = min(4.0, 8.0 - non_mono_ded)
                    if add_ded > 0:
                        non_mono_ded += add_ded
                        ts_deduction += add_ded
                        ts_notes.append(f"{ep.episode_id} {sname} unsorted timestamps (-{add_ded:g})")

            # 检查时钟偏移（actions vs robot_state）
            if not ep.clock_offset_corrected:
                offset_s, offset_method = detect_clock_offset_s(
                    state_df,
                    action_df,
                    state_unit=state_unit,
                    action_unit=action_unit,
                    joint_cols=state_joints,
                )
                if abs(offset_s) > CLOCK_OFFSET_THRESHOLD_S:
                    issues.append(
                        Issue(
                            issue_id=f"safe::clock_offset::{ep.episode_id}",
                            code="CLOCK_OFFSET_DETECTED",
                            category=IssueCategory.SAFE_AUTO_FIX,
                            dimension=IssueDimension.TIMESTAMPS,
                            severity=IssueSeverity.HIGH,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: {offset_s * 1000:+.1f}ms clock offset",
                            description=(
                                f"actions stream is shifted by {offset_s * 1000:+.1f}ms relative to robot_state "
                                f"(detected via {offset_method}). Will be compensated during synchronization."
                            ),
                            auto_fixable=True,
                            details={
                                "offset_s": offset_s,
                                "offset_ms": round(offset_s * 1000.0, 2),
                                "method": offset_method,
                            },
                        )
                    )
                    add_ded = min(6.0, 10.0 - clock_offset_ded)
                    if add_ded > 0:
                        clock_offset_ded += add_ded
                        ts_deduction += add_ded
                        ts_notes.append(f"{ep.episode_id} clock offset {offset_s * 1000:+.0f}ms (-{add_ded:g})")

            # 尚未同步到相机帧率时间轴（100Hz vs 30fps）
            if vid is not None and vid.fps > 0:
                state_hz = ep.state_info.estimated_hz
                if state_hz > 0 and abs(state_hz - vid.fps) > 2.0:
                    issues.append(
                        Issue(
                            issue_id=f"safe::unsynced::{ep.episode_id}",
                            code="UNSYNCED_SAMPLING_RATE",
                            category=IssueCategory.SAFE_AUTO_FIX,
                            dimension=IssueDimension.TIMESTAMPS,
                            severity=IssueSeverity.LOW,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: sensor rate ({state_hz:.0f}Hz) unsynced with video ({vid.fps:.0f}fps)",
                            description=f"Control logs run at ~{state_hz:.0f}Hz and will be linearly resampled onto the exact {vid.fps:.0f}fps camera frame timeline.",
                            auto_fixable=True,
                            details={"state_hz": state_hz, "video_fps": vid.fps},
                        )
                    )
                    if unsynced_ded == 0.0:
                        unsynced_ded = 4.0
                        ts_deduction += 4.0
                        ts_notes.append("Sensors not synced to camera frames (-4)")

            # 视频与状态总时长差检查
            if vid is not None and vid.duration_s > 0:
                s_ts = _normalized_timestamps(state_df, state_unit)
                s_fin = s_ts[np.isfinite(s_ts)]
                if len(s_fin) > 1:
                    s_dur = float(s_fin[-1] - s_fin[0])
                    if abs(vid.duration_s - s_dur) > DURATION_MISMATCH_TOLERANCE_S:
                        add_ded = min(3.0, 6.0 - dur_mismatch_ded)
                        if add_ded > 0:
                            dur_mismatch_ded += add_ded
                            video_deduction += add_ded
                            video_notes.append(f"{ep.episode_id} video/state duration drift (-{add_ded:g})")

        # 2.4 状态维度（20 分）与动作维度（20 分）：NaN 与 尖峰异常值 -> 必须人工审核
        for sname, df_cur, jcols, unit_val, dim in (
            ("robot_state", state_df, state_joints, state_unit, IssueDimension.STATE),
            ("actions", action_df, action_joints, action_unit, IssueDimension.ACTION),
        ):
            ts_sec = _normalized_timestamps(df_cur, unit_val)

            # 2.4a 逐单元格检测 NaN / Inf
            for col in jcols:
                col_vals = df_cur[col].to_numpy(dtype=np.float64)
                bad_indices = np.where(~np.isfinite(col_vals))[0]
                for r_idx in bad_indices:
                    r_idx_int = int(r_idx)
                    t_val = round(float(ts_sec[r_idx_int]), 4) if np.isfinite(ts_sec[r_idx_int]) else None
                    issue_id = f"review::nan::{ep.episode_id}::{sname}::{col}::row_{r_idx_int}"
                    ep_fps = ep.sync_summary.target_fps if is_synced and ep.sync_summary.target_fps > 0 else ir.fps
                    ack = _is_cell_anomaly_acknowledged(
                        bundle, ep_data, issue_id, sname, col, "nan", t_val, ep_fps
                    )
                    issues.append(
                        Issue(
                            issue_id=issue_id,
                            code=f"{sname.upper()}_NAN_VALUE",
                            category=IssueCategory.NEEDS_REVIEW,
                            dimension=dim,
                            severity=IssueSeverity.HIGH,
                            episode_id=ep.episode_id,
                            title=f"{ep.episode_id}: missing {sname} value (NaN) on {col}",
                            description=(
                                f"Detected NaN/Inf in {sname} at row {r_idx_int} (t={t_val}s) on {col}. "
                                f"Requires human approval: Fill (linear interpolation), Remove, or Keep."
                            ),
                            auto_fixable=False,
                            suggested_actions=[ReviewAction.FILL, ReviewAction.REMOVE, ReviewAction.KEEP],
                            recommended_action=ReviewAction.FILL,
                            details={
                                "stream": sname,
                                "column": col,
                                "row_index": r_idx_int,
                                "timestamp_s": t_val,
                                "observed_value": None,
                            },
                            resolved=ack,
                            resolution="Kept by human reviewer" if ack else None,
                        )
                    )
                    if dim == IssueDimension.STATE:
                        add_ded = min(5.0, 12.0 - state_nan_ded)
                        if add_ded > 0:
                            state_nan_ded += add_ded
                            state_deduction += add_ded
                            state_notes.append(f"{ep.episode_id} {col} NaN (-{add_ded:g})")
                    else:
                        add_ded = min(4.0, 10.0 - action_nan_ded)
                        if add_ded > 0:
                            action_nan_ded += add_ded
                            action_deduction += add_ded
                            action_notes.append(f"{ep.episode_id} {col} NaN (-{add_ded:g})")

            # 2.4b 检测尖峰异常值
            outliers = detect_spike_outliers(df_cur, jcols, unit=unit_val)
            for out in outliers:
                r_idx_int = out["row_index"]
                col = out["column"]
                t_val = out["timestamp_s"]
                issue_id = f"review::outlier::{ep.episode_id}::{sname}::{col}::row_{r_idx_int}"
                ep_fps = ep.sync_summary.target_fps if is_synced and ep.sync_summary.target_fps > 0 else ir.fps
                ack = _is_cell_anomaly_acknowledged(
                    bundle, ep_data, issue_id, sname, col, "outlier", t_val, ep_fps
                )
                issues.append(
                    Issue(
                        issue_id=issue_id,
                        code="ACTION_SPIKE_OUTLIER" if dim == IssueDimension.ACTION else "STATE_SPIKE_OUTLIER",
                        category=IssueCategory.NEEDS_REVIEW,
                        dimension=dim,
                        severity=IssueSeverity.CRITICAL,
                        episode_id=ep.episode_id,
                        title=f"{ep.episode_id}: {sname} spike outlier on {col} (t={t_val}s)",
                        description=(
                            f"{col} spiked to {out['observed_value']} at t={t_val}s, far outside expected range "
                            f"{out['expected_range']} (local median ~{out['expected_local']}). "
                            f"Never silently overwritten — approve Fill, Remove, or Keep."
                        ),
                        auto_fixable=False,
                        suggested_actions=[ReviewAction.FILL, ReviewAction.REMOVE, ReviewAction.KEEP],
                        recommended_action=ReviewAction.FILL,
                        details={
                            "stream": sname,
                            **out,
                        },
                        resolved=ack,
                        resolution="Kept by human reviewer" if ack else None,
                    )
                )
                if dim == IssueDimension.STATE:
                    add_ded = min(5.0, 10.0 - state_outlier_ded)
                    if add_ded > 0:
                        state_outlier_ded += add_ded
                        state_deduction += add_ded
                        state_notes.append(f"{ep.episode_id} {col} spike (-{add_ded:g})")
                else:
                    add_ded = min(8.0, 16.0 - action_outlier_ded)
                    if add_ded > 0:
                        action_outlier_ded += add_ded
                        action_deduction += add_ded
                        action_notes.append(f"{ep.episode_id} {col} spike {out['observed_value']} (-{add_ded:g})")

        # 2.5 Episodes 维度（10 分）：首尾静止空闲帧检测（按列量纲统一折算到弧度标尺，兼容角度制真机）
        if not ep.trim_summary.applied:
            s_ts = _normalized_timestamps(state_df, state_unit)
            s_vals = normalize_joint_matrix_to_radians(state_df, state_joints)
            idle_info = detect_idle_bounds(s_ts, s_vals)
            if idle_info["has_excess_idle"]:
                issues.append(
                    Issue(
                        issue_id=f"safe::idle_frames::{ep.episode_id}",
                        code="IDLE_LEADING_TRAILING_FRAMES",
                        category=IssueCategory.SAFE_AUTO_FIX,
                        dimension=IssueDimension.EPISODES,
                        severity=IssueSeverity.LOW,
                        episode_id=ep.episode_id,
                        title=f"{ep.episode_id}: leading/trailing idle margins",
                        description=(
                            f"Detected {idle_info['leading_idle_s']:.2f}s leading and {idle_info['trailing_idle_s']:.2f}s trailing idle segments. "
                            f"Will trim after sync while preserving {IDLE_PAD_FRAMES} safety pad frames per side."
                        ),
                        auto_fixable=True,
                        details=idle_info,
                    )
                )
                add_ded = min(2.0, 6.0 - idle_ep_ded)
                if add_ded > 0:
                    idle_ep_ded += add_ded
                    ep_deduction += add_ded
                    ep_notes.append(f"{ep.episode_id} idle margins (-{add_ded:g})")

        # 2.6 物理运动学与策略可训练性诊断（速度/Jerk/跟踪误差/夹爪抖动）
        ep_unresolved_reviews = sum(
            1
            for i in issues
            if i.episode_id == ep.episode_id and i.category == IssueCategory.NEEDS_REVIEW and not i.resolved
        )
        ep_has_offset = any(
            i.episode_id == ep.episode_id and i.code == "CLOCK_OFFSET_DETECTED"
            for i in issues
        )
        ep.kinematics = analyze_episode_kinematics(
            state_df=state_df,
            action_df=action_df,
            state_unit=state_unit,
            action_unit=action_unit,
            unresolved_review_count=ep_unresolved_reviews,
            has_clock_offset=ep_has_offset,
        )
        if ep.kinematics.joint_unit != "unknown":
            ir.detected_joint_unit = ep.kinematics.joint_unit

    # --- 3. 汇总 100 分制评分 ---
    video_dim = DimensionScore(
        dimension=IssueDimension.VIDEO,
        score=round(max(0.0, 20.0 - video_deduction), 1),
        max_score=20.0,
        deductions=video_notes,
    )
    ts_dim = DimensionScore(
        dimension=IssueDimension.TIMESTAMPS,
        score=round(max(0.0, 20.0 - ts_deduction), 1),
        max_score=20.0,
        deductions=ts_notes,
    )
    state_dim = DimensionScore(
        dimension=IssueDimension.STATE,
        score=round(max(0.0, 20.0 - state_deduction), 1),
        max_score=20.0,
        deductions=state_notes,
    )
    action_dim = DimensionScore(
        dimension=IssueDimension.ACTION,
        score=round(max(0.0, 20.0 - action_deduction), 1),
        max_score=20.0,
        deductions=action_notes,
    )
    ep_dim = DimensionScore(
        dimension=IssueDimension.EPISODES,
        score=round(max(0.0, 10.0 - ep_deduction), 1),
        max_score=10.0,
        deductions=ep_notes,
    )
    meta_dim = DimensionScore(
        dimension=IssueDimension.METADATA,
        score=round(max(0.0, 10.0 - meta_deduction), 1),
        max_score=10.0,
        deductions=meta_notes,
    )

    total = round(
        video_dim.score
        + ts_dim.score
        + state_dim.score
        + action_dim.score
        + ep_dim.score
        + meta_dim.score,
        1,
    )

    safe_issues = [i for i in issues if i.category == IssueCategory.SAFE_AUTO_FIX]
    review_issues = [i for i in issues if i.category == IssueCategory.NEEDS_REVIEW]

    score = QualityScore(
        total=total,
        grade=_grade_from_score(total),  # type: ignore[arg-type]
        video=video_dim,
        timestamps=ts_dim,
        state=state_dim,
        action=action_dim,
        episodes=ep_dim,
        metadata=meta_dim,
        safe_issue_count=len(safe_issues),
        review_issue_count=len([i for i in review_issues if not i.resolved]),
    )

    return InspectionReport(
        score=score,
        issues=issues,
        safe_auto_fix_issues=safe_issues,
        needs_review_issues=review_issues,
    )
