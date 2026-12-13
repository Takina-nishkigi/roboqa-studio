"""
RoboQA Studio - Timestamp Synchronization & Episode Segmentation (STRICT: Sync BEFORE Segment)

严格执行流水线顺序：
1. Stage 3 — Timestamp Synchronization（时间同步）：
   - 将高频 robot_state 与 actions 按检测到的时钟偏移量对齐；
   - 通过保留未审批 NaN 的线性插值，重采样到相机精确帧时间轴（如 30fps）。
2. Stage 4 — Episode Segmentation（空闲帧裁剪与分段）：
   - 仅在同步完成后执行（运行时强制校验 Sync BEFORE Segment）；
   - 基于关节空间位移阈值裁剪首尾静止空闲段，保留首尾安全过渡帧并记录精确视频帧切片范围 [start_frame, end_frame)。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.core.ingest import DatasetBundle
from backend.core.kinematics import normalize_joint_matrix_to_radians
from backend.core.repair import apply_human_review_decisions, apply_safe_auto_fixes
from backend.core.schemas import (
    InspectionReport,
    OperationRecord,
    ReviewDecision,
    SyncSummary,
    TrimSummary,
)
from backend.core.validator import (
    CLOCK_OFFSET_THRESHOLD_S,
    IDLE_DISPLACEMENT_THRESHOLD,
    IDLE_PAD_FRAMES,
    detect_clock_offset_s,
    detect_idle_bounds,
    validate_dataset,
)


def _nan_preserving_linear_interp(
    src_t: np.ndarray,
    src_v: np.ndarray,
    dst_t: np.ndarray,
) -> np.ndarray:
    """
    严格遵守“不静默掩盖未审批 NaN”的线性插值：
    - 当目标时刻 dst_t 两侧紧邻采样点均有限时，执行标准线性插值；
    - 当任一紧邻采样点为 NaN（即人类尚未批准 Fill/Remove）时，输出保持 NaN；
    - 当 dst_t 超出源时间区间两端时，采用端点钳位（clamping）。
    """
    n_src = len(src_t)
    out = np.empty(len(dst_t), dtype=np.float64)
    if n_src == 0:
        out.fill(np.nan)
        return out
    if n_src == 1:
        out.fill(src_v[0])
        return out

    idx_right = np.searchsorted(src_t, dst_t, side="left")

    for i, t in enumerate(dst_t):
        r = int(idx_right[i])
        if r <= 0:
            out[i] = src_v[0]
            continue
        if r >= n_src:
            out[i] = src_v[-1]
            continue

        # 若目标时刻恰好命中某个源样本（误差 < 1e-9s），直接取值（避免邻点影响）
        if abs(src_t[r] - t) < 1e-9:
            out[i] = src_v[r]
            continue
        l = r - 1
        if abs(src_t[l] - t) < 1e-9:
            out[i] = src_v[l]
            continue

        vl = src_v[l]
        vr = src_v[r]
        if not (np.isfinite(vl) and np.isfinite(vr)):
            out[i] = np.nan
            continue

        dt = src_t[r] - src_t[l]
        if dt <= 0:
            out[i] = vl
        else:
            alpha = (t - src_t[l]) / dt
            out[i] = vl + alpha * (vr - vl)

    return out


def _resample_table_to_timeline(
    df: pd.DataFrame,
    src_timestamps_s: np.ndarray,
    target_timestamps_s: np.ndarray,
) -> Tuple[pd.DataFrame, float]:
    """将单个表格按给定时间轴重采样，并返回最大邻近时间间隔（max_dt_s）。"""
    joint_cols = [c for c in df.columns if c != "timestamp"]

    # 过滤掉 timestamp 本身为 NaN 的行并按时间排序、去重
    valid_ts_mask = np.isfinite(src_timestamps_s)
    work_t = src_timestamps_s[valid_ts_mask]
    work_df = df.loc[valid_ts_mask].reset_index(drop=True)

    order = np.argsort(work_t, kind="mergesort")
    work_t = work_t[order]
    work_df = work_df.iloc[order].reset_index(drop=True)

    # 若存在完全相同时间戳（如 apply_safe_fixes=False 时），仅在插值视图去重
    _, uniq_idx = np.unique(work_t, return_index=True)
    work_t = work_t[uniq_idx]
    work_df = work_df.iloc[uniq_idx].reset_index(drop=True)

    synced_data = {"timestamp": np.round(target_timestamps_s, 6)}
    for col in joint_cols:
        src_v = work_df[col].to_numpy(dtype=np.float64)
        synced_data[col] = _nan_preserving_linear_interp(work_t, src_v, target_timestamps_s)

    # 计算每个目标帧到最近源样本的最大时间差（衡量同步精度）
    if len(work_t) > 0:
        idx_r = np.clip(np.searchsorted(work_t, target_timestamps_s), 0, len(work_t) - 1)
        idx_l = np.clip(idx_r - 1, 0, len(work_t) - 1)
        nearest_dt = np.minimum(
            np.abs(target_timestamps_s - work_t[idx_r]),
            np.abs(target_timestamps_s - work_t[idx_l]),
        )
        max_dt = float(np.max(nearest_dt)) if len(nearest_dt) > 0 else 0.0
    else:
        max_dt = 0.0

    return pd.DataFrame(synced_data), round(max_dt, 6)


def synchronize_episodes(
    bundle: DatasetBundle,
    apply_clock_offset_fix: bool = True,
) -> DatasetBundle:
    """
    Stage 3：将每个有效 episode 的高频 robot_state 和 actions 对齐并重采样到相机帧时间轴。
    """
    for ep in bundle.ir.episodes:
        if ep.removed_by_user or ep.is_failed or ep.video is None or not ep.video.readable:
            continue
        ep_data = bundle.episodes_data.get(ep.episode_id)
        if ep_data is None or ep_data.state_df is None or ep_data.action_df is None:
            continue

        target_fps = ep.video.fps if ep.video.fps > 0 else bundle.ir.fps
        n_frames = ep.video.frame_count
        if n_frames <= 0 or target_fps <= 0:
            continue

        # 若原始单位仍为毫秒（例如跳过 safe_fix 时），临时换算为秒用于只读同步
        state_scale = 1000.0 if ep.state_info.timestamp_unit == "milliseconds" else 1.0
        action_scale = 1000.0 if ep.action_info.timestamp_unit == "milliseconds" else 1.0

        state_ts_raw = ep_data.state_df["timestamp"].to_numpy(dtype=np.float64) / state_scale
        action_ts_raw = ep_data.action_df["timestamp"].to_numpy(dtype=np.float64) / action_scale

        # 检测 actions 相对 robot_state 的时钟偏移
        detected_offset_s, offset_method = detect_clock_offset_s(
            ep_data.state_df,
            ep_data.action_df,
            state_unit=ep.state_info.timestamp_unit,
            action_unit=ep.action_info.timestamp_unit,
            joint_cols=[c for c in ep_data.state_df.columns if c != "timestamp"],
        )

        applied_offset_s = 0.0
        if apply_clock_offset_fix and abs(detected_offset_s) > CLOCK_OFFSET_THRESHOLD_S:
            action_ts_aligned = action_ts_raw - detected_offset_s
            applied_offset_s = detected_offset_s
            ep.clock_offset_corrected = True
        else:
            action_ts_aligned = action_ts_raw

        # 将时间轴平移至相对 episode 起点（t=0 对齐首帧）
        finite_state_ts = state_ts_raw[np.isfinite(state_ts_raw)]
        t_origin = float(finite_state_ts[0]) if len(finite_state_ts) > 0 else 0.0
        state_ts_rel = state_ts_raw - t_origin
        action_ts_rel = action_ts_aligned - t_origin

        # 构造相机帧精确时间轴
        frame_timestamps = np.arange(n_frames, dtype=np.float64) / target_fps

        synced_state_df, max_state_dt = _resample_table_to_timeline(
            ep_data.state_df, state_ts_rel, frame_timestamps
        )
        synced_action_df, max_action_dt = _resample_table_to_timeline(
            ep_data.action_df, action_ts_rel, frame_timestamps
        )

        ep_data.synced_timestamps = frame_timestamps
        ep_data.synced_state_df = synced_state_df
        ep_data.synced_action_df = synced_action_df

        # 同步平移人工 Keep 的异常时间戳签名，保证重采样后仍可与对应帧匹配
        for rec in ep_data.acknowledged_anomalies:
            if rec.get("timestamp_s") is not None:
                shift_s = t_origin + (applied_offset_s if rec.get("stream") == "actions" else 0.0)
                rec["timestamp_s"] = round(float(rec["timestamp_s"]) - shift_s, 6)

        ep.sync_summary = SyncSummary(
            applied=True,
            target_fps=round(target_fps, 4),
            detected_clock_offset_s=detected_offset_s,
            applied_clock_offset_s=applied_offset_s,
            interpolation_method="nan_preserving_linear",
            synced_frame_count=n_frames,
            max_state_dt_s=max_state_dt,
            max_action_dt_s=max_action_dt,
        )

        bundle.operations.append(
            OperationRecord(
                stage="sync",
                episode_id=ep.episode_id,
                operation="synchronize_to_camera_timeline",
                details={
                    "target_fps": round(target_fps, 4),
                    "synced_frames": n_frames,
                    "detected_clock_offset_ms": round(detected_offset_s * 1000.0, 2),
                    "applied_clock_offset_ms": round(applied_offset_s * 1000.0, 2),
                    "offset_method": offset_method,
                    "max_state_dt_ms": round(max_state_dt * 1000.0, 3),
                    "max_action_dt_ms": round(max_action_dt * 1000.0, 3),
                },
            )
        )

    return bundle


def segment_and_trim_episodes(
    bundle: DatasetBundle,
    displacement_threshold: float = IDLE_DISPLACEMENT_THRESHOLD,
    pad_frames: int = IDLE_PAD_FRAMES,
) -> DatasetBundle:
    """
    Stage 4：在时间同步完成之后裁剪首尾静止空闲帧（严格校验 Sync BEFORE Segment）。
    """
    for ep in bundle.ir.episodes:
        if ep.removed_by_user or ep.is_failed:
            continue
        ep_data = bundle.episodes_data.get(ep.episode_id)
        if ep_data is None:
            continue

        if not ep.sync_summary.applied or ep_data.synced_state_df is None or ep_data.synced_action_df is None:
            raise RuntimeError(
                f"Pipeline order violation (Sync BEFORE Segment): episode '{ep.episode_id}' must be synchronized before trimming."
            )

        orig_n = len(ep_data.synced_state_df)
        ts_arr = ep_data.synced_timestamps
        if ts_arr is None or orig_n == 0:
            continue

        joint_cols = [c for c in ep_data.synced_state_df.columns if c != "timestamp"]
        state_vals = normalize_joint_matrix_to_radians(ep_data.synced_state_df, joint_cols)

        bounds = detect_idle_bounds(
            timestamps_s=ts_arr,
            state_values=state_vals,
            displacement_threshold=displacement_threshold,
            pad_frames=pad_frames,
        )

        if bounds["has_excess_idle"]:
            start_f = int(bounds["start_idx"])
            end_f = int(bounds["end_idx"])
        else:
            start_f = 0
            end_f = orig_n

        kept_n = end_f - start_f
        target_fps = ep.sync_summary.target_fps if ep.sync_summary.target_fps > 0 else bundle.ir.fps
        new_ts = np.arange(kept_n, dtype=np.float64) / target_fps

        ep_data.synced_state_df = (
            ep_data.synced_state_df.iloc[start_f:end_f].copy().reset_index(drop=True)
        )
        ep_data.synced_action_df = (
            ep_data.synced_action_df.iloc[start_f:end_f].copy().reset_index(drop=True)
        )
        ep_data.synced_state_df["timestamp"] = np.round(new_ts, 6)
        ep_data.synced_action_df["timestamp"] = np.round(new_ts, 6)
        ep_data.synced_timestamps = new_ts

        if start_f > 0 and target_fps > 0:
            trim_shift_s = start_f / target_fps
            for rec in ep_data.acknowledged_anomalies:
                if rec.get("timestamp_s") is not None:
                    rec["timestamp_s"] = round(float(rec["timestamp_s"]) - trim_shift_s, 6)

        ep.trim_summary = TrimSummary(
            applied=True,
            original_frame_count=orig_n,
            start_frame=start_f,
            end_frame=end_f,
            kept_frame_count=kept_n,
            trimmed_leading_frames=start_f,
            trimmed_trailing_frames=orig_n - end_f,
            idle_displacement_threshold=displacement_threshold,
            pad_frames=pad_frames,
        )

        bundle.operations.append(
            OperationRecord(
                stage="segment",
                episode_id=ep.episode_id,
                operation="trim_idle_frames",
                details={
                    "original_frames": orig_n,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "kept_frames": kept_n,
                    "trimmed_leading_frames": start_f,
                    "trimmed_trailing_frames": orig_n - end_f,
                },
            )
        )

    return bundle


def run_processing_pipeline(
    raw_bundle: DatasetBundle,
    before_report: InspectionReport,
    apply_safe_fixes: bool = True,
    review_decisions: Optional[List[ReviewDecision]] = None,
    trim_idle_frames: Optional[bool] = None,
    excluded_episode_ids: Optional[List[str]] = None,
) -> Tuple[DatasetBundle, InspectionReport]:
    """
    在原始 DatasetBundle 的深拷贝上执行完整确定性处理流水线（非破坏性）：
      1. 应用人工审核决策（Keep / Remove / Fill）与人工手动剔除的失败 episode
      2. 若 apply_safe_fixes=True：执行安全自动修复
      3. Sync：对齐时钟偏移并将高频状态/动作重采样到相机帧时间轴
      4. Segment：若启用空闲帧裁剪，裁剪首尾静止帧（严格在 Sync 之后）
      5. Re-validate：重新计算处理后的 100 分质量评分与剩余 Issues
    """
    processed = raw_bundle.clone()
    decisions = review_decisions or []

    # 0. 应用人类观看视频后主动标记剔除的 episode（可追溯记入 manifest）
    if excluded_episode_ids:
        excl_set = set(excluded_episode_ids)
        for ep in processed.ir.episodes:
            if ep.episode_id in excl_set and not ep.removed_by_user:
                ep.removed_by_user = True
                processed.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=ep.episode_id,
                        operation="exclude_episode_manually",
                        details={"reason": "Marked as excluded by human reviewer during visual inspection"},
                    )
                )

    # 1. 人工审核决策（在行级去重之前执行，保持 row_index 与原始报告精确对齐）
    if decisions:
        processed = apply_human_review_decisions(processed, before_report, decisions)

    # 2. 安全自动修复
    if apply_safe_fixes:
        processed = apply_safe_auto_fixes(processed)

    # 3. 时间同步（Sync）
    if apply_safe_fixes:
        processed = synchronize_episodes(processed, apply_clock_offset_fix=True)

        # 4. 分段与空闲帧裁剪（Segment，严格在 Sync 之后）
        should_trim = apply_safe_fixes if trim_idle_frames is None else trim_idle_frames
        if should_trim:
            processed = segment_and_trim_episodes(processed)

    # 5. 处理后重评（After Score）
    after_report = validate_dataset(processed)
    return processed, after_report
