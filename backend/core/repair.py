"""
RoboQA Studio - Repair Engine (Safe Auto-Fix + Human-in-the-Loop Review)

严格执行确定性修复边界：
1. 人工审核决策（ReviewDecision: Keep / Remove / Fill）：
   - 仅对用户明确提交决策的 needs_review 问题执行处理；
   - 未获决策的尖峰异常值、NaN、缺失元数据、损坏 episode 绝不被静默修改。
2. 安全自动修复（apply_safe_fixes=True）：
   - 规范化视频目标文件名（不改原文件）；
   - 时间戳毫秒 -> 秒单位换算；
   - 非单调时间戳排序与重复时间戳去重。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.core.ingest import DatasetBundle
from backend.core.schemas import (
    InspectionReport,
    Issue,
    IssueCategory,
    OperationRecord,
    ReviewAction,
    ReviewDecision,
)


def _interpolate_single_cell(series: pd.Series, timestamps: np.ndarray, row_idx: int) -> float:
    """用左右最近的有效邻居按时间戳线性插值填补单个单元格。"""
    vals = series.to_numpy(dtype=np.float64)
    n = len(vals)
    left_idx: Optional[int] = None
    right_idx: Optional[int] = None

    for i in range(row_idx - 1, -1, -1):
        if np.isfinite(vals[i]) and np.isfinite(timestamps[i]):
            left_idx = i
            break
    for i in range(row_idx + 1, n):
        if np.isfinite(vals[i]) and np.isfinite(timestamps[i]):
            right_idx = i
            break

    if left_idx is not None and right_idx is not None:
        t_cur = timestamps[row_idx]
        t_l = timestamps[left_idx]
        t_r = timestamps[right_idx]
        if np.isfinite(t_cur) and t_r > t_l:
            alpha = (t_cur - t_l) / (t_r - t_l)
            return float(vals[left_idx] + alpha * (vals[right_idx] - vals[left_idx]))
        return float(0.5 * (vals[left_idx] + vals[right_idx]))
    if left_idx is not None:
        return float(vals[left_idx])
    if right_idx is not None:
        return float(vals[right_idx])
    return 0.0


def apply_human_review_decisions(
    bundle: DatasetBundle,
    inspection: InspectionReport,
    decisions: List[ReviewDecision],
) -> DatasetBundle:
    """
    在原数据副本上应用人工审核决策（Keep / Remove / Fill）。
    按 issue_id 精确匹配；必须在行级去重/裁剪之前执行，确保 row_index 严格对应。
    """
    if not decisions:
        return bundle

    issue_map: Dict[str, Issue] = {i.issue_id: i for i in inspection.issues}
    # 记录按 (episode_id, stream) 分组待删除的行索引，批量删除避免索引漂移
    rows_to_drop: Dict[Tuple[str, str], set[int]] = {}

    for dec in decisions:
        issue = issue_map.get(dec.issue_id)
        if issue is None:
            bundle.operations.append(
                OperationRecord(
                    stage="human_review",
                    operation="unmatched_decision_ignored",
                    details={"issue_id": dec.issue_id, "action": dec.action.value},
                )
            )
            continue

        if issue.category != IssueCategory.NEEDS_REVIEW:
            continue

        # 1. 元数据缺失（robot_type / task）
        if issue.code in {"MISSING_ROBOT_TYPE", "MISSING_TASK"}:
            field_name = issue.details.get("field")
            if dec.action == ReviewAction.FILL:
                val = dec.fill_value
                if val is None or str(val).strip() == "":
                    val = issue.details.get("default_suggestion", "unknown")
                val_str = str(val).strip()
                if field_name == "robot_type":
                    bundle.ir.robot_type = val_str
                    bundle.ir.root_metadata["robot_type"] = val_str
                    for ep in bundle.ir.episodes:
                        ep.metadata["robot_type"] = val_str
                elif field_name == "task":
                    bundle.ir.task = val_str
                    bundle.ir.root_metadata["task"] = val_str
                    for ep in bundle.ir.episodes:
                        ep.metadata["task"] = val_str
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        operation="fill_metadata",
                        details={
                            "issue_id": dec.issue_id,
                            "field": field_name,
                            "value": val_str,
                            "note": dec.note,
                        },
                    )
                )
            elif dec.action == ReviewAction.KEEP:
                bundle.acknowledged_issue_ids.add(dec.issue_id)
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        operation="keep_missing_metadata",
                        details={"issue_id": dec.issue_id, "field": field_name, "note": dec.note},
                    )
                )
            continue

        # 2. 损坏 Episode
        if issue.code == "FAILED_EPISODE" and issue.episode_id:
            target_ep = next((e for e in bundle.ir.episodes if e.episode_id == issue.episode_id), None)
            if target_ep is None:
                continue
            if dec.action == ReviewAction.REMOVE:
                target_ep.removed_by_user = True
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=issue.episode_id,
                        operation="remove_failed_episode",
                        details={"issue_id": dec.issue_id, "reason": target_ep.failure_reason, "note": dec.note},
                    )
                )
            elif dec.action == ReviewAction.KEEP:
                bundle.acknowledged_issue_ids.add(dec.issue_id)
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=issue.episode_id,
                        operation="keep_failed_episode",
                        details={"issue_id": dec.issue_id, "note": dec.note},
                    )
                )
            continue

        # 3. 表格级 NaN 或 动作/状态尖峰异常值
        if issue.episode_id and issue.details.get("stream") in {"robot_state", "actions"}:
            ep_id = issue.episode_id
            stream = str(issue.details["stream"])
            col = str(issue.details["column"])
            row_idx = int(issue.details["row_index"])
            ep_data = bundle.episodes_data.get(ep_id)
            if ep_data is None:
                continue
            df = ep_data.state_df if stream == "robot_state" else ep_data.action_df
            if df is None or row_idx < 0 or row_idx >= len(df) or col not in df.columns:
                continue

            if dec.action == ReviewAction.KEEP:
                bundle.acknowledged_issue_ids.add(dec.issue_id)
                ep_data.acknowledged_issue_ids.add(dec.issue_id)
                raw_ts = issue.details.get("timestamp_s")
                ep_data.acknowledged_anomalies.append(
                    {
                        "issue_id": dec.issue_id,
                        "stream": stream,
                        "column": col,
                        "kind": "nan" if "NAN" in issue.code else "outlier",
                        "timestamp_s": float(raw_ts) if raw_ts is not None else None,
                    }
                )
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=ep_id,
                        operation="keep_cell_anomaly",
                        details={
                            "issue_id": dec.issue_id,
                            "stream": stream,
                            "column": col,
                            "row_index": row_idx,
                            "observed_value": issue.details.get("observed_value"),
                            "note": dec.note,
                        },
                    )
                )
            elif dec.action == ReviewAction.REMOVE:
                rows_to_drop.setdefault((ep_id, stream), set()).add(row_idx)
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=ep_id,
                        operation="remove_anomalous_row",
                        details={
                            "issue_id": dec.issue_id,
                            "stream": stream,
                            "column": col,
                            "row_index": row_idx,
                            "timestamp_s": issue.details.get("timestamp_s"),
                            "observed_value": issue.details.get("observed_value"),
                            "note": dec.note,
                        },
                    )
                )
            elif dec.action == ReviewAction.FILL:
                old_val = df.at[row_idx, col]
                if dec.fill_value is not None:
                    new_val = float(dec.fill_value)
                    fill_method = "manual_value"
                else:
                    # 先临时置为 NaN，防止尖峰本身干扰邻居插值
                    ts_arr = df["timestamp"].to_numpy(dtype=np.float64)
                    temp_series = df[col].copy()
                    temp_series.iloc[row_idx] = np.nan
                    new_val = _interpolate_single_cell(temp_series, ts_arr, row_idx)
                    fill_method = "linear_interpolation"

                df.at[row_idx, col] = new_val
                bundle.operations.append(
                    OperationRecord(
                        stage="human_review",
                        episode_id=ep_id,
                        operation="fill_cell_anomaly",
                        details={
                            "issue_id": dec.issue_id,
                            "stream": stream,
                            "column": col,
                            "row_index": row_idx,
                            "timestamp_s": issue.details.get("timestamp_s"),
                            "old_value": None if pd.isna(old_val) else round(float(old_val), 4),
                            "new_value": round(float(new_val), 4),
                            "fill_method": fill_method,
                            "note": dec.note,
                        },
                    )
                )

    # 批量执行行删除，避免删除过程中行号偏移
    for (ep_id, stream), idx_set in rows_to_drop.items():
        ep_data = bundle.episodes_data.get(ep_id)
        if ep_data is None:
            continue
        if stream == "robot_state" and ep_data.state_df is not None:
            ep_data.state_df = ep_data.state_df.drop(index=sorted(idx_set)).reset_index(drop=True)
        elif stream == "actions" and ep_data.action_df is not None:
            ep_data.action_df = ep_data.action_df.drop(index=sorted(idx_set)).reset_index(drop=True)

    return bundle


def apply_safe_auto_fixes(bundle: DatasetBundle) -> DatasetBundle:
    """
    执行确定性安全自动修复（绝不篡改正常轨迹值或未审批的异常值）：
    1. 标记视频目标规范文件名（不触碰原始磁盘文件）；
    2. 毫秒时间戳换算为秒；
    3. 丢弃 timestamp 本身为 NaN 的坏行、按时间升序重排、去除完全重复的时间戳行。
    """
    for ep in bundle.ir.episodes:
        if ep.removed_by_user or ep.is_failed:
            continue
        ep_data = bundle.episodes_data.get(ep.episode_id)
        if ep_data is None:
            continue

        # 1. 视频文件名规范化（导出阶段将按 canonical_filename 写入新目录）
        if ep.video is not None and not ep.filename_normalized:
            ep.filename_normalized = True
            bundle.operations.append(
                OperationRecord(
                    stage="safe_fix",
                    episode_id=ep.episode_id,
                    operation="normalize_video_filename",
                    details={
                        "original_filename": ep.video.original_filename,
                        "canonical_filename": ep.video.canonical_filename,
                    },
                )
            )

        # 2 & 3. 表格时间戳单位标准化、排序与去重
        for stream_name, table_info in (("robot_state", ep.state_info), ("actions", ep.action_info)):
            df = ep_data.state_df if stream_name == "robot_state" else ep_data.action_df
            if df is None or df.empty:
                continue

            # 毫秒 -> 秒
            if table_info.timestamp_unit == "milliseconds":
                df["timestamp"] = df["timestamp"].astype(float) / 1000.0
                table_info.timestamp_unit = "seconds"
                bundle.operations.append(
                    OperationRecord(
                        stage="safe_fix",
                        episode_id=ep.episode_id,
                        operation="normalize_timestamp_unit",
                        details={"stream": stream_name, "from": "milliseconds", "to": "seconds"},
                    )
                )

            # 按时间排序（若非单调）
            ts_vals = df["timestamp"].to_numpy(dtype=np.float64)
            finite_ts = ts_vals[np.isfinite(ts_vals)]
            if len(finite_ts) > 1 and np.any(np.diff(finite_ts) < 0):
                df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
                bundle.operations.append(
                    OperationRecord(
                        stage="safe_fix",
                        episode_id=ep.episode_id,
                        operation="sort_timestamps",
                        details={"stream": stream_name},
                    )
                )

            # 去除重复时间戳
            dup_count = int(df["timestamp"].duplicated().sum())
            if dup_count > 0:
                df = df.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
                table_info.duplicate_timestamp_count = 0
                ep.duplicates_removed = True
                bundle.operations.append(
                    OperationRecord(
                        stage="safe_fix",
                        episode_id=ep.episode_id,
                        operation="deduplicate_timestamps",
                        details={"stream": stream_name, "removed_rows": dup_count},
                    )
                )

            table_info.row_count = len(df)
            if stream_name == "robot_state":
                ep_data.state_df = df
            else:
                ep_data.action_df = df

        ep.timestamps_normalized = True

    return bundle
