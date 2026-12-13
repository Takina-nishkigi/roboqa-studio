"""
RoboQA Studio - Non-Destructive Exporter (LeRobot v3 + Raw Cleaned + Processing Manifest)

核心保证：
1. 严禁覆写原始输入目录（路径级强校验）；
2. 仅导出 MVP 范围内的两种格式：
   - `lerobot_v3`（Parquet + MP4 + meta/info.json + meta/stats.json + meta/tasks.parquet + meta/episodes/...）
   - `raw_cleaned`（规范文件名 MP4 + 已同步裁剪的 CSV + 补全后的 metadata.json）
3. 自动生成 `processing_manifest.json`，完整记录操作日志、人工审核决策、前后评分以及所有输入/输出文件 SHA256。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.core.ingest import DatasetBundle, compute_sha256
from backend.core.schemas import (
    EpisodeIR,
    InspectionReport,
    OperationRecord,
    ProcessingManifest,
    ReviewDecision,
)

# 串行化视频编码器调用，防止并发线程同时打开 OpenCV MSMF / FFmpeg 造成死锁或文件锁冲突
_VIDEO_ENCODE_LOCK = threading.RLock()


def _create_cv_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> Tuple[cv2.VideoWriter, str]:
    """创建优先浏览器兼容 H.264 的 OpenCV VideoWriter。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        (cv2.CAP_MSMF, "H264", "opencv_msmf_h264"),
        (cv2.CAP_ANY, "avc1", "opencv_avc1"),
        (cv2.CAP_ANY, "mp4v", "opencv_mp4v"),
    ]
    for api_pref, fourcc_str, label in candidates:
        writer = cv2.VideoWriter(
            str(output_path),
            api_pref,
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, label
        writer.release()
    raise RuntimeError(f"Unable to initialize video writer: {output_path}")


def _slice_video_with_ffmpeg(
    src_path: Path,
    dst_path: Path,
    start_frame: int,
    end_frame: int,
    fps: float,
) -> bool:
    """若系统存在 ffmpeg，则使用 ffmpeg 精确按帧切片并转码为标准 H.264 yuv420p。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # select='between(n,start,end-1)' 精确选帧，setpts 重置时间戳从 0 开始
    vf = f"select='between(n\\,{start_frame}\\,{end_frame - 1})',setpts=N/({fps}*TB)"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vf",
        vf,
        "-r",
        f"{fps:.6f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0
    except Exception:
        return False


def _transcode_mp4_to_h264_ffmpeg(mp4_path: Path) -> bool:
    """当 OpenCV 在 Linux 容器下退回到 mp4v 时，使用 ffmpeg 转为标准浏览器兼容 H.264。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not mp4_path.exists() or mp4_path.stat().st_size == 0:
        return False
    tmp_h264 = mp4_path.with_name(f"{mp4_path.stem}_{uuid.uuid4().hex[:6]}_h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(mp4_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_h264),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if proc.returncode == 0 and tmp_h264.exists() and tmp_h264.stat().st_size > 0:
            tmp_h264.replace(mp4_path)
            return True
        tmp_h264.unlink(missing_ok=True)
        return False
    except Exception:
        tmp_h264.unlink(missing_ok=True)
        return False


def _read_video_frame_slice(
    src_path: Path,
    start_frame: int,
    end_frame: int,
) -> Tuple[List[np.ndarray], int, int]:
    """使用 OpenCV 精确读取 [start_frame, end_frame) 帧切片。"""
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open source video: {src_path}")

    frames: List[np.ndarray] = []
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    try:
        idx = 0
        while idx < end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start_frame:
                frames.append(frame)
            idx += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Empty video frame slice: {src_path} [{start_frame}, {end_frame})")
    if width <= 0 or height <= 0:
        height, width = frames[0].shape[:2]
    return frames, width, height


def write_sliced_video(
    src_path: Path,
    dst_path: Path,
    start_frame: int,
    end_frame: int,
    fps: float,
) -> Tuple[int, str]:
    """
    导出单 episode 切片视频（优先 ffmpeg，无 ffmpeg 时回退 OpenCV H.264）。
    返回 (实际写入帧数, 编码后端标识)。
    """
    expected_frames = max(0, end_frame - start_frame)
    if expected_frames == 0:
        raise ValueError(f"Invalid frame slice interval: [{start_frame}, {end_frame})")

    with _VIDEO_ENCODE_LOCK:
        if _slice_video_with_ffmpeg(src_path, dst_path, start_frame, end_frame, fps):
            return expected_frames, "ffmpeg_libx264"

        frames, width, height = _read_video_frame_slice(src_path, start_frame, end_frame)
        writer, backend_label = _create_cv_video_writer(dst_path, fps, width, height)
        try:
            for fr in frames:
                writer.write(fr)
        finally:
            writer.release()
        return len(frames), backend_label


def _write_concatenated_chunk_video(
    slices: Sequence[Tuple[Path, int, int]],
    dst_path: Path,
    fps: float,
) -> Tuple[List[int], int, int, str]:
    """
    将多个 episode 的裁剪后帧序列流式顺序拼接为 LeRobot v3 单个 chunk MP4 视频。
    逐帧读取并即时写入，避免在低内存容器（如 Render 512MB）中缓存整段原始帧导致 OOM。
    返回 (各 episode 实际写入帧数列表, width, height, backend_label)。
    """
    per_ep_counts: List[int] = []
    writer: Optional[cv2.VideoWriter] = None
    backend_label = "opencv_msmf_h264"
    target_w, target_h = 0, 0

    with _VIDEO_ENCODE_LOCK:
        try:
            for src_path, start_f, end_f in slices:
                cap = cv2.VideoCapture(str(src_path))
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Unable to open source video: {src_path}")
                written = 0
                try:
                    idx = 0
                    while idx < end_f:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if idx >= start_f:
                            if writer is None:
                                target_h, target_w = frame.shape[:2]
                                writer, backend_label = _create_cv_video_writer(dst_path, fps, target_w, target_h)
                            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                                frame = cv2.resize(frame, (target_w, target_h))
                            writer.write(frame)
                            written += 1
                        idx += 1
                finally:
                    cap.release()
                if written == 0:
                    raise RuntimeError(f"Empty video frame slice: {src_path} [{start_f}, {end_f})")
                per_ep_counts.append(written)
        finally:
            if writer is not None:
                writer.release()

        if backend_label == "opencv_mp4v" and _transcode_mp4_to_h264_ffmpeg(dst_path):
            backend_label = "ffmpeg_libx264"

    return per_ep_counts, target_w, target_h, backend_label


def _compute_array_stats(arr: np.ndarray) -> Dict[str, Any]:
    """计算 LeRobot meta/stats.json 所需的 min/max/mean/std/count（容忍少量 NaN）。"""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "min": [round(float(x), 6) if np.isfinite(x) else 0.0 for x in np.nanmin(arr, axis=0)],
        "max": [round(float(x), 6) if np.isfinite(x) else 0.0 for x in np.nanmax(arr, axis=0)],
        "mean": [round(float(x), 6) if np.isfinite(x) else 0.0 for x in np.nanmean(arr, axis=0)],
        "std": [round(float(x), 6) if np.isfinite(x) else 0.0 for x in np.nanstd(arr, axis=0)],
        "count": [int(arr.shape[0])],
    }


def _ensure_safe_output_dir(source_dir: Path, output_dir: Path) -> None:
    """强校验：导出路径绝不能等于或嵌套在原始输入目录内。"""
    src = source_dir.resolve()
    dst = output_dir.resolve()
    if dst == src or src in dst.parents:
        raise ValueError(
            f"Non-destructive violation: output directory '{dst}' cannot match or nest inside source directory '{src}'."
        )


def _get_exportable_episodes(bundle: DatasetBundle) -> List[EpisodeIR]:
    return [
        ep
        for ep in bundle.ir.episodes
        if not ep.removed_by_user and not ep.is_failed and ep.video is not None and ep.video.readable
    ]


def export_dataset(
    bundle: DatasetBundle,
    before_report: InspectionReport,
    after_report: InspectionReport,
    output_dir: str | Path,
    export_lerobot_v3: bool = True,
    export_raw_cleaned: bool = True,
    apply_safe_fixes: bool = True,
    review_decisions: Optional[List[ReviewDecision]] = None,
) -> ProcessingManifest:
    """
    将处理后的 DatasetBundle 非破坏性导出至 output_dir：
    - `<output_dir>/lerobot_v3/`（若 export_lerobot_v3=True）
    - `<output_dir>/raw_cleaned/`（若 export_raw_cleaned=True）
    - `<output_dir>/processing_manifest.json`（含全量输入/输出 SHA256）
    """
    source_path = Path(bundle.ir.source_dir).resolve()
    out_path = Path(output_dir).resolve()
    _ensure_safe_output_dir(source_path, out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    exportable = _get_exportable_episodes(bundle)
    if not exportable:
        raise ValueError("No valid episodes available to export (all episodes are failed or excluded).")

    # 校验每个待导出 episode 都已完成同步
    for ep in exportable:
        ep_data = bundle.episodes_data.get(ep.episode_id)
        if (
            ep_data is None
            or ep_data.synced_state_df is None
            or ep_data.synced_action_df is None
            or not ep.sync_summary.applied
        ):
            raise RuntimeError(
                f"Episode '{ep.episode_id}' is not synchronized yet. Run the processing pipeline before exporting."
            )

    fps = float(bundle.ir.fps or 30.0)
    joint_names = list(bundle.ir.joint_names)
    if not joint_names:
        first_df = bundle.episodes_data[exportable[0].episode_id].synced_state_df
        assert first_df is not None
        joint_names = [c for c in first_df.columns if c != "timestamp"]

    camera_key = exportable[0].video.camera_key if exportable[0].video else "camera_front"
    video_feature_key = f"observation.images.{camera_key}"
    robot_type = bundle.ir.robot_type or "unknown"
    default_task = bundle.ir.task or "unspecified_task"

    # 收集唯一任务列表
    task_list: List[str] = []
    ep_task_indices: Dict[str, int] = {}
    for ep in exportable:
        t_str = str(ep.metadata.get("task") or default_task).strip() or default_task
        if t_str not in task_list:
            task_list.append(t_str)
        ep_task_indices[ep.episode_id] = task_list.index(t_str)

    export_formats: List[str] = []
    lr_encoder_backend: Optional[str] = None
    raw_encoder_backend: Optional[str] = None
    episode_summaries: List[Dict[str, Any]] = []

    # 预先确定每个 episode 的切片帧区间
    ep_slices: List[Tuple[EpisodeIR, Path, int, int, pd.DataFrame, pd.DataFrame]] = []
    for ep in exportable:
        ep_data = bundle.episodes_data[ep.episode_id]
        assert ep.video is not None
        assert ep_data.synced_state_df is not None
        assert ep_data.synced_action_df is not None

        if ep.trim_summary.applied:
            start_f = ep.trim_summary.start_frame
            end_f = ep.trim_summary.end_frame
        else:
            start_f = 0
            end_f = len(ep_data.synced_state_df)

        # 保证表格行数与视频帧区间长度完全一致
        n_rows = min(len(ep_data.synced_state_df), len(ep_data.synced_action_df), end_f - start_f)
        end_f = start_f + n_rows
        s_df = ep_data.synced_state_df.iloc[:n_rows].reset_index(drop=True)
        a_df = ep_data.synced_action_df.iloc[:n_rows].reset_index(drop=True)
        ep_slices.append((ep, Path(ep.video.source_path), start_f, end_f, s_df, a_df))

    # --- 1. 导出 LeRobot v3 ---
    if export_lerobot_v3:
        export_formats.append("lerobot_v3")
        lr_root = out_path / "lerobot_v3"
        meta_dir = lr_root / "meta"
        episodes_meta_dir = meta_dir / "episodes" / "chunk-000"
        data_dir = lr_root / "data" / "chunk-000"
        video_dir = lr_root / "videos" / video_feature_key / "chunk-000"

        for d in (meta_dir, episodes_meta_dir, data_dir, video_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 1.1 拼接 chunk 视频
        chunk_video_path = video_dir / "file-000.mp4"
        video_slice_specs = [(src_p, sf, ef) for _, src_p, sf, ef, _, _ in ep_slices]
        written_counts, vid_w, vid_h, lr_encoder_backend = _write_concatenated_chunk_video(
            video_slice_specs, chunk_video_path, fps
        )

        # 1.2 组装主数据表（Parquet）与 episode 索引表
        obs_states: List[List[float]] = []
        actions_list: List[List[float]] = []
        ep_indices_col: List[int] = []
        frame_indices_col: List[int] = []
        timestamps_col: List[float] = []
        global_indices_col: List[int] = []
        task_indices_col: List[int] = []
        next_done_col: List[bool] = []

        episodes_meta_rows: List[Dict[str, Any]] = []
        global_idx = 0
        cum_video_frames = 0

        for new_ep_idx, ((ep, _, start_f, end_f, s_df, a_df), vid_n) in enumerate(
            zip(ep_slices, written_counts)
        ):
            n_frames = min(len(s_df), len(a_df), vid_n)
            ep_from_idx = global_idx
            t_idx = ep_task_indices[ep.episode_id]

            s_mat = s_df[joint_names].to_numpy(dtype=np.float32)[:n_frames]
            a_mat = a_df[joint_names].to_numpy(dtype=np.float32)[:n_frames]
            ts_vec = (np.arange(n_frames, dtype=np.float32) / np.float32(fps))

            for f_i in range(n_frames):
                obs_states.append(s_mat[f_i].tolist())
                actions_list.append(a_mat[f_i].tolist())
                ep_indices_col.append(new_ep_idx)
                frame_indices_col.append(f_i)
                timestamps_col.append(float(ts_vec[f_i]))
                global_indices_col.append(global_idx)
                task_indices_col.append(t_idx)
                next_done_col.append(f_i == n_frames - 1)
                global_idx += 1

            ep_to_idx = global_idx
            from_ts = round(cum_video_frames / fps, 6)
            to_ts = round((cum_video_frames + n_frames) / fps, 6)
            cum_video_frames += n_frames

            episodes_meta_rows.append(
                {
                    "episode_index": new_ep_idx,
                    "tasks": [task_list[t_idx]],
                    "length": n_frames,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "dataset_from_index": ep_from_idx,
                    "dataset_to_index": ep_to_idx,
                    f"videos/{video_feature_key}/chunk_index": 0,
                    f"videos/{video_feature_key}/file_index": 0,
                    f"videos/{video_feature_key}/from_timestamp": from_ts,
                    f"videos/{video_feature_key}/to_timestamp": to_ts,
                }
            )

        dim = len(joint_names)
        data_table = pa.table(
            {
                "observation.state": pa.array(obs_states, type=pa.list_(pa.float32(), dim)),
                "action": pa.array(actions_list, type=pa.list_(pa.float32(), dim)),
                "episode_index": pa.array(ep_indices_col, type=pa.int64()),
                "frame_index": pa.array(frame_indices_col, type=pa.int64()),
                "timestamp": pa.array(timestamps_col, type=pa.float32()),
                "index": pa.array(global_indices_col, type=pa.int64()),
                "task_index": pa.array(task_indices_col, type=pa.int64()),
                "next.done": pa.array(next_done_col, type=pa.bool_()),
            }
        )
        pq.write_table(data_table, data_dir / "file-000.parquet")

        # 1.3 meta/tasks.parquet
        tasks_table = pa.table(
            {
                "task_index": pa.array(list(range(len(task_list))), type=pa.int64()),
                "task": pa.array(task_list, type=pa.string()),
            }
        )
        pq.write_table(tasks_table, meta_dir / "tasks.parquet")

        # 1.4 meta/episodes/chunk-000/file-000.parquet
        ep_meta_df = pd.DataFrame(episodes_meta_rows)
        pq.write_table(pa.Table.from_pandas(ep_meta_df, preserve_index=False), episodes_meta_dir / "file-000.parquet")

        # 1.5 meta/stats.json
        stats_payload = {
            "observation.state": _compute_array_stats(np.asarray(obs_states, dtype=np.float64)),
            "action": _compute_array_stats(np.asarray(actions_list, dtype=np.float64)),
            "timestamp": _compute_array_stats(np.asarray(timestamps_col, dtype=np.float64)),
            "frame_index": _compute_array_stats(np.asarray(frame_indices_col, dtype=np.float64)),
            "episode_index": _compute_array_stats(np.asarray(ep_indices_col, dtype=np.float64)),
            "index": _compute_array_stats(np.asarray(global_indices_col, dtype=np.float64)),
            "task_index": _compute_array_stats(np.asarray(task_indices_col, dtype=np.float64)),
        }
        (meta_dir / "stats.json").write_text(
            json.dumps(stats_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 1.6 meta/info.json
        total_eps = len(ep_slices)
        info_payload = {
            "codebase_version": "v3.0",
            "robot_type": robot_type,
            "total_episodes": total_eps,
            "total_frames": global_idx,
            "total_tasks": len(task_list),
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": fps,
            "splits": {"train": f"0:{total_eps}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                video_feature_key: {
                    "dtype": "video",
                    "shape": [vid_h, vid_w, 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        "video.fps": fps,
                        "video.height": vid_h,
                        "video.width": vid_w,
                        "video.channels": 3,
                        "video.codec": "mp4v" if lr_encoder_backend == "opencv_mp4v" else "h264",
                        "video.encoder_backend": lr_encoder_backend,
                    },
                },
                "observation.state": {
                    "dtype": "float32",
                    "shape": [dim],
                    "names": joint_names,
                },
                "action": {
                    "dtype": "float32",
                    "shape": [dim],
                    "names": joint_names,
                },
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None},
                "next.done": {"dtype": "bool", "shape": [1], "names": None},
            },
        }
        (meta_dir / "info.json").write_text(
            json.dumps(info_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # --- 2. 导出 Raw Cleaned ---
    if export_raw_cleaned:
        export_formats.append("raw_cleaned")
        raw_clean_root = out_path / "raw_cleaned"
        raw_clean_root.mkdir(parents=True, exist_ok=True)

        cleaned_root_meta = {
            **bundle.ir.root_metadata,
            "dataset_name": f"{bundle.ir.dataset_name}_cleaned",
            "robot_type": robot_type,
            "task": default_task,
            "fps": fps,
            "camera_names": [camera_key],
            "joint_names": joint_names,
            "synced": True,
            "trimmed": any(ep.trim_summary.applied for ep, *_ in ep_slices),
        }
        (raw_clean_root / "metadata.json").write_text(
            json.dumps(cleaned_root_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        for ep, src_vid_path, start_f, end_f, s_df, a_df in ep_slices:
            ep_out_dir = raw_clean_root / ep.episode_id
            ep_out_dir.mkdir(parents=True, exist_ok=True)

            assert ep.video is not None
            dst_vid_path = ep_out_dir / ep.video.canonical_filename
            written_n, vid_backend = write_sliced_video(src_vid_path, dst_vid_path, start_f, end_f, fps)
            raw_encoder_backend = vid_backend

            s_df.to_csv(ep_out_dir / "robot_state.csv", index=False)
            a_df.to_csv(ep_out_dir / "actions.csv", index=False)

            ep_meta_clean = {
                **ep.metadata,
                "episode_id": ep.episode_id,
                "robot_type": robot_type,
                "task": str(ep.metadata.get("task") or default_task),
                "fps": fps,
                "frame_count": written_n,
                "camera_names": [camera_key],
                "joint_names": joint_names,
                "sync_summary": ep.sync_summary.model_dump(),
                "trim_summary": ep.trim_summary.model_dump(),
            }
            (ep_out_dir / "metadata.json").write_text(
                json.dumps(ep_meta_clean, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    # 汇总每个 episode 的导出摘要
    for ep, _, start_f, end_f, s_df, _ in ep_slices:
        episode_summaries.append(
            {
                "episode_id": ep.episode_id,
                "original_video": ep.video.original_filename if ep.video else None,
                "canonical_video": ep.video.canonical_filename if ep.video else None,
                "original_frames": ep.video.frame_count if ep.video else 0,
                "exported_frames": len(s_df),
                "slice_start_frame": start_f,
                "slice_end_frame": end_f,
                "applied_clock_offset_ms": round(ep.sync_summary.applied_clock_offset_s * 1000.0, 2),
                "trimmed_leading_frames": ep.trim_summary.trimmed_leading_frames,
                "trimmed_trailing_frames": ep.trim_summary.trimmed_trailing_frames,
            }
        )

    if lr_encoder_backend and raw_encoder_backend and lr_encoder_backend != raw_encoder_backend:
        encoder_backend_used = f"{lr_encoder_backend} / {raw_encoder_backend}"
    else:
        encoder_backend_used = lr_encoder_backend or raw_encoder_backend or "opencv_msmf_h264"

    bundle.operations.append(
        OperationRecord(
            stage="export",
            operation="export_dataset",
            details={
                "output_dir": str(out_path),
                "export_formats": export_formats,
                "exported_episodes": len(ep_slices),
                "video_encoder_backend": encoder_backend_used,
            },
        )
    )

    # --- 3. 计算全部输出文件 SHA256 并写入 processing_manifest.json ---
    output_hashes: Dict[str, str] = {}
    manifest_path = out_path / "processing_manifest.json"
    for p in sorted(out_path.rglob("*")):
        if p.is_file() and p.resolve() != manifest_path.resolve():
            rel = str(p.relative_to(out_path)).replace("\\", "/")
            output_hashes[rel] = compute_sha256(p)

    manifest = ProcessingManifest(
        source_dir=str(source_path),
        output_dir=str(out_path),
        export_formats=export_formats,
        video_encoder_backend=encoder_backend_used,
        before_score=before_report.score,
        after_score=after_report.score,
        apply_safe_fixes=apply_safe_fixes,
        review_decisions=list(review_decisions or []),
        operations=bundle.operations,
        episode_summaries=episode_summaries,
        input_hashes=bundle.ir.input_file_hashes,
        output_hashes=output_hashes,
    )

    # 公网托管模式下，落盘到下载包里的 processing_manifest.json 也同步脱敏服务端绝对路径
    public_mode = os.environ.get("ROBOQA_PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes"}
    if public_mode:
        disk_payload = manifest.model_dump()
        disk_payload["source_dir"] = f"session://{bundle.ir.dataset_name}"
        disk_payload["output_dir"] = f"export://{out_path.name}"
        for op_dict in disk_payload.get("operations", []):
            details = op_dict.get("details")
            if isinstance(details, dict):
                if "source_dir" in details:
                    details["source_dir"] = f"session://{bundle.ir.dataset_name}"
                if "output_dir" in details:
                    details["output_dir"] = f"export://{out_path.name}"
        manifest_path.write_text(
            json.dumps(disk_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        manifest_path.write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
    return manifest


def verify_exported_bundle(
    output_dir: str | Path,
    manifest: ProcessingManifest,
) -> Dict[str, Any]:
    """
    导出后真实反读验真（Post-Export Round-Trip Validation）：
    1. 逐文件重算全部输出文件的 SHA256，与 processing_manifest.json 核对；
    2. 若包含 LeRobot v3：重读主 Parquet 行数与拼接 MP4 帧数，确认 1:1 严格对齐；
    3. 若包含 Raw Cleaned：核对各 episode 的 CSV 行数与裁剪 MP4 帧数对齐。
    """
    out_path = Path(output_dir).resolve()
    checks: List[str] = []
    passed = True

    # 1. 重算全部输出文件 SHA256
    verified_sha = 0
    total_sha = len(manifest.output_hashes)
    for rel_path, expected_hash in manifest.output_hashes.items():
        fp = out_path / rel_path
        if not fp.exists() or compute_sha256(fp) != expected_hash:
            passed = False
            checks.append(f"SHA256 mismatch: {rel_path}")
        else:
            verified_sha += 1
    if verified_sha == total_sha:
        checks.append(f"SHA256 verified ({verified_sha}/{total_sha} files)")

    parquet_rows: Optional[int] = None
    video_frames: Optional[int] = None
    frames_aligned = True

    # 2. 反读 LeRobot v3 Parquet 与 MP4 帧数对齐
    if "lerobot_v3" in manifest.export_formats:
        pq_path = out_path / "lerobot_v3" / "data" / "chunk-000" / "file-000.parquet"
        if pq_path.exists():
            parquet_rows = int(pq.read_metadata(pq_path).num_rows)
        else:
            passed = False
            frames_aligned = False
            checks.append("Missing LeRobot v3 data parquet")

        vid_candidates = list((out_path / "lerobot_v3" / "videos").rglob("file-000.mp4"))
        if vid_candidates:
            cap = cv2.VideoCapture(str(vid_candidates[0]))
            if cap.isOpened():
                video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
        else:
            passed = False
            frames_aligned = False
            checks.append("Missing LeRobot v3 chunk MP4")

        if parquet_rows is not None and video_frames is not None:
            if parquet_rows == video_frames and parquet_rows > 0:
                checks.append(f"LeRobot v3 aligned ({parquet_rows} Parquet rows == {video_frames} MP4 frames)")
            else:
                passed = False
                frames_aligned = False
                checks.append(f"Frame mismatch: {parquet_rows} Parquet rows != {video_frames} MP4 frames")

    # 3. 反读 Raw Cleaned 核验（校验 CSV 存在且行数与裁剪后 MP4 帧数 1:1 对齐）
    if "raw_cleaned" in manifest.export_formats:
        raw_ok = True
        for ep_sum in manifest.episode_summaries:
            ep_id = str(ep_sum.get("episode_id"))
            ep_dir = out_path / "raw_cleaned" / ep_id
            s_csv = ep_dir / "robot_state.csv"
            a_csv = ep_dir / "actions.csv"
            vid_name = str(ep_sum.get("canonical_video") or "camera_front.mp4")
            vid_p = ep_dir / vid_name
            if not (s_csv.exists() and a_csv.exists() and vid_p.exists()):
                raw_ok = False
                passed = False
                checks.append(f"Missing cleaned files in {ep_id}")
                continue
            try:
                s_rows = len(pd.read_csv(s_csv))
                a_rows = len(pd.read_csv(a_csv))
                cap = cv2.VideoCapture(str(vid_p))
                v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
                cap.release()
                if not (s_rows == a_rows == v_frames and s_rows > 0):
                    raw_ok = False
                    passed = False
                    frames_aligned = False
                    checks.append(f"Raw Cleaned mismatch in {ep_id}: state={s_rows}, action={a_rows}, video={v_frames}")
            except Exception as exc:
                raw_ok = False
                passed = False
                checks.append(f"Raw Cleaned verify error in {ep_id}: {exc}")
        if raw_ok:
            checks.append(f"Raw Cleaned verified ({len(manifest.episode_summaries)} episodes, CSV==MP4)")

    return {
        "passed": passed,
        "parquet_rows": parquet_rows,
        "video_frames": video_frames,
        "frames_aligned": frames_aligned,
        "verified_sha256_files": verified_sha,
        "total_output_files": total_sha,
        "checks": checks,
    }
