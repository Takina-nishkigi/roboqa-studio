"""
RoboQA Studio - Universal Raw Dataset Ingestor

将本地原始机器人数据集（支持标准/灵活 CSV、单表合并 CSV、LeRobot v2/v3 Parquet、
ALOHA/Robomimic HDF5、JSON/JSONL、NPZ 及图像帧文件夹）只读解析为 Universal IR（DatasetIR）。
严格遵守非破坏性原则：绝不写入或修改原始目录中的任何文件。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from backend.core.adapters import (
    detect_lerobot_dataset,
    extract_video_from_npz_if_present,
    find_flexible_episode_tables,
    find_hdf5_files,
    find_image_sequence_dir,
    load_hdf5_dataset_records,
    load_lerobot_dataset_records,
    materialize_image_dir_to_mp4,
)
from backend.core.schemas import (
    DatasetIR,
    EpisodeIR,
    OperationRecord,
    TableInfo,
    VideoStreamInfo,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
TIMESTAMP_CANDIDATES = ("timestamp", "time", "t", "ts", "time_s", "timestamp_s", "frame_time")


@dataclass
class EpisodeData:
    """单个 Episode 在内存中的原始与处理态数据表。"""

    episode_id: str
    state_df: Optional[pd.DataFrame] = None
    action_df: Optional[pd.DataFrame] = None
    # 同步后（按相机帧时间轴对齐，Sync BEFORE Segment）的数据表
    synced_timestamps: Optional[np.ndarray] = None
    synced_state_df: Optional[pd.DataFrame] = None
    synced_action_df: Optional[pd.DataFrame] = None
    # 记录用户在审核阶段显式标记为 Keep 的问题 ID 与时间戳签名（跨重采样/裁剪后仍可精准匹配）
    acknowledged_issue_ids: set[str] = field(default_factory=set)
    acknowledged_anomalies: List[Dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "EpisodeData":
        return EpisodeData(
            episode_id=self.episode_id,
            state_df=self.state_df.copy(deep=True) if self.state_df is not None else None,
            action_df=self.action_df.copy(deep=True) if self.action_df is not None else None,
            synced_timestamps=self.synced_timestamps.copy() if self.synced_timestamps is not None else None,
            synced_state_df=self.synced_state_df.copy(deep=True) if self.synced_state_df is not None else None,
            synced_action_df=self.synced_action_df.copy(deep=True) if self.synced_action_df is not None else None,
            acknowledged_issue_ids=set(self.acknowledged_issue_ids),
            acknowledged_anomalies=[dict(rec) for rec in self.acknowledged_anomalies],
        )


@dataclass
class DatasetBundle:
    """将可序列化的 DatasetIR 与内存态 DataFrame 绑定在一起的工作包。"""

    ir: DatasetIR
    episodes_data: Dict[str, EpisodeData] = field(default_factory=dict)
    operations: List[OperationRecord] = field(default_factory=list)
    acknowledged_issue_ids: set[str] = field(default_factory=set)

    def clone(self) -> "DatasetBundle":
        return DatasetBundle(
            ir=self.ir.model_copy(deep=True),
            episodes_data={k: v.clone() for k, v in self.episodes_data.items()},
            operations=[op.model_copy(deep=True) for op in self.operations],
            acknowledged_issue_ids=set(self.acknowledged_issue_ids),
        )


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """流式计算文件 SHA256 哈希。"""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonicalize_video_filename(original_name: str) -> Tuple[str, str]:
    """将脏视频文件名映射为规范化 (camera_key, canonical_filename)。"""
    stem = Path(original_name).stem.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]

    view_keywords = ("front", "wrist", "top", "overhead", "high", "left", "right", "side", "back", "hand", "agentview")
    matched_views = [v for v in view_keywords if v in tokens]

    if matched_views:
        camera_key = f"camera_{matched_views[0]}"
    else:
        noise = {"cam", "camera", "video", "final", "raw", "rec", "copy"}
        meaningful = [t for t in tokens if t not in noise]
        if meaningful:
            camera_key = f"camera_{'_'.join(meaningful[:2])}"
        else:
            camera_key = "camera_front"

    return camera_key, f"{camera_key}.mp4"


def is_clean_video_filename(original_name: str, canonical_name: str) -> bool:
    """判断原始视频文件名是否已符合规范（小写、无空格/特殊符号、.mp4 后缀）。"""
    return original_name == canonical_name and bool(re.fullmatch(r"[a-z0-9_]+\.mp4", original_name))


def _probe_video_with_ffprobe(video_path: Path) -> Optional[Dict[str, Any]]:
    """优先尝试调用 ffprobe 获取视频流精确元数据；若系统无 ffprobe 则返回 None。"""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        if not streams:
            return None
        st = streams[0]
        rate_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            fps = float(num) / float(den) if float(den) != 0 else 0.0
        else:
            fps = float(rate_str)
        width = int(st.get("width") or 0)
        height = int(st.get("height") or 0)
        nb_frames = int(st.get("nb_frames") or 0)
        duration = float(st.get("duration") or 0.0)
        if nb_frames <= 0 and fps > 0 and duration > 0:
            nb_frames = int(round(fps * duration))
        if duration <= 0 and fps > 0 and nb_frames > 0:
            duration = nb_frames / fps
        return {
            "readable": width > 0 and height > 0 and nb_frames > 0,
            "fps": round(fps, 4),
            "frame_count": nb_frames,
            "width": width,
            "height": height,
            "duration_s": round(duration, 4),
            "codec": str(st.get("codec_name") or ""),
            "probe_backend": "ffprobe",
        }
    except Exception:
        return None


def probe_video(video_path: Path) -> VideoStreamInfo:
    """探测单个视频文件：优先 ffprobe，无 ffprobe 时无损回退 OpenCV。"""
    camera_key, canonical_name = canonicalize_video_filename(video_path.name)
    sha256 = compute_sha256(video_path)

    ff_info = _probe_video_with_ffprobe(video_path)
    if ff_info is not None:
        return VideoStreamInfo(
            camera_key=camera_key,
            original_filename=video_path.name,
            canonical_filename=canonical_name,
            source_path=str(video_path.resolve()),
            sha256=sha256,
            **ff_info,
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return VideoStreamInfo(
            camera_key=camera_key,
            original_filename=video_path.name,
            canonical_filename=canonical_name,
            source_path=str(video_path.resolve()),
            sha256=sha256,
            readable=False,
            probe_backend="opencv",
            error="OpenCV could not open video file",
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
        ok, _ = cap.read()
        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        readable = bool(ok and width > 0 and height > 0 and frame_count > 0)
        return VideoStreamInfo(
            camera_key=camera_key,
            original_filename=video_path.name,
            canonical_filename=canonical_name,
            source_path=str(video_path.resolve()),
            sha256=sha256,
            readable=readable,
            fps=round(fps, 4),
            frame_count=frame_count,
            width=width,
            height=height,
            duration_s=round(duration, 4),
            codec=codec or "unknown",
            probe_backend="opencv",
            error=None if readable else "Failed to decode first video frame or invalid dimensions",
        )
    finally:
        cap.release()


def _detect_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in TIMESTAMP_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _infer_timestamp_unit(ts: np.ndarray, video_duration_s: float) -> str:
    """结合视频时长与步长中位数确定性判断时间戳单位（秒 vs 毫秒）。"""
    finite = ts[np.isfinite(ts)]
    if len(finite) < 2:
        return "unknown"

    span = float(finite[-1] - finite[0])
    diffs = np.diff(finite)
    pos_diffs = diffs[diffs > 0]
    med_dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0

    if video_duration_s > 0.1 and span > 0:
        ratio = span / video_duration_s
        if 500.0 <= ratio <= 1500.0:
            return "milliseconds"
        if 0.2 <= ratio <= 5.0:
            return "seconds"

    if med_dt >= 1.0:
        return "milliseconds"
    return "seconds"


def _build_table_info_from_df(
    df: Optional[pd.DataFrame],
    stream_name: str,
    video_duration_s: float,
    source_path: Optional[Path] = None,
    sha256: Optional[str] = None,
    missing_label: Optional[str] = None,
) -> Tuple[TableInfo, Optional[pd.DataFrame]]:
    """将已加载的内存 DataFrame 标准化并提取 TableInfo（供 CSV / Parquet / HDF5 / JSON / NPZ 共用）。"""
    if df is None:
        return (
            TableInfo(
                stream_name=stream_name,  # type: ignore[arg-type]
                source_path=str(source_path.resolve()) if source_path else None,
                sha256=sha256,
                exists=False,
                error=f"Missing {missing_label or stream_name} stream",
            ),
            None,
        )

    if df.empty:
        return (
            TableInfo(
                stream_name=stream_name,  # type: ignore[arg-type]
                source_path=str(source_path.resolve()) if source_path else None,
                sha256=sha256,
                exists=True,
                row_count=0,
                columns=list(df.columns),
                error="Table has zero rows",
            ),
            df,
        )

    df = df.copy()
    ts_col = _detect_timestamp_column(df)
    if ts_col is None:
        return (
            TableInfo(
                stream_name=stream_name,  # type: ignore[arg-type]
                source_path=str(source_path.resolve()) if source_path else None,
                sha256=sha256,
                exists=True,
                row_count=len(df),
                columns=list(df.columns),
                error="Missing timestamp column",
            ),
            df,
        )

    if ts_col != "timestamp":
        df = df.rename(columns={ts_col: "timestamp"})

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    joint_cols = [c for c in df.columns if c != "timestamp"]
    for col in joint_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ts_arr = df["timestamp"].to_numpy(dtype=np.float64)
    unit = _infer_timestamp_unit(ts_arr, video_duration_s)
    scale = 1000.0 if unit == "milliseconds" else 1.0

    finite_ts = ts_arr[np.isfinite(ts_arr)]
    diffs = np.diff(finite_ts) if len(finite_ts) > 1 else np.array([], dtype=np.float64)
    dup_count = int(df["timestamp"].duplicated().sum())
    non_mono_count = int(np.sum(diffs < 0)) if len(diffs) > 0 else 0
    pos_diffs = diffs[diffs > 0] / scale
    est_hz = round(1.0 / float(np.median(pos_diffs)), 2) if len(pos_diffs) > 0 else 0.0
    t_start = float(finite_ts[0] / scale) if len(finite_ts) > 0 else 0.0
    t_end = float(finite_ts[-1] / scale) if len(finite_ts) > 0 else 0.0
    duration_s = round(max(0.0, t_end - t_start), 4)
    nan_count = int(df[joint_cols].isna().sum().sum()) + int(df["timestamp"].isna().sum())

    info = TableInfo(
        stream_name=stream_name,  # type: ignore[arg-type]
        source_path=str(source_path.resolve()) if source_path else None,
        sha256=sha256,
        exists=True,
        row_count=len(df),
        columns=list(df.columns),
        joint_columns=joint_cols,
        estimated_hz=est_hz,
        duration_s=duration_s,
        t_start=round(t_start, 6),
        t_end=round(t_end, 6),
        timestamp_unit=unit,  # type: ignore[arg-type]
        duplicate_timestamp_count=dup_count,
        non_monotonic_count=non_mono_count,
        nan_count=nan_count,
    )
    return info, df


def _load_csv_table(
    csv_path: Optional[Path],
    stream_name: str,
    video_duration_s: float,
) -> Tuple[TableInfo, Optional[pd.DataFrame]]:
    """读取单个 CSV 表格流并提取元信息。"""
    if csv_path is None or not csv_path.exists():
        return _build_table_info_from_df(None, stream_name, video_duration_s, missing_label=f"{stream_name}.csv")

    sha256 = compute_sha256(csv_path)
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return (
            TableInfo(
                stream_name=stream_name,  # type: ignore[arg-type]
                source_path=str(csv_path.resolve()),
                sha256=sha256,
                exists=True,
                error=f"CSV parse failed: {exc}",
            ),
            None,
        )
    return _build_table_info_from_df(df, stream_name, video_duration_s, source_path=csv_path, sha256=sha256)


def _read_json_safe(json_path: Path) -> Tuple[Dict[str, Any], Optional[str]]:
    if not json_path.exists():
        return {}, None
    sha = compute_sha256(json_path)
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return (data if isinstance(data, dict) else {}), sha
    except Exception:
        return {}, sha


def _dir_has_episode_content(d: Path) -> bool:
    """判断目录是否包含视频、表格、轨迹日志或连续帧图片。"""
    supported_suffixes = VIDEO_EXTENSIONS | {".csv", ".parquet", ".jsonl", ".npz"}
    for f in d.iterdir():
        if f.is_file():
            if f.suffix.lower() in supported_suffixes:
                return True
            if f.suffix.lower() == ".json" and f.name.lower() != "metadata.json":
                return True
    return find_image_sequence_dir(d) is not None


def _find_episode_dirs(root_dir: Path) -> List[Path]:
    """发现 episode 子目录；若无有效子目录且根目录直接包含数据，则视为单 episode 目录。"""
    subdirs = [
        p
        for p in sorted(root_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    episode_dirs = [d for d in subdirs if _dir_has_episode_content(d)]
    if episode_dirs:
        return episode_dirs
    if _dir_has_episode_content(root_dir):
        return [root_dir]
    return []


def _pick_videos(ep_dir: Path) -> Tuple[Optional[Path], List[Path]]:
    videos = sorted(
        [f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS],
        key=lambda p: (0 if any(t in p.stem.lower() for t in ("front", "high", "top", "above", "main")) else 1, p.name.lower()),
    )
    if not videos:
        return None, []
    return videos[0], videos[1:]


def _sanitize_episode_id(raw_id: str, fallback_idx: int) -> str:
    """将 episode 标识消毒为安全文件名片段，防止恶意文件夹名/HDF5 键导致路径穿越。"""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw_id).strip()).strip("._-")
    return cleaned or f"episode_{fallback_idx:03d}"


def _assemble_bundle_from_adapter_records(
    root_dir: Path,
    payload: Dict[str, Any],
) -> DatasetBundle:
    """将 LeRobot / HDF5 适配器返回的统一记录组装成 DatasetBundle。"""
    input_hashes: Dict[str, str] = {}
    for p in payload.get("source_files_to_hash", []):
        if p.is_file():
            try:
                rel = str(p.relative_to(root_dir)).replace("\\", "/")
            except ValueError:
                rel = p.name
            input_hashes[rel] = compute_sha256(p)

    episodes: List[EpisodeIR] = []
    episodes_data: Dict[str, EpisodeData] = {}
    joint_names_acc: List[str] = list(payload.get("joint_names") or [])
    camera_names_acc: List[str] = list(payload.get("camera_names") or [])
    fps_candidates: List[float] = []
    used_ep_ids: set[str] = set()

    for rec in payload["episodes"]:
        ep_idx = int(rec["episode_index"])
        base_id = _sanitize_episode_id(rec["episode_id"], ep_idx)
        ep_id = base_id
        suffix = 1
        while ep_id in used_ep_ids:
            ep_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ep_ids.add(ep_id)
        video_path: Optional[Path] = rec.get("video_path")
        raw_cam_paths: Dict[str, Path] = dict(rec.get("camera_paths") or {})
        primary_cam_override: Optional[str] = rec.get("primary_camera_key")
        cameras_map: Dict[str, VideoStreamInfo] = {}
        video_info: Optional[VideoStreamInfo] = None

        if raw_cam_paths:
            for ck, cp in raw_cam_paths.items():
                if cp.exists():
                    v_inf = probe_video(cp)
                    v_inf.camera_key = ck
                    v_inf.canonical_filename = f"{ck}.mp4"
                    cameras_map[ck] = v_inf
                    if ck not in camera_names_acc:
                        camera_names_acc.append(ck)
            if primary_cam_override and primary_cam_override in cameras_map:
                video_info = cameras_map[primary_cam_override]
            elif cameras_map:
                video_info = next(iter(cameras_map.values()))
        elif video_path is not None and video_path.exists():
            video_info = probe_video(video_path)
            cameras_map[video_info.camera_key] = video_info
            if video_info.camera_key not in camera_names_acc:
                camera_names_acc.append(video_info.camera_key)

        if video_info is not None and video_info.fps > 0:
            fps_candidates.append(video_info.fps)

        vid_dur = video_info.duration_s if (video_info and video_info.readable) else 0.0
        tbl_src: Optional[Path] = rec.get("table_source_path")
        tbl_sha = compute_sha256(tbl_src) if (tbl_src and tbl_src.exists()) else None

        state_info, state_df = _build_table_info_from_df(
            rec.get("state_df"), "robot_state", vid_dur, source_path=tbl_src, sha256=tbl_sha
        )
        action_info, action_df = _build_table_info_from_df(
            rec.get("action_df"), "actions", vid_dur, source_path=tbl_src, sha256=tbl_sha
        )
        if not joint_names_acc and state_info.joint_columns:
            joint_names_acc = list(state_info.joint_columns)
        if not joint_names_acc and action_info.joint_columns:
            joint_names_acc = list(action_info.joint_columns)

        fail_reasons: List[str] = []
        if video_info is None:
            fail_reasons.append("Missing video or image stream")
        elif not video_info.readable:
            fail_reasons.append(f"Unreadable video stream: {video_info.error or 'unknown'}")
        if not state_info.exists or state_info.row_count == 0 or state_info.error:
            fail_reasons.append(f"Unavailable state stream: {state_info.error or 'empty'}")
        if not action_info.exists or action_info.row_count == 0 or action_info.error:
            fail_reasons.append(f"Unavailable action stream: {action_info.error or 'empty'}")

        filename_ok = bool(rec.get("canonical_video_ok")) or (
            video_info is not None
            and is_clean_video_filename(video_info.original_filename, video_info.canonical_filename)
        )

        ep_ir = EpisodeIR(
            episode_id=ep_id,
            episode_index=ep_idx,
            source_dir=rec["source_dir"],
            video=video_info,
            cameras=cameras_map,
            extra_cameras=[k for k in cameras_map.keys() if video_info is None or k != video_info.camera_key],
            state_info=state_info,
            action_info=action_info,
            metadata=dict(rec.get("metadata") or {}),
            is_failed=bool(fail_reasons),
            failure_reason="; ".join(fail_reasons) if fail_reasons else None,
            filename_normalized=filename_ok,
        )
        episodes.append(ep_ir)
        episodes_data[ep_id] = EpisodeData(
            episode_id=ep_id,
            state_df=state_df,
            action_df=action_df,
        )

    dataset_fps = float(payload.get("fps") or (np.median(fps_candidates) if fps_candidates else 30.0))
    root_meta_path: Optional[Path] = payload.get("root_metadata_path")
    root_meta_sha = compute_sha256(root_meta_path) if (root_meta_path and root_meta_path.exists()) else None

    dataset_ir = DatasetIR(
        dataset_name=str(payload.get("dataset_name") or root_dir.name),
        source_dir=str(root_dir),
        detected_format=str(payload.get("detected_format") or "adapted"),
        root_metadata=dict(payload.get("root_metadata") or {}),
        root_metadata_path=str(root_meta_path.resolve()) if root_meta_path else None,
        root_metadata_sha256=root_meta_sha,
        robot_type=str(payload["robot_type"]).strip() if payload.get("robot_type") else None,
        task=str(payload["task"]).strip() if payload.get("task") else None,
        fps=round(dataset_fps, 4),
        joint_names=joint_names_acc,
        camera_names=camera_names_acc or ["camera_front"],
        episodes=episodes,
        input_file_hashes=input_hashes,
    )

    op = OperationRecord(
        stage="ingest",
        operation="ingest_dataset",
        details={
            "source_dir": str(root_dir),
            "detected_format": dataset_ir.detected_format,
            "episode_count": len(episodes),
            "hashed_input_files": len(input_hashes),
        },
    )
    return DatasetBundle(ir=dataset_ir, episodes_data=episodes_data, operations=[op])


def ingest_dataset(folder_path: str | Path) -> DatasetBundle:
    """
    主入口：自动识别数据集格式并只读解析为 Universal IR（DatasetBundle）。
    优先级：
    1. LeRobot v2 / v3 (meta/info.json + data/**/*.parquet)
    2. ALOHA / ACT / Robomimic HDF5 (.hdf5 / .h5)
    3. 多格式 Episode 目录（标准/灵活 CSV、单表 CSV、Parquet、JSON/JSONL、NPZ + 视频/图像序列）
    """
    root_dir = Path(folder_path).resolve()
    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist or is not a folder: {root_dir}")

    # 适配器 1：LeRobot v2 / v3 Parquet + MP4
    if detect_lerobot_dataset(root_dir):
        payload = load_lerobot_dataset_records(root_dir)
        return _assemble_bundle_from_adapter_records(root_dir, payload)

    # 适配器 2：ALOHA / ACT / Robomimic HDF5
    h5_files = find_hdf5_files(root_dir)
    if h5_files:
        payload = load_hdf5_dataset_records(root_dir, h5_files)
        return _assemble_bundle_from_adapter_records(root_dir, payload)

    # 适配器 3：Episode 目录（标准/灵活 CSV、单表合并 CSV、Parquet、JSON/JSONL、NPZ、图像序列）
    ep_dirs = _find_episode_dirs(root_dir)
    if not ep_dirs:
        raise ValueError(
            "No supported robotics data found. Supported inputs: MP4/MOV or PNG/JPG frames + "
            "CSV/Parquet/JSONL/NPZ logs, LeRobot datasets, or ALOHA/Robomimic HDF5 files."
        )

    input_hashes: Dict[str, str] = {}
    root_meta_path = root_dir / "metadata.json"
    root_meta, root_meta_sha = _read_json_safe(root_meta_path)
    if root_meta_sha:
        input_hashes[str(root_meta_path.relative_to(root_dir)).replace("\\", "/")] = root_meta_sha

    episodes: List[EpisodeIR] = []
    episodes_data: Dict[str, EpisodeData] = {}
    joint_names_acc: List[str] = list(root_meta.get("joint_names") or [])
    camera_names_acc: List[str] = list(root_meta.get("camera_names") or [])
    fps_candidates: List[float] = []
    detected_table_formats: set[str] = set()
    used_image_sequences = False

    default_fps = float(root_meta.get("fps") or 30.0)
    used_ep_ids: set[str] = set()

    for idx, ep_dir in enumerate(ep_dirs):
        raw_ep_id = ep_dir.name if ep_dir != root_dir else "episode_000"
        base_id = _sanitize_episode_id(raw_ep_id, idx)
        ep_id = base_id
        suffix = 1
        while ep_id in used_ep_ids:
            ep_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ep_ids.add(ep_id)

        ep_meta_path = ep_dir / "metadata.json"
        if ep_dir == root_dir:
            ep_meta = copy.deepcopy(root_meta)
            ep_meta_sha = root_meta_sha
        else:
            ep_meta, ep_meta_sha = _read_json_safe(ep_meta_path)
            if ep_meta_sha:
                input_hashes[str(ep_meta_path.relative_to(root_dir)).replace("\\", "/")] = ep_meta_sha

        ep_fps = float(ep_meta.get("fps") or default_fps)

        video_path, extra_vid_paths = _pick_videos(ep_dir)
        video_from_raw_disk = video_path is not None
        if video_path is None:
            # 若无 MP4，自动检查连续图像帧目录或 .npz 内嵌帧
            img_dir = find_image_sequence_dir(ep_dir)
            if img_dir is not None:
                video_path = materialize_image_dir_to_mp4(
                    img_dir, cache_key=f"imgseq::{img_dir.resolve()}", fps=ep_fps
                )
                used_image_sequences = video_path is not None
            if video_path is None:
                video_path = extract_video_from_npz_if_present(ep_dir, fps=ep_fps)

        video_info: Optional[VideoStreamInfo] = None
        cameras_map: Dict[str, VideoStreamInfo] = {}
        extra_cams: List[str] = []
        if video_path is not None and video_path.exists():
            video_info = probe_video(video_path)
            cameras_map[video_info.camera_key] = video_info
            if video_from_raw_disk:
                rel = str(video_path.relative_to(root_dir)).replace("\\", "/")
                input_hashes[rel] = video_info.sha256
            if video_info.fps > 0:
                fps_candidates.append(video_info.fps)
            if video_info.camera_key not in camera_names_acc:
                camera_names_acc.append(video_info.camera_key)
            for evp in extra_vid_paths:
                ev_inf = probe_video(evp)
                ck = ev_inf.camera_key
                if ck in cameras_map:
                    ck = f"{ck}_{len(cameras_map)}"
                    ev_inf.camera_key = ck
                cameras_map[ck] = ev_inf
                extra_cams.append(ck)
                rel_e = str(evp.relative_to(root_dir)).replace("\\", "/")
                input_hashes[rel_e] = ev_inf.sha256
                if ck not in camera_names_acc:
                    camera_names_acc.append(ck)

        vid_dur = video_info.duration_s if (video_info and video_info.readable) else 0.0

        preloaded_s, preloaded_a, s_src_path, a_src_path, tbl_fmt = find_flexible_episode_tables(
            ep_dir, default_fps=ep_fps
        )
        if tbl_fmt != "none":
            detected_table_formats.add(tbl_fmt)

        if preloaded_s is not None:
            s_sha = compute_sha256(s_src_path) if (s_src_path and s_src_path.exists()) else None
            state_info, state_df = _build_table_info_from_df(
                preloaded_s, "robot_state", vid_dur, source_path=s_src_path, sha256=s_sha
            )
        else:
            state_info, state_df = _load_csv_table(s_src_path, "robot_state", vid_dur)

        if s_src_path and s_src_path.exists() and state_info.sha256:
            input_hashes[str(s_src_path.relative_to(root_dir)).replace("\\", "/")] = state_info.sha256
        if not joint_names_acc and state_info.joint_columns:
            joint_names_acc = list(state_info.joint_columns)

        if preloaded_a is not None:
            a_sha = compute_sha256(a_src_path) if (a_src_path and a_src_path.exists()) else None
            action_info, action_df = _build_table_info_from_df(
                preloaded_a, "actions", vid_dur, source_path=a_src_path, sha256=a_sha
            )
        else:
            action_info, action_df = _load_csv_table(a_src_path, "actions", vid_dur)

        if a_src_path and a_src_path.exists() and action_info.sha256:
            input_hashes[str(a_src_path.relative_to(root_dir)).replace("\\", "/")] = action_info.sha256
        if not joint_names_acc and action_info.joint_columns:
            joint_names_acc = list(action_info.joint_columns)

        fail_reasons: List[str] = []
        if video_info is None:
            fail_reasons.append("Missing video or image sequence")
        elif not video_info.readable:
            fail_reasons.append(f"Unreadable video: {video_info.error or 'unknown'}")
        if not state_info.exists or state_info.row_count == 0 or state_info.error:
            fail_reasons.append(f"robot_state unavailable: {state_info.error or 'empty'}")
        if not action_info.exists or action_info.row_count == 0 or action_info.error:
            fail_reasons.append(f"actions unavailable: {action_info.error or 'empty'}")

        filename_ok = (
            video_info is not None
            and is_clean_video_filename(video_info.original_filename, video_info.canonical_filename)
        )

        ep_ir = EpisodeIR(
            episode_id=ep_id,
            episode_index=idx,
            source_dir=str(ep_dir.resolve()),
            video=video_info,
            cameras=cameras_map,
            extra_cameras=extra_cams,
            state_info=state_info,
            action_info=action_info,
            metadata=ep_meta,
            metadata_path=str(ep_meta_path.resolve()) if ep_meta_path.exists() else None,
            metadata_sha256=ep_meta_sha,
            is_failed=bool(fail_reasons),
            failure_reason="; ".join(fail_reasons) if fail_reasons else None,
            filename_normalized=filename_ok,
        )
        episodes.append(ep_ir)
        episodes_data[ep_id] = EpisodeData(
            episode_id=ep_id,
            state_df=state_df,
            action_df=action_df,
        )

    dataset_fps = float(root_meta.get("fps") or (np.median(fps_candidates) if fps_candidates else 30.0))
    robot_type_raw = root_meta.get("robot_type")
    if not robot_type_raw:
        ep_rtypes = [ep.metadata.get("robot_type") for ep in episodes if ep.metadata.get("robot_type")]
        robot_type_raw = ep_rtypes[0] if ep_rtypes else None
    robot_type = str(robot_type_raw).strip() if robot_type_raw else None

    task_raw = root_meta.get("task")
    if not task_raw:
        ep_tasks = [ep.metadata.get("task") for ep in episodes if ep.metadata.get("task")]
        task_raw = ep_tasks[0] if ep_tasks else None
    task = str(task_raw).strip() if task_raw else None

    fmt_label = "+".join(sorted(detected_table_formats)) if detected_table_formats else "folder_raw"
    if used_image_sequences:
        fmt_label = f"{fmt_label}+image_frames"

    dataset_ir = DatasetIR(
        dataset_name=str(root_meta.get("dataset_name") or root_dir.name),
        source_dir=str(root_dir),
        detected_format=fmt_label,
        root_metadata=root_meta,
        root_metadata_path=str(root_meta_path.resolve()) if root_meta_path.exists() else None,
        root_metadata_sha256=root_meta_sha,
        robot_type=robot_type,
        task=task,
        fps=round(dataset_fps, 4),
        joint_names=joint_names_acc,
        camera_names=camera_names_acc or ["camera_front"],
        episodes=episodes,
        input_file_hashes=input_hashes,
    )

    op = OperationRecord(
        stage="ingest",
        operation="ingest_dataset",
        details={
            "source_dir": str(root_dir),
            "detected_format": fmt_label,
            "episode_count": len(episodes),
            "hashed_input_files": len(input_hashes),
        },
    )
    return DatasetBundle(ir=dataset_ir, episodes_data=episodes_data, operations=[op])
