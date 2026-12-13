"""
RoboQA Studio - Universal Multi-Format Dataset Adapters

支持将网上和机器人实验室常见的多类原始格式只读适配为统一内部表示（Universal IR）：
1. 标准与灵活 CSV 目录（robot_state.csv / actions.csv、模糊命名 CSV、单表合并 CSV）
2. LeRobot v2 / v3 数据集（meta/info.json + data/**/*.parquet + videos/**/*.mp4）
3. ALOHA / ACT / Robomimic HDF5（.hdf5 / .h5，支持单 episode 文件与多 demo 单文件、压缩 JPEG 与 RGB 张量）
4. JSON / JSONL 轨迹与 NumPy .npz 压缩包
5. 连续图像帧序列文件夹（images/、frames/、rgb/ 下的 .png/.jpg）

严格遵守非破坏性原则：所有从 HDF5、图像序列或拼接视频物化的预览 MP4 一律写入隔离缓存目录，
绝不触碰或修改原始输入目录中的任何文件。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import h5py  # type: ignore[import-untyped]
except Exception:
    h5py = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
HDF5_EXTENSIONS = {".hdf5", ".h5"}
JSON_TRAJ_EXTENSIONS = {".jsonl", ".json"}
TIMESTAMP_ALIASES = ("timestamp", "time", "t", "ts", "time_s", "timestamp_s", "frame_time")

ADAPTER_CACHE_ROOT = Path(tempfile.gettempdir()) / "roboqa_adapter_cache"


def _make_cache_dir(source_key: str) -> Path:
    digest = hashlib.sha1(source_key.encode("utf-8", errors="ignore")).hexdigest()[:12]
    out = ADAPTER_CACHE_ROOT / digest
    out.mkdir(parents=True, exist_ok=True)
    return out


def _create_h264_writer(dst_path: Path, fps: float, width: int, height: int) -> Tuple[cv2.VideoWriter, str]:
    """创建优先浏览器兼容 H.264 的 OpenCV VideoWriter，并返回 (writer, fourcc_str)。"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        (cv2.CAP_MSMF, "H264"),
        (cv2.CAP_ANY, "avc1"),
        (cv2.CAP_ANY, "mp4v"),
    ]
    for api_pref, fourcc_str in candidates:
        writer = cv2.VideoWriter(
            str(dst_path),
            api_pref,
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, fourcc_str
        writer.release()
    raise RuntimeError(f"Unable to initialize video writer for cache file: {dst_path}")


def _ensure_browser_h264(mp4_path: Path, codec_used: str) -> None:
    """在 Linux / Docker 环境下，若 OpenCV 退回到 mp4v 且系统存在 ffmpeg，则转码为浏览器兼容 H.264。"""
    if codec_used.lower() in {"h264", "avc1"}:
        return
    if not mp4_path.exists() or mp4_path.stat().st_size == 0:
        return
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and tmp_h264.exists() and tmp_h264.stat().st_size > 0:
            tmp_h264.replace(mp4_path)
        else:
            tmp_h264.unlink(missing_ok=True)
    except Exception:
        tmp_h264.unlink(missing_ok=True)


def _decode_frame_item(item: Any) -> Optional[np.ndarray]:
    """将 RGB uint8 张量或压缩 JPEG 字节流统一解码为 OpenCV BGR uint8 帧。"""
    arr = np.asarray(item)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        frame = arr[:, :, :3]
        if frame.dtype != np.uint8:
            max_v = float(np.nanmax(frame)) if frame.size else 1.0
            if max_v <= 1.0:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        # HDF5/NPZ 常见 RGB 通道，转为 OpenCV BGR 写入
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # 压缩字节数组（如 ALOHA compressed JPEG）
    if arr.ndim == 1 and arr.dtype == np.uint8:
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return decoded
    if isinstance(item, (bytes, bytearray, np.bytes_)):
        buf = np.frombuffer(bytes(item), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return None


def materialize_frames_to_mp4(
    frames_iterable: Sequence[Any],
    cache_key: str,
    filename: str = "camera_front.mp4",
    fps: float = 30.0,
) -> Optional[Path]:
    """将内存帧序列或压缩字节序列写入隔离缓存 MP4，供视频播放器与导出管线复用。"""
    if len(frames_iterable) == 0:
        return None
    cache_dir = _make_cache_dir(cache_key)
    dst_path = cache_dir / filename
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path

    first = _decode_frame_item(frames_iterable[0])
    if first is None:
        return None
    height, width = first.shape[:2]
    tmp_path = cache_dir / f"{dst_path.stem}_{uuid.uuid4().hex[:6]}.mp4"
    writer, codec_used = _create_h264_writer(tmp_path, fps, width, height)
    try:
        for raw_fr in frames_iterable:
            fr = _decode_frame_item(raw_fr)
            if fr is None:
                continue
            if fr.shape[1] != width or fr.shape[0] != height:
                fr = cv2.resize(fr, (width, height))
            writer.write(fr)
    finally:
        writer.release()
    if tmp_path.exists() and tmp_path.stat().st_size > 0:
        _ensure_browser_h264(tmp_path, codec_used)
        tmp_path.replace(dst_path)
    else:
        tmp_path.unlink(missing_ok=True)
    return dst_path if dst_path.exists() and dst_path.stat().st_size > 0 else None


def materialize_image_dir_to_mp4(
    image_dir: Path,
    cache_key: str,
    fps: float = 30.0,
) -> Optional[Path]:
    """将按序命名的 .png/.jpg 图像文件夹组装为隔离缓存 MP4（绝不改动原图）。"""
    img_files = sorted(
        [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)],
    )
    if not img_files:
        return None

    cache_dir = _make_cache_dir(cache_key)
    cam_stem = re.sub(r"[^a-z0-9_]+", "_", image_dir.name.lower()).strip("_")
    out_name = f"camera_{cam_stem}.mp4" if cam_stem and not cam_stem.startswith("camera_") else f"{cam_stem or 'camera_front'}.mp4"
    dst_path = cache_dir / out_name
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path

    first = cv2.imread(str(img_files[0]))
    if first is None:
        return None
    height, width = first.shape[:2]
    tmp_path = cache_dir / f"{dst_path.stem}_{uuid.uuid4().hex[:6]}.mp4"
    writer, codec_used = _create_h264_writer(tmp_path, fps, width, height)
    try:
        for p in img_files:
            fr = cv2.imread(str(p))
            if fr is None:
                continue
            if fr.shape[1] != width or fr.shape[0] != height:
                fr = cv2.resize(fr, (width, height))
            writer.write(fr)
    finally:
        writer.release()
    if tmp_path.exists() and tmp_path.stat().st_size > 0:
        _ensure_browser_h264(tmp_path, codec_used)
        tmp_path.replace(dst_path)
    else:
        tmp_path.unlink(missing_ok=True)
    return dst_path if dst_path.exists() and dst_path.stat().st_size > 0 else None


def find_image_sequence_dir(ep_dir: Path) -> Optional[Path]:
    """在 episode 目录中寻找包含多张连续帧图片的目录（images/、frames/、rgb/ 或当前目录）。"""
    preferred = ("images", "frames", "rgb", "camera_front", "cam_front", "cam_high", "video_frames")
    subdirs = [d for d in sorted(ep_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    for name in preferred:
        for d in subdirs:
            if d.name.lower() == name:
                imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
                if len(imgs) >= 3:
                    return d
    for d in subdirs:
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
        if len(imgs) >= 3:
            return d
    direct_imgs = [f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    if len(direct_imgs) >= 3:
        return ep_dir
    return None


def _matrix_to_dataframe(
    mat: np.ndarray,
    timestamps: Optional[np.ndarray],
    joint_names: Optional[List[str]] = None,
    default_fps: float = 30.0,
) -> pd.DataFrame:
    """将 (T, D) 浮点矩阵转换为带 timestamp 列的标准化 DataFrame。"""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, dim = arr.shape
    if timestamps is not None and len(timestamps) == n_rows:
        ts = np.asarray(timestamps, dtype=np.float64)
    else:
        ts = np.arange(n_rows, dtype=np.float64) / max(default_fps, 1.0)

    if joint_names and len(joint_names) == dim:
        cols = list(joint_names)
    else:
        cols = [f"joint_{i}" for i in range(dim)]

    data: Dict[str, Any] = {"timestamp": ts}
    for i, c in enumerate(cols):
        data[c] = arr[:, i]
    return pd.DataFrame(data)


def _detect_ts_col(df: pd.DataFrame) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for alias in TIMESTAMP_ALIASES:
        if alias in lower_map:
            return lower_map[alias]
    return None


def split_combined_dataframe(
    df: pd.DataFrame,
    default_fps: float = 30.0,
    joint_names_hint: Optional[List[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    从单表（合并 CSV / Parquet / JSONL）中智能拆出 (state_df, action_df)：
    - 支持向量列（如 `observation.state` + `action`）
    - 支持前缀标量列（如 `state_0..` / `obs_joint_0..` / `qpos_0..` 与 `action_0..` / `cmd_0..`）
    """
    if df.empty:
        return None, None

    ts_col = _detect_ts_col(df)
    if ts_col is not None:
        ts_arr = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    else:
        ts_arr = np.arange(len(df), dtype=np.float64) / max(default_fps, 1.0)

    # 情形 1：LeRobot / 列表向量列（observation.state / state / qpos 与 action / actions）
    state_vec_col = next(
        (c for c in ("observation.state", "state", "qpos", "robot_state") if c in df.columns),
        None,
    )
    action_vec_col = next(
        (c for c in ("action", "actions", "cmd", "command") if c in df.columns),
        None,
    )
    if state_vec_col and action_vec_col:
        s_first = df[state_vec_col].iloc[0]
        a_first = df[action_vec_col].iloc[0]
        if isinstance(s_first, (list, tuple, np.ndarray)) and isinstance(a_first, (list, tuple, np.ndarray)):
            s_mat = np.vstack([np.asarray(x, dtype=np.float64) for x in df[state_vec_col]])
            a_mat = np.vstack([np.asarray(x, dtype=np.float64) for x in df[action_vec_col]])
            s_df = _matrix_to_dataframe(s_mat, ts_arr, joint_names_hint, default_fps)
            a_df = _matrix_to_dataframe(a_mat, ts_arr, joint_names_hint, default_fps)
            return s_df, a_df

    # 情形 2：标量列按前缀拆分为 state vs action
    state_prefixes = ("observation.state.", "observation_state_", "robot_state_", "state_", "state.", "obs_", "qpos_")
    action_prefixes = ("action_", "action.", "actions_", "actions.", "cmd_", "command_", "act_")

    state_cols: List[Tuple[str, str]] = []
    action_cols: List[Tuple[str, str]] = []
    for col in df.columns:
        if col == ts_col:
            continue
        low = col.lower().strip()
        matched_s = next((p for p in state_prefixes if low.startswith(p)), None)
        if matched_s:
            clean = col[len(matched_s):] or col
            state_cols.append((col, clean))
            continue
        matched_a = next((p for p in action_prefixes if low.startswith(p)), None)
        if matched_a:
            clean = col[len(matched_a):] or col
            action_cols.append((col, clean))

    if state_cols and action_cols:
        s_dict: Dict[str, Any] = {"timestamp": ts_arr}
        for orig, clean in state_cols:
            s_dict[clean] = pd.to_numeric(df[orig], errors="coerce")
        a_dict: Dict[str, Any] = {"timestamp": ts_arr}
        for orig, clean in action_cols:
            a_dict[clean] = pd.to_numeric(df[orig], errors="coerce")
        return pd.DataFrame(s_dict), pd.DataFrame(a_dict)

    return None, None


def find_flexible_episode_tables(
    ep_dir: Path,
    default_fps: float = 30.0,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[Path], Optional[Path], str]:
    """
    在单个 episode 目录中自动发现状态/动作数据表，支持：
    1. 精确 robot_state.csv + actions.csv
    2. 模糊命名双 CSV（state*.csv / qpos*.csv / obs*.csv 与 action*.csv / cmd*.csv）
    3. 单表合并 CSV
    4. 单 episode .parquet
    5. .jsonl / .json 轨迹日志
    6. .npz NumPy 归档
    返回：(state_df, action_df, state_source_path, action_source_path, format_tag)
    """
    # 1. 精确匹配默认双 CSV（保持 100% 原始行为）
    exact_s = ep_dir / "robot_state.csv"
    exact_a = ep_dir / "actions.csv"
    if exact_s.exists() or exact_a.exists():
        return None, None, exact_s if exact_s.exists() else None, exact_a if exact_a.exists() else None, "standard_csv"

    # 2. 模糊匹配其他 CSV 文件
    csv_files = sorted([f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() == ".csv"])
    if csv_files:
        state_cand = next(
            (f for f in csv_files if any(k in f.stem.lower() for k in ("state", "qpos", "obs", "joint", "proprio"))),
            None,
        )
        action_cand = next(
            (f for f in csv_files if f != state_cand and any(k in f.stem.lower() for k in ("action", "cmd", "command", "control", "target"))),
            None,
        )
        if state_cand and action_cand:
            return None, None, state_cand, action_cand, "flexible_csv"

        # 尝试单表合并 CSV
        for f in csv_files:
            try:
                raw_df = pd.read_csv(f)
                s_df, a_df = split_combined_dataframe(raw_df, default_fps=default_fps)
                if s_df is not None and a_df is not None:
                    return s_df, a_df, f, f, "combined_csv"
            except Exception:
                continue

    # 3. 单 episode .parquet
    pq_files = sorted([f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() == ".parquet"])
    for pf in pq_files:
        try:
            raw_df = pq.read_table(pf).to_pandas()
            s_df, a_df = split_combined_dataframe(raw_df, default_fps=default_fps)
            if s_df is not None and a_df is not None:
                return s_df, a_df, pf, pf, "episode_parquet"
        except Exception:
            continue

    # 4. .jsonl / .json 轨迹文件（跳过 metadata.json）
    traj_json_files = sorted(
        [
            f
            for f in ep_dir.iterdir()
            if f.is_file() and f.suffix.lower() in JSON_TRAJ_EXTENSIONS and f.name.lower() != "metadata.json"
        ]
    )
    for jf in traj_json_files:
        try:
            if jf.suffix.lower() == ".jsonl":
                rows = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
                raw_df = pd.DataFrame(rows)
            else:
                obj = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(obj, list):
                    raw_df = pd.DataFrame(obj)
                elif isinstance(obj, dict) and isinstance(obj.get("frames") or obj.get("steps"), list):
                    raw_df = pd.DataFrame(obj.get("frames") or obj.get("steps"))
                else:
                    continue
            s_df, a_df = split_combined_dataframe(raw_df, default_fps=default_fps)
            if s_df is not None and a_df is not None:
                return s_df, a_df, jf, jf, "json_trajectory"
        except Exception:
            continue

    # 5. .npz 归档
    npz_files = sorted([f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() == ".npz"])
    for nf in npz_files:
        try:
            with np.load(nf, allow_pickle=False) as z:
                keys = list(z.keys())
                s_key = next((k for k in keys if any(t in k.lower() for t in ("state", "qpos", "obs"))), None)
                a_key = next((k for k in keys if any(t in k.lower() for t in ("action", "cmd", "act"))), None)
                t_key = next((k for k in keys if k.lower() in TIMESTAMP_ALIASES or "time" in k.lower()), None)
                if s_key and a_key:
                    ts = z[t_key] if t_key else None
                    s_df = _matrix_to_dataframe(z[s_key], ts, default_fps=default_fps)
                    a_df = _matrix_to_dataframe(z[a_key], ts, default_fps=default_fps)
                    return s_df, a_df, nf, nf, "numpy_npz"
        except Exception:
            continue

    return None, None, None, None, "none"


def extract_video_from_npz_if_present(ep_dir: Path, fps: float = 30.0) -> Optional[Path]:
    """若 episode 目录里的 .npz 内嵌图像张量，则物化为只读缓存 MP4。"""
    npz_files = sorted([f for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() == ".npz"])
    for nf in npz_files:
        try:
            with np.load(nf, allow_pickle=False) as z:
                img_key = next(
                    (k for k in z.keys() if any(t in k.lower() for t in ("image", "frame", "rgb", "cam"))),
                    None,
                )
                if img_key:
                    arr = z[img_key]
                    if arr.ndim == 4 and arr.shape[0] >= 2:
                        return materialize_frames_to_mp4(arr, cache_key=f"npz::{nf.resolve()}::{img_key}", fps=fps)
        except Exception:
            continue
    return None


def detect_lerobot_dataset(root_dir: Path) -> bool:
    """判断输入目录是否为标准 LeRobot v2 / v3 数据集目录。"""
    info_json = root_dir / "meta" / "info.json"
    data_dir = root_dir / "data"
    if info_json.exists() and data_dir.exists():
        return any(data_dir.rglob("*.parquet"))
    if data_dir.exists():
        pq_list = list(data_dir.rglob("*.parquet"))
        if pq_list:
            try:
                cols = set(pq.read_schema(pq_list[0]).names)
                if "episode_index" in cols and ("observation.state" in cols or "action" in cols):
                    return True
            except Exception:
                return False
    return False


def _slice_concat_video_to_cache(
    src_video: Path,
    start_s: float,
    end_s: float,
    fps: float,
    cache_key: str,
) -> Optional[Path]:
    """从 LeRobot v3 多 episode 拼接 MP4 中只读切出单个 episode 的预览视频。"""
    cache_dir = _make_cache_dir(cache_key)
    dst_path = cache_dir / "camera_front.mp4"
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
        start_f = max(0, int(round(start_s * vid_fps)))
        end_f = max(start_f + 1, int(round(end_s * vid_fps)))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            return None
        tmp_path = cache_dir / f"{dst_path.stem}_{uuid.uuid4().hex[:6]}.mp4"
        writer, codec_used = _create_h264_writer(tmp_path, vid_fps, width, height)
        try:
            idx = 0
            written = 0
            while idx < end_f:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx >= start_f:
                    writer.write(frame)
                    written += 1
                idx += 1
        finally:
            writer.release()
        if written > 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            _ensure_browser_h264(tmp_path, codec_used)
            tmp_path.replace(dst_path)
            return dst_path
        tmp_path.unlink(missing_ok=True)
        return None
    finally:
        cap.release()


def load_lerobot_dataset_records(root_dir: Path) -> Dict[str, Any]:
    """
    解析 LeRobot v2 / v3 数据集目录，返回统一的中间记录供 ingest_dataset 组装 DatasetBundle。
    """
    info_path = root_dir / "meta" / "info.json"
    info: Dict[str, Any] = {}
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            info = {}

    fps = float(info.get("fps") or 30.0)
    robot_type = info.get("robot_type")
    features = info.get("features") or {}

    joint_names: List[str] = []
    obs_feat = features.get("observation.state") or {}
    if isinstance(obs_feat.get("names"), list):
        joint_names = [str(n) for n in obs_feat["names"]]

    # 解析任务表（支持 v3 tasks.parquet 与 v2 tasks.jsonl）
    task_map: Dict[int, str] = {}
    tasks_pq = root_dir / "meta" / "tasks.parquet"
    tasks_jsonl = root_dir / "meta" / "tasks.jsonl"
    if tasks_pq.exists():
        try:
            tdf = pq.read_table(tasks_pq).to_pandas()
            if "task_index" in tdf.columns and "task" in tdf.columns:
                for _, row in tdf.iterrows():
                    task_map[int(row["task_index"])] = str(row["task"])
            elif "task" in tdf.columns:
                for idx, row in tdf.iterrows():
                    task_map[int(idx)] = str(row["task"])
        except Exception:
            pass
    elif tasks_jsonl.exists():
        try:
            for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "task_index" in obj and "task" in obj:
                    task_map[int(obj["task_index"])] = str(obj["task"])
        except Exception:
            pass

    # 解析 v3 episode 时间片段索引（若有拼接视频）
    ep_video_spans: Dict[int, Tuple[float, float]] = {}
    ep_meta_dir = root_dir / "meta" / "episodes"
    if ep_meta_dir.exists():
        for pf in sorted(ep_meta_dir.rglob("*.parquet")):
            try:
                edf = pq.read_table(pf).to_pandas()
                from_col = next((c for c in edf.columns if c.endswith("/from_timestamp")), None)
                to_col = next((c for c in edf.columns if c.endswith("/to_timestamp")), None)
                if "episode_index" in edf.columns and from_col and to_col:
                    for _, row in edf.iterrows():
                        ep_video_spans[int(row["episode_index"])] = (
                            float(row[from_col]),
                            float(row[to_col]),
                        )
            except Exception:
                continue

    # 读取所有 data/**/*.parquet 并按 episode_index 分组
    data_files = sorted((root_dir / "data").rglob("*.parquet"))
    frames_list: List[pd.DataFrame] = []
    for pf in data_files:
        frames_list.append(pq.read_table(pf).to_pandas())
    if not frames_list:
        raise ValueError(f"No parquet data files found under {root_dir / 'data'}")
    full_df = pd.concat(frames_list, ignore_index=True)

    if "episode_index" not in full_df.columns:
        full_df["episode_index"] = 0

    # 搜索所有视频文件并按相机视角分组（兼容 v2 observation.images.<cam>/episode_*.mp4 与 v3 observation.images.<cam>/chunk-*/file-*.mp4）
    video_root = root_dir / "videos"
    all_videos = sorted(video_root.rglob("*.mp4")) if video_root.exists() else []

    def _extract_lerobot_cam_key(vp: Path) -> str:
        raw_cam = (
            vp.parent.parent.name
            if vp.parent.name.startswith("chunk-")
            else vp.parent.name
        )
        raw_cam = raw_cam.replace("observation.images.", "").replace("observation.image", "front")
        clean = re.sub(r"[^a-z0-9_]+", "_", raw_cam.lower()).strip("_") or "front"
        return clean if clean.startswith("camera_") else f"camera_{clean}"

    videos_by_cam: Dict[str, List[Path]] = {}
    for vp in all_videos:
        ck = _extract_lerobot_cam_key(vp)
        videos_by_cam.setdefault(ck, []).append(vp)
    ordered_cam_keys = sorted(
        videos_by_cam.keys(),
        key=lambda k: (0 if any(t in k for t in ("front", "above", "top", "high")) else 1, k),
    )

    episode_records: List[Dict[str, Any]] = []
    for ep_idx, grp in full_df.groupby("episode_index", sort=True):
        ep_idx_int = int(ep_idx)
        ep_id = f"episode_{ep_idx_int:03d}"
        grp = grp.reset_index(drop=True)
        s_df, a_df = split_combined_dataframe(grp, default_fps=fps, joint_names_hint=joint_names or None)

        ep_task: Optional[str] = None
        if "task_index" in grp.columns and len(grp) > 0:
            t_idx = int(grp["task_index"].iloc[0])
            ep_task = task_map.get(t_idx)

        # 为每个相机视角定位对应的 episode 视频
        camera_paths: Dict[str, Path] = {}
        for ck in ordered_cam_keys:
            cam_vids = videos_by_cam[ck]
            matched_vp: Optional[Path] = None
            for vp in cam_vids:
                if re.search(rf"episode[_-]?0*{ep_idx_int}\.mp4$", vp.name.lower()):
                    matched_vp = vp
                    break
            if matched_vp is None and cam_vids:
                primary_chunk = cam_vids[0]
                if ep_idx_int in ep_video_spans:
                    start_s, end_s = ep_video_spans[ep_idx_int]
                    matched_vp = _slice_concat_video_to_cache(
                        primary_chunk,
                        start_s=start_s,
                        end_s=end_s,
                        fps=fps,
                        cache_key=f"lerobot_v3::{ck}::{primary_chunk.resolve()}::{ep_idx_int}::{start_s}_{end_s}",
                    )
                elif len(cam_vids) > ep_idx_int:
                    matched_vp = cam_vids[ep_idx_int]
                else:
                    matched_vp = primary_chunk
            if matched_vp is not None:
                camera_paths[ck] = matched_vp

        primary_cam_key = ordered_cam_keys[0] if ordered_cam_keys else None
        video_path = camera_paths.get(primary_cam_key) if primary_cam_key else None

        episode_records.append(
            {
                "episode_id": ep_id,
                "episode_index": ep_idx_int,
                "source_dir": str(root_dir),
                "video_path": video_path,
                "primary_camera_key": primary_cam_key,
                "camera_paths": camera_paths,
                "canonical_video_ok": True,
                "state_df": s_df,
                "action_df": a_df,
                "table_source_path": data_files[0],
                "metadata": {
                    "episode_id": ep_id,
                    "robot_type": robot_type,
                    "task": ep_task or (next(iter(task_map.values()), None)),
                    "fps": fps,
                },
                "extra_cameras": [k for k in ordered_cam_keys if k != primary_cam_key],
            }
        )

    return {
        "detected_format": f"lerobot_{info.get('codebase_version', 'parquet')}",
        "dataset_name": root_dir.name,
        "root_metadata": info,
        "root_metadata_path": info_path if info_path.exists() else None,
        "robot_type": robot_type,
        "task": next(iter(task_map.values()), None),
        "fps": fps,
        "joint_names": joint_names,
        "camera_names": ordered_cam_keys or ["camera_front"],
        "episodes": episode_records,
        "source_files_to_hash": [p for p in sorted(root_dir.rglob("*")) if p.is_file()],
    }


def find_hdf5_files(root_dir: Path) -> List[Path]:
    """发现目录树中的 .hdf5 / .h5 数据文件。"""
    return sorted([p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in HDF5_EXTENSIONS])


def _extract_hdf5_group_episode(
    grp: Any,
    h5_file: Path,
    ep_id: str,
    ep_idx: int,
    default_fps: float,
) -> Dict[str, Any]:
    """从单个 HDF5 Group（ALOHA 根节点或 Robomimic /data/demo_i）抽取状态、动作与内嵌视频。"""
    # 递归收集所有 dataset 路径
    datasets: Dict[str, Any] = {}

    def _visit(name: str, obj: Any) -> None:
        if h5py is not None and isinstance(obj, h5py.Dataset):
            datasets[name.lower()] = obj

    grp.visititems(_visit)

    # 定位状态数组（qpos / state / joint_pos / obs）
    state_ds = None
    for cand in ("observations/qpos", "obs/robot0_joint_pos", "obs/state", "state", "qpos", "robot_state"):
        if cand in datasets:
            state_ds = datasets[cand]
            break
    if state_ds is None:
        for k, ds in datasets.items():
            if ds.ndim in (1, 2) and any(tok in k for tok in ("qpos", "state", "joint_pos", "proprio")):
                state_ds = ds
                break

    # 定位动作数组
    action_ds = None
    for cand in ("action", "actions", "cmd", "commands"):
        if cand in datasets:
            action_ds = datasets[cand]
            break
    if action_ds is None:
        for k, ds in datasets.items():
            if ds.ndim in (1, 2) and any(tok in k for tok in ("action", "cmd", "control")):
                action_ds = ds
                break

    # 定位时间戳（可选）
    ts_ds = None
    for cand in ("timestamps", "timestamp", "time", "t"):
        if cand in datasets:
            ts_ds = datasets[cand]
            break

    fps = float(grp.attrs.get("fps") or default_fps or 30.0)
    ts_arr = np.asarray(ts_ds[...], dtype=np.float64) if ts_ds is not None else None

    state_df = _matrix_to_dataframe(state_ds[...], ts_arr, default_fps=fps) if state_ds is not None else None
    action_df = _matrix_to_dataframe(action_ds[...], ts_arr, default_fps=fps) if action_ds is not None else None

    # 定位图像流（ALOHA /observations/images/<cam> 或 Robomimic obs/*image*）
    img_keys = [
        k
        for k, ds in datasets.items()
        if (
            "image" in k
            or "rgb" in k
            or "cam" in k
        )
        and (
            (ds.ndim == 4 and ds.shape[-1] in (3, 4))
            or (ds.ndim == 1 and ds.shape[0] >= 2)  # compressed JPEG array
        )
    ]
    img_keys.sort(key=lambda k: (0 if any(t in k for t in ("front", "high", "top", "agentview")) else 1, k))

    video_path: Optional[Path] = None
    extra_cameras: List[str] = []
    if img_keys:
        primary_key = img_keys[0]
        cam_name = re.sub(r"[^a-z0-9_]+", "_", primary_key.split("/")[-1]).strip("_") or "front"
        if not cam_name.startswith("camera_"):
            cam_name = f"camera_{cam_name}"
        video_path = materialize_frames_to_mp4(
            datasets[primary_key],
            cache_key=f"h5::{h5_file.resolve()}::{ep_id}::{primary_key}",
            filename=f"{cam_name}.mp4",
            fps=fps,
        )
        for ek in img_keys[1:]:
            ec = re.sub(r"[^a-z0-9_]+", "_", ek.split("/")[-1]).strip("_")
            if ec:
                extra_cameras.append(ec if ec.startswith("camera_") else f"camera_{ec}")

    robot_type = grp.attrs.get("robot_type")
    task = grp.attrs.get("task") or grp.attrs.get("language_instruction")
    if isinstance(robot_type, bytes):
        robot_type = robot_type.decode("utf-8", errors="ignore")
    if isinstance(task, bytes):
        task = task.decode("utf-8", errors="ignore")

    return {
        "episode_id": ep_id,
        "episode_index": ep_idx,
        "source_dir": str(h5_file.parent),
        "video_path": video_path,
        "state_df": state_df,
        "action_df": action_df,
        "table_source_path": h5_file,
        "metadata": {
            "episode_id": ep_id,
            "robot_type": str(robot_type).strip() if robot_type else None,
            "task": str(task).strip() if task else None,
            "fps": fps,
        },
        "extra_cameras": extra_cameras,
    }


def load_hdf5_dataset_records(root_dir: Path, h5_files: List[Path]) -> Dict[str, Any]:
    """解析 ALOHA / ACT / Robomimic HDF5 数据集。"""
    if h5py is None:
        raise RuntimeError("h5py is required to read .hdf5/.h5 robotics datasets. Install with `pip install h5py`.")

    root_meta_path = root_dir / "metadata.json"
    root_meta: Dict[str, Any] = {}
    if root_meta_path.exists():
        try:
            root_meta = json.loads(root_meta_path.read_text(encoding="utf-8"))
        except Exception:
            root_meta = {}

    default_fps = float(root_meta.get("fps") or 30.0)
    episode_records: List[Dict[str, Any]] = []
    ep_counter = 0

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as hf:
            file_fps = float(hf.attrs.get("fps") or default_fps)
            # Robomimic 风格：/data/demo_0, /data/demo_1...
            if "data" in hf and isinstance(hf["data"], h5py.Group):
                demo_keys = sorted(
                    [k for k in hf["data"].keys() if isinstance(hf["data"][k], h5py.Group)],
                    key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)],
                )
                for dk in demo_keys:
                    rec = _extract_hdf5_group_episode(
                        hf["data"][dk],
                        h5_file=h5_path,
                        ep_id=f"{h5_path.stem}_{dk}" if len(h5_files) > 1 else dk,
                        ep_idx=ep_counter,
                        default_fps=file_fps,
                    )
                    episode_records.append(rec)
                    ep_counter += 1
            else:
                # ALOHA / ACT 风格：一个 .hdf5 文件就是一个 episode
                rec = _extract_hdf5_group_episode(
                    hf,
                    h5_file=h5_path,
                    ep_id=h5_path.stem,
                    ep_idx=ep_counter,
                    default_fps=file_fps,
                )
                episode_records.append(rec)
                ep_counter += 1

    robot_type = root_meta.get("robot_type") or next(
        (r["metadata"].get("robot_type") for r in episode_records if r["metadata"].get("robot_type")),
        None,
    )
    task = root_meta.get("task") or next(
        (r["metadata"].get("task") for r in episode_records if r["metadata"].get("task")),
        None,
    )

    return {
        "detected_format": "hdf5_aloha_robomimic",
        "dataset_name": str(root_meta.get("dataset_name") or root_dir.name),
        "root_metadata": root_meta,
        "root_metadata_path": root_meta_path if root_meta_path.exists() else None,
        "robot_type": robot_type,
        "task": task,
        "fps": default_fps,
        "joint_names": list(root_meta.get("joint_names") or []),
        "camera_names": list(root_meta.get("camera_names") or ["camera_front"]),
        "episodes": episode_records,
        "source_files_to_hash": h5_files + ([root_meta_path] if root_meta_path.exists() else []),
    }
