"""
RoboQA Studio - FastAPI Routes

暴露 4 个核心 MVP 接口 + 1 个支持 HTTP Range 拖拽的视频流接口 + 健康检查：
1. POST /api/ingest
2. POST /api/process
3. GET  /api/preview/{session_id}/{episode_id}
4. POST /api/export
+  GET  /api/video/{session_id}/{episode_id}
+  GET  /api/health
"""

from __future__ import annotations

import math
import re
import shutil
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.api.session_store import (
    DEFAULT_EXPORTS_ROOT,
    DEFAULT_SAMPLE_DIR,
    MAX_ZIP_FILES,
    SESSIONS_TEMP_ROOT,
    SessionState,
    extract_zip_safely,
    get_max_upload_bytes,
    is_public_mode,
    session_store,
)
from backend.core.exporter_lerobot import export_dataset, verify_exported_bundle, write_sliced_video
from backend.core.ingest import DatasetBundle, ingest_dataset
from backend.core.schemas import InspectionReport, ReviewDecision
from backend.core.sync import _nan_preserving_linear_interp, run_processing_pipeline
from backend.core.validator import validate_dataset

router = APIRouter(prefix="/api", tags=["roboqa"])

_RANGE_HEADER_RE = re.compile(r"bytes=(\d*)-(\d*)")
_VIDEO_CHUNK_BYTES = 256 * 1024


class ProcessRequest(BaseModel):
    session_id: str
    apply_safe_fixes: bool = True
    trim_idle_frames: Optional[bool] = None
    review_decisions: List[ReviewDecision] = Field(default_factory=list)
    excluded_episode_ids: List[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    session_id: str
    output_dir: Optional[str] = Field(
        default=None,
        description="Non-destructive output directory; leave blank to auto-create a timestamped folder under exports/",
    )
    export_lerobot_v3: bool = True
    export_raw_cleaned: bool = True


def _sanitize_float_series(values: np.ndarray) -> List[Optional[float]]:
    """将浮点数组转为严格合法 JSON（NaN/Inf -> None，保留两位以上有效精度）。"""
    out: List[Optional[float]] = []
    for v in values:
        fv = float(v)
        if math.isfinite(fv):
            out.append(round(fv, 5))
        else:
            out.append(None)
    return out


def _mask_path_for_client(path_str: Optional[str], fallback_label: str) -> Optional[str]:
    """公网托管模式下隐藏宿主机/容器绝对路径，仅返回安全逻辑名称。"""
    if path_str is None:
        return None
    if not is_public_mode():
        return path_str
    return fallback_label


def _serialize_issues(issues: List[Any]) -> List[Dict[str, Any]]:
    """序列化 Issue 列表；公网模式下脱敏 metadata_path 等服务端本地路径。"""
    public = is_public_mode()
    out: List[Dict[str, Any]] = []
    for item in issues:
        d = item.model_dump()
        if public and isinstance(d.get("details"), dict) and d["details"].get("metadata_path"):
            d["details"] = {**d["details"], "metadata_path": "metadata.json"}
        out.append(d)
    return out


def _build_file_associations(ep: Any, detected_format: str) -> Dict[str, Any]:
    """生成前端 File Association 面板所需的自动匹配与置信度摘要。"""
    vid = ep.video
    if vid is None or not vid.readable:
        vid_assoc = {"source": None, "canonical": None, "confidence": "Missing", "detail": "No readable video"}
    else:
        vid_clean = vid.original_filename == vid.canonical_filename
        vid_assoc = {
            "source": vid.original_filename,
            "canonical": vid.canonical_filename,
            "confidence": "High" if vid_clean else "Medium",
            "detail": f"{vid.fps:.0f}fps · {vid.frame_count}f"
            + (f" (+{len(ep.extra_cameras)} extra cam)" if ep.extra_cameras else ""),
        }

    if not ep.state_info.exists or ep.state_info.error:
        st_assoc = {"source": None, "confidence": "Missing", "detail": ep.state_info.error or "Missing"}
    else:
        st_name = Path(ep.state_info.source_path).name if ep.state_info.source_path else "robot_state"
        high_conf = st_name == "robot_state.csv" or detected_format.startswith(("lerobot_", "hdf5_"))
        st_assoc = {
            "source": st_name,
            "confidence": "High" if high_conf else "Medium",
            "detail": f"{ep.state_info.estimated_hz:.0f}Hz · {ep.state_info.row_count} rows",
        }

    if not ep.action_info.exists or ep.action_info.error:
        act_assoc = {"source": None, "confidence": "Missing", "detail": ep.action_info.error or "Missing"}
    else:
        act_name = Path(ep.action_info.source_path).name if ep.action_info.source_path else "actions"
        high_conf = act_name == "actions.csv" or detected_format.startswith(("lerobot_", "hdf5_"))
        act_assoc = {
            "source": act_name,
            "confidence": "High" if high_conf else "Medium",
            "detail": f"{ep.action_info.estimated_hz:.0f}Hz · {ep.action_info.row_count} rows",
        }

    has_meta = bool(ep.metadata)
    meta_assoc = {
        "source": "metadata.json" if has_meta else None,
        "confidence": "High" if (has_meta and ep.metadata.get("robot_type") and ep.metadata.get("task")) else ("Medium" if has_meta else "Missing"),
        "detail": "Complete" if (has_meta and ep.metadata.get("robot_type") and ep.metadata.get("task")) else ("Partial fields" if has_meta else "Not provided"),
    }

    return {
        "video": vid_assoc,
        "state": st_assoc,
        "action": act_assoc,
        "metadata": meta_assoc,
    }


def _serialize_dataset_summary(bundle: DatasetBundle) -> Dict[str, Any]:
    """生成前端仪表盘与 Episode 选择器所需的轻量数据集摘要。"""
    ir = bundle.ir
    public = is_public_mode()
    episodes_payload: List[Dict[str, Any]] = []
    for ep in ir.episodes:
        vid_dict = ep.video.model_dump() if ep.video else None
        if public and vid_dict is not None:
            vid_dict["source_path"] = vid_dict.get("original_filename") or "video.mp4"
        st_dict = ep.state_info.model_dump()
        act_dict = ep.action_info.model_dump()
        if public:
            st_dict["source_path"] = "robot_state" if st_dict.get("exists") else None
            act_dict["source_path"] = "actions" if act_dict.get("exists") else None

        episodes_payload.append(
            {
                "episode_id": ep.episode_id,
                "episode_index": ep.episode_index,
                "is_failed": ep.is_failed,
                "failure_reason": ep.failure_reason,
                "removed_by_user": ep.removed_by_user,
                "filename_normalized": ep.filename_normalized,
                "timestamps_normalized": ep.timestamps_normalized,
                "clock_offset_corrected": ep.clock_offset_corrected,
                "extra_cameras": ep.extra_cameras,
                "available_cameras": list(ep.cameras.keys()) if ep.cameras else ([ep.video.camera_key] if ep.video else []),
                "file_associations": _build_file_associations(ep, ir.detected_format),
                "video": vid_dict,
                "state_info": st_dict,
                "action_info": act_dict,
                "sync_summary": ep.sync_summary.model_dump(),
                "trim_summary": ep.trim_summary.model_dump(),
                "kinematics": ep.kinematics.model_dump(),
            }
        )

    # 汇总全数据集策略可训练性指标
    active_eps = [e for e in ir.episodes if not e.removed_by_user and not e.is_failed]
    train_ready_cnt = sum(1 for e in active_eps if e.kinematics.policy_readiness == "Train-Ready")
    needs_repair_cnt = sum(1 for e in active_eps if e.kinematics.policy_readiness == "Needs Repair")
    high_risk_cnt = sum(1 for e in active_eps if e.kinematics.policy_readiness == "High Risk")
    avg_smooth = round(float(np.mean([e.kinematics.smoothness_score for e in active_eps])), 1) if active_eps else 0.0
    peak_vel = round(max((e.kinematics.max_velocity_rad_s for e in active_eps), default=0.0), 2)
    avg_rms = round(float(np.mean([e.kinematics.tracking_rms_rad for e in active_eps])), 4) if active_eps else 0.0

    # 按文件扩展名统计输入文件数（供 Dataset Overview 展示）
    file_type_counts: Dict[str, int] = {}
    for rel_path in ir.input_file_hashes.keys():
        ext = Path(rel_path).suffix.lower().lstrip(".") or "other"
        file_type_counts[ext] = file_type_counts.get(ext, 0) + 1

    return {
        "dataset_name": ir.dataset_name,
        "source_dir": _mask_path_for_client(ir.source_dir, f"session://{ir.dataset_name}"),
        "detected_format": ir.detected_format,
        "detected_joint_unit": ir.detected_joint_unit,
        "robot_type": ir.robot_type,
        "task": ir.task,
        "fps": ir.fps,
        "joint_names": ir.joint_names,
        "camera_names": ir.camera_names,
        "episode_count": len(ir.episodes),
        "active_episode_count": len(active_eps),
        "hashed_input_files": len(ir.input_file_hashes),
        "file_type_counts": file_type_counts,
        "policy_readiness_summary": {
            "train_ready_count": train_ready_cnt,
            "needs_repair_count": needs_repair_cnt,
            "high_risk_count": high_risk_cnt,
            "avg_smoothness_score": avg_smooth,
            "max_velocity_rad_s": peak_vel,
            "avg_tracking_rms_rad": avg_rms,
        },
        "episodes": episodes_payload,
    }


def _get_session_or_404(session_id: str) -> SessionState:
    session = session_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return session


def _extract_raw_preview_arrays(
    state_df: pd.DataFrame,
    action_df: pd.DataFrame,
    state_unit: str,
    action_unit: str,
    joint_names: List[str],
) -> Tuple[List[float], Dict[str, List[Optional[float]]], Dict[str, List[Optional[float]]]]:
    """
    构造原始未修复态（Before）的共享时间轴曲线：
    - 保留动作与状态之间的真实时钟偏移（例如 +80ms 相位差）以便可视化对比；
    - 保留原始 NaN（输出为 null）与尖峰异常值（如 +9.85 rad），绝不掩盖缺陷。
    """
    s_scale = 1000.0 if state_unit == "milliseconds" else 1.0
    a_scale = 1000.0 if action_unit == "milliseconds" else 1.0

    s_ts_raw = state_df["timestamp"].to_numpy(dtype=np.float64) / s_scale
    a_ts_raw = action_df["timestamp"].to_numpy(dtype=np.float64) / a_scale

    s_valid = np.isfinite(s_ts_raw)
    s_ts = s_ts_raw[s_valid]
    s_work = state_df.loc[s_valid].reset_index(drop=True)
    s_order = np.argsort(s_ts, kind="mergesort")
    s_ts = s_ts[s_order]
    s_work = s_work.iloc[s_order].reset_index(drop=True)
    _, s_uniq = np.unique(s_ts, return_index=True)
    s_ts = s_ts[s_uniq]
    s_work = s_work.iloc[s_uniq].reset_index(drop=True)

    a_valid = np.isfinite(a_ts_raw)
    a_ts = a_ts_raw[a_valid]
    a_work = action_df.loc[a_valid].reset_index(drop=True)
    a_order = np.argsort(a_ts, kind="mergesort")
    a_ts = a_ts[a_order]
    a_work = a_work.iloc[a_order].reset_index(drop=True)
    _, a_uniq = np.unique(a_ts, return_index=True)
    a_ts = a_ts[a_uniq]
    a_work = a_work.iloc[a_uniq].reset_index(drop=True)

    if len(s_ts) == 0:
        return [], {j: [] for j in joint_names}, {j: [] for j in joint_names}

    t_origin = float(s_ts[0])
    s_rel = s_ts - t_origin
    a_rel = a_ts - t_origin

    # 若数据点非常密集（> 800 行），适度等步长采样但强制保留首尾与含 NaN/极值的索引
    max_points = 800
    if len(s_rel) > max_points:
        step = max(1, len(s_rel) // max_points)
        keep_set = set(np.arange(0, len(s_rel), step).tolist())
        keep_set.add(len(s_rel) - 1)
        for col in joint_names:
            if col in s_work.columns:
                sv = s_work[col].to_numpy(dtype=np.float64)
                bad_s = np.where(~np.isfinite(sv))[0][:50]
                keep_set.update(int(i) for i in bad_s)
                fin_idx = np.where(np.isfinite(sv))[0]
                if len(fin_idx) > 0:
                    fin_vals = sv[fin_idx]
                    keep_set.add(int(fin_idx[int(np.argmax(fin_vals))]))
                    keep_set.add(int(fin_idx[int(np.argmin(fin_vals))]))
            if col in a_work.columns and len(a_rel) > 0:
                av = a_work[col].to_numpy(dtype=np.float64)
                key_a_indices: List[int] = [int(i) for i in np.where(~np.isfinite(av))[0][:50]]
                fin_a = np.where(np.isfinite(av))[0]
                if len(fin_a) > 0:
                    fin_av = av[fin_a]
                    key_a_indices.append(int(fin_a[int(np.argmax(fin_av))]))
                    key_a_indices.append(int(fin_a[int(np.argmin(fin_av))]))
                for ai in key_a_indices:
                    pos = int(np.clip(np.searchsorted(s_rel, a_rel[ai]), 0, len(s_rel) - 1))
                    keep_set.add(pos)
                    if pos > 0:
                        keep_set.add(pos - 1)
        keep_idx = np.array(sorted(keep_set), dtype=int)
        s_rel = s_rel[keep_idx]
        s_work = s_work.iloc[keep_idx].reset_index(drop=True)

    timestamps_list = [round(float(t), 4) for t in s_rel]
    state_map: Dict[str, List[Optional[float]]] = {}
    action_map: Dict[str, List[Optional[float]]] = {}

    for col in joint_names:
        if col in s_work.columns:
            state_map[col] = _sanitize_float_series(s_work[col].to_numpy(dtype=np.float64))
        else:
            state_map[col] = [None] * len(s_rel)

        if col in a_work.columns and len(a_rel) > 0:
            a_interp = _nan_preserving_linear_interp(
                a_rel,
                a_work[col].to_numpy(dtype=np.float64),
                s_rel,
            )
            action_map[col] = _sanitize_float_series(a_interp)
        else:
            action_map[col] = [None] * len(s_rel)

    return timestamps_list, state_map, action_map


def _get_or_create_preview_video(
    session: SessionState,
    episode_id: str,
    mode: Literal["raw", "processed"],
    camera: Optional[str] = None,
) -> Path:
    """
    获取供浏览器 <video> 播放的 MP4 路径（支持多视角相机切换）：
    - raw 模式或未裁剪时：直接只读流式输出对应相机原始视频；
    - processed 且已裁剪时：惰性生成并缓存裁剪后的 H.264 MP4 到会话临时目录（绝不触碰源目录）。
    """
    bundle = (
        session.processed_bundle
        if (mode == "processed" and session.processed_bundle is not None)
        else session.raw_bundle
    )
    ep = next((e for e in bundle.ir.episodes if e.episode_id == episode_id), None)
    if ep is None:
        raise HTTPException(status_code=404, detail=f"Episode not found: {episode_id}")

    selected_vid = ep.cameras.get(camera) if (camera and ep.cameras) else ep.video
    if selected_vid is None:
        selected_vid = ep.video
    if selected_vid is None or not selected_vid.readable:
        raise HTTPException(status_code=400, detail=f"Episode '{episode_id}' has no readable video stream")

    src_path = Path(selected_vid.source_path)
    if not src_path.exists():
        raise HTTPException(status_code=404, detail=f"Source video file not found: {src_path}")

    if mode != "processed" or not ep.trim_summary.applied:
        return src_path

    start_f = ep.trim_summary.start_frame
    end_f = ep.trim_summary.end_frame
    orig_n = ep.trim_summary.original_frame_count
    if start_f <= 0 and end_f >= orig_n:
        return src_path

    cam_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", selected_vid.camera_key or "cam")
    cache_key = f"{episode_id}::{cam_tag}::v{session.process_version}"
    with session.video_lock:
        cached = session.preview_video_cache.get(cache_key)
        if cached is not None and cached.exists() and cached.stat().st_size > 0:
            return cached

        preview_dir = session.temp_workspace_dir / "preview_videos"
        preview_dir.mkdir(parents=True, exist_ok=True)
        dst_path = preview_dir / f"{episode_id}_{cam_tag}_v{session.process_version}_trimmed.mp4"
        tmp_path = preview_dir / f"{episode_id}_{cam_tag}_v{session.process_version}_{uuid.uuid4().hex[:6]}.mp4"
        fps = ep.sync_summary.target_fps if ep.sync_summary.target_fps > 0 else bundle.ir.fps
        write_sliced_video(src_path, tmp_path, start_f, end_f, fps)
        tmp_path.replace(dst_path)
        session.preview_video_cache[cache_key] = dst_path
        return dst_path


def _file_range_iterator(path: Path, start: int, end: int, chunk_size: int = _VIDEO_CHUNK_BYTES):
    with path.open("rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("/health")
def health_check() -> Dict[str, Any]:
    public = is_public_mode()
    return {
        "status": "ok",
        "service": "RoboQA Studio",
        "public_mode": public,
        "max_upload_mb": get_max_upload_bytes() // (1024 * 1024),
        "default_sample_path": "" if public else str(DEFAULT_SAMPLE_DIR),
        "sample_available": DEFAULT_SAMPLE_DIR.exists(),
    }


@router.post("/ingest")
async def api_ingest(request: Request) -> Dict[str, Any]:
    """
    Endpoint 1: POST /api/ingest
    Supports local folder path JSON (`{"folder_path": "..."}` or `{"use_sample": true}`)
    as well as multipart/form-data `.zip` archives or multi-file folder uploads.
    """
    content_type = (request.headers.get("content-type") or "").lower()
    folder_path_str: Optional[str] = None
    use_sample = False
    input_mode: Literal["folder", "zip", "sample"] = "folder"
    preallocated_sid = uuid.uuid4().hex[:12]
    preallocated_ws_dir: Optional[Path] = None

    def _cleanup_preallocated() -> None:
        if preallocated_ws_dir is not None and preallocated_ws_dir.exists():
            shutil.rmtree(preallocated_ws_dir, ignore_errors=True)

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            raw_use_sample = str(form.get("use_sample") or "").strip().lower()
            use_sample = raw_use_sample in {"1", "true", "yes"}
            raw_fp = form.get("folder_path")
            if isinstance(raw_fp, str) and raw_fp.strip():
                folder_path_str = raw_fp.strip()

            upload_files = [item for item in form.getlist("files") if hasattr(item, "read")]
            single_file = form.get("file")
            if single_file is not None and hasattr(single_file, "read") and not upload_files:
                upload_files = [single_file]

            if len(upload_files) == 1 and (getattr(upload_files[0], "filename", "") or "").lower().endswith(".zip"):
                upload_file = upload_files[0]
                preallocated_ws_dir = session_store.allocate_session_dir(preallocated_sid)
                zip_dst = preallocated_ws_dir / "uploaded.zip"
                max_bytes = get_max_upload_bytes()
                total_read = 0
                with zip_dst.open("wb") as out_f:
                    while True:
                        chunk = await upload_file.read(1024 * 1024)
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if total_read > max_bytes:
                            out_f.close()
                            zip_dst.unlink(missing_ok=True)
                            raise HTTPException(
                                status_code=413,
                                detail=f"Uploaded zip exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                            )
                        out_f.write(chunk)
                if total_read == 0:
                    zip_dst.unlink(missing_ok=True)
                    raise HTTPException(status_code=400, detail="Uploaded zip archive is empty")
                try:
                    extracted_root = extract_zip_safely(zip_dst, preallocated_ws_dir / "uploaded_raw")
                except (zipfile.BadZipFile, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=f"Failed to extract zip archive: {exc}") from exc
                finally:
                    zip_dst.unlink(missing_ok=True)
                folder_path_str = str(extracted_root)
                input_mode = "zip"
            elif upload_files:
                # 支持网页直接拖拽文件夹或批量多文件上传（保留相对目录结构，防路径穿越与超限）
                if len(upload_files) > MAX_ZIP_FILES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Upload exceeds maximum file count ({MAX_ZIP_FILES}).",
                    )
                rel_paths = [str(p) for p in form.getlist("relative_paths")]
                preallocated_ws_dir = session_store.allocate_session_dir(preallocated_sid)
                upload_root = (preallocated_ws_dir / "uploaded_raw").resolve()
                upload_root.mkdir(parents=True, exist_ok=True)
                max_bytes = get_max_upload_bytes()
                total_read = 0

                for idx, uf in enumerate(upload_files):
                    raw_rel = rel_paths[idx] if idx < len(rel_paths) and rel_paths[idx].strip() else (getattr(uf, "filename", "") or f"file_{idx}")
                    clean_rel = raw_rel.replace("\\", "/").lstrip("/")
                    if not clean_rel or clean_rel.startswith("__MACOSX/") or "/.DS_Store" in f"/{clean_rel}":
                        continue
                    target_path = (upload_root / clean_rel).resolve()
                    if upload_root not in target_path.parents and target_path != upload_root:
                        raise HTTPException(status_code=400, detail=f"Blocked unsafe upload path: {raw_rel}")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with target_path.open("wb") as out_f:
                        while True:
                            chunk = await uf.read(1024 * 1024)
                            if not chunk:
                                break
                            total_read += len(chunk)
                            if total_read > max_bytes:
                                out_f.close()
                                raise HTTPException(
                                    status_code=413,
                                    detail=f"Uploaded files exceed maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                                )
                            out_f.write(chunk)

                top_entries = [p for p in upload_root.iterdir() if p.name != "__MACOSX" and not p.name.startswith(".")]
                resolved_root = top_entries[0].resolve() if (len(top_entries) == 1 and top_entries[0].is_dir()) else upload_root
                folder_path_str = str(resolved_root)
                input_mode = "zip"
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Request body must be valid JSON or multipart/form-data: {exc}") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object")
            use_sample = bool(body.get("use_sample", False))
            raw_fp = body.get("folder_path")
            if isinstance(raw_fp, str) and raw_fp.strip():
                folder_path_str = raw_fp.strip()

        if use_sample or folder_path_str == "__sample__":
            if not DEFAULT_SAMPLE_DIR.exists():
                raise HTTPException(status_code=404, detail=f"Built-in sample dataset not found: {DEFAULT_SAMPLE_DIR}")
            folder_path_str = str(DEFAULT_SAMPLE_DIR)
            input_mode = "sample"
        elif input_mode == "folder" and folder_path_str and is_public_mode():
            raise HTTPException(
                status_code=403,
                detail="Arbitrary server folder paths are disabled in public hosted mode. Upload a .zip archive or load the sample dataset.",
            )

        if not folder_path_str:
            raise HTTPException(
                status_code=400,
                detail="Provide a local folder_path, upload a .zip archive, or set use_sample=true.",
            )

        try:
            raw_bundle = ingest_dataset(folder_path_str)
            before_report = validate_dataset(raw_bundle)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Dataset ingestion failed: {exc}") from exc
    except Exception:
        _cleanup_preallocated()
        raise

    session = session_store.create(
        raw_bundle=raw_bundle,
        before_report=before_report,
        input_mode=input_mode,
        session_id=preallocated_sid,
        temp_workspace_dir=preallocated_ws_dir,
    )

    return {
        "session_id": session.session_id,
        "input_mode": session.input_mode,
        "dataset": _serialize_dataset_summary(raw_bundle),
        "before_score": before_report.score.model_dump(),
        "issues": _serialize_issues(before_report.issues),
        "safe_auto_fix_issues": _serialize_issues(before_report.safe_auto_fix_issues),
        "needs_review_issues": _serialize_issues(before_report.needs_review_issues),
    }


@router.post("/process")
def api_process(req: ProcessRequest) -> Dict[str, Any]:
    """
    Endpoint 2: POST /api/process
    Executes human review decisions, deterministic safe auto-fixes, clock/timeline synchronization,
    and idle-frame trimming (strictly Sync BEFORE Segment) on a non-destructive copy, returning the
    updated 100-point After Score, remaining issues, and operation audit log.
    """
    session = _get_session_or_404(req.session_id)

    try:
        processed_bundle, after_report = run_processing_pipeline(
            raw_bundle=session.raw_bundle,
            before_report=session.before_report,
            apply_safe_fixes=req.apply_safe_fixes,
            review_decisions=req.review_decisions,
            trim_idle_frames=req.trim_idle_frames,
            excluded_episode_ids=req.excluded_episode_ids,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing pipeline failed: {exc}") from exc

    session.bump_process_version()
    session.processed_bundle = processed_bundle
    session.after_report = after_report
    session.last_apply_safe_fixes = req.apply_safe_fixes
    session.last_trim_idle_frames = (
        req.apply_safe_fixes if req.trim_idle_frames is None else req.trim_idle_frames
    )
    session.last_review_decisions = list(req.review_decisions)
    session.last_excluded_episode_ids = list(req.excluded_episode_ids)

    return {
        "session_id": session.session_id,
        "apply_safe_fixes": req.apply_safe_fixes,
        "trim_idle_frames": session.last_trim_idle_frames,
        "excluded_episode_ids": session.last_excluded_episode_ids,
        "before_score": session.before_report.score.model_dump(),
        "after_score": after_report.score.model_dump(),
        "score_delta": round(after_report.score.total - session.before_report.score.total, 1),
        "issues": _serialize_issues(after_report.issues),
        "safe_auto_fix_issues": _serialize_issues(after_report.safe_auto_fix_issues),
        "needs_review_issues": _serialize_issues(after_report.needs_review_issues),
        "applied_decisions": [d.model_dump() for d in req.review_decisions],
        "operations": [
            {
                **op.model_dump(),
                "details": {
                    k: (
                        f"session://{processed_bundle.ir.dataset_name}"
                        if (is_public_mode() and k == "source_dir")
                        else v
                    )
                    for k, v in op.details.items()
                },
            }
            for op in processed_bundle.operations
        ],
        "dataset": _serialize_dataset_summary(processed_bundle),
    }


@router.get("/preview/{session_id}/{episode_id}")
def api_preview(
    session_id: str,
    episode_id: str,
    mode: Literal["auto", "raw", "processed"] = Query(default="auto"),
    camera: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """
    Endpoint 3: GET /api/preview/{session_id}/{episode_id}
    Returns the Range-seekable video stream URL, synchronized timestamps, joint state/action arrays,
    and active anomaly markers for the interactive video-chart inspector.
    """
    session = _get_session_or_404(session_id)

    has_processed = session.processed_bundle is not None and session.after_report is not None
    if mode == "processed" and not has_processed:
        raise HTTPException(status_code=400, detail="Session has not been processed yet; processed preview unavailable")

    resolved_mode: Literal["raw", "processed"]
    if mode == "auto":
        resolved_mode = "processed" if has_processed else "raw"
    else:
        resolved_mode = mode

    bundle = session.processed_bundle if resolved_mode == "processed" else session.raw_bundle
    report: InspectionReport = (
        session.after_report if resolved_mode == "processed" else session.before_report
    )  # type: ignore[assignment]
    assert bundle is not None

    ep = next((e for e in bundle.ir.episodes if e.episode_id == episode_id), None)
    if ep is None:
        raise HTTPException(status_code=404, detail=f"Episode not found: {episode_id}")

    ep_data = bundle.episodes_data.get(episode_id)
    if ep_data is None:
        raise HTTPException(status_code=404, detail=f"Episode data missing: {episode_id}")

    joint_names = list(bundle.ir.joint_names)
    use_synced_tables = (
        resolved_mode == "processed"
        and ep.sync_summary.applied
        and ep_data.synced_state_df is not None
        and ep_data.synced_action_df is not None
    )

    if use_synced_tables:
        s_df = ep_data.synced_state_df
        a_df = ep_data.synced_action_df
        assert s_df is not None and a_df is not None
        if not joint_names:
            joint_names = [c for c in s_df.columns if c != "timestamp"]
        timestamps = [round(float(t), 4) for t in s_df["timestamp"].to_numpy(dtype=np.float64)]
        state_map = {
            col: _sanitize_float_series(s_df[col].to_numpy(dtype=np.float64))
            for col in joint_names
            if col in s_df.columns
        }
        action_map = {
            col: _sanitize_float_series(a_df[col].to_numpy(dtype=np.float64))
            for col in joint_names
            if col in a_df.columns
        }
        fps = ep.sync_summary.target_fps if ep.sync_summary.target_fps > 0 else bundle.ir.fps
        frame_count = len(timestamps)
        duration_s = round(frame_count / fps, 4) if fps > 0 else 0.0
    else:
        if ep_data.state_df is None or ep_data.action_df is None:
            raise HTTPException(status_code=400, detail=f"Episode '{episode_id}' is missing state or action data")
        if not joint_names:
            joint_names = [c for c in ep_data.state_df.columns if c != "timestamp"]
        timestamps, state_map, action_map = _extract_raw_preview_arrays(
            state_df=ep_data.state_df,
            action_df=ep_data.action_df,
            state_unit="seconds" if ep.timestamps_normalized else ep.state_info.timestamp_unit,
            action_unit="seconds" if ep.timestamps_normalized else ep.action_info.timestamp_unit,
            joint_names=joint_names,
        )
        fps = ep.video.fps if (ep.video and ep.video.fps > 0) else bundle.ir.fps
        frame_count = ep.video.frame_count if ep.video else len(timestamps)
        duration_s = ep.video.duration_s if (ep.video and ep.video.duration_s > 0) else (
            timestamps[-1] if timestamps else 0.0
        )

    ep_anomalies = [
        {
            "issue_id": i.issue_id,
            "code": i.code,
            "category": i.category.value,
            "severity": i.severity.value,
            "title": i.title,
            "stream": i.details.get("stream"),
            "column": i.details.get("column"),
            "timestamp_s": i.details.get("timestamp_s"),
            "observed_value": i.details.get("observed_value"),
            "expected_local": i.details.get("expected_local"),
            "resolved": i.resolved,
        }
        for i in report.issues
        if i.episode_id == episode_id
    ]

    available_cameras = list(ep.cameras.keys()) if ep.cameras else ([ep.video.camera_key] if ep.video else [])
    active_cam_info = ep.cameras.get(camera) if (camera and ep.cameras) else ep.video
    if active_cam_info is None:
        active_cam_info = ep.video
    active_cam_key = active_cam_info.camera_key if active_cam_info else None
    cam_qs = f"&camera={active_cam_key}" if (active_cam_key and len(available_cameras) > 1) else ""

    return {
        "session_id": session_id,
        "episode_id": episode_id,
        "mode": resolved_mode,
        "has_processed": has_processed,
        "active_camera": active_cam_key,
        "available_cameras": available_cameras,
        "video_url": (
            f"/api/video/{session_id}/{episode_id}?mode={resolved_mode}&v={session.process_version}{cam_qs}"
            if resolved_mode == "processed"
            else f"/api/video/{session_id}/{episode_id}?mode=raw{cam_qs}"
        ),
        "original_filename": active_cam_info.original_filename if active_cam_info else None,
        "canonical_filename": active_cam_info.canonical_filename if active_cam_info else None,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "width": active_cam_info.width if active_cam_info else 0,
        "height": active_cam_info.height if active_cam_info else 0,
        "joint_names": joint_names,
        "timestamps": timestamps,
        "state": state_map,
        "action": action_map,
        "anomalies": ep_anomalies,
        "sync_summary": ep.sync_summary.model_dump(),
        "trim_summary": ep.trim_summary.model_dump(),
        "kinematics": ep.kinematics.model_dump(),
    }


@router.get("/video/{session_id}/{episode_id}")
def api_video_stream(
    request: Request,
    session_id: str,
    episode_id: str,
    mode: Literal["raw", "processed"] = Query(default="raw"),
    camera: Optional[str] = Query(default=None),
) -> StreamingResponse:
    """
    Streams MP4 video with HTTP Range (206 Partial Content) support and multi-camera view switching
    for responsive frame-accurate seeking in browser `<video>` players.
    """
    session = _get_session_or_404(session_id)
    video_path = _get_or_create_preview_video(session, episode_id, mode, camera=camera)
    file_size = video_path.stat().st_size

    range_header = request.headers.get("range")
    if range_header:
        match = _RANGE_HEADER_RE.match(range_header.strip())
        if not match:
            raise HTTPException(status_code=416, detail="Invalid Range header")
        start_str, end_str = match.groups()
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else file_size - 1
        if start >= file_size or end < start:
            raise HTTPException(status_code=416, detail="Requested Range exceeds file size")
        end = min(end, file_size - 1)
        content_length = end - start + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "no-store",
        }
        return StreamingResponse(
            _file_range_iterator(video_path, start, end),
            status_code=206,
            media_type="video/mp4",
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Cache-Control": "no-store",
    }
    return StreamingResponse(
        _file_range_iterator(video_path, 0, file_size - 1),
        status_code=200,
        media_type="video/mp4",
        headers=headers,
    )


@router.post("/export")
def api_export(req: ExportRequest) -> Dict[str, Any]:
    """
    Endpoint 4: POST /api/export
    Non-destructively compiles LeRobot v3, Raw Cleaned, and processing_manifest.json (with input/output SHA256 hashes).
    """
    session = _get_session_or_404(req.session_id)

    if not req.export_lerobot_v3 and not req.export_raw_cleaned:
        raise HTTPException(
            status_code=400,
            detail="Select at least one supported export format (lerobot_v3 or raw_cleaned).",
        )

    if session.processed_bundle is None or session.after_report is None:
        raise HTTPException(
            status_code=400,
            detail="Session has not been processed yet. Call POST /api/process before exporting.",
        )

    if req.output_dir and req.output_dir.strip():
        if is_public_mode():
            raise HTTPException(
                status_code=403,
                detail="Custom server output directories are disabled in public hosted mode. Leave output_dir empty and download the exported .zip.",
            )
        target_out_dir = Path(req.output_dir.strip()).expanduser()
    else:
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", session.processed_bundle.ir.dataset_name).strip("_") or "dataset"
        target_out_dir = DEFAULT_EXPORTS_ROOT / f"{safe_name}_{ts_tag}_{session.session_id[:6]}"

    try:
        manifest = export_dataset(
            bundle=session.processed_bundle,
            before_report=session.before_report,
            after_report=session.after_report,
            output_dir=target_out_dir,
            export_lerobot_v3=req.export_lerobot_v3,
            export_raw_cleaned=req.export_raw_cleaned,
            apply_safe_fixes=session.last_apply_safe_fixes,
            review_decisions=session.last_review_decisions,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc

    out_path = Path(manifest.output_dir)
    manifest_path = out_path / "processing_manifest.json"
    total_exported_frames = sum(int(ep.get("exported_frames", 0)) for ep in manifest.episode_summaries)
    export_id = session_store.register_export(out_path)
    export_verification = verify_exported_bundle(out_path, manifest)
    manifest_dict = manifest.model_dump()
    if is_public_mode():
        ds_label = f"session://{session.processed_bundle.ir.dataset_name}"
        out_label = f"export://{out_path.name}"
        manifest_dict["source_dir"] = ds_label
        manifest_dict["output_dir"] = out_label
        for op_dict in manifest_dict.get("operations", []):
            details = op_dict.get("details")
            if isinstance(details, dict):
                if "source_dir" in details:
                    details["source_dir"] = ds_label
                if "output_dir" in details:
                    details["output_dir"] = out_label

    return {
        "session_id": session.session_id,
        "export_id": export_id,
        "download_url": f"/api/export/{export_id}/download",
        "output_dir": _mask_path_for_client(manifest.output_dir, f"export://{out_path.name}"),
        "manifest_path": _mask_path_for_client(str(manifest_path), f"export://{out_path.name}/processing_manifest.json"),
        "export_formats": manifest.export_formats,
        "coming_soon_formats": ["rlds", "hdf5"],
        "video_encoder_backend": manifest.video_encoder_backend,
        "before_score": manifest.before_score.model_dump(),
        "after_score": manifest.after_score.model_dump(),
        "episode_summaries": manifest.episode_summaries,
        "total_exported_frames": total_exported_frames,
        "input_file_count": len(manifest.input_hashes),
        "output_file_count": len(manifest.output_hashes),
        "output_files": sorted(manifest.output_hashes.keys()),
        "export_verification": export_verification,
        "manifest": manifest_dict,
    }


@router.get("/export/{export_id}/download")
def api_download_export_zip(export_id: str) -> FileResponse:
    """Packages an exported non-destructive output directory into a downloadable `.zip` archive."""
    export_dir = session_store.get_export_dir(export_id)
    if export_dir is None or not export_dir.exists():
        raise HTTPException(status_code=404, detail=f"Export bundle not found: {export_id}")

    dl_root = SESSIONS_TEMP_ROOT / "_downloads"
    dl_root.mkdir(parents=True, exist_ok=True)
    zip_path = dl_root / f"{export_dir.name}.zip"
    tmp_zip = dl_root / f"{export_dir.name}_{uuid.uuid4().hex[:6]}.zip"

    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(export_dir.rglob("*")):
                if p.is_file():
                    arcname = f"{export_dir.name}/{p.relative_to(export_dir).as_posix()}"
                    zf.write(p, arcname=arcname)
        tmp_zip.replace(zip_path)
    finally:
        tmp_zip.unlink(missing_ok=True)

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"{export_dir.name}.zip",
    )
