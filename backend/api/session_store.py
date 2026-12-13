"""
RoboQA Studio - Local Session Store, Public-Mode Guard & Safe Zip Extractor

仅使用本地内存与临时目录管理会话状态（不引入数据库/云存储），
并提供面向公网托管（如 HuggingFace Spaces）的安全防护：
1. ROBOQA_PUBLIC_MODE=1 时禁止任意服务端本地路径读写；
2. Zip Slip 路径穿越拦截 + 软链接拒绝 + Zip Bomb 实时解压字节上限与文件数上限；
3. 自动过期清理（TTL + 最大会话数 LRU），避免公网访客耗尽磁盘与内存。
"""

from __future__ import annotations

import os
import shutil
import stat
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from backend.core.ingest import DatasetBundle
from backend.core.schemas import InspectionReport, ReviewDecision

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SESSIONS_TEMP_ROOT = PROJECT_ROOT / ".roboqa_sessions"
DEFAULT_EXPORTS_ROOT = PROJECT_ROOT / "exports"
DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "sample_dirty_data"

MAX_ZIP_FILES = 2000
MAX_SESSIONS_IN_MEMORY = 40
PUBLIC_SESSION_TTL_SECONDS = 2 * 3600  # 公网模式临时目录 2 小时自动回收


def is_public_mode() -> bool:
    """是否处于公网托管安全模式（环境变量 ROBOQA_PUBLIC_MODE=1/true）。"""
    return os.environ.get("ROBOQA_PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes"}


def get_max_upload_bytes() -> int:
    """上传 .zip 大小上限（公网默认 150MB，本地默认 500MB）。"""
    env_mb = os.environ.get("ROBOQA_MAX_UPLOAD_MB")
    if env_mb and env_mb.isdigit():
        return int(env_mb) * 1024 * 1024
    return (150 if is_public_mode() else 500) * 1024 * 1024


def get_max_extract_bytes() -> int:
    """防 Zip Bomb 最大解压总字节上限（公网默认 350MB，本地默认 1.5GB）。"""
    env_mb = os.environ.get("ROBOQA_MAX_EXTRACT_MB")
    if env_mb and env_mb.isdigit():
        return int(env_mb) * 1024 * 1024
    return (350 if is_public_mode() else 1536) * 1024 * 1024


def get_max_sessions_in_memory() -> int:
    """内存保留的最大活跃会话数（支持通过 ROBOQA_MAX_SESSIONS 适配 512MB 容器）。"""
    env_val = os.environ.get("ROBOQA_MAX_SESSIONS")
    if env_val and env_val.isdigit():
        return max(1, int(env_val))
    return MAX_SESSIONS_IN_MEMORY


@dataclass
class SessionState:
    """单个本地质检会话的完整状态。"""

    session_id: str
    created_at_utc: str
    created_monotonic: float
    source_dir: str
    input_mode: Literal["folder", "zip", "sample"]
    raw_bundle: DatasetBundle
    before_report: InspectionReport
    temp_workspace_dir: Path
    processed_bundle: Optional[DatasetBundle] = None
    after_report: Optional[InspectionReport] = None
    last_apply_safe_fixes: bool = False
    last_trim_idle_frames: bool = True
    last_review_decisions: List[ReviewDecision] = field(default_factory=list)
    last_excluded_episode_ids: List[str] = field(default_factory=list)
    process_version: int = 0
    preview_video_cache: Dict[str, Path] = field(default_factory=dict)
    video_lock: threading.RLock = field(default_factory=threading.RLock)

    def bump_process_version(self) -> None:
        """重新处理数据后递增版本号（不删除正在流式播放的旧缓存文件，避免并发句柄冲突）。"""
        with self.video_lock:
            self.process_version += 1
            self.preview_video_cache.clear()


class SessionStore:
    """线程安全的本地内存会话仓库，内置 LRU 与 TTL 磁盘清理。"""

    def __init__(self, temp_root: Path = SESSIONS_TEMP_ROOT) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, SessionState] = {}
        self._exports: Dict[str, Tuple[Path, float]] = {}
        self._temp_root = temp_root

    def prune_expired(self) -> None:
        """清理过期或超出 LRU 上限的会话临时目录，防止公网托管磁盘/内存泄漏。"""
        now = time.monotonic()
        with self._lock:
            # 1. 公网模式按 TTL 清理超时会话与导出目录
            if is_public_mode():
                expired_sids = [
                    sid
                    for sid, st in self._sessions.items()
                    if (now - st.created_monotonic) > PUBLIC_SESSION_TTL_SECONDS
                ]
                for sid in expired_sids:
                    st = self._sessions.pop(sid)
                    shutil.rmtree(st.temp_workspace_dir, ignore_errors=True)

                expired_eids = [
                    eid
                    for eid, (_, ts) in self._exports.items()
                    if (now - ts) > PUBLIC_SESSION_TTL_SECONDS
                ]
                for eid in expired_eids:
                    exp_dir, _ = self._exports.pop(eid)
                    shutil.rmtree(exp_dir, ignore_errors=True)

                dl_root = self._temp_root / "_downloads"
                if dl_root.exists():
                    wall_now = time.time()
                    for zp in dl_root.glob("*.zip"):
                        try:
                            if (wall_now - zp.stat().st_mtime) > PUBLIC_SESSION_TTL_SECONDS:
                                zp.unlink(missing_ok=True)
                        except OSError:
                            pass

            # 2. 内存会话数量上限（LRU 淘汰最早会话）
            max_sess = get_max_sessions_in_memory()
            if len(self._sessions) > max_sess:
                ordered = sorted(self._sessions.values(), key=lambda s: s.created_monotonic)
                for st in ordered[: len(self._sessions) - max_sess]:
                    self._sessions.pop(st.session_id, None)
                    shutil.rmtree(st.temp_workspace_dir, ignore_errors=True)

    def register_export(self, output_dir: Path) -> str:
        self.prune_expired()
        export_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._exports[export_id] = (output_dir.resolve(), time.monotonic())
        return export_id

    def get_export_dir(self, export_id: str) -> Optional[Path]:
        with self._lock:
            entry = self._exports.get(export_id)
            return entry[0] if entry else None

    def allocate_session_dir(self, session_id: str) -> Path:
        session_dir = (self._temp_root / session_id).resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    def create(
        self,
        raw_bundle: DatasetBundle,
        before_report: InspectionReport,
        input_mode: Literal["folder", "zip", "sample"],
        session_id: Optional[str] = None,
        temp_workspace_dir: Optional[Path] = None,
    ) -> SessionState:
        self.prune_expired()
        sid = session_id or uuid.uuid4().hex[:12]
        ws_dir = temp_workspace_dir or self.allocate_session_dir(sid)
        state = SessionState(
            session_id=sid,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            created_monotonic=time.monotonic(),
            source_dir=raw_bundle.ir.source_dir,
            input_mode=input_mode,
            raw_bundle=raw_bundle,
            before_report=before_report,
            temp_workspace_dir=ws_dir,
        )
        with self._lock:
            self._sessions[sid] = state
        return state

    def get(self, session_id: str) -> Optional[SessionState]:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> List[SessionState]:
        with self._lock:
            return list(self._sessions.values())


def extract_zip_safely(
    zip_path: Path,
    extract_root: Path,
    max_files: int = MAX_ZIP_FILES,
    max_total_bytes: Optional[int] = None,
) -> Path:
    """
    安全解压上传的数据集 zip 包：
    1. 严格校验 Zip Slip（禁止路径穿越到 extract_root 之外）；
    2. 拒绝压缩包内的软链接（防 symlink 逃逸）；
    3. 实时流式统计解压字节数与文件数（防 Zip Bomb 撑爆磁盘）；
    4. 若解压后只有一个顶层业务目录（忽略 __MACOSX），自动解包定位到该数据集根目录。
    """
    extract_root = extract_root.resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    byte_limit = max_total_bytes if max_total_bytes is not None else get_max_extract_bytes()

    file_count = 0
    total_written = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_name = member.filename.replace("\\", "/")
            if not member_name or member_name.startswith("__MACOSX/"):
                continue

            # 拒绝 Unix 软链接条目
            unix_mode = member.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ValueError(f"Blocked symlink entry inside zip archive: {member.filename}")

            target_path = (extract_root / member_name).resolve()
            if extract_root not in target_path.parents and target_path != extract_root:
                raise ValueError(f"Blocked unsafe zip path traversal entry: {member.filename}")

            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            file_count += 1
            if file_count > max_files:
                raise ValueError(f"Zip archive exceeds maximum allowed file count ({max_files}).")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target_path.open("wb") as dst:
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > byte_limit:
                        raise ValueError(
                            f"Zip archive uncompressed size exceeds limit ({byte_limit // (1024 * 1024)} MB)."
                        )
                    dst.write(chunk)

    top_entries = [
        p
        for p in extract_root.iterdir()
        if p.name != "__MACOSX" and not p.name.startswith(".")
    ]
    if len(top_entries) == 1 and top_entries[0].is_dir():
        return top_entries[0].resolve()
    return extract_root


# 全局单例会话存储
session_store = SessionStore()
