"""
RoboQA Studio - Universal Internal Representation (IR) & Core Schemas

所有核心模块均围绕本文件中的通用内部表示（Universal IR）解耦运行，
不与任何特定目标格式（如 LeRobot / RLDS / HDF5）强耦合。
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


class IssueCategory(str, Enum):
    """Quality issue category separating deterministic safe auto-fixes from human-gated review items."""

    SAFE_AUTO_FIX = "safe_auto_fix"
    NEEDS_REVIEW = "needs_review"


class IssueDimension(str, Enum):
    """Six scoring dimensions of the 100-point quality rubric."""

    VIDEO = "video"
    TIMESTAMPS = "timestamps"
    STATE = "state"
    ACTION = "action"
    EPISODES = "episodes"
    METADATA = "metadata"


class IssueSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewAction(str, Enum):
    """Permitted human review actions for flagged anomalies."""

    KEEP = "Keep"
    REMOVE = "Remove"
    FILL = "Fill"


class VideoStreamInfo(BaseModel):
    """Metadata and read-only source path for a single camera video stream."""

    camera_key: str = Field(..., description="Canonical camera identifier, e.g. camera_front")
    original_filename: str = Field(..., description="Original source video filename")
    canonical_filename: str = Field(..., description="Normalized target filename, e.g. camera_front.mp4")
    source_path: str = Field(..., description="Absolute path to read-only source video file")
    sha256: str = Field(..., description="SHA256 digest of the source video file")
    readable: bool = True
    fps: float = 0.0
    frame_count: int = 0
    width: int = 0
    height: int = 0
    duration_s: float = 0.0
    codec: str = ""
    probe_backend: str = "opencv"
    error: Optional[str] = None


class TableInfo(BaseModel):
    """Summary metadata for a single tabular telemetry stream (robot_state / actions)."""

    stream_name: Literal["robot_state", "actions"]
    source_path: Optional[str] = None
    sha256: Optional[str] = None
    exists: bool = False
    row_count: int = 0
    columns: List[str] = Field(default_factory=list)
    joint_columns: List[str] = Field(default_factory=list)
    estimated_hz: float = 0.0
    duration_s: float = 0.0
    t_start: float = 0.0
    t_end: float = 0.0
    timestamp_unit: Literal["seconds", "milliseconds", "unknown"] = "seconds"
    duplicate_timestamp_count: int = 0
    non_monotonic_count: int = 0
    nan_count: int = 0
    error: Optional[str] = None


class SyncSummary(BaseModel):
    """Execution summary for timestamp synchronization (Sync BEFORE Segment)."""

    applied: bool = False
    target_fps: float = 30.0
    detected_clock_offset_s: float = 0.0
    applied_clock_offset_s: float = 0.0
    interpolation_method: str = "linear"
    synced_frame_count: int = 0
    max_state_dt_s: float = 0.0
    max_action_dt_s: float = 0.0


class TrimSummary(BaseModel):
    """Execution summary for leading/trailing idle-frame segmentation."""

    applied: bool = False
    original_frame_count: int = 0
    start_frame: int = 0
    end_frame: int = 0  # exclusive
    kept_frame_count: int = 0
    trimmed_leading_frames: int = 0
    trimmed_trailing_frames: int = 0
    idle_displacement_threshold: float = 0.025
    pad_frames: int = 2


class KinematicDiagnostics(BaseModel):
    """Per-episode kinematic and policy-readiness diagnostic metrics."""

    joint_unit: Literal["radians", "degrees", "percent", "unknown"] = "radians"
    max_velocity_rad_s: float = 0.0
    max_jerk_rad_s3: float = 0.0
    velocity_violation_count: int = 0
    jerk_spike_count: int = 0
    tracking_rms_rad: float = 0.0
    gripper_chatter_count: int = 0
    smoothness_score: float = 100.0
    policy_readiness: Literal["Train-Ready", "Needs Repair", "High Risk"] = "Train-Ready"
    summary: str = ""


class EpisodeIR(BaseModel):
    """Universal Internal Representation metadata for a single episode."""

    episode_id: str
    episode_index: int
    source_dir: str
    video: Optional[VideoStreamInfo] = None
    cameras: Dict[str, VideoStreamInfo] = Field(default_factory=dict)
    extra_cameras: List[str] = Field(default_factory=list)
    state_info: TableInfo
    action_info: TableInfo
    metadata: Dict[str, Any] = Field(default_factory=dict)
    metadata_path: Optional[str] = None
    metadata_sha256: Optional[str] = None
    is_failed: bool = False
    failure_reason: Optional[str] = None
    sync_summary: SyncSummary = Field(default_factory=SyncSummary)
    trim_summary: TrimSummary = Field(default_factory=TrimSummary)
    kinematics: KinematicDiagnostics = Field(default_factory=KinematicDiagnostics)
    # 状态标记（记录本 episode 已通过哪些处理阶段）
    filename_normalized: bool = False
    timestamps_normalized: bool = False
    duplicates_removed: bool = False
    clock_offset_corrected: bool = False
    removed_by_user: bool = False


class DatasetIR(BaseModel):
    """Universal Internal Representation metadata for an entire robotics dataset."""

    dataset_name: str
    source_dir: str
    detected_format: str = "folder_csv"
    detected_joint_unit: str = "radians"
    root_metadata: Dict[str, Any] = Field(default_factory=dict)
    root_metadata_path: Optional[str] = None
    root_metadata_sha256: Optional[str] = None
    robot_type: Optional[str] = None
    task: Optional[str] = None
    fps: float = 30.0
    joint_names: List[str] = Field(default_factory=list)
    camera_names: List[str] = Field(default_factory=list)
    episodes: List[EpisodeIR] = Field(default_factory=list)
    input_file_hashes: Dict[str, str] = Field(
        default_factory=dict,
        description="Relative path -> SHA256 map for all input files read from the source dataset",
    )


class Issue(BaseModel):
    """A single deterministic data quality finding."""

    issue_id: str
    code: str = Field(..., description="Machine-readable issue code, e.g. ACTION_SPIKE_OUTLIER")
    category: IssueCategory
    dimension: IssueDimension
    severity: IssueSeverity
    episode_id: Optional[str] = None
    title: str
    description: str
    auto_fixable: bool
    suggested_actions: List[ReviewAction] = Field(default_factory=list)
    recommended_action: Optional[ReviewAction] = None
    # 问题定位上下文（时间戳、列名、期望范围、观测值、行号等）
    details: Dict[str, Any] = Field(default_factory=dict)
    resolved: bool = False
    resolution: Optional[str] = None


class DimensionScore(BaseModel):
    """Score and deduction breakdown for one quality rubric dimension."""

    dimension: IssueDimension
    score: float
    max_score: float
    deductions: List[str] = Field(default_factory=list)


class QualityScore(BaseModel):
    """100-point dataset quality score (Video 20, Timestamps 20, State 20, Action 20, Episodes 10, Metadata 10)."""

    total: float = Field(..., ge=0.0, le=100.0)
    grade: Literal["A", "B", "C", "D", "F"]
    video: DimensionScore
    timestamps: DimensionScore
    state: DimensionScore
    action: DimensionScore
    episodes: DimensionScore
    metadata: DimensionScore
    safe_issue_count: int = 0
    review_issue_count: int = 0


class ReviewDecision(BaseModel):
    """Explicit human approval decision for a needs_review issue."""

    issue_id: str
    action: ReviewAction
    fill_value: Optional[Any] = Field(
        default=None,
        description="Explicit value when action=Fill for missing metadata (e.g. robot_type); tabular Fill defaults to linear interpolation",
    )
    note: Optional[str] = None


class OperationRecord(BaseModel):
    """Auditable operation record in the processing log."""

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    stage: Literal["ingest", "safe_fix", "human_review", "sync", "segment", "export"]
    episode_id: Optional[str] = None
    operation: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ProcessingManifest(BaseModel):
    """
    Full structure of processing_manifest.json written on export, recording all operations,
    human review decisions, before/after scores, and input/output SHA256 digests.
    """

    manifest_version: str = "1.0.0"
    tool: str = "RoboQA Studio"
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    source_dir: str
    output_dir: str
    export_formats: List[str] = Field(default_factory=list)
    video_encoder_backend: str = "opencv_msmf_h264"
    before_score: QualityScore
    after_score: QualityScore
    apply_safe_fixes: bool = True
    review_decisions: List[ReviewDecision] = Field(default_factory=list)
    operations: List[OperationRecord] = Field(default_factory=list)
    episode_summaries: List[Dict[str, Any]] = Field(default_factory=list)
    input_hashes: Dict[str, str] = Field(default_factory=dict)
    output_hashes: Dict[str, str] = Field(default_factory=dict)


class InspectionReport(BaseModel):
    """Deterministic inspection report containing the 100-point score and categorized issues."""

    score: QualityScore
    issues: List[Issue] = Field(default_factory=list)
    safe_auto_fix_issues: List[Issue] = Field(default_factory=list)
    needs_review_issues: List[Issue] = Field(default_factory=list)
