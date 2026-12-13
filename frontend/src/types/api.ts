export type IssueCategory = "safe_auto_fix" | "needs_review";
export type IssueDimension = "video" | "timestamps" | "state" | "action" | "episodes" | "metadata";
export type IssueSeverity = "low" | "medium" | "high" | "critical";
export type ReviewAction = "Keep" | "Remove" | "Fill";

export interface DimensionScore {
  dimension: IssueDimension;
  score: number;
  max_score: number;
  deductions: string[];
}

export interface QualityScore {
  total: number;
  grade: "A" | "B" | "C" | "D" | "F";
  video: DimensionScore;
  timestamps: DimensionScore;
  state: DimensionScore;
  action: DimensionScore;
  episodes: DimensionScore;
  metadata: DimensionScore;
  safe_issue_count: number;
  review_issue_count: number;
}

export interface Issue {
  issue_id: string;
  code: string;
  category: IssueCategory;
  dimension: IssueDimension;
  severity: IssueSeverity;
  episode_id: string | null;
  title: string;
  description: string;
  auto_fixable: boolean;
  suggested_actions: ReviewAction[];
  recommended_action: ReviewAction | null;
  details: Record<string, unknown>;
  resolved: boolean;
  resolution: string | null;
}

export interface ReviewDecision {
  issue_id: string;
  action: ReviewAction;
  fill_value?: string | number | null;
  note?: string | null;
}

export interface SyncSummary {
  applied: boolean;
  target_fps: number;
  detected_clock_offset_s: number;
  applied_clock_offset_s: number;
  interpolation_method: string;
  synced_frame_count: number;
  max_state_dt_s: number;
  max_action_dt_s: number;
}

export interface TrimSummary {
  applied: boolean;
  original_frame_count: number;
  start_frame: number;
  end_frame: number;
  kept_frame_count: number;
  trimmed_leading_frames: number;
  trimmed_trailing_frames: number;
  idle_displacement_threshold: number;
  pad_frames: number;
}

export interface VideoStreamInfo {
  camera_key: string;
  original_filename: string;
  canonical_filename: string;
  source_path: string;
  sha256: string;
  readable: boolean;
  fps: number;
  frame_count: number;
  width: number;
  height: number;
  duration_s: number;
  codec: string;
  probe_backend: string;
  error: string | null;
}

export interface TableInfo {
  stream_name: "robot_state" | "actions";
  source_path: string | null;
  exists: boolean;
  row_count: number;
  estimated_hz: number;
  duration_s: number;
  t_start: number;
  t_end: number;
  timestamp_unit: "seconds" | "milliseconds" | "unknown";
  duplicate_timestamp_count: number;
  nan_count: number;
  error: string | null;
}

export interface FileAssociationEntry {
  source: string | null;
  canonical?: string | null;
  confidence: "High" | "Medium" | "Missing";
  detail: string;
}

export interface EpisodeFileAssociations {
  video: FileAssociationEntry;
  state: FileAssociationEntry;
  action: FileAssociationEntry;
  metadata: FileAssociationEntry;
}

export interface KinematicDiagnostics {
  joint_unit: "radians" | "degrees" | "percent" | "unknown";
  max_velocity_rad_s: number;
  max_jerk_rad_s3: number;
  velocity_violation_count: number;
  jerk_spike_count: number;
  tracking_rms_rad: number;
  gripper_chatter_count: number;
  smoothness_score: number;
  policy_readiness: "Train-Ready" | "Needs Repair" | "High Risk";
  summary: string;
}

export interface PolicyReadinessSummary {
  train_ready_count: number;
  needs_repair_count: number;
  high_risk_count: number;
  avg_smoothness_score: number;
  max_velocity_rad_s: number;
  avg_tracking_rms_rad: number;
}

export interface CleaningRecipe {
  schema: "roboqa.cleaning_recipe.v1";
  exported_at_utc: string;
  source_dataset: string;
  apply_safe_fixes: boolean;
  trim_idle_frames: boolean;
  default_robot_type?: string | null;
  default_task?: string | null;
  issue_policies: Record<string, ReviewAction>;
}

export interface EpisodeSummary {
  episode_id: string;
  episode_index: number;
  is_failed: boolean;
  failure_reason: string | null;
  removed_by_user: boolean;
  filename_normalized: boolean;
  timestamps_normalized: boolean;
  clock_offset_corrected: boolean;
  extra_cameras?: string[];
  available_cameras?: string[];
  file_associations?: EpisodeFileAssociations;
  video: VideoStreamInfo | null;
  state_info?: TableInfo;
  action_info?: TableInfo;
  sync_summary: SyncSummary;
  trim_summary: TrimSummary;
  kinematics?: KinematicDiagnostics;
}

export interface DatasetSummary {
  dataset_name: string;
  source_dir: string;
  detected_format?: string;
  detected_joint_unit?: "radians" | "degrees" | "percent" | "unknown";
  robot_type: string | null;
  task: string | null;
  fps: number;
  joint_names: string[];
  camera_names: string[];
  episode_count: number;
  active_episode_count: number;
  hashed_input_files: number;
  file_type_counts?: Record<string, number>;
  policy_readiness_summary?: PolicyReadinessSummary;
  episodes: EpisodeSummary[];
}

export interface OperationRecord {
  timestamp_utc: string;
  stage: "ingest" | "safe_fix" | "human_review" | "sync" | "segment" | "export";
  episode_id: string | null;
  operation: string;
  details: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  service: string;
  public_mode?: boolean;
  max_upload_mb?: number;
  default_sample_path: string;
  sample_available: boolean;
}

export interface IngestResponse {
  session_id: string;
  input_mode: "folder" | "zip" | "sample";
  dataset: DatasetSummary;
  before_score: QualityScore;
  issues: Issue[];
  safe_auto_fix_issues: Issue[];
  needs_review_issues: Issue[];
}

export interface ProcessResponse {
  session_id: string;
  apply_safe_fixes: boolean;
  trim_idle_frames: boolean;
  excluded_episode_ids?: string[];
  before_score: QualityScore;
  after_score: QualityScore;
  score_delta: number;
  issues: Issue[];
  safe_auto_fix_issues: Issue[];
  needs_review_issues: Issue[];
  applied_decisions: ReviewDecision[];
  operations: OperationRecord[];
  dataset: DatasetSummary;
}

export interface PreviewAnomaly {
  issue_id: string;
  code: string;
  category: IssueCategory;
  severity: IssueSeverity;
  title: string;
  stream: string | null;
  column: string | null;
  timestamp_s: number | null;
  observed_value: number | null;
  expected_local: number | null;
  resolved: boolean;
}

export interface PreviewResponse {
  session_id: string;
  episode_id: string;
  mode: "raw" | "processed";
  has_processed: boolean;
  active_camera?: string | null;
  available_cameras?: string[];
  video_url: string;
  original_filename: string | null;
  canonical_filename: string | null;
  fps: number;
  frame_count: number;
  duration_s: number;
  width: number;
  height: number;
  joint_names: string[];
  timestamps: number[];
  state: Record<string, Array<number | null>>;
  action: Record<string, Array<number | null>>;
  anomalies: PreviewAnomaly[];
  sync_summary: SyncSummary;
  trim_summary: TrimSummary;
  kinematics?: KinematicDiagnostics;
}

export interface ExportVerification {
  passed: boolean;
  parquet_rows: number | null;
  video_frames: number | null;
  frames_aligned: boolean;
  verified_sha256_files: number;
  total_output_files: number;
  checks: string[];
}

export interface ExportResponse {
  session_id: string;
  export_id?: string;
  download_url?: string;
  output_dir: string;
  manifest_path: string;
  export_formats: string[];
  coming_soon_formats: string[];
  video_encoder_backend: string;
  before_score: QualityScore;
  after_score: QualityScore;
  episode_summaries: Array<Record<string, unknown>>;
  total_exported_frames: number;
  input_file_count: number;
  output_file_count: number;
  output_files: string[];
  export_verification?: ExportVerification;
  manifest: Record<string, unknown>;
}
