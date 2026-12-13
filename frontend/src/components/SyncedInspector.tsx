import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Crosshair,
  Ban,
  RotateCcw,
  Camera,
  Gauge,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EpisodeSummary, PreviewAnomaly, PreviewResponse } from "../types/api";

export interface JumpTarget {
  episodeId: string;
  joint?: string | null;
  timestamp_s?: number | null;
  preferMode?: "raw" | "processed";
  nonce: number;
}

interface SyncedInspectorProps {
  episodes: EpisodeSummary[];
  selectedEpisodeId: string;
  onSelectEpisode: (episodeId: string) => void;
  preview: PreviewResponse | null;
  previewMode: "raw" | "processed";
  hasProcessed: boolean;
  onChangeMode: (mode: "raw" | "processed") => void;
  loading: boolean;
  jumpTarget: JumpTarget | null;
  excludedEpisodeIds: string[];
  onToggleExcludeEpisode: (episodeId: string) => void;
  selectedCamera: string | null;
  onSelectCamera: (cameraKey: string) => void;
}

interface ChartPoint {
  t: number;
  state: number | null;
  action: number | null;
}

export const SyncedInspector: React.FC<SyncedInspectorProps> = ({
  episodes,
  selectedEpisodeId,
  onSelectEpisode,
  preview,
  previewMode,
  hasProcessed,
  onChangeMode,
  loading,
  jumpTarget,
  excludedEpisodeIds,
  onToggleExcludeEpisode,
  selectedCamera,
  onSelectCamera,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const scrubbingRef = useRef(false);
  const pendingSeekRef = useRef<number | null>(null);

  const [selectedJoint, setSelectedJoint] = useState<string>("joint_1");
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [currentTime, setCurrentTime] = useState<number>(0);

  // 当预览切换 episode 或关节列表变化时，确保所选关节有效（优先默认选含异常的关节）
  useEffect(() => {
    if (!preview || preview.joint_names.length === 0) return;
    if (!preview.joint_names.includes(selectedJoint)) {
      const anomalyJoint = preview.anomalies.find((a) => a.column && preview.joint_names.includes(a.column))?.column;
      setSelectedJoint(anomalyJoint || preview.joint_names[0]);
    }
  }, [preview, selectedJoint]);

  // 处理来自右侧 ReviewPanel 的“Inspect frame”精准跳转请求
  useEffect(() => {
    if (!jumpTarget) return;
    if (jumpTarget.joint) {
      setSelectedJoint(jumpTarget.joint);
    }
    if (typeof jumpTarget.timestamp_s === "number") {
      pendingSeekRef.current = jumpTarget.timestamp_s;
      const vid = videoRef.current;
      if (vid && vid.readyState >= 1) {
        vid.pause();
        setIsPlaying(false);
        const clamped = Math.max(0, Math.min(vid.duration || jumpTarget.timestamp_s, jumpTarget.timestamp_s));
        vid.currentTime = clamped;
        setCurrentTime(clamped);
        pendingSeekRef.current = null;
      }
    }
  }, [jumpTarget]);

  // 播放时用 requestAnimationFrame 实现 60fps 游标与视频精准同步
  useEffect(() => {
    let rafId = 0;
    const tick = () => {
      const vid = videoRef.current;
      if (vid && !vid.paused) {
        setCurrentTime(vid.currentTime);
        rafId = requestAnimationFrame(tick);
      }
    };
    if (isPlaying) {
      rafId = requestAnimationFrame(tick);
    }
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // 视频 URL 切换时重置播放态
  useEffect(() => {
    setIsPlaying(false);
    if (pendingSeekRef.current === null) {
      setCurrentTime(0);
    }
  }, [preview?.video_url]);

  const seekToTime = useCallback((t: number) => {
    const vid = videoRef.current;
    const maxDur = vid?.duration && Number.isFinite(vid.duration) ? vid.duration : preview?.duration_s ?? t;
    const clamped = Math.max(0, Math.min(maxDur, t));
    setCurrentTime(clamped);
    if (vid) {
      vid.currentTime = clamped;
    }
  }, [preview?.duration_s]);

  const togglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.playbackRate = playbackRate;
      vid.play().then(() => setIsPlaying(true)).catch(() => setIsPlaying(false));
    } else {
      vid.pause();
      setIsPlaying(false);
    }
  };

  const stepFrame = (deltaFrames: number) => {
    const vid = videoRef.current;
    const fps = preview?.fps || 30;
    if (vid) {
      vid.pause();
      setIsPlaying(false);
    }
    seekToTime(currentTime + deltaFrames / fps);
  };

  const toggleRate = () => {
    const next = playbackRate === 1 ? 0.5 : 1;
    setPlaybackRate(next);
    if (videoRef.current) {
      videoRef.current.playbackRate = next;
    }
  };

  // 构建当前关节的 Recharts 数据数组
  const chartData: ChartPoint[] = useMemo(() => {
    if (!preview) return [];
    const sArr = preview.state[selectedJoint] || [];
    const aArr = preview.action[selectedJoint] || [];
    return preview.timestamps.map((t, i) => ({
      t,
      state: sArr[i] ?? null,
      action: aArr[i] ?? null,
    }));
  }, [preview, selectedJoint]);

  // 与当前时间最接近的曲线坐标点（供竖线游标与实时读数）
  const activePoint = useMemo(() => {
    if (chartData.length === 0) return null;
    let best = chartData[0];
    let bestDiff = Math.abs(chartData[0].t - currentTime);
    for (let i = 1; i < chartData.length; i++) {
      const d = Math.abs(chartData[i].t - currentTime);
      if (d < bestDiff) {
        bestDiff = d;
        best = chartData[i];
      }
    }
    return best;
  }, [chartData, currentTime]);

  // 统计哪些关节存在异常，在关节 pill 上显示小红点
  const anomalousJoints = useMemo(() => {
    const set = new Set<string>();
    if (!preview) return set;
    for (const a of preview.anomalies) {
      if (a.column && !a.resolved) set.add(a.column);
    }
    return set;
  }, [preview]);

  // 可快速跳转的定位型异常（尖峰 / NaN）
  const jumpableAnomalies: PreviewAnomaly[] = useMemo(() => {
    if (!preview) return [];
    return preview.anomalies.filter(
      (a) => typeof a.timestamp_s === "number" && (a.code.includes("OUTLIER") || a.code.includes("NAN"))
    );
  }, [preview]);

  // 当前所选关节上的异常点，用于图表高亮标红
  const currentJointAnomalies = useMemo(() => {
    return jumpableAnomalies.filter((a) => a.column === selectedJoint);
  }, [jumpableAnomalies, selectedJoint]);

  const handleChartMouseEvent = (chartState: { activeLabel?: string | number } | null) => {
    if (!chartState || chartState.activeLabel === undefined) return;
    const t = Number(chartState.activeLabel);
    if (Number.isFinite(t)) {
      seekToTime(t);
    }
  };

  const fps = preview?.fps || 30;
  const totalFrames = preview?.frame_count || 0;
  const currentFrame = Math.min(Math.max(0, Math.round(currentTime * fps)), Math.max(0, totalFrames - 1));
  const durationS = preview?.duration_s || 0;
  const currentEpisode = episodes.find((e) => e.episode_id === selectedEpisodeId) ?? null;

  // 提取当前 episode 的多流同步可视化参数（采样率、时钟偏移、首尾空闲裁剪比例）
  const rawStateHz = currentEpisode?.state_info?.estimated_hz || fps;
  const rawActionHz = currentEpisode?.action_info?.estimated_hz || fps;
  const offsetAnomaly = preview?.anomalies.find((a) => a.code === "CLOCK_OFFSET_DETECTED");
  const rawOffsetMs =
    previewMode === "processed"
      ? 0
      : offsetAnomaly
      ? Number(
          (offsetAnomaly.title.match(/([+-]?\d+(?:\.\d+)?)ms/)?.[1] ?? "0")
        )
      : Math.round((currentEpisode?.sync_summary.detected_clock_offset_s || 0) * 1000);
  const idleAnomaly = preview?.anomalies.find((a) => a.code === "IDLE_LEADING_TRAILING_FRAMES");
  const isSyncedView = previewMode === "processed" && Boolean(preview?.sync_summary.applied);
  const offsetPct = Math.min(18, Math.max(0, (Math.abs(rawOffsetMs) / Math.max(durationS * 1000, 500)) * 100 * 3.5));

  const isCurrentExcluded = excludedEpisodeIds.includes(selectedEpisodeId);

  return (
    <section className="flex flex-col rounded-lg border border-bench-border bg-bench-surface">
      {/* 顶部 Episode 切换与 Raw/Processed 模式切换 */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-bench-border px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {episodes.map((ep) => {
            const active = ep.episode_id === selectedEpisodeId;
            const excluded = excludedEpisodeIds.includes(ep.episode_id) || ep.removed_by_user;
            const readiness = ep.kinematics?.policy_readiness;
            const dotColor =
              readiness === "High Risk"
                ? "bg-red-500"
                : readiness === "Needs Repair"
                ? "bg-amber-400"
                : "bg-emerald-500";
            return (
              <button
                key={ep.episode_id}
                type="button"
                onClick={() => onSelectEpisode(ep.episode_id)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
                  active
                    ? "border-bench-ink bg-bench-ink text-white"
                    : "border-bench-border bg-bench-bg text-bench-muted hover:border-slate-300 hover:text-bench-ink"
                } ${excluded ? "opacity-50 line-through" : ""}`}
                title={ep.kinematics ? `${readiness} (smoothness ${ep.kinematics.smoothness_score}/100)` : ep.episode_id}
              >
                {!excluded && readiness && (
                  <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`} />
                )}
                <span>{ep.episode_id}</span>
                {ep.trim_summary.applied && !excluded && (
                  <span
                    className={`rounded px-1 py-0.5 text-[10px] ${
                      active ? "bg-white/15 text-white" : "bg-emerald-50 text-emerald-700"
                    }`}
                  >
                    {ep.trim_summary.kept_frame_count}f
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {selectedEpisodeId && (
            <button
              type="button"
              onClick={() => onToggleExcludeEpisode(selectedEpisodeId)}
              className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                isCurrentExcluded
                  ? "border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100"
                  : "border-bench-border bg-white text-bench-muted hover:border-red-300 hover:text-red-700"
              }`}
              title="Manually exclude or restore this episode (e.g. failed grasp spotted in video)"
            >
              {isCurrentExcluded ? (
                <>
                  <RotateCcw className="h-3 w-3" />
                  Restore episode
                </>
              ) : (
                <>
                  <Ban className="h-3 w-3" />
                  Exclude
                </>
              )}
            </button>
          )}

          <div className="inline-flex rounded-md border border-bench-border bg-bench-bg p-0.5 text-xs">
            <button
              type="button"
              onClick={() => onChangeMode("raw")}
              className={`rounded px-2.5 py-1 font-medium transition-colors ${
                previewMode === "raw"
                  ? "bg-white text-bench-ink shadow-sm"
                  : "text-bench-muted hover:text-bench-ink"
              }`}
            >
              Raw (Before)
            </button>
            <button
              type="button"
              disabled={!hasProcessed}
              onClick={() => onChangeMode("processed")}
              className={`rounded px-2.5 py-1 font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                previewMode === "processed"
                  ? "bg-white text-bench-ink shadow-sm"
                  : "text-bench-muted hover:text-bench-ink"
              }`}
            >
              Processed (After)
            </button>
          </div>
        </div>
      </div>

      {/* 主体：视频视口 + 同步曲线 */}
      <div className="p-4">
        {loading && !preview ? (
          <div className="flex h-80 items-center justify-center gap-2 text-sm text-bench-muted">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Loading episode telemetry...</span>
          </div>
        ) : preview ? (
          <>
            {/* 多流时间轴同步可视化条（直观展示多频率 + 时钟漂移对齐 + 首尾 IDLE 裁剪） */}
            <div className="mb-3 rounded-md border border-bench-border bg-bench-bg/70 px-3 py-2.5 text-[11px]">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-bench-ink">
                  Multi-stream timeline synchronization
                </span>
                <span
                  className={`rounded px-2 py-0.5 font-mono text-[10px] font-medium ${
                    isSyncedView
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : Math.abs(rawOffsetMs) > 20 || Math.abs(rawStateHz - fps) > 2
                      ? "bg-amber-50 text-amber-800 border border-amber-200"
                      : "bg-slate-100 text-bench-muted"
                  }`}
                >
                  {isSyncedView
                    ? `Aligned @ ${fps.toFixed(0)}fps · 0.0ms drift${
                        preview.trim_summary.applied
                          ? ` · trimmed ${preview.trim_summary.trimmed_leading_frames}f / ${preview.trim_summary.trimmed_trailing_frames}f idle`
                          : ""
                      }`
                    : `${Math.abs(rawOffsetMs) > 20 ? `${rawOffsetMs > 0 ? "+" : ""}${rawOffsetMs}ms action drift · ` : ""}${rawStateHz.toFixed(0)}Hz logs vs ${fps.toFixed(0)}fps video${
                        idleAnomaly ? " · idle margins detected" : ""
                      }`}
                </span>
              </div>

              <div className="space-y-1.5 font-mono text-[10px]">
                <div className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-3 truncate text-bench-muted">
                    Camera ({fps.toFixed(0)} fps)
                  </span>
                  <div className="relative col-span-9 h-2.5 overflow-hidden rounded bg-slate-200">
                    <div className="h-full w-full rounded bg-slate-700" />
                    {!isSyncedView && idleAnomaly && (
                      <>
                        <div className="absolute inset-y-0 left-0 w-[14%] bg-amber-400/75" title="Leading idle margin" />
                        <div className="absolute inset-y-0 right-0 w-[14%] bg-amber-400/75" title="Trailing idle margin" />
                      </>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-3 truncate text-bench-muted">
                    State ({isSyncedView ? `${fps.toFixed(0)} Hz` : `${rawStateHz.toFixed(0)} Hz`})
                  </span>
                  <div className="relative col-span-9 h-2.5 overflow-hidden rounded bg-slate-200">
                    <div className="h-full w-full rounded bg-[#0D5BFF]" />
                  </div>
                </div>

                <div className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-3 truncate text-bench-muted">
                    Actions ({isSyncedView ? `${fps.toFixed(0)} Hz` : `${rawActionHz.toFixed(0)} Hz`})
                  </span>
                  <div className="relative col-span-9 h-2.5 overflow-hidden rounded bg-slate-200">
                    <div
                      className={`h-full rounded transition-all duration-300 ${
                        isSyncedView ? "bg-emerald-500" : Math.abs(rawOffsetMs) > 20 ? "bg-[#EA580C]" : "bg-[#EA580C]/85"
                      }`}
                      style={{
                        marginLeft: !isSyncedView && rawOffsetMs > 20 ? `${offsetPct}%` : "0%",
                        width: !isSyncedView && rawOffsetMs > 20 ? `${Math.max(70, 100 - offsetPct)}%` : "100%",
                      }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* 视频窗口与独立顶部状态条（绝不遮挡机器人画面与 HUD） */}
            <div className="overflow-hidden rounded-md border border-bench-border bg-slate-950">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-3 py-1.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-100">
                    {previewMode === "processed"
                      ? preview.canonical_filename || "camera_front.mp4"
                      : preview.original_filename || "video.mp4"}
                  </span>
                  {previewMode === "processed" && preview.sync_summary.applied && (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-600/90 px-2 py-0.5 font-mono text-[11px] text-white">
                      <CheckCircle2 className="h-3 w-3" />
                      Synced {preview.fps.toFixed(0)}fps
                      {Math.abs(preview.sync_summary.applied_clock_offset_s) > 0.001
                        ? ` (${(preview.sync_summary.applied_clock_offset_s * 1000).toFixed(0)}ms fixed)`
                        : ""}
                    </span>
                  )}
                  {previewMode === "processed" && preview.trim_summary.applied && (
                    <span className="rounded bg-blue-600/90 px-2 py-0.5 font-mono text-[11px] text-white">
                      Trimmed {preview.trim_summary.original_frame_count}→{preview.trim_summary.kept_frame_count}f
                    </span>
                  )}
                </div>

                {/* 多视角相机切换器（当 Episode 包含多个相机流时显示） */}
                <div className="flex items-center gap-1.5">
                  {preview.available_cameras && preview.available_cameras.length > 1 && (
                    <div className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950/80 p-0.5">
                      <Camera className="ml-1 h-3 w-3 text-slate-400" />
                      {preview.available_cameras.map((camKey) => {
                        const isActiveCam = (selectedCamera || preview.active_camera) === camKey;
                        const shortLabel = camKey.replace(/^camera_/, "");
                        return (
                          <button
                            key={camKey}
                            type="button"
                            onClick={() => {
                              // 切换视角时尽量保持当前时间游标，方便多机位同步核验
                              pendingSeekRef.current = currentTime;
                              onSelectCamera(camKey);
                            }}
                            className={`rounded px-2 py-0.5 font-mono text-[10px] transition-colors ${
                              isActiveCam
                                ? "bg-bench-accent font-semibold text-white"
                                : "text-slate-300 hover:bg-slate-800 hover:text-white"
                            }`}
                            title={`Switch camera view to ${camKey}`}
                          >
                            {shortLabel}
                          </button>
                        );
                      })}
                    </div>
                  )}
                  {loading && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-slate-300">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      Updating
                    </span>
                  )}
                </div>
              </div>

              <div className="relative flex items-center justify-center bg-[#0B1120]">
                <video
                  ref={videoRef}
                  key={preview.video_url}
                  src={preview.video_url}
                  playsInline
                  preload="auto"
                  onLoadedMetadata={(e) => {
                    const vid = e.currentTarget;
                    vid.playbackRate = playbackRate;
                    if (pendingSeekRef.current !== null) {
                      const target = Math.max(0, Math.min(vid.duration || pendingSeekRef.current, pendingSeekRef.current));
                      vid.currentTime = target;
                      setCurrentTime(target);
                      pendingSeekRef.current = null;
                    }
                  }}
                  onTimeUpdate={(e) => {
                    if (!scrubbingRef.current) {
                      setCurrentTime(e.currentTarget.currentTime);
                    }
                  }}
                  onEnded={() => setIsPlaying(false)}
                  onClick={togglePlay}
                  className="max-h-[300px] w-full cursor-pointer object-contain"
                />
              </div>

              {/* 视频传输控制条 */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-slate-900 px-3 py-2 text-slate-200">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={togglePlay}
                    className="inline-flex h-7 w-7 items-center justify-center rounded bg-bench-accent text-white hover:bg-bench-accentHover"
                    title={isPlaying ? "Pause" : "Play"}
                  >
                    {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 fill-current" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => stepFrame(-1)}
                    className="inline-flex h-7 items-center gap-1 rounded border border-slate-700 px-2 font-mono text-[11px] hover:bg-slate-800"
                    title="Step back 1 frame"
                  >
                    <SkipBack className="h-3 w-3" />
                    -1f
                  </button>
                  <button
                    type="button"
                    onClick={() => stepFrame(1)}
                    className="inline-flex h-7 items-center gap-1 rounded border border-slate-700 px-2 font-mono text-[11px] hover:bg-slate-800"
                    title="Step forward 1 frame"
                  >
                    +1f
                    <SkipForward className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    onClick={toggleRate}
                    className="inline-flex h-7 items-center rounded border border-slate-700 px-2 font-mono text-[11px] hover:bg-slate-800"
                    title="Toggle playback speed"
                  >
                    {playbackRate}x
                  </button>
                </div>

                <div className="flex flex-1 items-center gap-3">
                  <input
                    type="range"
                    min={0}
                    max={Math.max(durationS, 0.01)}
                    step={1 / Math.max(fps, 1)}
                    value={Math.min(currentTime, durationS)}
                    onChange={(e) => seekToTime(Number(e.target.value))}
                    className="h-1.5 w-full cursor-pointer accent-[#0D5BFF]"
                    aria-label="Timeline scrubber"
                  />
                </div>

                <div className="font-mono text-[11px] text-slate-300 tabular-nums">
                  t={currentTime.toFixed(2)}s / {durationS.toFixed(2)}s
                  <span className="ml-2 text-slate-400">
                    F {currentFrame}/{Math.max(0, totalFrames - 1)}
                  </span>
                </div>
              </div>
            </div>

            {/* 单 Episode 运动学与策略可训练性诊断条 */}
            {preview.kinematics && (
              <div className="mt-3 rounded-md border border-bench-border bg-white px-3 py-2 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1 font-semibold text-bench-ink">
                      <Gauge className="h-3.5 w-3.5 text-bench-accent" />
                      Kinematics
                    </span>
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        preview.kinematics.policy_readiness === "Train-Ready"
                          ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                          : preview.kinematics.policy_readiness === "Needs Repair"
                          ? "border-amber-200 bg-amber-50 text-amber-800"
                          : "border-red-200 bg-red-50 text-red-700"
                      }`}
                    >
                      {preview.kinematics.policy_readiness}
                    </span>
                    <span className="text-bench-muted">{preview.kinematics.summary}</span>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-bench-muted tabular-nums">
                    <span>
                      smooth: <strong className="text-bench-ink">{preview.kinematics.smoothness_score.toFixed(0)}/100</strong>
                    </span>
                    <span>
                      v_max:{" "}
                      <strong
                        className={
                          preview.kinematics.velocity_violation_count > 0 ? "text-red-700" : "text-bench-ink"
                        }
                      >
                        {preview.kinematics.max_velocity_rad_s.toFixed(2)} rad/s
                      </strong>
                    </span>
                    <span>
                      jerk: <strong className="text-bench-ink">{preview.kinematics.max_jerk_rad_s3.toFixed(0)} rad/s³</strong>
                    </span>
                    <span>
                      RMS: <strong className="text-bench-ink">{preview.kinematics.tracking_rms_rad.toFixed(3)} rad</strong>
                    </span>
                    {preview.kinematics.gripper_chatter_count > 0 && (
                      <span className="text-amber-800">
                        chatter: <strong>{preview.kinematics.gripper_chatter_count}</strong>
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* 异常快速跳转条（点击直接切关节并跳视频帧） */}
            {jumpableAnomalies.length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5 rounded-md border border-red-200 bg-red-50/70 px-3 py-2">
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-red-700">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Jump to anomaly:
                </span>
                {jumpableAnomalies.map((anom) => (
                  <button
                    key={anom.issue_id}
                    type="button"
                    onClick={() => {
                      if (anom.column) setSelectedJoint(anom.column);
                      if (typeof anom.timestamp_s === "number") {
                        if (videoRef.current) {
                          videoRef.current.pause();
                          setIsPlaying(false);
                        }
                        seekToTime(anom.timestamp_s);
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded border border-red-200 bg-white px-2 py-0.5 font-mono text-[11px] text-red-700 transition-colors hover:border-red-400 hover:bg-red-50"
                  >
                    <Crosshair className="h-3 w-3" />
                    {anom.column}{" "}
                    {anom.code.includes("OUTLIER")
                      ? `spike (${anom.observed_value})`
                      : "NaN"}{" "}
                    @ {anom.timestamp_s?.toFixed(2)}s
                  </button>
                ))}
              </div>
            )}

            {/* 关节选择器 + 实时状态/动作数值读数 */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1">
                {preview.joint_names.map((j) => {
                  const isActive = j === selectedJoint;
                  const hasAlert = anomalousJoints.has(j);
                  return (
                    <button
                      key={j}
                      type="button"
                      onClick={() => setSelectedJoint(j)}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${
                        isActive
                          ? "border-bench-accent bg-bench-accent/10 font-semibold text-bench-accent"
                          : "border-bench-border bg-white text-bench-muted hover:border-slate-300 hover:text-bench-ink"
                      }`}
                    >
                      <span>{j}</span>
                      {hasAlert && <span className="h-1.5 w-1.5 rounded-full bg-red-500" />}
                    </button>
                  );
                })}
              </div>

              {activePoint && (
                <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
                  <span className="inline-flex items-center gap-1.5 text-bench-ink">
                    <span className="h-2 w-2 rounded-full bg-[#0D5BFF]" />
                    state: {activePoint.state !== null ? activePoint.state.toFixed(3) : "NaN"}
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-bench-ink">
                    <span className="h-2 w-2 rounded-full bg-[#EA580C]" />
                    action: {activePoint.action !== null ? activePoint.action.toFixed(3) : "NaN"}
                  </span>
                </div>
              )}
            </div>

            {/* Recharts 同步时间序列图：点击或拖拽即跳帧 */}
            <div className="mt-2 select-none rounded-md border border-bench-border bg-bench-bg/50 p-2">
              <div className="mb-1 flex items-center justify-between px-1 text-[11px] text-bench-subtle">
                <span>Click or drag along the chart to scrub video frame-by-frame</span>
                <span className="font-mono">
                  {chartData.length} samples · {selectedJoint} (
                  {preview.kinematics?.joint_unit === "degrees"
                    ? "deg"
                    : preview.kinematics?.joint_unit === "percent"
                    ? "%"
                    : "rad"}
                  )
                </span>
              </div>
              <div
                className="h-56 w-full cursor-crosshair"
                onMouseDown={() => {
                  scrubbingRef.current = true;
                  if (videoRef.current && !videoRef.current.paused) {
                    videoRef.current.pause();
                    setIsPlaying(false);
                  }
                }}
                onMouseUp={() => {
                  scrubbingRef.current = false;
                }}
                onMouseLeave={() => {
                  scrubbingRef.current = false;
                }}
              >
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={chartData}
                    margin={{ top: 10, right: 16, left: -12, bottom: 4 }}
                    onClick={(state) => handleChartMouseEvent(state as { activeLabel?: string | number })}
                    onMouseMove={(state) => {
                      if (scrubbingRef.current) {
                        handleChartMouseEvent(state as { activeLabel?: string | number });
                      }
                    }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E6EC" />
                    <XAxis
                      dataKey="t"
                      type="number"
                      domain={["dataMin", "dataMax"]}
                      tickFormatter={(v: number) => `${v.toFixed(1)}s`}
                      tick={{ fontSize: 11, fill: "#64748B" }}
                      stroke="#CBD5E1"
                    />
                    <YAxis
                      tick={{ fontSize: 11, fill: "#64748B" }}
                      stroke="#CBD5E1"
                      width={48}
                    />
                    <Tooltip
                      labelFormatter={(v) => `t = ${Number(v).toFixed(3)}s`}
                      formatter={(val: unknown, name: string) => [
                        typeof val === "number" ? val.toFixed(4) : "NaN (missing)",
                        name === "state" ? "robot_state" : "action",
                      ]}
                      contentStyle={{
                        fontSize: "12px",
                        borderRadius: "6px",
                        borderColor: "#E2E6EC",
                        backgroundColor: "rgba(255,255,255,0.96)",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="state"
                      name="state"
                      stroke="#0D5BFF"
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                      connectNulls={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="action"
                      name="action"
                      stroke="#EA580C"
                      strokeWidth={1.75}
                      strokeDasharray="4 2"
                      dot={false}
                      isAnimationActive={false}
                      connectNulls={false}
                    />

                    {/* 标红当前关节的尖峰或 NaN 时间点 */}
                    {currentJointAnomalies.map((anom) => {
                      if (typeof anom.timestamp_s !== "number") return null;
                      if (anom.code.includes("OUTLIER") && typeof anom.observed_value === "number") {
                        return (
                          <ReferenceDot
                            key={anom.issue_id}
                            x={anom.timestamp_s}
                            y={anom.observed_value}
                            r={5}
                            fill="#DC2626"
                            stroke="#FFFFFF"
                            strokeWidth={2}
                          />
                        );
                      }
                      return (
                        <ReferenceLine
                          key={anom.issue_id}
                          x={anom.timestamp_s}
                          stroke="#DC2626"
                          strokeDasharray="3 3"
                          strokeWidth={1.5}
                        />
                      );
                    })}

                    {/* 当前视频播放游标 */}
                    {activePoint && (
                      <ReferenceLine
                        x={activePoint.t}
                        stroke="#0F172A"
                        strokeWidth={1.5}
                      />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        ) : (
          <div className="flex h-64 items-center justify-center text-sm text-bench-muted">
            Select an episode to inspect synchronized video and joint trajectories.
          </div>
        )}
      </div>
    </section>
  );
};
