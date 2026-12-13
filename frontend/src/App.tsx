import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, FolderSync, RotateCcw } from "lucide-react";
import {
  exportDatasetApi,
  fetchHealth,
  fetchPreview,
  ingestFiles,
  ingestFolder,
  ingestSample,
  ingestZip,
  processDataset,
} from "./api/client";
import { ExportPanel } from "./components/ExportPanel";
import { FileAssociationStrip } from "./components/FileAssociationStrip";
import { HealthDashboard } from "./components/HealthDashboard";
import { LandingUpload, UploadedFileEntry } from "./components/LandingUpload";
import { DraftDecision, ReviewPanel } from "./components/ReviewPanel";
import { JumpTarget, SyncedInspector } from "./components/SyncedInspector";
import type {
  CleaningRecipe,
  ExportResponse,
  HealthResponse,
  IngestResponse,
  Issue,
  PreviewResponse,
  ProcessResponse,
  ReviewAction,
  ReviewDecision,
} from "./types/api";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [ingesting, setIngesting] = useState(false);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [session, setSession] = useState<IngestResponse | null>(null);

  const [processResult, setProcessResult] = useState<ProcessResponse | null>(null);
  const [processing, setProcessing] = useState(false);
  const [processError, setProcessError] = useState<string | null>(null);

  const [trimIdleFrames, setTrimIdleFrames] = useState(true);
  const [draftDecisions, setDraftDecisions] = useState<Record<string, DraftDecision>>({});
  const [excludedEpisodeIds, setExcludedEpisodeIds] = useState<string[]>([]);

  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string>("");
  const [selectedCamera, setSelectedCamera] = useState<string | null>(null);
  const [previewMode, setPreviewMode] = useState<"raw" | "processed">("raw");
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewReqSeqRef = useRef(0);
  const [jumpTarget, setJumpTarget] = useState<JumpTarget | null>(null);
  const [recipeNotice, setRecipeNotice] = useState<string | null>(null);

  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportResult, setExportResult] = useState<ExportResponse | null>(null);

  // 初始化检测后端健康状态
  useEffect(() => {
    fetchHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err instanceof Error ? err.message : "Backend unreachable");
      });
  }, []);

  // 拉取当前选中 episode 的预览数据（支持多相机视角切换，带请求序号防并发竞态覆盖）
  const loadEpisodePreview = useCallback(
    async (sid: string, epId: string, mode: "raw" | "processed", camera?: string | null) => {
      if (!sid || !epId) return;
      const seq = ++previewReqSeqRef.current;
      setPreviewLoading(true);
      setPreviewError(null);
      try {
        const res = await fetchPreview(sid, epId, mode, camera);
        if (seq === previewReqSeqRef.current) {
          setPreview(res);
        }
      } catch (err) {
        if (seq === previewReqSeqRef.current) {
          setPreviewError(err instanceof Error ? err.message : "Failed to load episode preview");
        }
      } finally {
        if (seq === previewReqSeqRef.current) {
          setPreviewLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    if (!session || !selectedEpisodeId) return;
    loadEpisodePreview(session.session_id, selectedEpisodeId, previewMode, selectedCamera);
  }, [session, selectedEpisodeId, previewMode, selectedCamera, processResult, loadEpisodePreview]);

  const applyIngestResult = (res: IngestResponse) => {
    setSession(res);
    setProcessResult(null);
    setProcessError(null);
    setExportResult(null);
    setExportError(null);
    setDraftDecisions({});
    setExcludedEpisodeIds([]);
    setSelectedCamera(null);
    setRecipeNotice(null);
    setPreview(null);
    setPreviewError(null);
    setPreviewMode("raw");
    const firstEp = res.dataset.episodes[0]?.episode_id || "";
    setSelectedEpisodeId(firstEp);
  };

  const handleIngestFolder = async (folderPath: string) => {
    setIngesting(true);
    setIngestError(null);
    try {
      const res = await ingestFolder(folderPath);
      applyIngestResult(res);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Failed to inspect folder");
    } finally {
      setIngesting(false);
    }
  };

  const handleIngestSample = async () => {
    setIngesting(true);
    setIngestError(null);
    try {
      const res = await ingestSample();
      applyIngestResult(res);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Failed to load sample dataset");
    } finally {
      setIngesting(false);
    }
  };

  const handleIngestZip = async (file: File) => {
    setIngesting(true);
    setIngestError(null);
    try {
      const res = await ingestZip(file);
      applyIngestResult(res);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Failed to extract zip");
    } finally {
      setIngesting(false);
    }
  };

  const handleIngestFiles = async (entries: UploadedFileEntry[]) => {
    setIngesting(true);
    setIngestError(null);
    try {
      const res = await ingestFiles(entries);
      applyIngestResult(res);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Failed to upload files");
    } finally {
      setIngesting(false);
    }
  };

  const executeProcess = async (
    decisionsToSend: ReviewDecision[],
    excludedToSend: string[] = excludedEpisodeIds
  ) => {
    if (!session) return;
    setProcessing(true);
    setProcessError(null);
    setExportResult(null);
    try {
      const res = await processDataset({
        session_id: session.session_id,
        apply_safe_fixes: true,
        trim_idle_frames: trimIdleFrames,
        review_decisions: decisionsToSend,
        excluded_episode_ids: excludedToSend,
      });
      setProcessResult(res);
      setPreviewMode("processed");
    } catch (err) {
      setProcessError(err instanceof Error ? err.message : "Processing pipeline failed");
    } finally {
      setProcessing(false);
    }
  };

  const handleToggleExcludeEpisode = (episodeId: string) => {
    const nextExcluded = excludedEpisodeIds.includes(episodeId)
      ? excludedEpisodeIds.filter((id) => id !== episodeId)
      : [...excludedEpisodeIds, episodeId];
    setExcludedEpisodeIds(nextExcluded);
    if (processResult) {
      executeProcess(processResult.applied_decisions, nextExcluded);
    }
  };

  const handleRunSafeFixesOnly = () => {
    // 保留已生效的人工决策或纯跑安全修复（若未选决策则传空数组，直观演示 47 -> 78 不静默掩盖审核项）
    const existing = processResult?.applied_decisions ?? [];
    executeProcess(existing);
  };

  const handleRunWithDecisions = () => {
    const decisions: ReviewDecision[] = Object.entries(draftDecisions).map(([issue_id, d]) => ({
      issue_id,
      action: d.action,
      fill_value: d.fill_value,
    }));
    executeProcess(decisions);
  };

  const handleSelectAllRecommended = () => {
    if (!session) return;
    const next: Record<string, DraftDecision> = { ...draftDecisions };
    for (const issue of session.needs_review_issues) {
      const rec = issue.recommended_action ?? issue.suggested_actions[0];
      if (!rec) continue;
      const isMeta = issue.code === "MISSING_ROBOT_TYPE" || issue.code === "MISSING_TASK";
      next[issue.issue_id] = {
        action: rec,
        fill_value:
          isMeta && rec === "Fill"
            ? String(issue.details?.default_suggestion || "so100")
            : undefined,
      };
    }
    setDraftDecisions(next);
  };

  // 导出确定性清洗配方（cleaning_recipe.json），可跨同批次/未来采集数据一键复用策略
  const handleExportRecipe = () => {
    if (!session) return;
    const issuePolicies: Record<string, ReviewAction> = {};
    let defaultRobotType = activeDataset?.robot_type ?? null;
    let defaultTask = activeDataset?.task ?? null;

    const appliedById = new Map((processResult?.applied_decisions ?? []).map((d) => [d.issue_id, d]));
    for (const issue of session.needs_review_issues) {
      const draft = draftDecisions[issue.issue_id];
      const applied = appliedById.get(issue.issue_id);
      const chosenAction =
        draft?.action ?? applied?.action ?? issue.recommended_action ?? issue.suggested_actions[0];
      if (chosenAction) {
        issuePolicies[issue.code] = chosenAction;
      }
      const chosenFill = draft?.fill_value ?? (typeof applied?.fill_value === "string" ? applied.fill_value : null);
      if (issue.code === "MISSING_ROBOT_TYPE" && chosenFill) {
        defaultRobotType = chosenFill;
      }
      if (issue.code === "MISSING_TASK" && chosenFill) {
        defaultTask = chosenFill;
      }
    }

    const recipe: CleaningRecipe = {
      schema: "roboqa.cleaning_recipe.v1",
      exported_at_utc: new Date().toISOString(),
      source_dataset: session.dataset.dataset_name,
      apply_safe_fixes: true,
      trim_idle_frames: trimIdleFrames,
      default_robot_type: defaultRobotType,
      default_task: defaultTask,
      issue_policies: issuePolicies,
    };

    const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "roboqa_cleaning_recipe.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setRecipeNotice(
      `Exported roboqa_cleaning_recipe.json (${Object.keys(issuePolicies).length} issue policies, trim_idle=${trimIdleFrames}).`
    );
  };

  // 导入清洗配方并将策略自动映射到当前数据集的所有同类人工审核项
  const handleImportRecipe = async (file: File) => {
    if (!session) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<CleaningRecipe>;
      if (!parsed || typeof parsed !== "object" || !parsed.issue_policies) {
        setRecipeNotice("Invalid recipe file: missing 'issue_policies' field.");
        return;
      }
      if (typeof parsed.trim_idle_frames === "boolean") {
        setTrimIdleFrames(parsed.trim_idle_frames);
      }

      const next: Record<string, DraftDecision> = { ...draftDecisions };
      let matched = 0;
      for (const issue of session.needs_review_issues) {
        const policyAction = parsed.issue_policies[issue.code];
        if (!policyAction || !issue.suggested_actions.includes(policyAction)) continue;
        let fillVal: string | undefined;
        if (policyAction === "Fill") {
          if (issue.code === "MISSING_ROBOT_TYPE") {
            fillVal = parsed.default_robot_type || String(issue.details?.default_suggestion || "so100");
          } else if (issue.code === "MISSING_TASK") {
            fillVal = parsed.default_task || String(issue.details?.default_suggestion || "manipulation_task");
          }
        }
        next[issue.issue_id] = { action: policyAction, fill_value: fillVal };
        matched += 1;
      }
      setDraftDecisions(next);
      setRecipeNotice(
        `Recipe '${file.name}' loaded: auto-mapped ${matched}/${session.needs_review_issues.length} review issues. Click "Apply decisions" to run.`
      );
    } catch (err) {
      setRecipeNotice(
        `Failed to parse recipe JSON: ${err instanceof Error ? err.message : "invalid JSON"}`
      );
    }
  };

  const handleInspectIssue = (issue: Issue) => {
    if (!issue.episode_id) return;
    const joint = typeof issue.details?.column === "string" ? issue.details.column : null;
    const ts = typeof issue.details?.timestamp_s === "number" ? issue.details.timestamp_s : null;
    // 跳转到 raw 视图以便精确核对原始异常帧
    setPreviewMode("raw");
    setSelectedEpisodeId(issue.episode_id);
    setJumpTarget({
      episodeId: issue.episode_id,
      joint,
      timestamp_s: ts,
      preferMode: "raw",
      nonce: Date.now(),
    });
  };

  const handleExport = async (params: {
    output_dir?: string;
    export_lerobot_v3: boolean;
    export_raw_cleaned: boolean;
  }) => {
    if (!session) return;
    setExporting(true);
    setExportError(null);
    try {
      // 若尚未执行过同步流水线，自动先跑一次确定性安全同步（保留当前已草拟的人工决策，绝不篡改未审批项）
      if (!processResult) {
        const drafted: ReviewDecision[] = Object.entries(draftDecisions).map(([issue_id, d]) => ({
          issue_id,
          action: d.action,
          fill_value: d.fill_value,
        }));
        const procRes = await processDataset({
          session_id: session.session_id,
          apply_safe_fixes: true,
          trim_idle_frames: trimIdleFrames,
          review_decisions: drafted,
          excluded_episode_ids: excludedEpisodeIds,
        });
        setProcessResult(procRes);
        setPreviewMode("processed");
      }

      const res = await exportDatasetApi({
        session_id: session.session_id,
        ...params,
      });
      setExportResult(res);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setExporting(false);
    }
  };

  const activeDataset = processResult?.dataset ?? session?.dataset ?? null;
  const currentScore = processResult?.after_score ?? session?.before_score ?? null;

  return (
    <div className="min-h-screen bg-bench-bg text-bench-ink">
      {/* 顶部精简工具栏 */}
      <header className="sticky top-0 z-20 border-b border-bench-border bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-5">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-bench-ink text-white">
              <Activity className="h-4 w-4" />
            </div>
            <div className="flex items-baseline gap-2.5 truncate">
              <span className="text-sm font-semibold tracking-tight text-bench-ink">
                RoboQA Studio
              </span>
              {activeDataset && (
                <span className="hidden truncate rounded border border-bench-border bg-bench-bg px-2 py-0.5 font-mono text-xs text-bench-muted sm:inline-block">
                  {activeDataset.dataset_name} ({activeDataset.episode_count} ep · {activeDataset.fps}fps)
                </span>
              )}
            </div>
          </div>

          <div className="flex items-center gap-3">
            {session && (
              <div className="hidden items-center gap-1.5 text-xs md:flex">
                <span className="rounded bg-bench-bg px-2 py-1 font-medium text-bench-ink">
                  1. Inspect
                </span>
                <span className="text-slate-300">/</span>
                <span
                  className={`rounded px-2 py-1 font-medium ${
                    processResult
                      ? "bg-emerald-50 text-emerald-700"
                      : "text-bench-subtle"
                  }`}
                >
                  2. Review & Sync
                </span>
                <span className="text-slate-300">/</span>
                <span
                  className={`rounded px-2 py-1 font-medium ${
                    exportResult
                      ? "bg-emerald-50 text-emerald-700"
                      : "text-bench-subtle"
                  }`}
                >
                  3. Export
                </span>
              </div>
            )}

            <div className="flex items-center gap-1.5 text-xs text-bench-subtle">
              <span
                className={`h-2 w-2 rounded-full ${
                  health ? "bg-emerald-500" : healthError ? "bg-red-500" : "bg-amber-400"
                }`}
              />
              <span className="hidden sm:inline">
                {health
                  ? health.public_mode
                    ? "Cloud API ready"
                    : "Local API ready"
                  : healthError
                  ? "API offline"
                  : "Connecting..."}
              </span>
            </div>

            {session && (
              <button
                type="button"
                onClick={() => {
                  setSession(null);
                  setProcessResult(null);
                  setPreview(null);
                  setExportResult(null);
                  setDraftDecisions({});
                  setExcludedEpisodeIds([]);
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-bench-border bg-white px-2.5 py-1.5 text-xs font-medium text-bench-muted hover:border-slate-300 hover:text-bench-ink"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                New dataset
              </button>
            )}
          </div>
        </div>
      </header>

      {/* 主内容区域 */}
      {!session ? (
        <LandingUpload
          defaultSamplePath={health?.default_sample_path || ""}
          sampleAvailable={health?.sample_available ?? true}
          publicMode={Boolean(health?.public_mode)}
          maxUploadMb={health?.max_upload_mb ?? 500}
          loading={ingesting}
          error={ingestError || (healthError ? `Cannot connect to RoboQA API backend: ${healthError}` : null)}
          onIngestFolder={handleIngestFolder}
          onIngestZip={handleIngestZip}
          onIngestFiles={handleIngestFiles}
          onIngestSample={handleIngestSample}
        />
      ) : (
        <main className="mx-auto max-w-[1440px] space-y-5 px-5 py-5">
          {/* 数据集元信息条 */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-bench-border bg-white px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-4 text-bench-muted">
              <span className="inline-flex items-center gap-1.5">
                <FolderSync className="h-3.5 w-3.5 text-bench-subtle" />
                <span className="font-mono text-[11px] text-bench-ink">{activeDataset?.source_dir}</span>
              </span>
              <span>
                format:{" "}
                <strong className="font-mono text-bench-ink">
                  {activeDataset?.detected_format || "folder_csv"}
                </strong>
              </span>
              {activeDataset?.detected_joint_unit && (
                <span>
                  unit:{" "}
                  <strong className="font-mono text-bench-ink">
                    {activeDataset.detected_joint_unit}
                  </strong>
                </span>
              )}
              <span>
                robot_type:{" "}
                <strong className="font-mono text-bench-ink">
                  {activeDataset?.robot_type || "missing"}
                </strong>
              </span>
              <span>
                task: <strong className="text-bench-ink">{activeDataset?.task || "missing"}</strong>
              </span>
            </div>
            <div className="font-mono text-[11px] text-bench-subtle">
              session {session.session_id} · {activeDataset?.hashed_input_files} files SHA256-verified
            </div>
          </div>

          {processError && (
            <div className="rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800">
              {processError}
            </div>
          )}

          {previewError && (
            <div className="rounded-md border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-800">
              Preview warning: {previewError}
            </div>
          )}

          {/* Row 0.5: 通用母格式与文件自动关联总览（可折叠） */}
          {activeDataset && <FileAssociationStrip dataset={activeDataset} />}

          {/* Row 1: 100 分健康评分与 6 维度拆解 + 运动学策略可训练性诊断 */}
          <HealthDashboard
            beforeScore={session.before_score}
            afterScore={processResult?.after_score ?? null}
            beforePolicySummary={session.dataset.policy_readiness_summary ?? null}
            afterPolicySummary={processResult?.dataset.policy_readiness_summary ?? null}
            detectedJointUnit={activeDataset?.detected_joint_unit ?? null}
          />

          {/* Row 2: 核心双栏工作台（左 7 列同步视频/曲线播放器，右 5 列审核与安全修复） */}
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
            <div className="xl:col-span-7">
              <SyncedInspector
                episodes={activeDataset?.episodes ?? []}
                selectedEpisodeId={selectedEpisodeId}
                onSelectEpisode={(epId) => {
                  setSelectedEpisodeId(epId);
                  const nextEp = activeDataset?.episodes.find((e) => e.episode_id === epId);
                  if (
                    selectedCamera &&
                    nextEp?.available_cameras &&
                    !nextEp.available_cameras.includes(selectedCamera)
                  ) {
                    setSelectedCamera(null);
                  }
                }}
                preview={preview}
                previewMode={previewMode}
                hasProcessed={Boolean(processResult)}
                onChangeMode={setPreviewMode}
                loading={previewLoading}
                jumpTarget={jumpTarget}
                excludedEpisodeIds={excludedEpisodeIds}
                onToggleExcludeEpisode={handleToggleExcludeEpisode}
                selectedCamera={selectedCamera}
                onSelectCamera={setSelectedCamera}
              />
            </div>

            <div className="xl:col-span-5">
              <ReviewPanel
                originalSafeIssues={session.safe_auto_fix_issues}
                originalReviewIssues={session.needs_review_issues}
                remainingSafeCount={currentScore?.safe_issue_count ?? 0}
                remainingReviewCount={currentScore?.review_issue_count ?? 0}
                appliedDecisions={processResult?.applied_decisions ?? []}
                draftDecisions={draftDecisions}
                trimIdleFrames={trimIdleFrames}
                onToggleTrimIdle={setTrimIdleFrames}
                onSetDraftDecision={(issueId, dec) =>
                  setDraftDecisions((prev) => ({ ...prev, [issueId]: dec }))
                }
                onSelectAllRecommended={handleSelectAllRecommended}
                onRunSafeFixesOnly={handleRunSafeFixesOnly}
                onRunWithDecisions={handleRunWithDecisions}
                onInspectIssue={handleInspectIssue}
                onExportRecipe={handleExportRecipe}
                onImportRecipe={handleImportRecipe}
                recipeNotice={recipeNotice}
                processing={processing}
                hasProcessed={Boolean(processResult)}
              />
            </div>
          </div>

          {/* Row 3: 非破坏性导出面板（LeRobot v3 + Raw Cleaned + Manifest + 反读验真） */}
          <ExportPanel
            hasProcessed={Boolean(processResult)}
            publicMode={Boolean(health?.public_mode)}
            remainingReviewCount={currentScore?.review_issue_count ?? 0}
            exporting={exporting}
            exportError={exportError}
            exportResult={exportResult}
            operations={processResult?.operations ?? []}
            onExport={handleExport}
            onReloadSample={handleIngestSample}
          />
        </main>
      )}
    </div>
  );
}
