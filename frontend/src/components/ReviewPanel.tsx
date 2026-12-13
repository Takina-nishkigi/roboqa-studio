import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Download,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Wrench,
} from "lucide-react";
import type { Issue, ReviewAction, ReviewDecision } from "../types/api";

export interface DraftDecision {
  action: ReviewAction;
  fill_value?: string;
}

interface ReviewPanelProps {
  originalSafeIssues: Issue[];
  originalReviewIssues: Issue[];
  remainingSafeCount: number;
  remainingReviewCount: number;
  appliedDecisions: ReviewDecision[];
  draftDecisions: Record<string, DraftDecision>;
  trimIdleFrames: boolean;
  onToggleTrimIdle: (val: boolean) => void;
  onSetDraftDecision: (issueId: string, decision: DraftDecision) => void;
  onSelectAllRecommended: () => void;
  onRunSafeFixesOnly: () => void;
  onRunWithDecisions: () => void;
  onInspectIssue: (issue: Issue) => void;
  onExportRecipe: () => void;
  onImportRecipe: (file: File) => void;
  recipeNotice: string | null;
  processing: boolean;
  hasProcessed: boolean;
}

export const ReviewPanel: React.FC<ReviewPanelProps> = ({
  originalSafeIssues,
  originalReviewIssues,
  remainingSafeCount,
  remainingReviewCount,
  appliedDecisions,
  draftDecisions,
  trimIdleFrames,
  onToggleTrimIdle,
  onSetDraftDecision,
  onSelectAllRecommended,
  onRunSafeFixesOnly,
  onRunWithDecisions,
  onInspectIssue,
  onExportRecipe,
  onImportRecipe,
  recipeNotice,
  processing,
  hasProcessed,
}) => {
  const [activeTab, setActiveTab] = useState<"review" | "safe">("review");
  const recipeInputRef = useRef<HTMLInputElement | null>(null);

  const appliedMap = new Map<string, ReviewDecision>(
    appliedDecisions.map((d) => [d.issue_id, d])
  );

  const draftedCount = Object.keys(draftDecisions).length;
  const safeAllFixed = hasProcessed && remainingSafeCount === 0;

  return (
    <section className="flex flex-col rounded-lg border border-bench-border bg-bench-surface">
      {/* 顶部操作区 */}
      <div className="border-b border-bench-border p-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-bench-ink">Repair & human review</h2>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-bench-muted">
            <input
              type="checkbox"
              checked={trimIdleFrames}
              onChange={(e) => onToggleTrimIdle(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 accent-[#0D5BFF]"
            />
            Trim idle frames
          </label>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
          <button
            type="button"
            disabled={processing}
            onClick={onRunSafeFixesOnly}
            className="inline-flex items-center justify-center gap-1.5 rounded-md border border-bench-ink bg-bench-ink px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-slate-800 disabled:opacity-50"
          >
            {processing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Wrench className="h-3.5 w-3.5" />
            )}
            Fix safe issues & sync
          </button>

          <button
            type="button"
            disabled={processing || draftedCount === 0}
            onClick={onRunWithDecisions}
            className="inline-flex items-center justify-center gap-1.5 rounded-md bg-bench-accent px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-bench-accentHover disabled:cursor-not-allowed disabled:opacity-45"
          >
            {processing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <SlidersHorizontal className="h-3.5 w-3.5" />
            )}
            Apply decisions ({draftedCount}/{originalReviewIssues.length})
          </button>
        </div>

        {/* 可复用清洗配方（cleaning_recipe.json 导出 / 导入复用） */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-bench-border bg-bench-bg/60 px-2.5 py-1.5 text-[11px]">
          <span className="font-medium text-bench-muted">Cleaning recipe (JSON)</span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onExportRecipe}
              className="inline-flex items-center gap-1 rounded border border-bench-border bg-white px-2 py-0.5 font-medium text-bench-ink transition-colors hover:border-slate-300"
              title="Export deterministic cleaning_recipe.json to replay across future recording batches"
            >
              <Download className="h-3 w-3" />
              Export recipe
            </button>
            <button
              type="button"
              onClick={() => recipeInputRef.current?.click()}
              className="inline-flex items-center gap-1 rounded border border-bench-border bg-white px-2 py-0.5 font-medium text-bench-ink transition-colors hover:border-bench-accent hover:text-bench-accent"
              title="Import a cleaning_recipe.json to auto-map review policies onto this dataset"
            >
              <Upload className="h-3 w-3" />
              Import recipe
            </button>
            <input
              ref={recipeInputRef}
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportRecipe(f);
                e.target.value = "";
              }}
            />
          </div>
        </div>

        {recipeNotice && (
          <div className="mt-2 rounded border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-[11px] text-emerald-800">
            {recipeNotice}
          </div>
        )}

        {/* 双标签切页：人工审核队列 vs 安全自动修复清单 */}
        <div className="mt-3 grid grid-cols-2 gap-1 rounded-md border border-bench-border bg-bench-bg p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setActiveTab("review")}
            className={`inline-flex items-center justify-center gap-1.5 rounded py-1.5 font-medium transition-colors ${
              activeTab === "review"
                ? "bg-white text-bench-ink shadow-sm"
                : "text-bench-muted hover:text-bench-ink"
            }`}
          >
            <AlertTriangle
              className={`h-3.5 w-3.5 ${
                remainingReviewCount === 0 ? "text-emerald-600" : "text-red-600"
              }`}
            />
            Needs review ({remainingReviewCount})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("safe")}
            className={`inline-flex items-center justify-center gap-1.5 rounded py-1.5 font-medium transition-colors ${
              activeTab === "safe"
                ? "bg-white text-bench-ink shadow-sm"
                : "text-bench-muted hover:text-bench-ink"
            }`}
          >
            <Wrench
              className={`h-3.5 w-3.5 ${
                safeAllFixed ? "text-emerald-600" : "text-amber-600"
              }`}
            />
            Safe fixes ({safeAllFixed ? "done" : remainingSafeCount})
          </button>
        </div>
      </div>

      {/* 滚动内容区 */}
      <div className="max-h-[580px] overflow-y-auto p-4">
        {activeTab === "review" ? (
          <div>
            <div className="mb-3 flex items-center justify-between gap-2">
              <span className="text-xs text-bench-muted">
                Explicit approval required — never silently altered
              </span>
              {originalReviewIssues.length > 0 && (
                <button
                  type="button"
                  onClick={onSelectAllRecommended}
                  className="inline-flex items-center gap-1 rounded border border-bench-border bg-bench-bg px-2 py-1 text-[11px] font-medium text-bench-muted transition-colors hover:border-slate-300 hover:text-bench-ink"
                  title="Pre-select recommended actions for your review before clicking Apply"
                >
                  <Sparkles className="h-3 w-3 text-bench-accent" />
                  Select recommended
                </button>
              )}
            </div>

            {originalReviewIssues.length === 0 ? (
              <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-xs text-emerald-800">
                No dangerous anomalies or missing metadata detected.
              </div>
            ) : (
              <div className="space-y-2.5">
                {originalReviewIssues.map((issue) => {
                  const draft = draftDecisions[issue.issue_id];
                  const applied = appliedMap.get(issue.issue_id);
                  const isMetadata =
                    issue.code === "MISSING_ROBOT_TYPE" || issue.code === "MISSING_TASK";
                  const defaultMetaVal =
                    typeof issue.details?.default_suggestion === "string"
                      ? issue.details.default_suggestion
                      : "so100";
                  const metaInputValue =
                    draft?.fill_value ??
                    (typeof applied?.fill_value === "string" ? applied.fill_value : defaultMetaVal);
                  const canInspect =
                    Boolean(issue.episode_id) && typeof issue.details?.timestamp_s === "number";

                  return (
                    <div
                      key={issue.issue_id}
                      className={`rounded-md border p-3 transition-colors ${
                        applied
                          ? "border-emerald-200 bg-emerald-50/40"
                          : "border-red-200/80 bg-red-50/25"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-xs font-semibold text-bench-ink">{issue.title}</span>
                            {applied && (
                              <span className="inline-flex items-center gap-1 rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-800">
                                <CheckCircle2 className="h-3 w-3" />
                                Applied: {applied.action}
                                {applied.fill_value ? ` (${applied.fill_value})` : ""}
                              </span>
                            )}
                          </div>
                          <p className="mt-1 text-[12px] leading-relaxed text-bench-muted">
                            {issue.description}
                          </p>
                        </div>

                        {canInspect && (
                          <button
                            type="button"
                            onClick={() => onInspectIssue(issue)}
                            className="inline-flex shrink-0 items-center gap-1 rounded border border-bench-border bg-white px-2 py-1 text-[11px] font-medium text-bench-ink hover:border-bench-accent hover:text-bench-accent"
                            title="Jump video and chart to this timestamp"
                          >
                            <Crosshair className="h-3 w-3" />
                            Inspect
                          </button>
                        )}
                      </div>

                      {isMetadata && (
                        <div className="mt-2.5 flex items-center gap-2">
                          <label
                            htmlFor={`meta-${issue.issue_id}`}
                            className="shrink-0 font-mono text-[11px] text-bench-muted"
                          >
                            {String(issue.details?.field || "value")}:
                          </label>
                          <input
                            id={`meta-${issue.issue_id}`}
                            type="text"
                            value={metaInputValue}
                            onChange={(e) =>
                              onSetDraftDecision(issue.issue_id, {
                                action: "Fill",
                                fill_value: e.target.value,
                              })
                            }
                            placeholder={defaultMetaVal}
                            className="w-full rounded border border-bench-border bg-white px-2 py-1 font-mono text-xs text-bench-ink focus:border-bench-accent"
                          />
                        </div>
                      )}

                      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                        {issue.suggested_actions.map((act) => {
                          const selected = draft?.action === act;
                          const isRec = issue.recommended_action === act;
                          return (
                            <button
                              key={act}
                              type="button"
                              onClick={() =>
                                onSetDraftDecision(issue.issue_id, {
                                  action: act,
                                  fill_value: isMetadata && act === "Fill" ? metaInputValue : undefined,
                                })
                              }
                              className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                                selected
                                  ? act === "Remove"
                                    ? "border-red-600 bg-red-600 text-white"
                                    : act === "Fill"
                                    ? "border-bench-accent bg-bench-accent text-white"
                                    : "border-bench-ink bg-bench-ink text-white"
                                  : "border-bench-border bg-white text-bench-muted hover:border-slate-400 hover:text-bench-ink"
                              }`}
                            >
                              {act === "Fill" && !isMetadata ? "Fill (interp)" : act}
                              {isRec && !selected ? " · rec" : ""}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-2">
            {originalSafeIssues.map((issue) => (
              <div
                key={issue.issue_id}
                className="flex items-start justify-between gap-2 rounded-md border border-bench-border bg-bench-bg/60 px-3 py-2"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    {safeAllFixed ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                    ) : (
                      <Wrench className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                    )}
                    <span
                      className={`truncate text-xs font-medium ${
                        safeAllFixed ? "text-bench-muted line-through" : "text-bench-ink"
                      }`}
                    >
                      {issue.title}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-bench-subtle">{issue.description}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
};
