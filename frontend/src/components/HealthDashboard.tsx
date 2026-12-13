import React from "react";
import { Gauge } from "lucide-react";
import type { DimensionScore, PolicyReadinessSummary, QualityScore } from "../types/api";

interface HealthDashboardProps {
  beforeScore: QualityScore;
  afterScore: QualityScore | null;
  beforePolicySummary?: PolicyReadinessSummary | null;
  afterPolicySummary?: PolicyReadinessSummary | null;
  detectedJointUnit?: string | null;
}

const DIMENSIONS: Array<{ key: keyof Pick<QualityScore, "video" | "timestamps" | "state" | "action" | "episodes" | "metadata">; label: string }> = [
  { key: "video", label: "Video" },
  { key: "timestamps", label: "Timestamps" },
  { key: "state", label: "State" },
  { key: "action", label: "Action" },
  { key: "episodes", label: "Episodes" },
  { key: "metadata", label: "Metadata" },
];

function gradeBadgeClasses(grade: QualityScore["grade"]): string {
  switch (grade) {
    case "A":
      return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "B":
      return "bg-blue-50 text-blue-700 border-blue-200";
    case "C":
      return "bg-amber-50 text-amber-700 border-amber-200";
    default:
      return "bg-red-50 text-red-700 border-red-200";
  }
}

function barColor(score: number, maxScore: number): string {
  const ratio = maxScore > 0 ? score / maxScore : 0;
  if (ratio >= 0.9) return "bg-emerald-500";
  if (ratio >= 0.65) return "bg-bench-accent";
  if (ratio >= 0.4) return "bg-amber-500";
  return "bg-red-500";
}

export const HealthDashboard: React.FC<HealthDashboardProps> = ({
  beforeScore,
  afterScore,
  beforePolicySummary,
  afterPolicySummary,
  detectedJointUnit,
}) => {
  const currentScore = afterScore ?? beforeScore;
  const delta = afterScore ? Number((afterScore.total - beforeScore.total).toFixed(1)) : 0;
  const activePolicy = afterPolicySummary ?? beforePolicySummary ?? null;
  const smoothDelta =
    afterPolicySummary && beforePolicySummary
      ? Number(
          (afterPolicySummary.avg_smoothness_score - beforePolicySummary.avg_smoothness_score).toFixed(1)
        )
      : 0;

  return (
    <section className="rounded-lg border border-bench-border bg-bench-surface">
      <div className="grid grid-cols-1 divide-y divide-bench-border lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        {/* 左侧：Before vs After 总分对比 */}
        <div className="flex flex-col justify-between p-5 lg:col-span-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-bench-ink">Dataset health score</h2>
            <span
              className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-xs font-semibold ${gradeBadgeClasses(
                currentScore.grade
              )}`}
            >
              Grade {currentScore.grade}
            </span>
          </div>

          <div className="mt-4 flex items-end gap-4">
            {afterScore ? (
              <>
                <div>
                  <div className="text-xs text-bench-subtle">Before</div>
                  <div className="font-mono text-2xl font-semibold text-slate-400 line-through decoration-slate-300 tabular-nums">
                    {beforeScore.total.toFixed(1)}
                  </div>
                </div>
                <div className="pb-1 text-slate-300">/</div>
                <div>
                  <div className="text-xs font-medium text-bench-muted">After</div>
                  <div className="flex items-baseline gap-2">
                    <span className="font-mono text-4xl font-bold tracking-tight text-bench-ink tabular-nums">
                      {afterScore.total.toFixed(1)}
                    </span>
                    <span className="font-mono text-xs text-bench-subtle">/100</span>
                  </div>
                </div>
                {delta > 0 && (
                  <span className="mb-1.5 rounded bg-emerald-50 px-2 py-0.5 font-mono text-xs font-semibold text-emerald-700 tabular-nums">
                    +{delta.toFixed(1)}
                  </span>
                )}
              </>
            ) : (
              <div>
                <div className="text-xs text-bench-subtle">Initial inspection</div>
                <div className="flex items-baseline gap-2">
                  <span className="font-mono text-4xl font-bold tracking-tight text-bench-ink tabular-nums">
                    {beforeScore.total.toFixed(1)}
                  </span>
                  <span className="font-mono text-xs text-bench-subtle">/100</span>
                </div>
              </div>
            )}
          </div>

          <div className="mt-4 flex flex-wrap gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-medium tabular-nums ${
                currentScore.safe_issue_count === 0
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-amber-200 bg-amber-50 text-amber-800"
              }`}
            >
              {currentScore.safe_issue_count} safe auto-fix
              {currentScore.safe_issue_count === 1 ? "" : "es"}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-medium tabular-nums ${
                currentScore.review_issue_count === 0
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-red-200 bg-red-50 text-red-700"
              }`}
            >
              {currentScore.review_issue_count} needs review
            </span>
          </div>
        </div>

        {/* 右侧：6 个维度得分细项 */}
        <div className="grid grid-cols-2 gap-x-6 gap-y-4 p-5 sm:grid-cols-3 lg:col-span-8">
          {DIMENSIONS.map(({ key, label }) => {
            const beforeDim: DimensionScore = beforeScore[key];
            const curDim: DimensionScore = currentScore[key];
            const pct = Math.min(100, Math.max(0, (curDim.score / curDim.max_score) * 100));
            const improved = afterScore !== null && curDim.score > beforeDim.score;

            return (
              <div key={key} className="flex flex-col justify-between">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-xs font-medium text-bench-muted">{label}</span>
                  <span className="font-mono text-xs font-semibold text-bench-ink tabular-nums">
                    {improved && (
                      <span className="mr-1 font-normal text-slate-400">
                        {beforeDim.score.toFixed(0)}→
                      </span>
                    )}
                    {curDim.score.toFixed(1)}
                    <span className="font-normal text-slate-400">/{curDim.max_score}</span>
                  </span>
                </div>

                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${barColor(
                      curDim.score,
                      curDim.max_score
                    )}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>

                <p
                  className="mt-1.5 truncate text-[11px] text-bench-subtle"
                  title={curDim.deductions.length ? curDim.deductions.join("; ") : "No deductions"}
                >
                  {curDim.deductions.length > 0 ? curDim.deductions[0] : "Pass"}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      {/* 底部：物理运动学与模仿学习策略可训练性诊断条 */}
      {activePolicy && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-bench-border bg-bench-bg/45 px-5 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold text-bench-ink">
              <Gauge className="h-3.5 w-3.5 text-bench-accent" />
              Policy readiness
            </span>
            <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-[11px] font-medium text-emerald-700 tabular-nums">
              {activePolicy.train_ready_count} Train-Ready
            </span>
            {activePolicy.needs_repair_count > 0 && (
              <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-800 tabular-nums">
                {activePolicy.needs_repair_count} Needs Repair
              </span>
            )}
            {activePolicy.high_risk_count > 0 && (
              <span className="rounded border border-red-200 bg-red-50 px-2 py-0.5 font-mono text-[11px] font-medium text-red-700 tabular-nums">
                {activePolicy.high_risk_count} High Risk
              </span>
            )}
            {detectedJointUnit && (
              <span className="rounded border border-bench-border bg-white px-2 py-0.5 font-mono text-[11px] text-bench-muted">
                auto-unit: <strong className="text-bench-ink">{detectedJointUnit}</strong>
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] text-bench-muted tabular-nums">
            <span>
              smoothness:{" "}
              <strong className="text-bench-ink">
                {activePolicy.avg_smoothness_score.toFixed(1)}/100
              </strong>
              {smoothDelta > 0.1 && (
                <span className="ml-1 rounded bg-emerald-50 px-1 py-0.5 text-[10px] font-semibold text-emerald-700">
                  +{smoothDelta.toFixed(1)}
                </span>
              )}
            </span>
            <span>
              peak vel:{" "}
              <strong
                className={
                  activePolicy.max_velocity_rad_s > 6.5 ? "text-red-700" : "text-bench-ink"
                }
              >
                {activePolicy.max_velocity_rad_s.toFixed(2)} rad/s
              </strong>
            </span>
            <span>
              tracking RMS:{" "}
              <strong className="text-bench-ink">
                {activePolicy.avg_tracking_rms_rad.toFixed(3)} rad
              </strong>
            </span>
          </div>
        </div>
      )}
    </section>
  );
};
