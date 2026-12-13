import React, { useState } from "react";
import {
  CheckCircle2,
  Copy,
  Download,
  FileJson,
  FolderOutput,
  History,
  Loader2,
  Lock,
  RotateCcw,
  ShieldCheck,
  AlertCircle,
} from "lucide-react";
import type { ExportResponse, OperationRecord } from "../types/api";

interface ExportPanelProps {
  hasProcessed: boolean;
  publicMode: boolean;
  remainingReviewCount: number;
  exporting: boolean;
  exportError: string | null;
  exportResult: ExportResponse | null;
  operations: OperationRecord[];
  onExport: (params: {
    output_dir?: string;
    export_lerobot_v3: boolean;
    export_raw_cleaned: boolean;
  }) => void;
  onReloadSample?: () => void;
}

export const ExportPanel: React.FC<ExportPanelProps> = ({
  hasProcessed,
  publicMode,
  remainingReviewCount,
  exporting,
  exportError,
  exportResult,
  operations,
  onExport,
  onReloadSample,
}) => {
  const [lerobotV3, setLerobotV3] = useState(true);
  const [rawCleaned, setRawCleaned] = useState(true);
  const [outputDir, setOutputDir] = useState("");
  const [showManifest, setShowManifest] = useState(false);
  const [showAuditLog, setShowAuditLog] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onExport({
      output_dir: outputDir.trim() || undefined,
      export_lerobot_v3: lerobotV3,
      export_raw_cleaned: rawCleaned,
    });
  };

  const handleCopyPath = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <section className="rounded-lg border border-bench-border bg-bench-surface p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-bench-border pb-3">
        <div>
          <h2 className="text-sm font-semibold text-bench-ink">Non-destructive export & audit manifest</h2>
          <p className="mt-0.5 text-xs text-bench-muted">
            Writes clean outputs to a brand-new folder and records all decisions & SHA256 hashes in{" "}
            <span className="font-mono text-[11px] text-bench-ink">processing_manifest.json</span>.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {operations.length > 0 && (
            <button
              type="button"
              onClick={() => setShowAuditLog((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded border border-bench-border bg-bench-bg px-2.5 py-1 text-xs font-medium text-bench-muted hover:border-slate-300 hover:text-bench-ink"
            >
              <History className="h-3.5 w-3.5" />
              {showAuditLog ? "Hide audit log" : `Audit log (${operations.length} ops)`}
            </button>
          )}
          {!hasProcessed && (
            <span className="rounded border border-blue-200 bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-800">
              Clicking export runs safe sync first (unapproved anomalies stay untouched)
            </span>
          )}
        </div>
      </div>

      {showAuditLog && operations.length > 0 && (
        <div className="mt-3 max-h-48 overflow-y-auto rounded-md border border-bench-border bg-bench-bg p-3">
          <div className="space-y-1.5 font-mono text-[11px]">
            {operations.map((op, idx) => (
              <div key={`${op.timestamp_utc}-${idx}`} className="flex flex-wrap items-baseline gap-2 text-bench-muted">
                <span className="rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-bench-ink border border-bench-border">
                  {op.stage}
                </span>
                {op.episode_id && <span className="text-bench-accent">{op.episode_id}</span>}
                <span className="font-semibold text-bench-ink">{op.operation}</span>
                <span className="truncate text-bench-subtle">{JSON.stringify(op.details)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <form onSubmit={handleSubmit} className="mt-4 space-y-4">
        {/* 导出格式选择（仅实现 LeRobot v3 与 Raw Cleaned；RLDS / HDF5 置灰标 Coming soon） */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label
            className={`flex cursor-pointer items-start gap-2.5 rounded-md border p-3 transition-colors ${
              lerobotV3
                ? "border-bench-accent bg-[#0D5BFF]/[0.03]"
                : "border-bench-border bg-white hover:border-slate-300"
            }`}
          >
            <input
              type="checkbox"
              checked={lerobotV3}
              onChange={(e) => setLerobotV3(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded accent-[#0D5BFF]"
            />
            <div>
              <div className="text-xs font-semibold text-bench-ink">LeRobot v3</div>
              <div className="mt-0.5 text-[11px] text-bench-subtle">
                Parquet + H.264 MP4 + meta/info.json, stats.json, tasks.parquet
              </div>
            </div>
          </label>

          <label
            className={`flex cursor-pointer items-start gap-2.5 rounded-md border p-3 transition-colors ${
              rawCleaned
                ? "border-bench-accent bg-[#0D5BFF]/[0.03]"
                : "border-bench-border bg-white hover:border-slate-300"
            }`}
          >
            <input
              type="checkbox"
              checked={rawCleaned}
              onChange={(e) => setRawCleaned(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded accent-[#0D5BFF]"
            />
            <div>
              <div className="text-xs font-semibold text-bench-ink">Raw Cleaned</div>
              <div className="mt-0.5 text-[11px] text-bench-subtle">
                Canonical MP4 + synced/trimmed CSV + patched metadata.json
              </div>
            </div>
          </label>

          <div className="flex cursor-not-allowed items-start gap-2.5 rounded-md border border-dashed border-bench-border bg-bench-bg/70 p-3 opacity-65">
            <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-semibold text-slate-500">RLDS</span>
                <span className="rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                  Coming soon
                </span>
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                TFRecord episode builder (Post-MVP)
              </div>
            </div>
          </div>

          <div className="flex cursor-not-allowed items-start gap-2.5 rounded-md border border-dashed border-bench-border bg-bench-bg/70 p-3 opacity-65">
            <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-semibold text-slate-500">HDF5</span>
                <span className="rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                  Coming soon
                </span>
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                ACT / Robomimic HDF5 exporter (Post-MVP)
              </div>
            </div>
          </div>
        </div>

        {/* 输出目录与导出按钮 */}
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          {!publicMode && (
            <div className="flex-1">
              <label htmlFor="export-dir-input" className="block text-xs font-medium text-bench-muted">
                Output directory (optional — leave blank to auto-create under local{" "}
                <span className="font-mono text-[11px]">exports/</span>)
              </label>
              <div className="relative mt-1">
                <FolderOutput className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  id="export-dir-input"
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder="Auto: ./exports/<dataset>_<timestamp>"
                  className="w-full rounded-md border border-bench-border bg-bench-bg py-2 pl-9 pr-3 font-mono text-xs text-bench-ink placeholder:text-slate-400 focus:border-bench-accent focus:bg-white"
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={exporting || (!lerobotV3 && !rawCleaned)}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-md bg-bench-accent px-5 py-2 text-sm font-medium text-white transition-colors hover:bg-bench-accentHover disabled:cursor-not-allowed disabled:opacity-45"
          >
            {exporting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            {exporting
              ? "Syncing, compiling & verifying..."
              : hasProcessed
              ? "Export dataset & manifest"
              : "Sync & Export dataset"}
          </button>
        </div>

        {remainingReviewCount > 0 && (
          <p className="text-xs text-amber-700">
            Note: {remainingReviewCount} human-review item(s) are still unapproved and will remain
            unaltered in the exported files until approved above.
          </p>
        )}

        {exportError && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
              <span>
                {exportError.includes("Session not found")
                  ? "Session expired (the server may have restarted or gone idle). Reload your dataset to continue."
                  : exportError}
              </span>
            </div>
            {exportError.includes("Session not found") && onReloadSample && (
              <button
                type="button"
                onClick={onReloadSample}
                className="inline-flex items-center gap-1 rounded border border-red-300 bg-white px-2.5 py-1 font-medium text-red-800 hover:bg-red-50"
              >
                <RotateCcw className="h-3 w-3" />
                Reload sample
              </button>
            )}
          </div>
        )}
      </form>

      {/* 导出成功回执与 Manifest 预览 */}
      {exportResult && (
        <div className="mt-5 rounded-md border border-emerald-200 bg-emerald-50/50 p-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <div>
                <h3 className="text-xs font-semibold text-emerald-900">
                  Export complete — {exportResult.total_exported_frames} synchronized frames compiled
                </h3>
                <div className="mt-1 flex flex-wrap items-center gap-2">
                  <code className="rounded bg-white px-2 py-0.5 font-mono text-[11px] text-bench-ink border border-emerald-200">
                    {exportResult.output_dir}
                  </code>
                  <button
                    type="button"
                    onClick={() => handleCopyPath(exportResult.output_dir)}
                    className="inline-flex items-center gap-1 rounded border border-emerald-300 bg-white px-2 py-0.5 text-[11px] font-medium text-emerald-800 hover:bg-emerald-50"
                  >
                    <Copy className="h-3 w-3" />
                    {copied ? "Copied" : "Copy path"}
                  </button>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {exportResult.download_url && (
                <a
                  href={exportResult.download_url}
                  download
                  className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-800"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download .zip
                </a>
              )}
              <button
                type="button"
                onClick={() => setShowManifest((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded border border-emerald-300 bg-white px-2.5 py-1 text-xs font-medium text-emerald-900 hover:bg-emerald-50"
              >
                <FileJson className="h-3.5 w-3.5" />
                {showManifest ? "Hide manifest JSON" : "View processing_manifest.json"}
              </button>
            </div>
          </div>

          {exportResult.export_verification && (
            <div
              className={`mt-3 flex flex-wrap items-center gap-2 rounded border px-3 py-2 text-xs ${
                exportResult.export_verification.passed
                  ? "border-emerald-300 bg-emerald-100/60 text-emerald-900"
                  : "border-red-300 bg-red-100/60 text-red-900"
              }`}
            >
              <ShieldCheck className="h-4 w-4 shrink-0" />
              <span className="font-semibold">
                {exportResult.export_verification.passed
                  ? "Post-export round-trip validation passed:"
                  : "Post-export validation warning:"}
              </span>
              <span className="font-mono text-[11px]">
                {exportResult.export_verification.checks.join(" · ")}
              </span>
            </div>
          )}

          <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div className="rounded border border-emerald-200/80 bg-white px-3 py-2">
              <div className="text-[11px] text-bench-subtle">Formats</div>
              <div className="mt-0.5 font-mono font-semibold text-bench-ink">
                {exportResult.export_formats.join(", ")}
              </div>
            </div>
            <div className="rounded border border-emerald-200/80 bg-white px-3 py-2">
              <div className="text-[11px] text-bench-subtle">Score transition</div>
              <div className="mt-0.5 font-mono font-semibold text-bench-ink tabular-nums">
                {exportResult.before_score.total.toFixed(1)} → {exportResult.after_score.total.toFixed(1)}
              </div>
            </div>
            <div className="rounded border border-emerald-200/80 bg-white px-3 py-2">
              <div className="text-[11px] text-bench-subtle">SHA256 hashed files</div>
              <div className="mt-0.5 font-mono font-semibold text-bench-ink tabular-nums">
                {exportResult.input_file_count} in / {exportResult.output_file_count} out
              </div>
            </div>
            <div className="rounded border border-emerald-200/80 bg-white px-3 py-2">
              <div className="text-[11px] text-bench-subtle">Video encoder</div>
              <div className="mt-0.5 font-mono font-semibold text-bench-ink">
                {exportResult.video_encoder_backend}
              </div>
            </div>
          </div>

          <div className="mt-3">
            <div className="text-[11px] font-medium text-emerald-900">Generated files:</div>
            <div className="mt-1 flex flex-wrap gap-1.5">
              {exportResult.output_files.map((rel) => (
                <span
                  key={rel}
                  className="rounded border border-emerald-200 bg-white px-2 py-0.5 font-mono text-[11px] text-bench-muted"
                >
                  {rel}
                </span>
              ))}
            </div>
          </div>

          {showManifest && (
            <pre className="mt-3 max-h-72 overflow-auto rounded-md border border-slate-200 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
              {JSON.stringify(exportResult.manifest, null, 2)}
            </pre>
          )}
        </div>
      )}
    </section>
  );
};
