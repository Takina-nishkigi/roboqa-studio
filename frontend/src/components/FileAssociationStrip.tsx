import React, { useState } from "react";
import { ChevronDown, ChevronRight, Layers } from "lucide-react";
import type { DatasetSummary, FileAssociationEntry } from "../types/api";

interface FileAssociationStripProps {
  dataset: DatasetSummary;
}

function confBadge(conf: FileAssociationEntry["confidence"]): string {
  if (conf === "High") return "bg-emerald-50 text-emerald-700 border-emerald-200";
  if (conf === "Medium") return "bg-amber-50 text-amber-800 border-amber-200";
  return "bg-red-50 text-red-700 border-red-200";
}

export const FileAssociationStrip: React.FC<FileAssociationStripProps> = ({ dataset }) => {
  const [expanded, setExpanded] = useState(false);
  const typeEntries = Object.entries(dataset.file_type_counts || {}).sort((a, b) => b[1] - a[1]);

  return (
    <section className="rounded-lg border border-bench-border bg-white">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-left text-xs hover:bg-bench-bg/50"
      >
        <div className="flex flex-wrap items-center gap-2.5">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-bench-subtle" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-bench-subtle" />
          )}
          <Layers className="h-3.5 w-3.5 text-bench-accent" />
          <span className="font-semibold text-bench-ink">
            Canonical IR & File Association
          </span>
          <span className="rounded border border-bench-border bg-bench-bg px-2 py-0.5 font-mono text-[11px] text-bench-ink">
            {dataset.detected_format || "folder_csv"}
          </span>
          <span className="text-bench-muted">
            {dataset.episode_count} episodes · {dataset.hashed_input_files} hashed files
          </span>
          {typeEntries.map(([ext, cnt]) => (
            <span
              key={ext}
              className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase text-bench-muted"
            >
              {cnt} {ext}
            </span>
          ))}
        </div>
        <span className="text-[11px] font-medium text-bench-accent">
          {expanded ? "Hide mapping" : "View stream matching"}
        </span>
      </button>

      {expanded && (
        <div className="border-t border-bench-border px-4 py-3">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-bench-border text-[11px] text-bench-subtle">
                  <th className="pb-2 pr-4 font-medium">Episode</th>
                  <th className="pb-2 pr-4 font-medium">Primary Video</th>
                  <th className="pb-2 pr-4 font-medium">State Stream</th>
                  <th className="pb-2 pr-4 font-medium">Action Stream</th>
                  <th className="pb-2 font-medium">Metadata</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-bench-border/70">
                {dataset.episodes.map((ep) => {
                  const fa = ep.file_associations;
                  if (!fa) return null;
                  return (
                    <tr key={ep.episode_id} className={ep.removed_by_user ? "opacity-50" : ""}>
                      <td className="py-2 pr-4 font-mono font-medium text-bench-ink">
                        {ep.episode_id}
                      </td>
                      {(["video", "state", "action", "metadata"] as const).map((slot) => {
                        const item = fa[slot];
                        return (
                          <td key={slot} className="py-2 pr-4">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono text-[11px] text-bench-ink">
                                {item.source || "—"}
                              </span>
                              <span
                                className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${confBadge(
                                  item.confidence
                                )}`}
                              >
                                {item.confidence}
                              </span>
                            </div>
                            <div className="text-[10px] text-bench-subtle">{item.detail}</div>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
};
