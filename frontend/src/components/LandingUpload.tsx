import React, { useEffect, useRef, useState } from "react";
import { FolderOpen, Upload, Play, ShieldCheck, FileCheck2, AlertCircle, FolderUp } from "lucide-react";

export interface UploadedFileEntry {
  file: File;
  relativePath: string;
}

interface LandingUploadProps {
  defaultSamplePath: string;
  sampleAvailable: boolean;
  publicMode: boolean;
  maxUploadMb: number;
  loading: boolean;
  error: string | null;
  onIngestFolder: (path: string) => void;
  onIngestZip: (file: File) => void;
  onIngestFiles: (entries: UploadedFileEntry[]) => void;
  onIngestSample: () => void;
}

// 递归读取浏览器拖入的文件夹条目（兼容 Chrome / Edge / Safari）
async function collectEntryFiles(
  entry: FileSystemEntry,
  prefix = ""
): Promise<UploadedFileEntry[]> {
  if (entry.isFile) {
    const fileEntry = entry as FileSystemFileEntry;
    const file = await new Promise<File>((resolve, reject) => fileEntry.file(resolve, reject));
    return [{ file, relativePath: prefix ? `${prefix}/${file.name}` : file.name }];
  }
  if (entry.isDirectory) {
    const dirEntry = entry as FileSystemDirectoryEntry;
    const reader = dirEntry.createReader();
    const allChildren: FileSystemEntry[] = [];
    while (true) {
      const batch = await new Promise<FileSystemEntry[]>((resolve, reject) =>
        reader.readEntries(resolve, reject)
      );
      if (batch.length === 0) break;
      allChildren.push(...batch);
    }
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    const results: UploadedFileEntry[] = [];
    for (const child of allChildren) {
      results.push(...(await collectEntryFiles(child, nextPrefix)));
    }
    return results;
  }
  return [];
}

export const LandingUpload: React.FC<LandingUploadProps> = ({
  defaultSamplePath,
  sampleAvailable,
  publicMode,
  maxUploadMb,
  loading,
  error,
  onIngestFolder,
  onIngestZip,
  onIngestFiles,
  onIngestSample,
}) => {
  const [folderPath, setFolderPath] = useState(defaultSamplePath);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (defaultSamplePath && !folderPath) {
      setFolderPath(defaultSamplePath);
    }
  }, [defaultSamplePath, folderPath]);

  const dispatchPickedFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (fileList.length === 1 && fileList[0].name.toLowerCase().endsWith(".zip")) {
      onIngestZip(fileList[0]);
      return;
    }
    const entries: UploadedFileEntry[] = Array.from(fileList).map((f) => {
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
      return { file: f, relativePath: rel };
    });
    onIngestFiles(entries);
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (loading) return;

    const items = Array.from(e.dataTransfer.items || []);
    const entriesWithWebkit = items
      .map((item) => (item as DataTransferItem & { webkitGetAsEntry?: () => FileSystemEntry | null }).webkitGetAsEntry?.())
      .filter((ent): ent is FileSystemEntry => Boolean(ent));

    if (entriesWithWebkit.length > 0) {
      const hasDir = entriesWithWebkit.some((ent) => ent.isDirectory);
      if (!hasDir && entriesWithWebkit.length === 1 && entriesWithWebkit[0].name.toLowerCase().endsWith(".zip")) {
        const file = e.dataTransfer.files?.[0];
        if (file) {
          onIngestZip(file);
          return;
        }
      }
      const collected: UploadedFileEntry[] = [];
      for (const ent of entriesWithWebkit) {
        collected.push(...(await collectEntryFiles(ent)));
      }
      if (collected.length > 0) {
        onIngestFiles(collected);
        return;
      }
    }

    dispatchPickedFiles(e.dataTransfer.files);
  };

  const handleFolderSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (folderPath.trim()) {
      onIngestFolder(folderPath.trim());
    }
  };

  return (
    <div className="mx-auto max-w-4xl px-6 py-12">
      <div className="mb-8">
        <h1 className="text-3xl font-semibold tracking-tight text-bench-ink">
          Clean, synchronize, and convert raw robotics recordings into canonical training data
        </h1>
        <p className="mt-2.5 max-w-2xl text-[15px] leading-relaxed text-bench-muted">
          Drop raw episode folders, loose CSV/MP4/HDF5/Parquet files, or a zip archive. RoboQA Studio
          automatically associates streams into a decoupled Universal Canonical IR, runs deterministic
          cleaning and clock alignment with human-gated anomaly review, and exports verified training
          datasets without modifying raw files.
        </p>
      </div>

      {sampleAvailable && (
        <div className="mb-6 flex flex-col items-start justify-between gap-4 rounded-lg border border-[#0D5BFF]/25 bg-[#0D5BFF]/[0.04] px-5 py-4 sm:flex-row sm:items-center">
          <div>
            <p className="text-sm font-semibold text-bench-ink">
              Try the built-in dirty robotics dataset (3 episodes)
            </p>
            <p className="mt-0.5 text-xs text-bench-muted">
              Includes messy filenames, +80ms clock drift, 2 NaNs, +9.85 rad action spike,
              duplicate/ms timestamps, idle margins, and missing robot_type.
            </p>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={onIngestSample}
            className="inline-flex shrink-0 items-center gap-2 rounded-md bg-bench-accent px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-bench-accentHover disabled:opacity-50"
          >
            <Play className="h-4 w-4 fill-current" />
            {loading ? "Inspecting..." : "Load sample dataset"}
          </button>
        </div>
      )}

      {error && (
        <div className="mb-6 flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{error}</span>
        </div>
      )}

      <div className={`grid grid-cols-1 gap-5 ${publicMode ? "" : "md:grid-cols-2"}`}>
        {/* 左侧：支持拖拽文件夹 / 批量多文件 / .zip */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col justify-between rounded-lg border-2 border-dashed bg-bench-surface p-6 transition-colors ${
            dragging
              ? "border-bench-accent bg-[#0D5BFF]/[0.03]"
              : "border-bench-border hover:border-slate-400"
          }`}
        >
          <div>
            <div className="mb-4 inline-flex h-10 w-10 items-center justify-center rounded-md border border-bench-border bg-bench-bg text-bench-ink">
              <Upload className="h-5 w-5" />
            </div>
            <h2 className="text-base font-semibold text-bench-ink">
              Drag & drop folder, files, or zip
            </h2>
            <p className="mt-1 text-sm text-bench-muted">
              Drop an entire episode directory, loose CSV/MP4/HDF5/Parquet/JSONL files, or a{" "}
              <span className="font-mono text-xs text-bench-ink">.zip</span> archive — no pre-packaging required.
            </p>
          </div>

          <div className="mt-6 flex flex-wrap items-center justify-between gap-2 border-t border-bench-border pt-3 text-xs text-bench-subtle">
            <span>Isolated sandbox · max {maxUploadMb} MB</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={loading}
                onClick={() => folderInputRef.current?.click()}
                className="inline-flex items-center gap-1 rounded border border-bench-border bg-bench-bg px-2.5 py-1 font-medium text-bench-ink hover:border-slate-400"
              >
                <FolderUp className="h-3.5 w-3.5" />
                Select folder
              </button>
              <button
                type="button"
                disabled={loading}
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1 rounded border border-bench-accent/30 bg-[#0D5BFF]/[0.06] px-2.5 py-1 font-medium text-bench-accent hover:bg-[#0D5BFF]/10"
              >
                Browse files / zip
              </button>
            </div>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".zip,.mp4,.mov,.avi,.mkv,.csv,.json,.jsonl,.parquet,.hdf5,.h5,.npz,.png,.jpg,.jpeg"
            onChange={(e) => {
              dispatchPickedFiles(e.target.files);
              e.target.value = "";
            }}
            className="hidden"
          />
          <input
            ref={folderInputRef}
            type="file"
            multiple
            // @ts-expect-error webkitdirectory is supported in Chromium/WebKit/Firefox
            webkitdirectory=""
            onChange={(e) => {
              dispatchPickedFiles(e.target.files);
              e.target.value = "";
            }}
            className="hidden"
          />
        </div>

        {/* 右侧：本地模式显示目录路径输入框；公网托管模式隐藏 */}
        {!publicMode && (
          <form
            onSubmit={handleFolderSubmit}
            className="flex flex-col justify-between rounded-lg border border-bench-border bg-bench-surface p-6"
          >
            <div>
              <div className="mb-4 inline-flex h-10 w-10 items-center justify-center rounded-md border border-bench-border bg-bench-bg text-bench-ink">
                <FolderOpen className="h-5 w-5" />
              </div>
              <h2 className="text-base font-semibold text-bench-ink">Open local folder path</h2>
              <p className="mt-1 text-sm text-bench-muted">
                Point directly to a large local disk directory without copying. Read-only ingest
                computes SHA256 hashes for every file.
              </p>
              <label htmlFor="folder-path-input" className="mt-4 block text-xs font-medium text-bench-muted">
                Absolute folder path
              </label>
              <input
                id="folder-path-input"
                type="text"
                value={folderPath}
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="C:\path\to\raw_robotics_dataset"
                className="mt-1.5 w-full rounded-md border border-bench-border bg-bench-bg px-3 py-2 font-mono text-xs text-bench-ink placeholder:text-slate-400 focus:border-bench-accent focus:bg-white"
              />
            </div>
            <div className="mt-5 flex justify-end">
              <button
                type="submit"
                disabled={loading || !folderPath.trim()}
                className="rounded-md border border-bench-ink bg-bench-ink px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-slate-800 disabled:opacity-50"
              >
                {loading ? "Inspecting..." : "Inspect folder"}
              </button>
            </div>
          </form>
        )}
      </div>

      {/* 支持的输入格式与工程原则说明 */}
      <div className="mt-6 rounded-lg border border-bench-border bg-bench-surface px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-bench-ink">Auto-detected input formats:</span>
          {[
            "MP4/MOV + CSV (standard or flexible)",
            "Single combined CSV",
            "LeRobot v2/v3 Parquet",
            "ALOHA / Robomimic HDF5",
            "JSON / JSONL / NPZ",
            "PNG/JPG image sequences",
          ].map((fmt) => (
            <span
              key={fmt}
              className="rounded border border-bench-border bg-bench-bg px-2 py-0.5 font-mono text-[11px] text-bench-muted"
            >
              {fmt}
            </span>
          ))}
        </div>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 border-t border-bench-border pt-6 text-xs text-bench-muted sm:grid-cols-2">
        <div className="flex items-start gap-2.5">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <p>
            <span className="font-semibold text-bench-ink">Algorithmic cleaning, human-gated.</span>{" "}
            Deterministic sync and safe repairs run automatically; spikes, NaNs, and missing metadata
            always require explicit approval.
          </p>
        </div>
        <div className="flex items-start gap-2.5">
          <FileCheck2 className="mt-0.5 h-4 w-4 shrink-0 text-bench-accent" />
          <p>
            <span className="font-semibold text-bench-ink">Canonical IR & verified outputs.</span>{" "}
            Raw files stay untouched; every export is round-trip verified and logged in{" "}
            <span className="font-mono text-[11px] text-bench-ink">processing_manifest.json</span>.
          </p>
        </div>
      </div>
    </div>
  );
};
