import type {
  ExportResponse,
  HealthResponse,
  IngestResponse,
  PreviewResponse,
  ProcessResponse,
  ReviewDecision,
} from "../types/api";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestFolder(folderPath: string): Promise<IngestResponse> {
  const res = await fetch("/api/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder_path: folderPath }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestSample(): Promise<IngestResponse> {
  const res = await fetch("/api/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ use_sample: true }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestZip(file: File): Promise<IngestResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/ingest", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestFiles(
  entries: Array<{ file: File; relativePath: string }>
): Promise<IngestResponse> {
  const form = new FormData();
  for (const { file, relativePath } of entries) {
    form.append("files", file, file.name);
    form.append("relative_paths", relativePath || file.name);
  }
  const res = await fetch("/api/ingest", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function processDataset(params: {
  session_id: string;
  apply_safe_fixes: boolean;
  trim_idle_frames: boolean;
  review_decisions: ReviewDecision[];
  excluded_episode_ids?: string[];
}): Promise<ProcessResponse> {
  const res = await fetch("/api/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchPreview(
  sessionId: string,
  episodeId: string,
  mode: "auto" | "raw" | "processed" = "auto",
  camera?: string | null
): Promise<PreviewResponse> {
  const camParam = camera ? `&camera=${encodeURIComponent(camera)}` : "";
  const res = await fetch(
    `/api/preview/${encodeURIComponent(sessionId)}/${encodeURIComponent(episodeId)}?mode=${mode}${camParam}`
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function exportDatasetApi(params: {
  session_id: string;
  output_dir?: string;
  export_lerobot_v3: boolean;
  export_raw_cleaned: boolean;
}): Promise<ExportResponse> {
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
