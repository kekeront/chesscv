import type { DoneEvent, JobCreated, JobStatus, PositionUpdate } from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8001";

export async function uploadVideo(file: File): Promise<JobCreated> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`Upload failed (${res.status}): ${text}`);
  }
  return (await res.json()) as JobCreated;
}

export async function fetchJob(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE}/jobs/${jobId}`);
  if (!res.ok) throw new Error(`Job ${jobId} fetch failed: ${res.status}`);
  return (await res.json()) as JobStatus;
}

export function pgnUrl(jobId: string): string {
  return `${API_BASE}/games/${jobId}/pgn`;
}

export function previewUrl(jobId: string): string {
  return `${API_BASE}/jobs/${jobId}/preview`;
}

export async function setCorners(
  jobId: string,
  corners: Array<[number, number]>,
): Promise<void> {
  const res = await fetch(`${API_BASE}/jobs/${jobId}/corners`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ corners }),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`Set corners failed (${res.status}): ${text}`);
  }
}

export interface PositionStreamHandlers {
  onPosition: (update: PositionUpdate) => void;
  onDone: (event: DoneEvent) => void;
  onError?: (error: Event) => void;
}

export function subscribePositions(
  jobId: string,
  handlers: PositionStreamHandlers
): () => void {
  const url = `${API_BASE}/stream/${jobId}`;
  const es = new EventSource(url);

  es.addEventListener("position", (e) => {
    try {
      const data = JSON.parse((e as MessageEvent).data) as PositionUpdate;
      handlers.onPosition(data);
    } catch (err) {
      console.error("Failed to parse position event", err);
    }
  });

  es.addEventListener("done", (e) => {
    try {
      const data = JSON.parse((e as MessageEvent).data) as DoneEvent;
      handlers.onDone(data);
    } catch (err) {
      console.error("Failed to parse done event", err);
    } finally {
      es.close();
    }
  });

  es.onerror = (event) => {
    handlers.onError?.(event);
  };

  return () => es.close();
}
