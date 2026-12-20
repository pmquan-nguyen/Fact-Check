import type { HistoryItem, Result, Stage } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "";

export type VerifyInput = { hypothesis: string; language: "auto" | "vi" | "en"; max_sources: number; explain_with_llm: boolean; deep: boolean };
export type Handlers = {
  onStage: (s: Stage) => void;
  onSource: (s: { url: string; title: string }) => void;
  onResult: (r: Result) => void;
  onError: (e: { code: string; message: string }) => void;
};

/** POST /api/verify and read its Server-Sent Events (EventSource only does GET). */
export async function verify(input: VerifyInput, h: Handlers, signal?: AbortSignal) {
  let res: Response;
  try {
    res = await fetch(`${API}/api/verify`, {
      method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(input), signal,
    });
  } catch {
    h.onError({ code: "backend_unreachable", message: "Cannot reach the backend. Is ./run.sh running?" });
    return;
  }
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => null);
    const msg = body?.detail?.[0]?.msg ?? `HTTP ${res.status}`;
    h.onError({ code: "bad_request", message: msg });
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let i: number;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (!data.length) continue;
      const payload = JSON.parse(data.join("\n"));
      if (event === "stage") h.onStage(payload.stage);
      else if (event === "source_found") h.onSource(payload);
      else if (event === "result") h.onResult(payload);
      else if (event === "error") h.onError(payload);
    }
  }
}

export async function getCheck(id: string): Promise<Result> {
  const r = await fetch(`${API}/api/history/${encodeURIComponent(id)}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function listHistory(): Promise<HistoryItem[]> {
  const r = await fetch(`${API}/api/history?limit=100`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()).items;
}

export async function sendFeedback(check_id: string, agree: boolean, note?: string) {
  const r = await fetch(`${API}/api/feedback`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ check_id, agree, note: note || null }),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
}

export async function health() {
  const r = await fetch(`${API}/api/health`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
