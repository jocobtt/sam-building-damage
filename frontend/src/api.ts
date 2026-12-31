import type { Analysis, Box, CompareResult, DamageView, EditState, GradeAnswer, Info, MaskAnswer, Side } from "./types";

/** An answer the server refused, with its own explanation (FastAPI's `detail`). */
export class ApiError extends Error {}

export function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function failure(response: Response): Promise<string> {
  try {
    const body = await response.json();
    const detail = body?.detail;
    if (typeof detail === "string") return detail;
    if (detail !== undefined) return JSON.stringify(detail);
  } catch {
    // not JSON: fall through to the status text
  }
  return response.statusText || `request failed (${response.status})`;
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init);
  if (!response.ok) throw new ApiError(await failure(response));
  return response;
}

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  return (await request(url, init)).json() as Promise<T>;
}

function post(body?: unknown): RequestInit {
  return body === undefined
    ? { method: "POST" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export const api = {
  info: () => json<Info>("/api/info"),

  analyzeFile: (file: Blob) =>
    json<Analysis>("/api/analyze", { method: "POST", body: file, headers: { "Content-Type": file.type || "application/octet-stream" } }),
  analyzeSample: (index: number) => json<Analysis>(`/api/samples/${index}/analyze`, { method: "POST" }),
  analyzePair: (index: number, side: Side) => json<Analysis>(`/api/pairs/${index}/${side}/analyze`, { method: "POST" }),

  sampleUrl: (index: number) => `/api/samples/${index}.png`,
  pairUrl: (index: number, side: Side) => `/api/pairs/${index}/${side}.png`,

  async mask(id: string, threshold: number): Promise<MaskAnswer> {
    const response = await request(`/api/analyze/${id}/mask.png?threshold=${threshold.toFixed(2)}`);
    const coverage = response.headers.get("X-Coverage");
    const count = response.headers.get("X-Count");
    return {
      blob: await response.blob(),
      coverage: coverage === null ? null : parseFloat(coverage),
      count: count === null ? null : parseInt(count, 10),
    };
  },
  binaryMaskUrl: (id: string, threshold: number) => `/api/analyze/${id}/mask.png?threshold=${threshold.toFixed(2)}&style=binary`,
  geojsonUrl: (id: string, threshold: number) => `/api/analyze/${id}/buildings.geojson?threshold=${threshold.toFixed(2)}`,

  reject: (id: string, threshold: number, x: number, y: number) => json<EditState>(`/api/analyze/${id}/reject`, post({ threshold, x, y })),
  add: (id: string, threshold: number, box: Box) => json<EditState>(`/api/analyze/${id}/add`, post({ threshold, box })),
  undo: (id: string, threshold: number) => json<EditState>(`/api/analyze/${id}/undo`, post({ threshold })),
  review: (id: string, threshold: number) => json<EditState>(`/api/analyze/${id}/review`, post({ threshold })),

  compare: (before: string, after: string, threshold: number) => json<CompareResult>("/api/compare", post({ before, after, threshold })),
  relabel: (id: string, x: number, y: number, level: number) => json<GradeAnswer>(`/api/compare/${id}/relabel`, post({ x, y, level })),
  undoGrade: (id: string) => json<GradeAnswer>(`/api/compare/${id}/undo`, post()),
  reviewGrades: (id: string) => json<GradeAnswer>(`/api/compare/${id}/review`, post()),
  overlayUrl(id: string, view: DamageView, onlyDamaged: boolean, version = 0): string {
    const query = [view === "structural" ? "view=structural" : "", onlyDamaged ? "minimum=1" : "", version ? `v=${version}` : ""].filter(Boolean).join("&");
    return `/api/compare/${id}/overlay.png${query ? "?" + query : ""}`;
  },
  /** The after image as it was graded: moved to line up with the before image. */
  alignedAfterUrl: (id: string) => `/api/compare/${id}/after.png`,
  compareGeojsonUrl: (id: string) => `/api/compare/${id}/buildings.geojson`,
};
