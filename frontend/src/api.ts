// Thin client for the local API (same origin, 127.0.0.1 only).
import type { CameraState } from "./camera";

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly stale = false) { super(message); }
}

async function call<T>(method: string, url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const init: RequestInit = { method, signal };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) { init.body = JSON.stringify(body); init.headers = { "Content-Type": "application/json" }; }
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status}`;
    let stale = false;
    try { const j = await r.json(); msg = j.error || (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)); stale = !!j.stale; } catch { /* non-JSON */ }
    throw new ApiError(msg, r.status, stale);
  }
  return (r.headers.get("content-type") || "").includes("application/json") ? r.json() : (r as any);
}

export interface ModelInfo { role: string; state: string; id: string | null; name: string | null; variant: string | null;
  precision: string | null; runtime: string | null; bytes: number | null; licence: string | null; load_ms: number | null; error: string | null }
export interface Health { ok: boolean; status: string; models: ModelInfo[]; bind: string }
export interface SessionInfo { session: string; name: string; working_size: [number, number]; metadata: any; diagonal_fov_deg: number; fov_source: string }
export interface SceneInfo { version: number; params: any; mesh: { vertices: number; triangles: number; rejected_triangles: number; grid: [number, number] };
  build_ms: number; intrinsics: { fx: number; fy: number; cx: number; cy: number; width: number; height: number; diagonal_fov_deg: number; fov_source: string; horizontal_fov_deg: number };
  z_range: [number, number]; histogram: number[]; identity_check: { mae: number; psnr_db: number | null; ssim: number; valid_fraction: number; size: [number, number]; render_ms: number } }
export interface DepthInfo { model: string; model_name: string; runtime: string; precision: string; model_input: [number, number]; inference_ms: number; total_ms: number }
export interface ViewStats { coverage: number; invalid_fraction: number; disoccluded_fraction: number; out_of_frame_fraction: number; small_gap_fraction: number;
  seam_fraction: number; synthesis_level: "LOW" | "MODERATE" | "HIGH"; render_ms: number; mask_ms: number; size: [number, number]; identity: boolean;
  quick_repair?: { ms: number; work_size: [number, number]; method: string }; identity_metrics?: { mae: number; psnr_db: number | null; ssim: number } }
export interface AiStats { model?: string; model_name?: string; crops: { box: number[]; model_input: number[]; scale: number; inference_ms: number }[];
  inference_ms: number; total_ms: number; effective_scale_min?: number; preserved_valid_pixels?: boolean; skipped?: string; cached?: boolean }
export interface RenderResp { view_id: string; camera_key: string; stats: ViewStats; ai: AiStats | null }

export interface V3ModelInfo { name: string; license: string; revision: string; repo: string; bytes: number; location: string; verified: boolean; files: number }
export interface V3Preset { label: string; mask_mode: string; model: string; steps: number; candidates: number; crop: string; init?: string; strength?: number;
  measured: { typical_s?: number; peak_gb?: number; heldout_db?: number; note?: string } | null }
export interface V3Status { available: boolean; environment: { python: string; present: boolean }; models: Record<string, V3ModelInfo>;
  worker: string; worker_info: any; active_job: V3Job | null; presets: Record<string, V3Preset> & { _default_prompt: any; _default_negative: any };
  memory: { phys_footprint?: number; swap_used: number | null; pressure_level: number; pressure: string }; total_memory_gb: number; removal: string }
export interface V3MaskStats { view_id: string; scene_version: number; mode: string; outpaint: string; strict_fraction: number; added_fraction: number;
  eligible_fraction: number; protected_fraction: number; out_of_frame_fraction: number; crop: number[] | null; cropped_away_fraction: number;
  frame_size: [number, number]; eligible_pixels: number; mask_sha?: string; edit?: string | null; manual_repair_pixels?: number;
  manual_protect_pixels?: number; protect_ignored_pixels?: number }
export interface ReliabilityStats { view_id: string; evidence: string;
  layers: Record<string, { fraction: number; pixels: number; outside_strict_mask: number }> }
export interface V3Candidate { seed: number; generation_ms: number; seam_error: number; seam_error_unrefined: number | null; model_colour_drift: number | null; preserved: boolean }
export interface V3Result { candidates: V3Candidate[]; selected: number; selection_rule: string; crops: { box: number[]; model_input: number[]; scale: number; ms: number }[];
  load_ms: number; prompt_ms: number; total_ms: number; steps_per_crop: number; model_label: string; device: string; dtype: string; elapsed_s: number;
  memory: { phys_footprint?: number; lifetime_max_phys_footprint?: number; job_max_phys_footprint?: number | null; swap_used: number | null; pressure_level: number }; max_pressure_level: number }
export interface V3Job { id: string; session_id: string; view_id: string; scene_version: number; camera: any; mode: string; outpaint: string; preset: string;
  settings: any; mask_stats: V3MaskStats; crop: number[] | null; created: number; state: string; phase: string; step: number; total_steps: number;
  started: number | null; finished: number | null; error_kind: string | null; error: string | null; result: V3Result | null; elapsed_s: number;
  stale: boolean; stale_reason: string | null; max_pressure: number; mask_sha: string; edit: string | null; effective_steps: number; reused: number; input_key: string }
export interface CompareVersion { coverage: number; mesh_ms: number; render_ms: number; mask_ms: number; repair_ms: number; repair_inference_ms: number;
  repair_crops: number; repair_model: string | null; preserved: boolean; params: any }
export interface CompareResp { id: string; session_id: string; scene_version: number; camera: any; camera_note: string; versions: Record<string, CompareVersion> }

export const api = {
  health: () => call<Health>("GET", "/api/health"),
  system: () => call<any>("GET", "/api/system"),
  models: () => call<any>("GET", "/api/models"),
  gallery: () => call<{ items: any[] }>("GET", "/api/gallery"),
  upload: (f: File) => { const fd = new FormData(); fd.append("file", f); return call<SessionInfo>("POST", "/api/sessions", fd); },
  fromGallery: (id: string) => call<SessionInfo>("POST", `/api/sessions/gallery/${encodeURIComponent(id)}`),
  depth: (sid: string) => call<{ depth: DepthInfo; scene: SceneInfo }>("POST", `/api/sessions/${sid}/depth`),
  scene: (sid: string, params: any) => call<{ scene: SceneInfo }>("POST", `/api/sessions/${sid}/scene`, params),
  mesh: async (sid: string) => (await fetch(`/api/sessions/${sid}/mesh.bin`, { cache: "no-store" })).arrayBuffer(),
  render: (sid: string, camera: CameraState, signal?: AbortSignal, long_side = 1024, expand_px = 2) =>
    call<RenderResp>("POST", `/api/sessions/${sid}/render`, { camera, long_side, expand_px }, signal),
  inpaint: (sid: string, vid: string, signal?: AbortSignal) => call<{ view_id: string; ai: AiStats }>("POST", `/api/sessions/${sid}/views/${vid}/inpaint`, undefined, signal),
  clear: () => call<any>("DELETE", "/api/sessions"),
  v3Status: () => call<V3Status>("GET", "/api/v3/status"),
  v3Mask: (sid: string, vid: string, mode: string, outpaint: string, edit: string | null = null) =>
    call<V3MaskStats>("POST", `/api/sessions/${sid}/views/${vid}/v3/mask`, { mode, outpaint, edit }),
  v3PutEdits: async (sid: string, vid: string, png: Blob) => {
    const r = await fetch(`/api/sessions/${sid}/views/${vid}/v3/edits`, { method: "PUT", headers: { "Content-Type": "image/png" }, body: png });
    if (!r.ok) { let m = `${r.status}`; try { const j = await r.json(); m = j.detail || j.error; } catch { /* */ } throw new ApiError(m, r.status); }
    return (await r.json()) as { edit: string; view_id: string; repair_pixels: number; protect_pixels: number };
  },
  reliability: (sid: string, vid: string) => call<ReliabilityStats>("GET", `/api/sessions/${sid}/views/${vid}/reliability`),
  v3Submit: (sid: string, vid: string, body: any) => call<V3Job>("POST", `/api/sessions/${sid}/views/${vid}/v3/jobs`, body),
  v3Job: (jid: string) => call<V3Job>("GET", `/api/v3/jobs/${jid}`),
  v3Cancel: (jid: string) => call<V3Job>("POST", `/api/v3/jobs/${jid}/cancel`),
  v3StopWorker: () => call<any>("POST", "/api/v3/worker/stop"),
  compare: (sid: string, camera: CameraState) => call<CompareResp>("POST", `/api/sessions/${sid}/compare`, { camera }),
  deleteSession: (sid: string) => call<any>("DELETE", `/api/sessions/${sid}`),
  exportUrl: () => "",
  export: async (sid: string, body: any) => {
    const r = await fetch(`/api/sessions/${sid}/export`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { let m = `${r.status}`; try { const j = await r.json(); m = j.error || j.detail; } catch { /* */ } throw new ApiError(m, r.status); }
    const cd = r.headers.get("content-disposition") || "";
    return { blob: await r.blob(), name: /filename="([^"]+)"/.exec(cd)?.[1] || "perspective_export.png" };
  },
};

export const viewImg = (sid: string, vid: string, kind: string) => `/api/sessions/${sid}/views/${vid}/${kind}.png`;
export const v3MaskImg = (sid: string, vid: string, mode: string, outpaint: string, kind: "regions" | "mask" | "auto", edit: string | null = null) =>
  `/api/sessions/${sid}/views/${vid}/v3/${mode}/${outpaint}/${kind}.png${edit ? `?edit=${edit}` : ""}`;
export const reliabilityImg = (sid: string, vid: string, layer: string) => `/api/sessions/${sid}/views/${vid}/reliability/${layer}.png`;
export const v3CandImg = (jid: string, idx: number, kind: "final" | "outline" | "regions") => `/api/v3/jobs/${jid}/candidates/${idx}/${kind}.png`;
export const compareImg = (cid: string, profile: string, kind: string) => `/api/compare/${cid}/${profile}/${kind}.png`;
