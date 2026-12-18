// PERSPECTIVE V4 — STUDIO. One photo -> 3D Gaussians (Apple SHARP), explored with a free virtual camera.
// Everything shown as a result comes from the local API (real scenes, real measurements). Conceptual
// material is never mixed in; the recording sequence plays the open scene's real data.
import "../styles.css";
import "./studio.css";
import { CameraState, IDENTITY } from "../camera";
import { K3, M4, center, classifyView, forward, interpolateView, kFromMatrix, kMatrix, kScaled, viewFromState } from "./cam";
import { PlyVertices, depthQuantile, parsePly } from "./ply";
import { SplatViewer, ViewMode } from "./viewer";

// ------------------------------------------------------------------ api
async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && (body.detail || body.error)) || `HTTP ${r.status}`);
  return body as T;
}
const post = (path: string, body: unknown) => api(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

// ------------------------------------------------------------------ dom helpers
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
const fmt = (v: unknown, d = 2) => (typeof v === "number" && isFinite(v) ? v.toFixed(d) : v == null ? "—" : String(v));
function toast(msg: string, error = false) {
  const t = document.createElement("div");
  t.className = "tsq-toast" + (error ? " error" : "");
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), error ? 6000 : 3000);
}
function setStatus(text: string, tone: "idle" | "busy" | "error" | "ok" = "idle") {
  $("status-text").textContent = text;
  $("status").dataset.tone = tone === "ok" ? "" : tone;
}

// ------------------------------------------------------------------ state
interface Cam { name: string; V: M4; k: K3; numPoints?: number }
interface SceneMeta {
  id: string; mode: "single"; title: string; status: string; photos: any[]; reference: string | null;
  capture_report?: any; result?: any; cameras?: any[]; coordinate_system?: string;
  last_job?: any; has_scene?: boolean; rejected?: any[]; notes?: string[];
}
const S = {
  scene: null as SceneMeta | null,
  ply: null as PlyVertices | null,
  cams: [] as Cam[],
  base: 0,
  unit: 1,
  pivot: 2,
  cam: { ...IDENTITY } as CameraState,
  view: null as M4 | null,
  job: null as any,
  browser: { loadMs: 0, splats: 0 },
  status: null as any,
  anim: 0,
  rec: { on: false, i: 0 },
};
const viewer = new SplatViewer($("canvas-host"));

// ------------------------------------------------------------------ status + memory chip
async function pollStatus() {
  try {
    S.status = await api("/api/v4/status");
    const m = S.status.memory || {};
    $("chip-mem").textContent = `pressure ${m.pressure ?? "?"} · swap ${fmt((m.swap_used || 0) / 2 ** 30, 1)} GB`;
    const eng = S.status.single;
    $("build-engine").textContent = "Apple SHARP · fp32 · MPS";
    if (!eng.available) $("build-engine").textContent += " · NOT INSTALLED";
    $("v4-missing").hidden = !!eng.available;
    if (!eng.available) $("v4-missing").innerHTML = `<b>V4 is not installed.</b> ${!S.status.environment?.present ? "The isolated environment <code>.venv-v4</code> is missing." : "The SHARP checkpoint is missing or incomplete."} ` +
      `Run <code>./scripts/setup_v4.sh</code> (about 2.8 GB download from Apple; research-use-only model licence). V1–V3 keep working without it.`;
  } catch { /* server restarting */ }
}
setInterval(pollStatus, 4000);
pollStatus();

// ------------------------------------------------------------------ upload
const fileInput = $<HTMLInputElement>("file");
$("pick-files").onclick = () => fileInput.click();
fileInput.onchange = () => { if (fileInput.files?.length) upload([...fileInput.files]); fileInput.value = ""; };
const vp = $("v4-viewport");
vp.addEventListener("dragover", (e) => { e.preventDefault(); vp.classList.add("dragging"); });
vp.addEventListener("dragleave", () => vp.classList.remove("dragging"));
vp.addEventListener("drop", (e) => {
  e.preventDefault(); vp.classList.remove("dragging");
  const files = [...(e.dataTransfer?.files || [])].filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name));
  if (files.length) upload(files);
});

async function upload(files: File[]) {
  if (files.length > 1) {
    toast(`V4 takes one photo; ${files.length} selected.`, true);
    return;
  }
  const fd = new FormData();
  fd.append("mode", "single");
  fd.append("files", files[0], files[0].name);
  setStatus("UPLOADING", "busy");
  try {
    const meta = await api<SceneMeta>("/api/v4/scenes", { method: "POST", body: fd });
    if (meta.rejected?.length) toast(`Rejected: ${meta.rejected.map((r: any) => `${r.file} (${r.reason})`).join("; ")}`, true);
    await openScene(meta.id);
    setStatus("READY TO BUILD", "idle");
  } catch (e: any) {
    setStatus("UPLOAD FAILED", "error");
    toast(e.message, true);
  }
}

// ------------------------------------------------------------------ scene lifecycle
function closeScene() {
  S.scene = null; S.ply = null; S.cams = []; S.job = null;
  viewer.clear();
  $("strip").innerHTML = "";
  $("scene-title").textContent = "No scene";
  $("scene-coord").textContent = "—";
  $("drop").hidden = false;
  $("render-label").hidden = true;
  $("hud").hidden = true;
  $("panel-capture").hidden = true;
  $("panel-coverage").hidden = true;
  ($("build") as HTMLButtonElement).disabled = true;
  renderStages(); renderMeasure();
}

async function openScene(id: string) {
  const meta = await api<SceneMeta>(`/api/v4/scenes/${id}`);
  S.scene = meta;
  $("scene-title").textContent = meta.title;
  $("scene-coord").textContent = meta.coordinate_system ? meta.coordinate_system.split(" (")[0].toUpperCase() : "NOT BUILT";
  $("scene-coord").title = meta.coordinate_system || "";
  renderStrip(); renderCapture(); renderStages(); renderMeasure();
  // keep the reason for a failed build visible in the BUILD panel (the toast disappears)
  const failMsg = meta.status === "failed" ? (meta.last_job?.error || meta.last_job?.error_kind || "build failed") : "";
  $("progress").hidden = !failMsg;
  $("progress").classList.toggle("failed", !!failMsg);
  if (failMsg) { ($("progress-bar") as HTMLElement).style.width = "0%"; $("progress-text").textContent = `FAILED · ${failMsg}`; }
  ($("build") as HTMLButtonElement).disabled = meta.status === "building";
  if (meta.has_scene) await loadScene(`/api/v4/scenes/${id}/file/scene.ply`, meta);
  else { viewer.clear(); $("drop").hidden = true; showPhotoOnly(); }
  if (meta.status === "building" && meta.last_job?.id) watchJob(meta.last_job.id);
}

function showPhotoOnly() {
  const ref = S.scene?.reference;
  $("render-label").hidden = true;
  $("hud").hidden = false;
  $("hud").textContent = ref ? `photo ${ref} · not built yet — BUILD SCENE to reconstruct` : "";
}

function camsFromMeta(meta: SceneMeta): Cam[] {
  return (meta.cameras || []).filter((c: any) => c.K && c.K[0][0]).map((c: any) => ({
    name: c.name, V: c.viewmat, k: kFromMatrix(c.K, c.size[0], c.size[1]), numPoints: c.num_points3D }));
}

async function loadScene(url: string, meta: SceneMeta, keepCamera = false) {
  setStatus("LOADING SCENE", "busy");
  const buf = await (await fetch(url, { cache: "no-store" })).arrayBuffer();
  const ply = parsePly(buf, 400_000);
  S.ply = ply;
  S.cams = camsFromMeta(meta);
  if (!S.cams.length) throw new Error("scene has no camera metadata");
  const refIdx = Math.max(0, S.cams.findIndex((c) => c.name === meta.reference || c.name.endsWith(meta.reference || "\u0000")));
  if (!keepCamera) S.base = refIdx;
  const r = await viewer.load(buf, 0.0);   // SHARP renders with eps2d = 0 (standard 3DGS uses 0.3)
  S.browser = { loadMs: r.loadMs, splats: r.splats || ply.count };
  viewer.setCentres(ply);
  $("drop").hidden = true;
  $("render-label").hidden = false;
  $("hud").hidden = false;
  rebase(keepCamera);
  renderCoverage(); renderMeasure();
  setStatus("SCENE READY", "ok");
}

/** Recompute the base camera's unit (near depth) and pivot, then apply the camera. */
function rebase(keepState = false) {
  const b = S.cams[S.base];
  if (!b || !S.ply) return;
  S.unit = depthQuantile(S.ply.positions, b.V, 0.02);
  const med = depthQuantile(S.ply.positions, b.V, 0.5);
  S.pivot = Math.max(1, med / S.unit);
  if (!keepState) S.cam = { ...IDENTITY, pivot_z: S.pivot };
  viewer.setSources(S.cams, S.unit * 0.25, b.name);
  viewer.showSources(sourcesOn);
  applyCamera();
}

/** Every camera the studio displays goes through here. */
function showView(V: M4, k: K3, near: number, far: number) {
  viewer.setView(V, k, near, far);
}
function applyCamera() {
  const b = S.cams[S.base];
  if (!b) return;
  S.view = viewFromState(b.V, S.cam, S.unit);
  const k = kScaled(b.k, b.k.width, b.k.height, S.cam.zoom);
  showView(S.view, k, Math.max(1e-3, S.unit * 0.02), S.unit * 400);
  const cls = classifyView(S.view, S.cams.map((c) => c.V), S.unit);
  const labels = { source: "SOURCE VIEW · observed", interpolated: "INTERPOLATED · between captured views", extrapolated: "EXTRAPOLATED · beyond captured views" };
  $("view-class").textContent = labels[cls.cls];
  $("view-class").dataset.cls = cls.cls;
  $("view-class").title = "Heuristic from camera positions and directions, not a calibrated measure. " +
    "With one photo every move away from it shows predicted, unobserved content.";
  const c = center(S.view), c0 = center(b.V);
  const d = Math.hypot(c[0] - c0[0], c[1] - c0[1], c[2] - c0[2]);
  const units = "m (SHARP estimate)";
  $("camnums").textContent = `tx ${fmt(S.cam.tx, 3)} ty ${fmt(S.cam.ty, 3)} tz ${fmt(S.cam.tz, 3)} · orbit ${fmt(S.cam.orbit_az, 1)}°/${fmt(S.cam.orbit_el, 1)}° · zoom ${fmt(S.cam.zoom, 2)} · ` +
    `unit = near depth ${fmt(S.unit, 3)} ${units} · moved ${fmt(d, 3)} (${fmt(d / S.unit * 100, 1)} % of near depth) · base ${b.name}`;
  renderCoverage();
}

// ------------------------------------------------------------------ photo strip
function renderStrip() {
  const m = S.scene;
  const el = $("strip");
  if (!m) { el.innerHTML = ""; return; }
  el.innerHTML = m.photos.map((p: any) => `<figure class="thumb ref" data-name="${esc(p.name)}">
      <img src="/api/v4/scenes/${m.id}/photo/${encodeURIComponent(p.name)}?size=220" alt="${esc(p.original_name || p.name)}" loading="lazy" />
      <figcaption><span class="mono">${esc((p.original_name || p.name).slice(0, 22))}</span></figcaption>
    </figure>`).join("");
  el.querySelectorAll<HTMLElement>(".thumb").forEach((t) => t.querySelector("img")!.addEventListener("click", () => inspectPhoto(t.dataset.name!)));
}

// ------------------------------------------------------------------ photo check
function renderCapture() {
  const m = S.scene;
  const rep = m?.capture_report;
  $("panel-capture").hidden = !rep;
  if (!rep) return;
  const issues = rep.photos.filter((p: any) => p.issues?.length);
  const warns: string[] = rep.warnings || [];
  const p0 = rep.photos[0] || {};
  $("capture").innerHTML = `
    <div class="v4-small mono">${esc(rep.note)}</div>
    ${warns.length ? `<ul class="v4-warn">${warns.map((w: string) => `<li>${esc(w)}</li>`).join("")}</ul>` : issues.length ? "" : `<div class="chip olive">no warnings</div>`}
    ${issues.length ? `<ul class="v4-list">${issues.map((p: any) => `<li>${p.issues.map(esc).join("; ")}</li>`).join("")}</ul>` : ""}
    <div class="kv"><span class="k">Size</span><span class="v">${esc((p0.size || []).join(" × ") || "—")}</span>
      <span class="k">Sharpness</span><span class="v">${fmt(p0.sharpness, 0)}</span>
      <span class="k">Focal (EXIF)</span><span class="v">${p0.exif?.FocalLengthIn35mmFilm ? `${fmt(p0.exif.FocalLengthIn35mmFilm, 0)} mm (35 mm eq.)` : p0.exif?.FocalLength ? `${fmt(p0.exif.FocalLength, 1)} mm` : "none"}</span></div>`;
}

// ------------------------------------------------------------------ coverage (top view of real camera positions)
function renderCoverage() {
  const svg = $("coverage") as unknown as SVGSVGElement;
  const panel = $("panel-coverage");
  if (!S.cams.length) { panel.hidden = true; return; }
  panel.hidden = false;
  $("coverage-units").textContent = "1 camera · metric estimate";
  // horizontal plane: orthogonal to the mean camera 'up' (-y axis of cameras)
  const ups = S.cams.map((c) => [-c.V[1][0], -c.V[1][1], -c.V[1][2]]);
  const U = [0, 1, 2].map((i) => ups.reduce((s, u) => s + u[i], 0));
  const un = Math.hypot(...U) || 1;
  const up = U.map((v) => v / un);
  const f0 = forward(S.cams[S.base].V);
  let e1 = [f0[0] - up[0] * (f0[0] * up[0] + f0[1] * up[1] + f0[2] * up[2]), f0[1] - up[1] * (f0[0] * up[0] + f0[1] * up[1] + f0[2] * up[2]), f0[2] - up[2] * (f0[0] * up[0] + f0[1] * up[1] + f0[2] * up[2])];
  const n1 = Math.hypot(...e1) || 1; e1 = e1.map((v) => v / n1);   // 'forward' of the base camera = screen up
  const e2 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
  const P = (p: number[]) => [-(p[0] * e2[0] + p[1] * e2[1] + p[2] * e2[2]), -(p[0] * e1[0] + p[1] * e1[1] + p[2] * e1[2])];
  const centres = S.cams.map((c) => P(center(c.V)));
  const cur = S.view ? P(center(S.view)) : centres[S.base];
  const pts: number[][] = [];
  if (S.ply) for (let i = 0; i < S.ply.positions.length; i += 3 * 97) pts.push(P([S.ply.positions[i], S.ply.positions[i + 1], S.ply.positions[i + 2]]));
  // bounds: every camera + the 5th-95th percentile of the Gaussian centres (far outliers would squash the plot)
  const q = (a: number[], f: number) => { const b = [...a].sort((u, v) => u - v); return b[Math.floor(f * (b.length - 1))] ?? 0; };
  const pxs = pts.map((p) => p[0]), pys = pts.map((p) => p[1]);
  const xs = [...centres.map((p) => p[0]), cur[0], ...(pts.length ? [q(pxs, 0.05), q(pxs, 0.95)] : [])];
  const ys = [...centres.map((p) => p[1]), cur[1], ...(pts.length ? [q(pys, 0.05), q(pys, 0.95)] : [])];
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const s = Math.min(280 / Math.max(1e-6, x1 - x0), 200 / Math.max(1e-6, y1 - y0));
  const X = (p: number[]) => 10 + (p[0] - x0) * s + (280 - (x1 - x0) * s) / 2;
  const Y = (p: number[]) => 10 + (p[1] - y0) * s + (200 - (y1 - y0) * s) / 2;
  const arrow = (c: Cam, col: string, w: number) => {
    const a = P(center(c.V)), f = forward(c.V);
    const b = [a[0] + (-(f[0] * e2[0] + f[1] * e2[1] + f[2] * e2[2])) * S.unit * 0.6, a[1] + (-(f[0] * e1[0] + f[1] * e1[1] + f[2] * e1[2])) * S.unit * 0.6];
    return `<line x1="${X(a)}" y1="${Y(a)}" x2="${X(b)}" y2="${Y(b)}" stroke="${col}" stroke-width="${w}"/>`;
  };
  const vf = S.view ? { name: "virtual", V: S.view, k: S.cams[S.base].k } : null;
  svg.innerHTML = `<rect x="0" y="0" width="300" height="220" fill="#FFF8EE"/>` +
    pts.filter((p) => p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1).map((p) => `<rect x="${X(p) - 0.6}" y="${Y(p) - 0.6}" width="1.2" height="1.2" fill="#A1AC59"/>`).join("") +
    S.cams.map((c, i) => arrow(c, i === S.base ? "#771B35" : "#171717", 2)).join("") +
    centres.map((p, i) => `<rect class="cov-cam" data-i="${i}" x="${X(p) - 4}" y="${Y(p) - 4}" width="8" height="8" fill="${i === S.base ? "#771B35" : "#DCC8E0"}" stroke="#171717" stroke-width="1.5"><title>${esc(S.cams[i].name)}</title></rect>`).join("") +
    (vf ? arrow(vf as Cam, "#FFB82E", 3) + `<circle cx="${X(cur)}" cy="${Y(cur)}" r="5" fill="#FFB82E" stroke="#171717" stroke-width="2"><title>virtual camera</title></circle>` : "");
  svg.querySelectorAll<SVGRectElement>(".cov-cam").forEach((r) => r.addEventListener("click", () => inspectPhoto(S.cams[+r.dataset.i!].name)));
  $("coverage-text").innerHTML = "Top view. One camera (dark red): only the visible side of the scene is observed. Mustard = virtual camera. Olive = Gaussian centres (sampled).";
}

// ------------------------------------------------------------------ build + job progress
const STAGES = [["uploaded", "Photo"], ["loading", "Load SHARP"], ["predicting", "Predict Gaussians"], ["saving", "Save scene"], ["ready", "Ready"]];
function renderStages() {
  const st = STAGES;
  const m = S.scene;
  // after a reload S.job is empty: a failed scene still carries its last job (stage + error)
  const job = S.job && S.job.scene_id === m?.id ? S.job : m?.status === "failed" ? m.last_job : S.job;
  let cur = m ? (m.status === "ready" ? "ready" : m.status === "building" ? (job?.stage || "uploaded") : "uploaded") : "";
  if (job && ["error", "cancelled"].includes(job.state)) cur = job.stage || "uploaded";
  const idx = st.findIndex(([k]) => k === cur);
  $("stages").innerHTML = st.map(([k, label], i) => {
    const state = !m ? "todo" : i < idx || cur === "ready" ? "done" : i === idx ? (job && job.state === "error" ? "error" : job && job.state === "cancelled" ? "error" : m.status === "building" ? "active" : "done") : "todo";
    return `<li class="${state}"><span class="n mono">${String(i + 1).padStart(2, "0")}</span>${esc(label)}</li>`;
  }).join("");
}

$("build").onclick = async () => {
  if (!S.scene) return;
  try {
    const job = await post(`/api/v4/scenes/${S.scene.id}/build`, {});
    S.scene.status = "building";
    ($("build") as HTMLButtonElement).disabled = true;
    watchJob(job.id);
  } catch (e: any) { toast(e.message, true); }
};
$("cancel").onclick = async () => { if (S.job) { try { await post(`/api/v4/jobs/${S.job.id}/cancel`, {}); toast("Cancelling…"); } catch (e: any) { toast(e.message, true); } } };

async function watchJob(id: string) {
  $("cancel").hidden = false;
  $("progress").hidden = false;
  $("progress").classList.remove("failed");
  for (;;) {
    let j: any;
    try { j = await api(`/api/v4/jobs/${id}`); } catch { await new Promise((r) => setTimeout(r, 1500)); continue; }
    S.job = j;
    renderStages();
    const frac = ({ loading: 0.15, predicting: 0.5, saving: 0.9 } as Record<string, number>)[j.stage] ?? 0.05;
    ($("progress-bar") as HTMLElement).style.width = `${Math.round((j.state === "done" ? 1 : frac) * 100)}%`;
    $("progress-text").textContent = `${(j.stage || j.state).toUpperCase()} · ${fmt(j.elapsed_s, 0)} s` +
      (j.cancel_requested && j.state === "running" ? " · CANCELLING (SHARP finishes its pass, then the result is discarded)" : "") +
      (j.detail ? ` · ${j.detail}` : "");
    setStatus(j.state === "running" ? (j.stage || "RUNNING").toUpperCase() : j.state.toUpperCase(), j.state === "error" ? "error" : j.state === "running" || j.state === "queued" ? "busy" : "ok");
    if (["done", "error", "cancelled"].includes(j.state)) break;
    await new Promise((r) => setTimeout(r, 1500));
  }
  $("cancel").hidden = true;
  const j = S.job;
  if (j.state === "done") { toast("Scene built"); await openScene(S.scene!.id); }
  else if (j.state === "cancelled") { toast("Cancelled"); await openScene(S.scene!.id); }
  else { toast(`Build failed: ${j.error || j.error_kind}`, true); await openScene(S.scene!.id); }
}

// ------------------------------------------------------------------ measurements
function renderMeasure() {
  const r = S.scene?.result;
  const rows: [string, string][] = [];
  if (r) {
    rows.push(["Model", "Apple SHARP · fp32 · " + (r.device || "mps")], ["Checkpoint", "2.81 GB · SHA-256 verified"],
      ["Load", `${fmt(r.load_s, 1)} s`], ["Prediction", `${fmt(r.predict_s, 1)} s (1536² network pass)`],
      ["Gaussians", (r.gaussians || 0).toLocaleString()], ["Peak memory", `${fmt(r.peak_footprint_gb, 2)} GB (process footprint)`],
      ["Max pressure", ({ 1: "normal", 2: "warn", 4: "CRITICAL" } as any)[r.max_pressure] || String(r.max_pressure)],
      ["Swap growth", `${fmt((r.swap_after_gb ?? 0) - (r.swap_before_gb ?? 0), 2)} GB`], ["Focal", `${fmt(r.f_px, 1)} px · ${esc(r.f_source)}`]);
  }
  if (S.browser.splats) rows.push(["Browser load", `${fmt(S.browser.loadMs / 1000, 2)} s · ${S.browser.splats.toLocaleString()} splats`]);
  rows.push(["Viewer", `${viewer.fps} fps · ${fmt(viewer.frameMs, 1)} ms CPU/frame`]);
  $("measure").innerHTML = rows.map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${esc(v)}</span>`).join("");
}
setInterval(() => { if (S.scene) renderMeasure(); }, 2000);
viewer.onFrame = () => {
  if ($("hud").hidden || !S.view || !S.ply) return;
  const t = `${viewer.fps} fps · ${S.ply.count.toLocaleString()} Gaussians · SHARP`;
  if (!$("hud").textContent?.startsWith(t.slice(0, 6)) || Math.random() < 0.05) $("hud").textContent = t;
};

// ------------------------------------------------------------------ camera interaction
const host = $("canvas-host");
let drag: { x: number; y: number; btn: number; shift: boolean; moved: boolean } | null = null;
host.addEventListener("contextmenu", (e) => e.preventDefault());
host.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, btn: e.button, shift: e.shiftKey, moved: false }; host.setPointerCapture(e.pointerId); stopAnim(); });
host.addEventListener("pointermove", (e) => {
  if (!drag || !S.view) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.btn === 2 || drag.shift) { S.cam.tx -= dx * 0.0015; S.cam.ty += dy * 0.0015; }
  else { S.cam.orbit_az = Math.max(-60, Math.min(60, S.cam.orbit_az + dx * 0.12)); S.cam.orbit_el = Math.max(-45, Math.min(45, S.cam.orbit_el - dy * 0.12)); }
  applyCamera();
});
host.addEventListener("pointerup", (e) => {
  const d = drag; drag = null;
  if (d && !d.moved) { const name = viewer.pickSource(e.clientX, e.clientY); if (name) inspectPhoto(name); }
});
host.addEventListener("wheel", (e) => {
  e.preventDefault(); stopAnim();
  if (e.altKey) S.cam.zoom = Math.max(0.5, Math.min(3, S.cam.zoom * Math.exp(-e.deltaY * 0.001)));
  else S.cam.tz = Math.max(-2, Math.min(0.9, S.cam.tz - e.deltaY * 0.0008));
  applyCamera();
}, { passive: false });

// presets: the V1-V3 parametrisation (units of near depth) about the base camera
const PRESETS: [string, string, Partial<CameraState>][] = [
  ["reset", "Reset", {}],
  ["left", "◀ Left", { tx: -0.08 }], ["right", "Right ▶", { tx: 0.08 }],
  ["up", "▲ Up", { ty: 0.06 }], ["down", "▼ Down", { ty: -0.06 }],
  ["in", "Push in", { tz: 0.15 }], ["out", "Pull back", { tz: -0.15 }],
  ["orbl", "↺ Orbit", { orbit_az: -10 }], ["orbr", "Orbit ↻", { orbit_az: 10 }],
];
$("presets").innerHTML = PRESETS.map(([id, label]) => `<button class="btn ${id === "reset" ? "btn-paper" : ""}" data-p="${id}">${label}</button>`).join("") +
  `<button class="btn" id="cam-sweep" title="Swing the camera left and right">Sweep</button>` +
  `<label class="v4-zoom">FOV ×<input type="range" id="zoom" min="0.5" max="2.5" step="0.01" value="1" /></label>`;
document.querySelectorAll<HTMLButtonElement>("#presets [data-p]").forEach((b) => (b.onclick = () => {
  const p = PRESETS.find(([id]) => id === b.dataset.p)!;
  animateTo({ ...IDENTITY, pivot_z: S.pivot, zoom: S.cam.zoom, ...p[2] });
}));
$("zoom").oninput = () => { S.cam.zoom = +($("zoom") as HTMLInputElement).value; applyCamera(); };
$("cam-sweep").onclick = () => sweep();

function stopAnim() { if (S.anim) cancelAnimationFrame(S.anim); S.anim = 0; }
function animateTo(target: CameraState, ms = 700) {
  stopAnim();
  const from = { ...S.cam }, t0 = performance.now();
  const keys = ["tx", "ty", "tz", "yaw", "pitch", "roll", "orbit_az", "orbit_el", "pivot_z", "zoom"] as const;
  const step = (t: number) => {
    const u = Math.min(1, (t - t0) / ms), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
    for (const k of keys) (S.cam as any)[k] = from[k] + (target[k] - from[k]) * e;
    applyCamera();
    if (u < 1) S.anim = requestAnimationFrame(step); else S.anim = 0;
  };
  S.anim = requestAnimationFrame(step);
}
/** Fly from the current virtual camera to captured camera i along an interpolated path, then rebase there. */
function flyToCamera(i: number, ms = 1100): Promise<void> {
  return new Promise((res) => {
    if (!S.view || !S.cams[i]) return res();
    stopAnim();
    const A = S.view, B = S.cams[i].V, t0 = performance.now();
    const step = (t: number) => {
      const u = Math.min(1, (t - t0) / ms), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      const V = interpolateView(A, B, e);
      S.view = V;
      showView(V, kScaled(S.cams[i].k, S.cams[i].k.width, S.cams[i].k.height, S.cam.zoom), Math.max(1e-3, S.unit * 0.02), S.unit * 400);
      const cls = classifyView(V, S.cams.map((c) => c.V), S.unit);
      $("view-class").textContent = cls.cls === "source" ? "SOURCE VIEW · observed" : cls.cls === "interpolated" ? "INTERPOLATED · between captured views" : "EXTRAPOLATED · beyond captured views";
      $("view-class").dataset.cls = cls.cls;
      if (u < 1) S.anim = requestAnimationFrame(step);
      else { S.anim = 0; S.base = i; S.cam = { ...IDENTITY, zoom: S.cam.zoom }; rebase(true); S.cam.pivot_z = S.pivot; applyCamera(); res(); }
    };
    S.anim = requestAnimationFrame(step);
  });
}
async function sweep() {
  if (S.cams.length < 2) { animateTo({ ...IDENTITY, pivot_z: S.pivot, orbit_az: -10 }); setTimeout(() => animateTo({ ...IDENTITY, pivot_z: S.pivot, orbit_az: 10 }, 1400), 800); return; }
  const order = S.cams.map((c, i) => ({ i, x: center(c.V) })).sort((a, b) => a.x[0] - b.x[0] || a.x[2] - b.x[2]).map((o) => o.i);
  for (const i of order) await flyToCamera(i, 900);
}

// ------------------------------------------------------------------ source photo inspection
function inspectPhoto(name: string) {
  if (!S.scene) return;
  const photo = S.scene.photos.find((p: any) => p.name === name || name.endsWith(p.name) || p.name.endsWith(name));
  const file = photo?.name || name;
  $("inspect").hidden = false;
  $("inspect-name").textContent = photo?.original_name || file;
  ($("inspect-img") as HTMLImageElement).src = `/api/v4/scenes/${S.scene.id}/photo/${encodeURIComponent(file)}?size=1024`;
  const ci = S.cams.findIndex((c) => c.name === name || c.name === file);
  ($("inspect-fly") as HTMLButtonElement).hidden = ci < 0;
  $("inspect-fly").onclick = () => { $("inspect").hidden = true; flyToCamera(ci); };
}
$("inspect-close").onclick = () => { $("inspect").hidden = true; };

// ------------------------------------------------------------------ export
async function exportView() {
  if (!S.scene || !S.view) return toast("Build or open a scene first", true);
  const b = S.cams[S.base];
  const k = kScaled(b.k, b.k.width, b.k.height, S.cam.zoom);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const cameraJson = { scene: S.scene.id, mode: S.scene.mode, coordinate_system: S.scene.coordinate_system,
    convention: "OpenCV world->camera (x right, y down, z forward)", viewmat: S.view, K: kMatrix(k), size: [k.width, k.height],
    relative_to: b.name, state: S.cam, unit_near_depth: S.unit, view_class: $("view-class").textContent, renderer: "" };
  const dl = (blob: Blob, name: string) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); };
  dl(await viewer.snapshot(), `perspective-v4-${stamp}-browser.png`);
  dl(new Blob([JSON.stringify({ ...cameraJson, renderer: "Spark 2.4 browser render (screen resolution)" }, null, 1)], { type: "application/json" }), `perspective-v4-${stamp}-camera.json`);
  toast("Rendering full resolution with the reference renderer…");
  try {
    let j = await post(`/api/v4/scenes/${S.scene.id}/render`, { viewmat: S.view, K: kMatrix(k), size: [Math.round(k.width), Math.round(k.height)] });
    while (!["done", "error", "cancelled"].includes(j.state)) { await new Promise((r) => setTimeout(r, 1000)); j = await api(`/api/v4/jobs/${j.id}`); }
    if (j.state !== "done") throw new Error(j.error || "render failed");
    dl(await (await fetch(`/api/v4/renders/${j.id}.png`)).blob(), `perspective-v4-${stamp}-full-${Math.round(k.width)}x${Math.round(k.height)}.png`);
    toast(`Full-resolution render: ${j.result.render_s} s · coverage ${(j.result.coverage * 100).toFixed(1)} %`);
  } catch (e: any) { toast(e.message, true); }
}

// ------------------------------------------------------------------ compare (input photo vs current view)
async function showCompare() {
  const box = $("compare");
  if (!box.hidden) { box.hidden = true; return; }
  if (!S.scene) return toast("Open a scene first", true);
  const items: string[] = [];
  const ref = S.scene.reference;
  if (ref) items.push(card("ORIGINAL", `/api/v4/scenes/${S.scene.id}/photo/${encodeURIComponent(ref)}?size=1024`, "input photo", "orig"));
  if (S.view) items.push(card("V4 · NOW", URL.createObjectURL(await viewer.snapshot()), $("view-class").textContent || "", "v4"));
  box.innerHTML = `<div class="v4-compare-head"><b>COMPARE</b><span class="mono">input photo and the current view; select cards to hide</span><button class="btn btn-paper" id="compare-close">Close</button></div><div class="contact-sheet v4-sheet">${items.join("")}</div>`;
  box.hidden = false;
  $("compare-close").onclick = () => { box.hidden = true; };
  box.querySelectorAll<HTMLElement>(".frame-card .fc-head").forEach((h) => h.addEventListener("click", () => h.parentElement!.classList.toggle("collapsed")));
}
function card(title: string, src: string, meta: string, cls: string) {
  return `<div class="frame-card ${cls}"><div class="fc-head"><span class="fc-title">${esc(title)}</span><span class="fc-meta">${esc(meta)}</span></div><div class="fc-img"><img src="${src}" alt="${esc(title)}"/></div></div>`;
}

// ------------------------------------------------------------------ scenes (built on this machine)
async function openLibrary() {
  const dlg = $("library") as HTMLDialogElement;
  const { scenes } = await api("/api/v4/scenes");
  $("library-list").innerHTML = scenes.length ? `<div class="v4-lib">${scenes.map((s: any) => `
    <button class="v4-lib-item" data-id="${esc(s.id)}"><b>${esc(s.title)}</b><span class="mono">SINGLE PHOTO · ${esc(s.status)}${s.has_scene ? " · built" : ""}</span></button>
    <button class="btn btn-danger v4-lib-del" data-id="${esc(s.id)}" title="Delete this scene and its photo">Delete</button>`).join("")}</div>` : "<p>No scenes yet.</p>";
  $("library-list").querySelectorAll<HTMLElement>(".v4-lib-item").forEach((b) => (b.onclick = async () => { dlg.close(); try { await openScene(b.dataset.id!); } catch (e: any) { toast(e.message, true); } }));
  $("library-list").querySelectorAll<HTMLElement>(".v4-lib-del").forEach((b) => (b.onclick = async () => {
    if (!confirm("Delete this scene and its uploaded photo from this machine?")) return;
    try { await api(`/api/v4/scenes/${b.dataset.id}`, { method: "DELETE" }); if (S.scene?.id === b.dataset.id) closeScene(); openLibrary(); } catch (e: any) { toast(e.message, true); }
  }));
  if (!dlg.open) dlg.showModal();
}
$("library-close").onclick = () => ($("library") as HTMLDialogElement).close();
$("open-library").onclick = openLibrary;

// ------------------------------------------------------------------ recording mode (plays the open scene's real data)
async function recStep(i: number) {
  if (!S.scene || !S.ply) { setRec(false); toast("Build or open a scene first", true); return; }
  const steps = defaultRecording();
  S.rec.i = Math.max(0, Math.min(steps.length - 1, i));
  const s = steps[S.rec.i];
  $("rec-step").textContent = `${String(S.rec.i + 1).padStart(2, "0")} / ${String(steps.length).padStart(2, "0")}`;
  $("rec-title").textContent = s.title;
  $("rec-sub").textContent = s.sub || "";
  $("compare").hidden = true; $("inspect").hidden = true;
  setViewMode(s.view || "splats");
  viewer.showSources(!!s.sources || sourcesOn);
  if (s.photo) inspectPhoto(s.photo === "reference" ? S.scene!.reference! : s.photo);
  if (s.camera === "reset") animateTo({ ...IDENTITY, pivot_z: S.pivot });
  if (s.camera === "sweep") sweep();
  if (s.camera && typeof s.camera === "object") animateTo({ ...IDENTITY, pivot_z: S.pivot, ...s.camera }, 1400);
  if (s.compare) showCompare();
}
interface RecStep { title: string; sub?: string; photo?: string; camera?: "reset" | "sweep" | Partial<CameraState>; view?: ViewMode; sources?: boolean; compare?: boolean }
function defaultRecording(): RecStep[] {
  return [
    { title: "THE PHOTO", sub: "one real photo", photo: "reference" },
    { title: "THE 3D SCENE", sub: "3D Gaussians predicted by Apple SHARP", camera: "reset" },
    { title: "WHAT IT IS MADE OF", sub: "Gaussian centres only (representation view)", view: "centres" },
    { title: "MOVE THE CAMERA", sub: "geometric render, live in the browser", camera: { orbit_az: 10 } },
    { title: "A NEW ANGLE", sub: "the virtual camera is labelled source / interpolated / extrapolated", camera: { tx: 0.08, orbit_az: 6 } },
    { title: "SIDE BY SIDE", sub: "input photo and the new view", compare: true },
  ];
}
function setRec(on: boolean) {
  S.rec.on = on;
  document.body.classList.toggle("v4-recording", on);
  $("rec").hidden = !on;
  if (on) recStep(0);
}

// ------------------------------------------------------------------ view mode + tools + keys
function setViewMode(m: ViewMode) {
  viewer.setMode(m);
  document.querySelectorAll<HTMLButtonElement>(".v4-view button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === m)));
}
document.querySelectorAll<HTMLButtonElement>(".v4-view button").forEach((b) => (b.onclick = () => setViewMode(b.dataset.view as ViewMode)));
let sourcesOn = false;
document.querySelectorAll<HTMLButtonElement>(".sidebar [data-tool]").forEach((b) => (b.onclick = () => {
  const t = b.dataset.tool;
  if (t === "new") { closeScene(); $("pick-files").focus(); }
  if (t === "library") openLibrary();
  if (t === "view") { $("compare").hidden = true; $("inspect").hidden = true; }
  if (t === "sources") { sourcesOn = !sourcesOn; viewer.showSources(sourcesOn); b.classList.toggle("active", sourcesOn); }
  if (t === "compare") showCompare();
  if (t === "export") exportView();
  if (t === "record") setRec(!S.rec.on);
}));
document.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).closest("input, textarea, select")) return;
  if (S.rec.on && (e.key === "ArrowRight" || e.key === " ")) { e.preventDefault(); recStep(S.rec.i + 1); return; }
  if (S.rec.on && e.key === "ArrowLeft") { e.preventDefault(); recStep(S.rec.i - 1); return; }
  if (e.key === "Escape") { if (S.rec.on) setRec(false); $("inspect").hidden = true; $("compare").hidden = true; }
  const map: Record<string, () => void> = { n: () => closeScene(), l: openLibrary, e: exportView, r: () => setRec(!S.rec.on), "7": showCompare,
    "0": () => animateTo({ ...IDENTITY, pivot_z: S.pivot, zoom: S.cam.zoom }), c: () => { sourcesOn = !sourcesOn; viewer.showSources(sourcesOn); } };
  map[e.key.toLowerCase()]?.();
});

// test hook (read-only state for browser tests)
(window as any).__v4 = { S, viewer, openScene, applyCamera, exportView, flyToCamera, sweep, inspectPhoto, showCompare, setRec, recStep, setViewMode, animateTo, IDENTITY };

// ------------------------------------------------------------------ boot
closeScene();
const q = new URLSearchParams(location.search);
if (q.get("scene")) openScene(q.get("scene")!).catch((e) => toast(e.message, true));
