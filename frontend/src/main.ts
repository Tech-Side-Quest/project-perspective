import "./styles.css";
import { api, ApiError, AiStats, CompareResp, DepthInfo, Health, ReliabilityStats, RenderResp, SceneInfo, SessionInfo, V3Job, V3MaskStats, V3Status,
  compareImg, reliabilityImg, v3CandImg, v3MaskImg, viewImg } from "./api";
import { EditState, MaskEditor, Tool, counts, editPng, hasEdits, loadChannel, newState } from "./maskEditor";
import { BRAND, VERSION_LABELS } from "./brand";
import { CameraState, IDENTITY, LIMITS, PRESETS_V1, PRESET_SPECS, Vec3, fromDiagonalFov, horizontalFovDeg, isIdentity, lerpState,
  parallaxLevel, parallaxOf, samplePoints, scaleTo, scaled, stateKey } from "./camera";
import { parseMesh } from "./mesh";
import { PreviewRenderer } from "./renderer";
import { fmtPct, synthesisCopy } from "./format";

/** Context-exclusion radius used when "Hide nearby foreground from AI fill" is on (px at a 1024 px view).
 *  12 = smallest radius that removed a mug's ghost handle (docs/ARCHITECTURE.md). */
const CONTEXT_GUARD_PX = 12;

type Tab = "original" | "perspective" | "depth" | "geometry" | "mask" | "reconstructed" | "compare";
type Mode = "raw" | "quick" | "ai";
type Version = "v1" | "v2" | "v3";
type MaskView = "categories" | "v3regions" | "v3modified" | "raw" | "edit";

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector(sel) as T;
const $$ = <T extends HTMLElement = HTMLElement>(sel: string) => Array.from(document.querySelectorAll(sel)) as T[];

const S = {
  health: null as Health | null,
  session: null as SessionInfo | null,
  depth: null as DepthInfo | null,
  scene: null as SceneInfo | null,
  cam: { ...IDENTITY } as CameraState,
  tab: "perspective" as Tab,
  mode: "raw" as Mode,
  depthKind: "colour" as "colour" | "gray",
  view: null as RenderResp | null,       // settled backend render for S.cam (if keys match)
  ai: new Map<string, AiStats>(),
  busy: "" as "" | "RECONSTRUCTING" | "INPAINTING",
  error: "",
  lab: false,
  dirty: true,
  system: null as any,
  fps: 0,
  lastFrameMs: 0,
  renderToken: 0,
  textureImg: null as HTMLImageElement | null,
  presets: {} as Record<string, CameraState>,  // calibrated per photo (v2) or the fixed v1 values
  parallaxPts: [] as Vec3[],
  version: "v2" as Version,
  maskView: "categories" as MaskView,
  v3: null as V3Status | null,
  v3Mask: null as V3MaskStats | null,
  v3Preset: "high",
  v3Mode: "strict",
  v3Outpaint: "preserve",
  v3Job: null as V3Job | null,                // the job being watched (running or last finished)
  v3Done: new Map<string, V3Job>(),           // view_id -> last finished job for that view (never shown if stale)
  v3Cand: new Map<string, number>(),          // job id -> candidate shown
  cmp: null as CompareResp | null,
  cmpStyle: "sheet" as "sheet" | "split",
  splitA: "v2", splitB: "v3",
  rec: 0,                                     // recording step (1-10), 0 = none
  edits: new Map<string, EditState>(),        // view_id -> mask edits (target-image pixels) for that view
  medCats: null as null | { key: string; data: Uint8Array },   // automatic categories for (view, mode, outpaint)
  medServer: null as V3MaskStats | null,      // server-computed stats of the edited mask (verification)
  medVerify: "" as "" | "pending" | "ok" | "bad" | "error",
  medVerifyMsg: "",
  medBase: "raw" as "raw" | "rel",
  rel: null as ReliabilityStats | null,
  modelsInfo: null as any,
};

const canvas = $<HTMLCanvasElement>("#gl");
const R = new PreviewRenderer(canvas);

// ------------------------------------------------------------------------------- status
function status(): string {
  if (S.busy) return S.busy;
  if (S.error) return "ERROR";
  const j = S.v3Job;
  if (j && !["done", "error", "cancelled"].includes(j.state)) return j.state === "loading" || j.state === "starting" ? "V3 MODEL LOADING" : "V3 GENERATING";
  const h = S.health;
  if (!h) return "LOCAL";
  if (h.status === "ERROR") return "ERROR";
  if (S.scene) return h.status === "MODELS READY" ? "DEPTH READY" : h.status;
  return h.status;
}
function paintStatus() {
  const st = status();
  const el = $("#status");
  el.dataset.state = st;
  el.dataset.tone = st === "ERROR" ? "error" : /ING$|GENERATING|LOADING/.test(st) ? "busy" : st === "LOCAL" ? "idle" : "ok";
  $("#status-text").textContent = st;
  const models = S.health?.models.filter((m) => m.state === "ready").map((m) => m.name?.replace("Depth Anything V2", "DA-V2")).join(" + ");
  const v3 = S.v3;
  const v3chip = !v3 ? "V3 STATUS UNKNOWN" : !v3.available ? "V3 MODEL NOT INSTALLED" : v3.worker === "stopped" ? "V3 INSTALLED · NOT LOADED"
    : v3.worker === "booting" ? "V3 WORKER STARTING" : `V3 WORKER ${v3.worker.toUpperCase()}`;
  $("#status-chips").innerHTML = [`<span class="chip">127.0.0.1 · on-device · no telemetry</span>`,
    models ? `<span class="chip">${models}</span>` : "", `<span class="chip${v3?.available ? "" : " paper"}">${v3chip}</span>`].join("");
}

function toast(msg: string, error = false, ms = 3200) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast tsq-toast" + (error ? " error" : "");
  t.hidden = false;
  clearTimeout((t as any)._h);
  (t as any)._h = setTimeout(() => (t.hidden = true), ms);
}

function busy(label: "" | "RECONSTRUCTING" | "INPAINTING", text = "") {
  S.busy = label;
  $("#busy").hidden = !label;
  $("#busy-text").textContent = text || label;
  paintStatus();
  updateButtons();
}

function fail(e: unknown, where: string) {
  if (e instanceof DOMException && e.name === "AbortError") return;
  if (e instanceof ApiError && e.stale) return;
  const msg = e instanceof Error ? e.message : String(e);
  S.error = `${where}: ${msg}`;
  toast(`${where} failed — ${msg}`, true, 6000);
  paintStatus();
  setTimeout(() => { S.error = ""; paintStatus(); }, 8000);
}

// ------------------------------------------------------------------------------- layout
function aspect(): number {
  const ws = S.session?.working_size;
  return ws ? ws[0] / ws[1] : 3 / 2;
}
function layout() {
  const vp = $("#viewport");
  const legendH = Math.max(34, $("#legend").offsetHeight + 8);
  const legendSpace = legendH + 30 + 14;  // legend rows (measured) + viewfinder caption + padding
  const padTop = parseFloat(vp.style.paddingTop) || 0;
  const W = vp.clientWidth - 24 - 12, H = vp.clientHeight - padTop - legendSpace - 16;
  const a = aspect();
  $("#contact").style.setProperty("--frame-aspect", String(a));
  let w = W, h = W / a;
  if (h > H) { h = H; w = H * a; }
  w = Math.max(64, Math.floor(w)); h = Math.max(64, Math.floor(h));
  const f = $("#frame");
  f.style.width = `${w}px`;
  f.style.height = `${h}px`;
  R.resize(w, h);
  $("#legend").style.width = `${w}px`;
  S.dirty = true;
}
new ResizeObserver(layout).observe($("#viewport"));
// split mode: the compare toolbar sits above the viewfinder, so reserve its live height
// (it wraps at narrow widths); the #viewport observer re-runs layout() when padding changes
function fitSplitHead() {
  const vp = $("#viewport");
  const split = vp.classList.contains("split") && !$("#sheet").hidden;
  const pad = split ? `${$("#sheet").offsetHeight + 12}px` : "";
  if (vp.style.paddingTop !== pad) vp.style.paddingTop = pad;
}
new ResizeObserver(fitSplitHead).observe($("#sheet"));

// ------------------------------------------------------------------------------- tabs & images
function setTab(t: Tab) {
  if (!S.scene && t !== "original" && t !== "perspective") { toast("Load a photo first."); return; }
  S.tab = t;
  $$("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  const tool: Record<Tab, string> = { original: "", perspective: "camera", depth: "depth", geometry: "geometry", mask: "mask", reconstructed: "", compare: "compare" };
  $$(".toolbar [data-tool]").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool[t]));
  R.mode = t === "geometry" ? "geometry" : "photo";
  S.dirty = true;
  paintStage();
}

function viewKind(mode: Mode, outline = true): string {
  if (mode === "raw") return "raw";
  return outline && ($<HTMLInputElement>("#outline-ai").checked) ? `${mode}_outline` : mode;
}

function currentView(): RenderResp | null {
  return S.view && S.view.camera_key === stateKey(S.cam) ? S.view : null;
}

/** The finished V3 job for this exact view, if any. Never returns a stale result (scene rebuilt, other camera). */
function v3ForView(v: RenderResp | null): V3Job | null {
  if (!v || !S.scene) return null;
  const j = S.v3Done.get(v.view_id);
  return j && j.state === "done" && !j.stale && j.scene_version === S.scene.version ? j : null;
}
function v3CandIdx(j: V3Job): number { return S.v3Cand.get(j.id) ?? j.result?.selected ?? 0; }
function hhmm(t: number | null): string { return t ? new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—"; }

/** Image URL + label for one version at the current camera (used by split compare and the contact sheet). */
function versionImage(which: string): { src: string; label: string } | null {
  const sid = S.session?.session;
  const v = currentView();
  if (!sid) return null;
  if (which === "original") return { src: `/api/sessions/${sid}/original.jpg`, label: "ORIGINAL PHOTO" };
  if (which === "v2lama") {
    return v && S.ai.has(v.view_id) && !isV1Scene() ? { src: viewImg(sid, v.view_id, viewKind("ai")), label: "V2 — LaMa (this view)" } : null;
  }
  if (which === "v3") {
    const j = v3ForView(v);
    return j ? { src: v3CandImg(j.id, v3CandIdx(j), $<HTMLInputElement>("#outline-ai").checked ? "outline" : "final"), label: VERSION_LABELS.v3.sheet } : null;
  }
  const c = cmpForView();
  if (c) return { src: compareImg(c.id, which, $<HTMLInputElement>("#outline-ai").checked ? "final_outline" : "final"), label: VERSION_LABELS[which as Version].sheet };
  return null;
}
function cmpForView(): CompareResp | null {
  const c = S.cmp;
  return c && S.scene && c.scene_version === S.scene.version && stateKey(c.camera) === stateKey(S.cam) ? c : null;
}

function paintStage() {
  const has = !!S.session;
  $("#empty").hidden = has;
  $("#viewfinder").style.visibility = has ? "visible" : "hidden";
  const sid = S.session?.session;
  const img = $<HTMLImageElement>("#img-main");
  const cmp = $("#compare");
  const vp = $("#viewport");
  const gl = S.tab === "perspective" || S.tab === "geometry";
  const sheetOn = S.tab === "compare" && has;
  vp.classList.toggle("sheet-on", sheetOn);
  vp.classList.toggle("split", sheetOn && S.cmpStyle === "split");
  $("#sheet").hidden = !sheetOn;
  fitSplitHead();
  canvas.style.display = gl && S.scene ? "block" : "none";
  cmp.style.display = sheetOn && S.cmpStyle === "split" ? "block" : "none";
  const v = currentView();
  let src = "";
  let badge = "";
  let badgeCls = "raw";
  let what = "";
  if (sid) {
    if (S.tab === "original" || (gl && !S.scene)) { src = `/api/sessions/${sid}/original.jpg`; what = "ORIGINAL PHOTO"; }
    else if (S.tab === "depth") { src = `/api/sessions/${sid}/depth/${S.depthKind}.png?v=${S.scene?.version}`; what = "RELATIVE DEPTH"; }
    else if (S.tab === "mask" && v) {
      const j = v3ForView(v);
      if (S.maskView === "v3regions") { src = v3MaskImg(sid, v.view_id, S.v3Mode, S.v3Outpaint, "regions"); what = `V3 AUTHORIZED REGION · ${S.v3Mode.toUpperCase()}`; }
      else if (S.maskView === "v3modified" && j) { src = v3CandImg(j.id, v3CandIdx(j), "regions"); what = "V3 MODIFIED PIXELS"; }
      else if (S.maskView === "raw") { src = viewImg(sid, v.view_id, "raw"); what = "RAW GEOMETRY · NO OVERLAY"; }
      else { src = viewImg(sid, v.view_id, "categories"); what = `${S.version === "v1" ? "V1" : "V2"} MISSING-REGION CATEGORIES`; }
    } else if (S.tab === "reconstructed" && v) {
      if (S.version === "v3" && S.mode === "ai") {
        const j = v3ForView(v);
        if (j) {
          src = v3CandImg(j.id, v3CandIdx(j), $<HTMLInputElement>("#outline-ai").checked ? "outline" : "final");
          const c = j.result!.candidates[v3CandIdx(j)];
          badge = `V3 ${VERSION_LABELS.v3.title.replace(/\.$/, "")} · seed ${c.seed} · generated ${hhmm(j.finished)} in ${j.elapsed_s.toFixed(0)} s`;
          badgeCls = "v3";
          what = "V3 GENERATIVE RECONSTRUCTION (synthesized pixels are invented)";
        } else {
          src = viewImg(sid, v.view_id, "raw");
          badge = "V3 NOT GENERATED FOR THIS VIEW · use GENERATE RECONSTRUCTION";
          what = "RAW GEOMETRY";
        }
      } else {
        const mode = S.mode === "ai" && !S.ai.has(v.view_id) ? "raw" : S.mode;
        src = viewImg(sid, v.view_id, viewKind(mode as Mode));
        badge = mode === "ai" ? `${S.version.toUpperCase()} AI RECONSTRUCTION · LaMa` : mode === "quick" ? "QUICK REPAIR · NOT AI" : "RAW GEOMETRY";
        badgeCls = mode === "ai" ? "ai" : mode === "quick" ? "quick" : "raw";
        if (S.mode === "ai" && !S.ai.has(v.view_id)) badge = "RAW GEOMETRY · press A for AI";
        what = badge;
      }
    } else if (gl) what = S.tab === "geometry" ? "LIVE GEOMETRY PREVIEW (WebGL)" : "LIVE PERSPECTIVE PREVIEW (WebGL)";
  }
  const editing = S.tab === "mask" && S.maskView === "edit" && S.version === "v3" && !!v && !!sid;
  $("#med").style.display = editing ? "block" : "none";
  if (editing) { src = ""; what = "MASK EDITOR · TARGET-IMAGE PIXELS"; void ensureEditor(); }
  img.style.display = src && !gl && !sheetOn ? "block" : "none";
  if (src && img.getAttribute("src") !== src) img.src = src;
  if (!src && !sheetOn) img.removeAttribute("src");
  const b = $("#badge");
  b.hidden = !badge;
  b.textContent = badge;
  b.className = "badge " + badgeCls;
  $("#vf-id").title = $("#vf-id").textContent = sid ? `${S.version.toUpperCase()} · ${what || S.tab.toUpperCase()}${v ? ` · view ${v.view_id.slice(0, 8)}` : ""}` : "—";
  $("#vf-dims").textContent = v ? `${v.stats.size[0]}×${v.stats.size[1]} px` : S.session ? `${S.session.working_size[0]}×${S.session.working_size[1]} px (working copy)` : "";
  if (sheetOn) paintSheet();
  $("#exp-v3").hidden = !v3ForView(v);
  paintLegend();
  paintHud();
}

function paintCompare() {
  const a = versionImage(S.splitA), b = versionImage(S.splitB);
  const ia = $<HTMLImageElement>("#cmp-a"), ib = $<HTMLImageElement>("#cmp-b");
  if (a) { if (ia.getAttribute("src") !== a.src) ia.src = a.src; } else ia.removeAttribute("src");
  if (b) { if (ib.getAttribute("src") !== b.src) ib.src = b.src; } else ib.removeAttribute("src");
  $("#cmp-label-a").textContent = a?.label ?? `${S.splitA.toUpperCase()} — not available for this camera`;
  $("#cmp-label-b").textContent = b?.label ?? `${S.splitB.toUpperCase()} — not available for this camera`;
}

const SW = (c: string, t: string) => `<span><i class="sw" style="background:${c}"></i>${t}</span>`;
function paintLegend() {
  const lg = $("#legend");
  let html = "";
  if (S.tab === "depth") {
    const ramp = S.depthKind === "colour" ? "linear-gradient(90deg,#000004,#1B0C41 13%,#4A0C6B 25%,#781C6D 38%,#A52C60 50%,#CF4446 63%,#ED6925 75%,#FB9B06 88%,#FCFFA4)" : "linear-gradient(90deg,#000,#fff)";
    html = `<span>FAR</span><span class="ramp" style="background:${ramp}"></span><span>NEAR</span><span class="note-inline">relative, no metric scale · inferno scale</span>
      <span style="margin-left:auto"></span><button class="lg-btn${S.depthKind === "colour" ? " active" : ""}" data-dk="colour">COLOUR</button><button class="lg-btn${S.depthKind === "gray" ? " active" : ""}" data-dk="gray">GRAYSCALE</button>`;
  } else if (S.tab === "mask") {
    const j = v3ForView(currentView());
    const btn = (k: MaskView, t: string, dis = false) => `<button class="lg-btn${S.maskView === k ? " active" : ""}" data-mv="${k}"${dis ? " disabled" : ""}>${t}</button>`;
    let keys = "";
    if (S.maskView === "categories") keys = SW("#FFB82E", "disoccluded") + SW("#771B35", "out of frame") + SW("#171717", "small gap") + SW("#DCC8E0", "seam band") + SW("#A1AC59", "distorted boundary");
    else if (S.maskView === "v3regions") keys = SW("#FFB82E", "unsupported (V2 mask)") + SW("#DCC8E0", "additional authorized repair") + SW("#171717", "protected near edge") + SW("#A1AC59", "kept original pixels (tint)") + (S.v3Outpaint === "crop" ? SW("#771B35", "cropped away") : "");
    else if (S.maskView === "v3modified") keys = SW("#FFB82E", "generated (V2 rule)") + SW("#DCC8E0", "generated (adaptive addition)") + SW("#A1AC59", "unchanged original pixels");
    else if (S.maskView === "edit") keys = `<span class="note-inline">wheel zoom · space-drag pan · [ ] brush · ⌘Z undo</span>`;
    html = `${btn("categories", "MISSING CATEGORIES")}${btn("v3regions", "V3 AUTHORIZED")}${btn("v3modified", "V3 MODIFIED", !j)}${S.version === "v3" ? btn("edit", "EDIT MASK") : ""}${btn("raw", "OVERLAY OFF")}
      ${keys}<span class="note-inline">interface colours, not confidence</span>`;
  } else if (S.tab === "perspective" && R.overlay) {
    html = SW("#FFB82E", "disoccluded") + SW("#771B35", "out of frame") + `<span class="note-inline">coverage is area to synthesise, not confidence</span>`;
  } else if (S.tab === "geometry") {
    html = SW("#A1AC59", "reconstructed surface") + SW("#FFB82E", "depth discontinuity") + SW("#771B35", "outside source view") + `<span class="note-inline">lattice every 8 mesh cells</span>`;
  } else if (S.tab === "perspective") {
    html = `<span class="note-inline">drag orbit · shift-drag move · scroll push/pull · alt-scroll zoom · checker = no source pixels</span>`;
  }
  lg.innerHTML = html;
  lg.hidden = !html || !S.session;
  lg.querySelectorAll<HTMLButtonElement>("[data-dk]").forEach((b) => (b.onclick = () => { S.depthKind = b.dataset.dk as any; paintStage(); }));
  lg.querySelectorAll<HTMLButtonElement>("[data-mv]").forEach((b) => (b.onclick = () => { S.maskView = b.dataset.mv as MaskView; paintStage(); paintMed(); }));
  const h = lg.offsetHeight;
  if (h !== legendHeight) { legendHeight = h; requestAnimationFrame(layout); }  // legend rows changed: refit the frame
}
let legendHeight = -1;

function paintHud() {
  const hud = $("#hud");
  if (!S.scene || !(S.tab === "perspective" || S.tab === "geometry")) { hud.textContent = ""; return; }
  const v = currentView();
  const c = S.cam;
  const pos = `x ${c.tx.toFixed(3)}  y ${c.ty.toFixed(3)}  z ${c.tz.toFixed(3)}  orbit ${c.orbit_az.toFixed(1)}°/${c.orbit_el.toFixed(1)}°`;
  const lvl = v && v.stats.coverage === 0 ? "NO SYNTHESIS REQUIRED" : `${v?.stats.synthesis_level} SYNTHESIS REQUIRED`;
  const px = parallaxNow();
  const par = px === null ? "" : `parallax ${(100 * px).toFixed(1)}% ${parallaxLevel(px).toLowerCase()}  ·  `;
  hud.textContent = v ? `${pos}  ·  ${par}missing ${fmtPct(v.stats.coverage)}  ·  ${lvl}` : `${pos}  ·  ${par}measuring…`;
  hud.dataset.parallax = px === null ? "" : parallaxLevel(px);
}

/** Near/far separation caused by the current move, as a fraction of frame width (see parallax.py). */
function parallaxNow(): number | null {
  if (!S.scene || !S.parallaxPts.length) return null;
  const it = S.scene.intrinsics;
  return parallaxOf(S.parallaxPts, { ...it }, S.cam, it.width, it.height).fraction;
}

// ------------------------------------------------------------------------------- camera controls
const CAM_LABELS: [keyof CameraState, string, (v: number) => string][] = [
  ["tx", "Move ↔", (v) => v.toFixed(3)], ["ty", "Move ↕", (v) => v.toFixed(3)], ["tz", "Push / pull", (v) => v.toFixed(2)],
  ["orbit_az", "Orbit ↔", (v) => `${v.toFixed(1)}°`], ["orbit_el", "Orbit ↕", (v) => `${v.toFixed(1)}°`], ["pivot_z", "Orbit pivot", (v) => v.toFixed(2)],
  ["yaw", "Yaw", (v) => `${v.toFixed(1)}°`], ["pitch", "Pitch", (v) => `${v.toFixed(1)}°`], ["roll", "Roll", (v) => `${v.toFixed(1)}°`],
  ["zoom", "Zoom · FOV", (v) => `${v.toFixed(2)}×`],
];
const CAM_GROUPS: [string, (keyof CameraState)[], boolean][] = [
  ["POSITION", ["tx", "ty", "tz"], true], ["ORBIT", ["orbit_az", "orbit_el", "pivot_z"], true],
  ["ORIENTATION", ["yaw", "pitch", "roll"], false], ["OPTICS", ["zoom"], true],
];
function buildCameraControls() {
  const box = $("#camera-controls");
  box.innerHTML = "";
  for (const [title, keys, open] of CAM_GROUPS) {
    const g = document.createElement("details");
    g.className = "group";
    g.open = open;
    g.innerHTML = `<summary>${title}</summary><div class="group-body controls"></div>`;
    const body = g.querySelector(".group-body")!;
    for (const k of keys) {
      const [, label] = CAM_LABELS.find(([kk]) => kk === k)!;
      const [min, max, step] = LIMITS[k];
      const l = document.createElement("label");
      l.className = "slider";
      l.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" data-cam="${k}" aria-label="${label}" /><output data-out="${k}"></output>`;
      body.appendChild(l);
      const input = l.querySelector("input")!;
      input.addEventListener("input", () => { cancelAnim(); setCam({ ...S.cam, [k]: parseFloat(input.value) }); });
      input.addEventListener("dblclick", () => setCam({ ...S.cam, [k]: (IDENTITY as any)[k] }));
    }
    box.appendChild(g);
  }
  box.appendChild($("#adv-geometry"));  // ADVANCED GEOMETRY: depth -> mesh settings (rebuilds the scene)
}
function paintCameraControls() {
  for (const [k, , fmt] of CAM_LABELS) {
    const i = document.querySelector<HTMLInputElement>(`[data-cam="${k}"]`);
    const o = document.querySelector<HTMLOutputElement>(`[data-out="${k}"]`);
    if (i && document.activeElement !== i) i.value = String(S.cam[k]);
    if (o) {
      o.textContent = fmt(S.cam[k]);
      if (k === "zoom" && S.scene) {
        const it = S.scene.intrinsics;
        const hf = horizontalFovDeg(scaled({ ...it }, it.width, it.height, S.cam.zoom));
        o.textContent = `${hf.toFixed(0)}°`;
        o.title = `${S.cam.zoom.toFixed(2)}× zoom`;
      }
    }
  }
  $$("#presets [data-preset]").forEach((b) => {
    const p = S.presets[b.dataset.preset!];
    b.classList.toggle("active", !!p && stateKey(p) === stateKey(S.cam));
  });
}

function clampCam(c: CameraState): CameraState {
  const o: any = { ...c };
  for (const k of Object.keys(LIMITS) as (keyof CameraState)[]) o[k] = Math.min(LIMITS[k][1], Math.max(LIMITS[k][0], o[k]));
  return o;
}
function setCam(c: CameraState, settle = true) {
  S.cam = clampCam(c);
  S.dirty = true;
  paintCameraControls();
  paintHud();
  if (settle) scheduleSettle();
}

let anim: number | null = null;
function cancelAnim() { if (anim) cancelAnimationFrame(anim); anim = null; }
function animateTo(target: CameraState, ms = 750) {
  cancelAnim();
  const from = { ...S.cam }, t0 = performance.now();
  const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const step = () => {
    const t = Math.min(1, (performance.now() - t0) / ms);
    setCam(lerpState(from, target, ease(t)), t >= 1);
    anim = t < 1 ? requestAnimationFrame(step) : null;
  };
  anim = requestAnimationFrame(step);
}

function buildPresets() {
  const box = $("#presets");
  box.innerHTML = `<span class="label">PRESETS</span>`;
  for (const name of Object.keys(PRESET_SPECS)) {
    const b = document.createElement("button");
    b.textContent = name;
    b.dataset.preset = name;
    b.onclick = () => applyPreset(name);
    box.appendChild(b);
  }
}
function applyPreset(name: string) {
  if (!S.scene) return;
  if (S.tab !== "perspective" && S.tab !== "geometry" && S.tab !== "reconstructed" && S.tab !== "compare" && S.tab !== "mask") setTab("perspective");
  const p = S.presets[name];
  if (p) animateTo({ ...p });
}

// pointer interaction on the canvas
let drag: { x: number; y: number; btn: number; shift: boolean; start: CameraState } | null = null;
canvas.addEventListener("pointerdown", (e) => {
  if (!S.scene) return;
  cancelAnim();
  canvas.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, btn: e.button, shift: e.shiftKey || e.button === 2, start: { ...S.cam } };
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  const w = canvas.clientWidth;
  if (drag.shift) setCam({ ...drag.start, tx: drag.start.tx - (dx / w) * 0.3, ty: drag.start.ty + (dy / w) * 0.3 });
  else setCam({ ...drag.start, orbit_az: drag.start.orbit_az + (dx / w) * 30, orbit_el: drag.start.orbit_el - (dy / w) * 30 });
});
const endDrag = () => { drag = null; };
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("dblclick", () => animateTo({ ...IDENTITY, pivot_z: S.cam.pivot_z }));
canvas.addEventListener("wheel", (e) => {
  if (!S.scene) return;
  e.preventDefault();
  cancelAnim();
  if (e.altKey || e.ctrlKey) setCam({ ...S.cam, zoom: S.cam.zoom * Math.exp(-e.deltaY * 0.0015) });
  else setCam({ ...S.cam, tz: S.cam.tz - e.deltaY * 0.0008 });
}, { passive: false });

// ------------------------------------------------------------------------------- settle: backend render
let settleTimer: number | undefined;
let renderAbort: AbortController | null = null;
function scheduleSettle(ms = 320) {
  clearTimeout(settleTimer);
  settleTimer = window.setTimeout(settle, ms);
}
async function settle() {
  const sid = S.session?.session;
  if (!sid || !S.scene) return;
  const cam = { ...S.cam };
  const key = stateKey(cam);
  if (S.view?.camera_key === key) { paintStage(); return; }
  renderAbort?.abort();
  renderAbort = new AbortController();
  const token = ++S.renderToken;
  try {
    const r = await api.render(sid, cam, renderAbort.signal);
    if (token !== S.renderToken || r.camera_key !== stateKey(S.cam)) return; // stale: camera moved on
    S.view = r;
    if (r.ai) S.ai.set(r.view_id, r.ai);
    paintRecon();
    paintStage();
    paintLab();
    if (S.version === "v3") { S.v3Mask = null; S.medServer = null; S.medVerify = ""; S.rel = null; paintGen(); void refreshV3Mask(); paintCost(); paintMed(); }
    if (S.rec) paintRecStats();
  } catch (e) { fail(e, "Render"); }
}

// ------------------------------------------------------------------------------- reconstruction panel
function paintRecon() {
  const v = currentView();
  const lvl = $("#recon-level");
  const info = $("#recon-info");
  if (!v) { lvl.dataset.level = ""; lvl.innerHTML = S.scene ? "Measuring view…" : "—"; info.innerHTML = ""; updateButtons(); return; }
  const st = v.stats;
  lvl.dataset.level = st.synthesis_level;
  lvl.innerHTML = st.coverage === 0 ? `NO SYNTHESIS REQUIRED<small>every pixel comes from the photo</small>`
    : `${st.synthesis_level} SYNTHESIS REQUIRED<small>${synthesisCopy(st.synthesis_level)}</small>`;
  const ai = S.ai.get(v.view_id);
  const rows: [string, string][] = [
    ["Missing area", fmtPct(st.coverage)],
    ["· disoccluded", fmtPct(st.disoccluded_fraction)],
    ["· out of frame", fmtPct(st.out_of_frame_fraction)],
    ["· small gaps", fmtPct(st.small_gap_fraction)],
    ["· seam band", fmtPct(st.seam_fraction)],
    ["· distorted boundary", fmtPct((st as any).boundary_fraction ?? 0)],
    ["Render · mask", `${st.render_ms.toFixed(0)} · ${st.mask_ms.toFixed(0)} ms`],
    ["Quick repair", st.quick_repair ? `${st.quick_repair.ms.toFixed(0)} ms` : "—"],
    ["AI reconstruction", ai ? (ai.skipped ? "not needed (no missing pixels)" : `${ai.total_ms.toFixed(0)} ms · ${ai.crops.length} crop${ai.crops.length === 1 ? "" : "s"}`) : "not run"],
  ];
  if (ai && !ai.skipped) rows.push(["Effective inpaint res.", `${Math.round((ai.effective_scale_min ?? 1) * 100)}% of view`], ["Valid pixels kept", ai.preserved_valid_pixels ? "bit-exact ✓" : "CHECK FAILED"]);
  if (st.identity_metrics) rows.push(["Identity PSNR / SSIM", `${st.identity_metrics.psnr_db ?? "∞"} dB / ${st.identity_metrics.ssim.toFixed(4)}`]);
  info.innerHTML = rows.map(([k, val]) => `<span class="k">${k}</span><span class="v">${val}</span>`).join("");
  $("#run-ai").parentElement!.hidden = S.version === "v3";
  updateButtons();
}

function setMode(m: Mode) {
  S.mode = m;
  $$("#mode-seg [data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
  if (S.tab !== "reconstructed" && S.tab !== "compare") setTab("reconstructed");
  else paintStage();
}

let aiAbort: AbortController | null = null;
async function runAI() {
  const sid = S.session?.session;
  if (!sid || !S.scene) return;
  clearTimeout(settleTimer);
  if (!currentView()) await settle();
  const v = currentView();
  if (!v) return;
  if (S.ai.has(v.view_id)) { setMode("ai"); return; }
  if (v.stats.coverage === 0) {
    toast("No missing pixels in this view — nothing to synthesise.");
  }
  aiAbort?.abort();
  aiAbort = new AbortController();
  busy("INPAINTING", "AI RECONSTRUCTION · LaMa on missing pixels only");
  try {
    const r = await api.inpaint(sid, v.view_id, aiAbort.signal);
    S.ai.set(r.view_id, r.ai);
    if (currentView()?.view_id === r.view_id) { setMode("ai"); paintRecon(); }
  } catch (e) { fail(e, "AI reconstruction"); }
  finally { busy(""); paintLab(); }
}

function updateButtons() {
  const has = !!S.scene;
  $<HTMLButtonElement>("#run-ai").disabled = !has || S.busy === "INPAINTING" || S.health?.models.find((m) => m.role === "inpainting")?.state !== "ready";
  $<HTMLButtonElement>("#do-export").disabled = !has || !!S.busy;
  $<HTMLButtonElement>("#apply-scene").disabled = !has || !!S.busy;
  $$<HTMLButtonElement>("[data-tab]").forEach((b) => (b.disabled = !has && !["original", "perspective"].includes(b.dataset.tab!)));
}

// ------------------------------------------------------------------------------- depth controls
const DEPTH_CONTROLS: [string, string, number, number, number, (v: number) => string][] = [
  ["depth_range", "Depth strength", 1.5, 10, 0.1, (v) => `${v.toFixed(1)}×`],
  ["edge_threshold", "Edge cut", 0.02, 0.3, 0.005, (v) => v.toFixed(3)],
  ["mesh_density", "Mesh density", 256, 1024, 64, (v) => `${v}`],
  ["lo_percentile", "Far clip %", 0, 10, 0.5, (v) => v.toFixed(1)],
  ["hi_percentile", "Near clip %", 90, 100, 0.5, (v) => v.toFixed(1)],
  ["source_fov_deg", "Source FOV", 30, 110, 1, (v) => `${v.toFixed(0)}°`],
];
function buildDepthControls() {
  const box = $("#depth-controls");
  box.innerHTML = "";
  for (const [k, label, min, max, step, fmt] of DEPTH_CONTROLS) {
    const l = document.createElement("label");
    l.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" data-depth="${k}" /><output data-dout="${k}"></output>`;
    box.appendChild(l);
    const i = l.querySelector("input")!;
    i.addEventListener("input", () => { l.querySelector("output")!.textContent = fmt(parseFloat(i.value)); });
  }
  const eng = document.createElement("label");
  eng.innerHTML = `<span>Geometry engine</span><select id="engine"><option value="v2">v2 · corrected</option><option value="v1">v1 · original (EP.004 baseline)</option></select>`;
  box.prepend(eng);
  eng.querySelector("select")!.addEventListener("change", (e) => {
    const val = (e.target as HTMLSelectElement).value;
    $<HTMLInputElement>("#edge-snap").checked = val === "v1";
    $<HTMLInputElement>("#ctx-guard").checked = false;  // both engines default to off; v1 never had it
    S.version = val === "v1" ? "v1" : S.version === "v1" ? "v2" : S.version;
    paintVersions();
    rebuildScene();
  });
  const snap = document.createElement("label");
  snap.className = "check";
  snap.innerHTML = `<input type="checkbox" id="edge-snap" /> Edge snapping (removes flying pixels at depth edges)`;
  box.appendChild(snap);
  const guard = document.createElement("label");
  guard.className = "check";
  guard.innerHTML = `<input type="checkbox" id="ctx-guard" /> Hide nearby foreground from AI fill (stops ghost copies of edges; can leave dark notches)`;
  box.appendChild(guard);
  const hist = document.createElement("canvas");
  hist.id = "hist"; hist.width = 600; hist.height = 90;
  hist.style.cssText = "width:100%;height:60px;margin-top:6px";
  box.appendChild(hist);
}
function paintDepth() {
  const sc = S.scene, d = S.depth;
  if (!sc) { $("#depth-info").innerHTML = `<span class="k">Model</span><span class="v">${S.health?.models.find((m) => m.role === "depth")?.name ?? "—"}</span>`; return; }
  const p = sc.params;
  for (const [k, , , , , fmt] of DEPTH_CONTROLS) {
    const val = k === "source_fov_deg" ? sc.intrinsics.diagonal_fov_deg : p[k];
    const i = document.querySelector<HTMLInputElement>(`[data-depth="${k}"]`)!;
    i.value = String(val);
    document.querySelector(`[data-dout="${k}"]`)!.textContent = fmt(val);
  }
  $<HTMLInputElement>("#edge-snap").checked = p.edge_snap;
  $<HTMLInputElement>("#ctx-guard").checked = (p.context_px ?? 0) > 0;
  $<HTMLSelectElement>("#engine").value = p.depth_upsampling === "bicubic" && p.stretch_metric === "raw" ? "v1" : "v2";
  const rows: [string, string][] = [
    ["Model", d ? `${d.model_name} · ${d.precision.split("/")[0].trim()}` : "—"],
    ["Runtime", d?.runtime ?? "—"],
    ["Model input", d ? `${d.model_input[0]}×${d.model_input[1]}` : "—"],
    ["Inference", d ? `${d.inference_ms.toFixed(0)} ms (total ${d.total_ms.toFixed(0)} ms)` : "—"],
    ["Engine", p.depth_upsampling === "bicubic" && p.stretch_metric === "raw" ? "v1 · original" : `v2 · ${p.depth_upsampling} depth upsampling`],
    ["Mesh", `${sc.mesh.vertices.toLocaleString()} v · ${sc.mesh.triangles.toLocaleString()} tri`],
    ["Cut at edges", `${sc.mesh.rejected_triangles.toLocaleString()} tri`],
    ["Source FOV", `${sc.intrinsics.diagonal_fov_deg.toFixed(1)}° diag · ${sc.intrinsics.fov_source}`],
    ["Output", "relative depth · no metric units"],
  ];
  $("#depth-info").innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join("");
  const c = $<HTMLCanvasElement>("#hist");
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, c.width, c.height);
  const h = sc.histogram, mx = Math.max(...h, 1);
  const bw = c.width / h.length;
  h.forEach((n, i) => {
    const t = i / (h.length - 1);
    ctx.fillStyle = t < 0.33 ? "#771B35" : t < 0.66 ? "#A1AC59" : "#FFB82E";
    const bh = (n / mx) * (c.height - 18);
    ctx.fillRect(i * bw + 1, c.height - 14 - bh, bw - 2, bh);
  });
  ctx.fillStyle = "#171717";
  ctx.font = "500 20px IBM Plex Mono";
  ctx.fillText("FAR", 2, c.height - 0);
  ctx.fillText("NEAR", c.width - 52, c.height - 0);
}

async function rebuildScene() {
  const sid = S.session?.session;
  if (!sid) return;
  const params: any = {};
  for (const [k] of DEPTH_CONTROLS) params[k] = parseFloat(document.querySelector<HTMLInputElement>(`[data-depth="${k}"]`)!.value);
  params.mesh_density = Math.round(params.mesh_density);
  // the FOV slider shows the effective FOV rounded to 1°: unless the user moved it, keep the scene's own
  // setting (null = EXIF/default), so an engine switch does not quietly change the geometry
  const sc = S.scene;
  if (sc && Math.round(sc.intrinsics.diagonal_fov_deg) === params.source_fov_deg) {
    if (sc.params.source_fov_deg == null) delete params.source_fov_deg; else params.source_fov_deg = sc.params.source_fov_deg;
  }
  params.edge_snap = $<HTMLInputElement>("#edge-snap").checked;
  params.context_px = $<HTMLInputElement>("#ctx-guard").checked ? CONTEXT_GUARD_PX : 0;
  params.engine = $<HTMLSelectElement>("#engine").value;
  busy("RECONSTRUCTING", "Rebuilding scene geometry");
  try {
    const r = await api.scene(sid, params);
    S.scene = r.scene;
    await loadMesh();
    toast(`Scene rebuilt · ${r.scene.mesh.triangles.toLocaleString()} triangles`);
  } catch (e) { fail(e, "Scene rebuild"); }
  finally { busy(""); }
}

// ------------------------------------------------------------------------------- session lifecycle
async function loadTexture(sid: string): Promise<HTMLImageElement> {
  const img = new Image();
  img.decoding = "async";
  img.src = `/api/sessions/${sid}/texture.jpg?t=${Date.now()}`;
  await img.decode();
  return img;
}

/** v2: scale each preset direction so its parallax hits the target for THIS photo, orbiting the
 *  subject's depth. v1 engine: the original fixed values (kept for the EP.004 comparison). */
function calibratePresets(positions: Float32Array) {
  const sc = S.scene!;
  const it = sc.intrinsics;
  const pivot = (sc as any).subject_z ?? 2;
  S.parallaxPts = samplePoints(positions);
  const v1 = sc.params?.depth_upsampling === "bicubic" && sc.params?.stretch_metric === "raw";
  const out: Record<string, CameraState> = {};
  for (const [name, [dir, target]] of Object.entries(PRESET_SPECS)) {
    if (v1) {
      const legacy = (PRESETS_V1 as Record<string, Partial<CameraState>>)[name];
      out[name] = { ...IDENTITY, ...(legacy ?? { orbit_az: 10, orbit_el: 3 }) };
    } else {
      out[name] = target <= 0 ? { ...IDENTITY, pivot_z: pivot } : scaleTo(dir, target, S.parallaxPts, { ...it }, it.width, it.height, pivot);
    }
  }
  S.presets = out;
  if (isIdentity(S.cam)) S.cam = { ...S.cam, pivot_z: out["Original"].pivot_z };
}

async function loadMesh() {
  const sid = S.session!.session;
  const buf = await api.mesh(sid);
  const mesh = parseMesh(buf);
  const it = S.scene!.intrinsics;
  if (!S.textureImg) S.textureImg = await loadTexture(sid);
  R.setScene(mesh, S.textureImg, { fx: it.fx, fy: it.fy, cx: it.cx, cy: it.cy, width: it.width, height: it.height }, S.scene!.mesh.grid,
    { max: S.scene!.params.stretch_max ?? 1.6, relative: (S.scene!.params.stretch_metric ?? "relative") === "relative" });
  S.view = null;
  S.ai.clear();
  S.dirty = true;
  calibratePresets(mesh.positions);
  if (isV1Scene()) S.version = "v1"; else if (S.version === "v1") S.version = "v2";
  paintVersions();
  paintDepth();
  paintCameraControls();
  paintRecon();
  scheduleSettle(50);
}

async function startSession(p: Promise<SessionInfo>, label: string) {
  if (S.busy) return;
  closeDrawers();
  busy("RECONSTRUCTING", `Loading ${label}`);
  try {
    if (S.session) api.deleteSession(S.session.session).catch(() => {});
    const info = await p;
    S.session = info; S.scene = null; S.depth = null; S.view = null; S.ai.clear(); S.textureImg = null;
    S.cam = { ...IDENTITY };
    layout();
    setTab("original");
    paintStage();
    busy("RECONSTRUCTING", "Estimating relative depth · Depth Anything V2 Small");
    const d = await api.depth(info.session);
    S.depth = d.depth; S.scene = d.scene;
    busy("RECONSTRUCTING", "Building textured depth mesh");
    await loadMesh();
    setTab("perspective");
    const ic = d.scene.identity_check;
    toast(`Depth ready in ${d.depth.inference_ms.toFixed(0)} ms · identity view PSNR ${ic.psnr_db ?? "∞"} dB`);
  } catch (e) { fail(e, "Loading photo"); }
  finally { busy(""); paintStage(); paintLab(); }
}

async function clearSession() {
  try { await api.clear(); } catch { /* server may be gone */ }
  S.session = null; S.scene = null; S.depth = null; S.view = null; S.ai.clear(); S.textureImg = null;
  S.cam = { ...IDENTITY };
  $<HTMLImageElement>("#img-main").removeAttribute("src");
  setTab("perspective");
  paintStage(); paintRecon(); paintDepth(); paintLab();
  toast("Session cleared — uploads and renders removed from memory and disk.");
}

// ------------------------------------------------------------------------------- export
async function doExport() {
  const sid = S.session?.session;
  if (!sid || !S.scene) return;
  const kind = $<HTMLSelectElement>("#exp-kind").value;
  const format = $<HTMLSelectElement>("#exp-fmt").value;
  const res = parseInt($<HTMLSelectElement>("#exp-res").value, 10);
  const needsView = !kind.startsWith("depth");
  busy(kind === "ai" || kind === "comparison" ? "INPAINTING" : "RECONSTRUCTING", `Rendering ${res}px export`);
  try {
    let vid: string | undefined;
    if (needsView) {
      const r = await api.render(sid, S.cam, undefined, res);
      vid = r.view_id;
      const wantsAi = kind === "ai" || (kind === "comparison" && S.view && S.ai.has(S.view.view_id));
      if (wantsAi) await api.inpaint(sid, vid);
    }
    const { blob, name } = await api.export(sid, { view_id: vid, kind, format });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    toast(`Exported ${name} (no metadata)`);
  } catch (e) { fail(e, "Export"); }
  finally { busy(""); }
}

// ------------------------------------------------------------------------------- lab
function paintLab() {
  if (!S.lab) return;
  const v = currentView();
  const ai = v ? S.ai.get(v.view_id) : undefined;
  const sys = S.system;
  const m = R.stats;
  const rows: [string, string][] = [
    ["preview fps", S.fps ? S.fps.toFixed(0) : "—"],
    ["frame (cpu submit)", S.lastFrameMs ? `${S.lastFrameMs.toFixed(2)} ms` : "—"],
    ["vertices", m.vertices ? m.vertices.toLocaleString() : "—"],
    ["triangles", m.triangles ? m.triangles.toLocaleString() : "—"],
    ["edge-cut triangles", m.rejected ? m.rejected.toLocaleString() : "—"],
    ["depth model", S.depth ? S.depth.model : "—"],
    ["depth inference", S.depth ? `${S.depth.inference_ms.toFixed(1)} ms` : "—"],
    ["depth input", S.depth ? `${S.depth.model_input.join("×")}` : "—"],
    ["working size", S.session ? S.session.working_size.join("×") : "—"],
    ["identity PSNR", S.scene ? `${S.scene.identity_check.psnr_db ?? "∞"} dB` : "—"],
    ["identity SSIM", S.scene ? S.scene.identity_check.ssim.toFixed(4) : "—"],
    ["identity MAE", S.scene ? S.scene.identity_check.mae.toFixed(3) : "—"],
    ["ref. render", v ? `${v.stats.render_ms.toFixed(0)} ms @ ${v.stats.size.join("×")}` : "—"],
    ["mask coverage", v ? fmtPct(v.stats.coverage) : "—"],
    ["quick repair", v?.stats.quick_repair ? `${v.stats.quick_repair.ms.toFixed(0)} ms` : "—"],
    ["LaMa total", ai && !ai.skipped ? `${ai.total_ms.toFixed(0)} ms` : ai?.skipped ? "skipped" : "—"],
    ["LaMa crops", ai ? `${ai.crops.length}` : "—"],
    ["inpaint model", S.health?.models.find((x) => x.role === "inpainting")?.id ?? "—"],
    ["server RSS", sys ? `${sys.process_rss_mb} MB` : "—"],
    ["free memory", sys ? `${sys.available_memory_mb} MB` : "—"],
    ["power", sys ? `${sys.power}${sys.low_power_mode ? " · low power" : ""}` : "—"],
    ["sessions in memory", sys ? `${sys.sessions}` : "—"],
  ];
  $("#lab-grid").innerHTML = rows.map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
}
function toggleLab(on = !S.lab) {
  S.lab = on;
  $("#lab").hidden = !on;
  $$(".toolbar [data-tool=lab]").forEach((b) => b.classList.toggle("active", on));
  paintLab();
}

// ------------------------------------------------------------------------------- render loop
let frames = 0, fpsT0 = performance.now();
function loop() {
  requestAnimationFrame(loop);
  if (document.hidden) return;
  const continuous = S.lab && (S.tab === "perspective" || S.tab === "geometry");
  if (R.ready && (S.dirty || continuous) && (S.tab === "perspective" || S.tab === "geometry")) {
    const t = performance.now();
    R.render(S.cam);
    S.lastFrameMs = performance.now() - t;
    S.dirty = false;
    frames++;
  }
  const now = performance.now();
  if (now - fpsT0 >= 1000) {
    S.fps = continuous ? (frames * 1000) / (now - fpsT0) : 0;
    frames = 0; fpsT0 = now;
    if (S.lab) paintLab();
  }
}

// ------------------------------------------------------------------------------- gallery / drawers
async function openGallery() {
  const d = $("#gallery");
  d.hidden = false;
  const grid = $("#gallery-grid");
  if (grid.childElementCount) return;
  try {
    const g = await api.gallery();
    for (const it of g.items) {
      const b = document.createElement("button");
      b.innerHTML = `<img src="/gallery/${it.thumb}" alt="" loading="lazy" /><div class="cap"><div class="t">${it.title}</div><div class="c">${it.category} · ${it.credit}</div></div>`;
      b.onclick = () => startSession(api.fromGallery(it.id), it.title);
      grid.appendChild(b);
    }
  } catch (e) { fail(e, "Gallery"); }
}
function closeDrawers() { $("#gallery").hidden = true; $("#help").hidden = true; }

const SHORTCUTS: [string, string][] = [
  ["1 – 7", "Switch view tab"], ["← → ↑ ↓", "Move camera"], ["W / S", "Push in / pull back"], ["Q / D", "Orbit left / right"],
  ["Z / X", "Zoom in / out"], ["0", "Reset to original view"], ["P", "Next preset"], ["A", "Run AI reconstruction"],
  ["V", "Cycle raw · quick · AI"], ["M", "Show missing regions"], ["L", "Lab readout"], ["R", "Recording mode"],
  ["U / G", "Upload / gallery"], ["E", "Export"], ["⇧1 / ⇧2 / ⇧3", "Version V1 / V2 / V3"], ["F", "Fullscreen viewfinder"],
  ["[ / ]", "Recording: previous / next step"], ["?", "This list"], ["Esc", "Close panels / leave recording"],
];

let presetIdx = 0;
window.addEventListener("keydown", (e) => {
  const tgt = e.target as HTMLElement;
  if (tgt && (tgt.tagName === "INPUT" || tgt.tagName === "SELECT" || tgt.tagName === "TEXTAREA") && (tgt as HTMLInputElement).type !== "range") return;
  if (e.metaKey || e.ctrlKey) return;
  const k = e.key;
  if (!$("#lightbox").hidden) { if (k === "Escape") $("#lightbox").hidden = true; return; }
  if (e.shiftKey && /^Digit[123]$/.test(e.code)) { e.preventDefault(); return void selectVersion(("v" + e.code.slice(-1)) as Version); }
  if (document.body.classList.contains("recording")) {
    if (k === "]" || k === "PageDown") { e.preventDefault(); return void setRec(S.rec + 1); }
    if (k === "[" || k === "PageUp") { e.preventDefault(); return void setRec(S.rec - 1); }
  }
  const tabs: Tab[] = ["original", "perspective", "depth", "geometry", "mask", "reconstructed", "compare"];
  const c = S.cam;
  const mv = (d: Partial<CameraState>) => { e.preventDefault(); cancelAnim(); setCam({ ...c, ...d }); };
  if (/^[1-7]$/.test(k)) return setTab(tabs[parseInt(k, 10) - 1]);
  switch (k) {
    case "ArrowLeft": return mv({ tx: c.tx - 0.01 });
    case "ArrowRight": return mv({ tx: c.tx + 0.01 });
    case "ArrowUp": return mv({ ty: c.ty + 0.01 });
    case "ArrowDown": return mv({ ty: c.ty - 0.01 });
    case "w": case "W": return mv({ tz: c.tz + 0.03 });
    case "s": case "S": return mv({ tz: c.tz - 0.03 });
    case "q": case "Q": return mv({ orbit_az: c.orbit_az - 1 });
    case "d": case "D": return mv({ orbit_az: c.orbit_az + 1 });
    case "z": case "Z": return mv({ zoom: c.zoom * 1.05 });
    case "x": case "X": return mv({ zoom: c.zoom / 1.05 });
    case "0": return animateTo({ ...IDENTITY, pivot_z: c.pivot_z });
    case "p": case "P": { const names = Object.keys(PRESET_SPECS); presetIdx = (presetIdx + 1) % names.length; return applyPreset(names[presetIdx]); }
    case "a": case "A": return S.version === "v3" ? setMode("ai") : void runAI();
    case "v": case "V": return setMode(S.mode === "raw" ? "quick" : S.mode === "quick" ? "ai" : "raw");
    case "m": case "M": return toggleOverlay();
    case "l": case "L": return toggleLab();
    case "r": case "R": return toggleRecording();
    case "f": case "F": document.body.classList.toggle("fullscreen-vf"); return layout();
    case "u": case "U": return $("#file").click();
    case "g": case "G": return void openGallery();
    case "e": case "E": return void doExport();
    case "?": $("#help").hidden = !$("#help").hidden; return;
    case "Escape": closeDrawers(); document.body.classList.remove("fullscreen-vf"); return toggleRecording(false);
  }
});

function toggleOverlay() {
  R.overlay = !R.overlay;
  $("#overlay-toggle").innerHTML = `${R.overlay ? "Hide" : "Show"} missing <kbd>M</kbd>`;
  S.dirty = true;
  paintLegend();
}

// ------------------------------------------------------------------------------- wiring
function wire() {
  $$("[data-tab]").forEach((b) => (b.onclick = () => setTab(b.dataset.tab as Tab)));
  $$("#mode-seg [data-mode]").forEach((b) => (b.onclick = () => (b.dataset.mode === "ai" && S.version !== "v3" && currentView() && !S.ai.has(currentView()!.view_id) ? runAI() : setMode(b.dataset.mode as Mode))));
  $$<HTMLButtonElement>(".ver[data-version]").forEach((b) => (b.onclick = () => void selectVersion(b.dataset.version as Version)));
  $$<HTMLButtonElement>("#gen-preset [data-preset-v3]").forEach((b) => (b.onclick = () => {
    S.v3Preset = b.dataset.presetV3!;
    const p = (S.v3?.presets as any)?.[S.v3Preset];
    if (p) { S.v3Mode = p.mask_mode === "maximum" ? "maximum" : p.mask_mode; $<HTMLInputElement>("#gen-cands").value = String(p.candidates); $<HTMLInputElement>("#gen-steps").value = ""; $<HTMLInputElement>("#gen-steps").placeholder = String(p.steps); }
    paintGen(); paintCost(); void refreshV3Mask(); refreshEditorCats();
  }));
  $$<HTMLButtonElement>("#gen-mode [data-gmode]").forEach((b) => (b.onclick = () => { S.v3Mode = b.dataset.gmode!; S.v3Mask = null; paintGen(); void refreshV3Mask(); refreshEditorCats(); }));
  $$<HTMLButtonElement>("#gen-outpaint [data-op]").forEach((b) => (b.onclick = () => { S.v3Outpaint = b.dataset.op!; S.v3Mask = null; paintGen(); void refreshV3Mask(); refreshEditorCats(); }));
  wireMed();
  $("#gen-inspect").onclick = () => { S.maskView = "v3regions"; setTab("mask"); };
  $("#gen-run").onclick = () => void runV3();
  $("#gen-cancel").onclick = () => void cancelV3();
  $("#gen-reset-prompt").onclick = () => { $<HTMLTextAreaElement>("#gen-prompt").value = (S.v3?.presets as any)?._default_prompt ?? ""; $<HTMLTextAreaElement>("#gen-neg").value = (S.v3?.presets as any)?._default_negative ?? ""; };
  $("#run-compare").onclick = () => void runCompare();
  $$<HTMLButtonElement>("#cmp-style [data-cs]").forEach((b) => (b.onclick = () => { S.cmpStyle = b.dataset.cs as any; paintStage(); }));
  const opts = [["original", "Original"], ["v1", "V1 (render on request)"], ["v2", "V2 (render on request)"], ["v2lama", "V2 LaMa (this view)"], ["v3", "V3 (this view)"]];
  for (const id of ["#split-a", "#split-b"]) {
    const sel = $<HTMLSelectElement>(id);
    sel.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.onchange = () => { if (id === "#split-a") S.splitA = sel.value; else S.splitB = sel.value; paintStage(); };
  }
  $("#lb-close").onclick = () => ($("#lightbox").hidden = true);
  $$<HTMLButtonElement>("#lb-zoom [data-z]").forEach((b) => (b.onclick = () => setLbZoom(parseInt(b.dataset.z!, 10))));
  $("#img-main").addEventListener("dblclick", () => { const im = $<HTMLImageElement>("#img-main"); if (im.src) openLightbox(im.src, $("#vf-id").textContent || ""); });
  $("#vf-full").onclick = () => { document.body.classList.toggle("fullscreen-vf"); layout(); };
  $("#exp-v3").onclick = () => {
    const j = v3ForView(currentView());
    if (!j) return;
    const a = document.createElement("a");
    a.href = v3CandImg(j.id, v3CandIdx(j), "final");
    a.download = `perspective_v3_${j.id}_seed${j.result!.candidates[v3CandIdx(j)].seed}.png`;
    a.click();
  };
  const tools: Record<string, () => void> = {
    upload: () => $("#file").click(), gallery: () => void openGallery(),
    camera: () => { setTab("perspective"); flash("camera"); }, depth: () => { setTab("depth"); flash("depth"); },
    geometry: () => setTab("geometry"), mask: () => setTab("mask"), compare: () => setTab("compare"),
    export: () => flash("export"), lab: () => toggleLab(), record: () => toggleRecording(),
    clear: () => void clearSession(),
  };
  $$(".toolbar [data-tool]").forEach((b) => (b.onclick = () => tools[b.dataset.tool!]?.()));
  $<HTMLInputElement>("#file").onchange = (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) startSession(api.upload(f), f.name);
    (e.target as HTMLInputElement).value = "";
  };
  $("#empty-upload").onclick = () => $("#file").click();
  $("#empty-gallery").onclick = () => void openGallery();
  $("#gallery-close").onclick = closeDrawers;
  $("#help-close").onclick = closeDrawers;
  $("#reset-cam").onclick = () => animateTo({ ...IDENTITY, pivot_z: S.cam.pivot_z });
  $("#overlay-toggle").onclick = toggleOverlay;
  $("#run-ai").onclick = () => void runAI();
  $("#apply-scene").onclick = () => void rebuildScene();
  $("#do-export").onclick = () => void doExport();
  $<HTMLInputElement>("#outline-ai").onchange = () => paintStage();
  $("#help-list").innerHTML = SHORTCUTS.map(([k, v]) => `<span class="k"><kbd>${k}</kbd></span><span class="v">${v}</span>`).join("");

  // drag-and-drop upload (only files the user drops)
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { depth++; $("#drop").hidden = false; } });
  window.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("#drop").hidden = true; } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault(); depth = 0; $("#drop").hidden = true;
    const f = e.dataTransfer?.files?.[0];
    if (f) startSession(api.upload(f), f.name);
  });

  // comparison split
  const handle = $("#cmp-handle");
  let splitting = false;
  const setSplit = (x: number) => {
    const r = $("#compare").getBoundingClientRect();
    const p = Math.min(1, Math.max(0, (x - r.left) / r.width));
    handle.style.left = `${p * 100}%`;
    $("#cmp-b-wrap").style.clipPath = `inset(0 0 0 ${p * 100}%)`;
  };
  handle.addEventListener("pointerdown", (e) => { splitting = true; handle.setPointerCapture(e.pointerId); });
  handle.addEventListener("pointermove", (e) => splitting && setSplit(e.clientX));
  handle.addEventListener("pointerup", () => (splitting = false));
  $("#compare").addEventListener("click", (e) => { if (e.target !== handle) setSplit((e as MouseEvent).clientX); });
  handle.addEventListener("keydown", (e) => {
    const cur = parseFloat(handle.style.left || "50") / 100;
    const r = $("#compare").getBoundingClientRect();
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.stopPropagation(); e.preventDefault(); setSplit(r.left + r.width * (cur + (e.key === "ArrowLeft" ? -0.05 : 0.05))); }
  });
}

function flash(section: string) {
  const el = document.querySelector<HTMLElement>(`[data-section="${section}"]`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "start" });
  el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
}

async function pollHealth() {
  try {
    S.health = await api.health();
    S.system = await api.system();
    S.v3 = await api.v3Status().catch(() => null);
    if (!S.modelsInfo) S.modelsInfo = await api.models().catch(() => null);
    const dp = (S.v3?.presets as any)?._default_prompt;
    if (dp && !$<HTMLTextAreaElement>("#gen-prompt").dataset.init) {
      $<HTMLTextAreaElement>("#gen-prompt").value = dp;
      $<HTMLTextAreaElement>("#gen-neg").value = (S.v3?.presets as any)?._default_negative ?? "";
      $<HTMLTextAreaElement>("#gen-prompt").dataset.init = "1";
    }
    if (S.version === "v3") { paintGen(); paintCost(); }
  } catch {
    S.health = null;
  }
  paintStatus();
  updateButtons();
  if (!S.scene) paintDepth();
  paintLab();
  const loading = S.health?.status === "LOADING MODELS";
  setTimeout(pollHealth, loading || jobActive() ? 1000 : 4000);
}

// ------------------------------------------------------------------------------- versions (V1 / V2 / V3)
function isV1Scene(): boolean { return !!S.scene && S.scene.params?.depth_upsampling === "bicubic" && S.scene.params?.stretch_metric === "raw"; }
function paintVersions() {
  $$<HTMLButtonElement>(".ver[data-version]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.version === S.version)));
  $("#gen-panel").hidden = S.version !== "v3";
  $("#cost-panel").hidden = S.version !== "v3";
  $("#med-panel").hidden = S.version !== "v3";
  if (S.version !== "v3" && S.maskView === "edit") S.maskView = "categories";
  $("#recon-ver").textContent = S.version === "v1" ? "V1 · original mesh + LaMa" : S.version === "v2" ? "V2 · corrected mesh + LaMa" : "V3 · V2 geometry; LaMa kept as baseline";
  $<HTMLButtonElement>("[data-mode=ai]").textContent = S.version === "v3" ? "V3 GENERATIVE" : "AI RECONSTRUCTION";
}
async function selectVersion(v: Version, quiet = false) {
  if (S.busy) return;
  S.version = v;
  paintVersions();
  if (S.scene && (v === "v1") !== isV1Scene()) {
    $<HTMLSelectElement>("#engine").value = v === "v1" ? "v1" : "v2";
    $<HTMLInputElement>("#edge-snap").checked = v === "v1";
    $<HTMLInputElement>("#ctx-guard").checked = false;
    if (!quiet) toast(`Camera kept exactly · ${v === "v1" ? "V1 presets are its original fixed values" : "V2/V3 presets are calibrated per photo"}`);
    await rebuildScene();
  }
  if (v === "v3") { flash("generative"); void refreshV3Mask(); }
  paintRecon(); paintStage(); paintGen(); paintCost(); paintMed();
}

// ------------------------------------------------------------------------------- generative lab (V3)
async function refreshV3Mask() {
  const sid = S.session?.session, v = currentView();
  if (S.version !== "v3" || !sid || !v) return;
  try {
    const st = editFor(v.view_id);
    const edit = st && hasEdits(st) ? await uploadEdits(sid, st) : null;
    const r = await api.v3Mask(sid, v.view_id, S.v3Mode, S.v3Outpaint, edit);
    if (currentView()?.view_id === r.view_id) {
      S.v3Mask = r;
      if (edit) checkServer(r, st!);
      paintGen(); paintCost(); paintMed(); if (S.tab === "mask") paintStage();
    }
  } catch (e) { fail(e, "V3 mask"); }
}
const V3_TERMINAL = ["done", "error", "cancelled"];
function jobActive(): boolean { return !!S.v3Job && !V3_TERMINAL.includes(S.v3Job.state); }
function presetModel(): string { return (S.v3?.presets as any)?.[S.v3Preset]?.model ?? ""; }
const GB = (b: number | null | undefined) => (b == null ? "—" : `${(b / 2 ** 30).toFixed(2)} GB`);
/** Peak footprint of one V3 job: the worker resets its interval counter per job; older results only have the
 *  worker-lifetime peak, which can include an earlier, larger model, so they say so. */
const jobPeak = (j: V3Job | null | undefined): { b: number | undefined; scope: string } => {
  const m = j?.result?.memory;
  return m?.job_max_phys_footprint ? { b: m.job_max_phys_footprint, scope: "this job" } : { b: m?.lifetime_max_phys_footprint, scope: "worker lifetime" };
};

function paintGen() {
  if (S.version !== "v3") return;
  const st = S.v3;
  const box = $("#gen-install");
  const mid = presetModel();
  const m = st?.models?.[mid];
  if (!st) box.innerHTML = `<span class="k">Checking V3 installation…</span>`;
  else if (!st.environment.present || !m || !m.verified) {
    box.className = "gen-install missing";
    box.innerHTML = `<span class="k">V3 MODEL NOT INSTALLED</span><span>${!st.environment.present ? "Isolated environment .venv-v3 is missing." : `Model ${mid} is not on disk or failed verification.`}</span>
      <span class="mono">install: .venv-v3/bin/python scripts/download_v3_models.py sdxl sd15 · remove: ${st.removal}</span>`;
  } else {
    box.className = "gen-install";
    box.innerHTML = `<span><span class="k">${m.name}</span> · ${(m.bytes / 1e9).toFixed(2)} GB · verified SHA-256 ✓</span>
      <span class="mono">${m.license} · ${m.repo}@${m.revision.slice(0, 8)}</span><span class="mono">${m.location.replace(/^.*project-perspective\//, "")} · worker ${st.worker}</span>`;
  }
  $$<HTMLButtonElement>("#gen-preset [data-preset-v3]").forEach((b) => b.classList.toggle("active", b.dataset.presetV3 === S.v3Preset));
  $$<HTMLButtonElement>("#gen-mode [data-gmode]").forEach((b) => b.classList.toggle("active", b.dataset.gmode === S.v3Mode));
  $$<HTMLButtonElement>("#gen-outpaint [data-op]").forEach((b) => b.classList.toggle("active", b.dataset.op === S.v3Outpaint));
  const v = currentView();
  const mk = S.v3Mask && v && S.v3Mask.view_id === v.view_id ? S.v3Mask : null;
  const p = (st?.presets as any)?.[S.v3Preset];
  const native = mid.startsWith("sdxl") ? 1024 : mid.startsWith("sd15") ? 512 : null;
  const metric = (k: string, val: string, m2 = "", cls = "") => `<div class="metric ${cls}"><div class="k">${k}</div><div class="v">${val}</div>${m2 ? `<div class="m">${m2}</div>` : ""}</div>`;
  $("#gen-stats").innerHTML = !v ? "" :
    metric("Unsupported", fmtPct(v.stats.coverage), "V2 missing-region mask", "lilac") +
    metric("Authorized", mk ? fmtPct(mk.eligible_fraction) : "…", mk ? `of ${mk.frame_size.join("×")} px${mk.crop ? " (cropped)" : ""}${mk.edit ? " · EDITED" : ""}` : "", "mustard") +
    metric("+ Adaptive", mk ? fmtPct(mk.added_fraction) : "…", mk ? `protected ${fmtPct(mk.protected_fraction)}` : "") +
    metric("Model res.", native ? `${native}²` : "—", p ? `${p.steps} steps · ${p.candidates} cand. · ${p.crop}` : "", "olive") +
    (p?.init === "prefill" ? `<div class="gen-init note">Starts from the <b>V2 LaMa fill</b> of this view and regenerates it
      (strength ${p.strength}). On real held-out views this scored best of every generative setting tested; from-scratch
      generation invented objects. Measured: <i>docs/BENCHMARKS.md</i>.</div>` : "");
  const running = jobActive();
  const ready = !!st?.available && !!m?.verified && !!v && !!mk && mk.eligible_pixels > 0;
  const run = $<HTMLButtonElement>("#gen-run");
  run.disabled = !ready || running || !!S.busy;
  run.textContent = running ? "GENERATING…" : mk && mk.eligible_pixels === 0 ? "NOTHING TO GENERATE" : "GENERATE RECONSTRUCTION";
  // progress (real values only)
  const j = S.v3Job;
  const pr = $("#gen-progress");
  pr.hidden = !running;
  if (j && running) {
    $("#gp-state").textContent = j.state === "starting" || j.state === "loading" ? "LOADING MODEL" : j.state.toUpperCase();
    const eff = j.effective_steps || 0, nc = j.settings?.candidates ?? 1;
    const crops = eff && j.total_steps % (eff * nc) === 0 ? j.total_steps / (eff * nc) : null;
    const split = eff ? ` = ${eff} effective steps × ${nc} candidate${nc === 1 ? "" : "s"}${crops ? ` × ${crops} crop${crops === 1 ? "" : "s"}` : ""}` : "";
    $("#gp-steps").innerHTML = j.total_steps > 0 && j.step > 0
      ? `denoising step ${j.step} / ${j.total_steps}${split}<div class="track"><div class="fill" style="width:${(100 * j.step / j.total_steps).toFixed(1)}%"></div></div>`
      : `waiting for the first denoising step (no step count yet)<div class="track"><div class="indet"></div></div>`;
    const lvl = st?.memory?.pressure_level ?? 1;
    const w = $("#gp-warn");
    w.hidden = lvl < 2;
    w.textContent = lvl >= 4 ? "System memory pressure CRITICAL — the job stops itself if it stays critical." : "System memory pressure WARN — other apps compete for memory; generation may slow down.";
  }
  paintEff();
  paintGenResult();
}
function tickElapsed() {
  const j = S.v3Job;
  if (j && jobActive() && j.started) $("#gp-elapsed").textContent = `${(Date.now() / 1000 - j.started).toFixed(1)} s`;
}
setInterval(tickElapsed, 200);

function paintGenResult() {
  const out = $("#gen-result");
  const v = currentView();
  const j = S.v3Job;
  if (!j || jobActive()) { out.innerHTML = ""; return; }
  if (j.state === "error") { out.innerHTML = `<div class="err"><b>V3 FAILED · ${j.error_kind ?? "error"}</b><br>${escapeHtml(j.error ?? "")}<br>Nothing was substituted: no LaMa result is shown under the V3 label.</div>`; return; }
  if (j.state === "cancelled") { out.innerHTML = `<div class="stale">Cancelled after ${j.elapsed_s.toFixed(1)} s — nothing was generated.</div>`; return; }
  const cur = v3ForView(v);
  if (!cur) { out.innerHTML = `<div class="stale">The last V3 result belongs to ${j.stale ? "an older scene" : "another camera"} — not shown here. Return to that view or generate again.</div>`; return; }
  const r = cur.result!;
  const sel = v3CandIdx(cur);
  const cands = r.candidates.map((c, i) => `<button class="cand${i === sel ? " active" : ""}" data-cand="${i}" title="candidate ${i + 1}"><img src="${v3CandImg(cur.id, i, "final")}" alt="" /><span>seed ${c.seed}${i === r.selected ? " · auto" : ""}<br>seam ${c.seam_error.toFixed(1)}</span></button>`).join("");
  const res = r.crops.map((c) => c.model_input.join("×")).join(", ");
  const s = cur.settings ?? {};
  const g = s.guidance ?? MODEL_GUIDANCE[s.model];
  const changed = settingsChanged(cur);
  const settingsLine = `<div class="settings">${s.steps} steps × strength ${s.strength ?? 1} = <b>${cur.effective_steps ?? "?"} effective</b> per crop · guidance ${g ?? "default"} ·
    seed ${s.seed} · ${r.candidates.length} cand. · ${cur.mode.toUpperCase()} mask ${cur.mask_sha}${cur.edit ? ` · edit ${cur.edit}` : " · no edits"}
    ${s.roi ? `· region ${s.roi.join(",")} pad ${s.roi_pad ?? 0.25}${s.roi_only ? " · LaMa + local model" : ""}` : ""}<br>prompt: ${escapeHtml((s.prompt ?? "").slice(0, 160))}${(s.prompt ?? "").length > 160 ? "…" : ""}</div>`;
  out.innerHTML = `${changed.length ? `<div class="changed">SETTINGS CHANGED SINCE THIS RESULT: ${changed.join(", ")} — press GENERATE to apply them</div>` : ""}
    ${cur.reused ? `<div class="reused">Reused ${cur.reused}× for an identical request (every input hashed) — not regenerated.</div>` : ""}${settingsLine}<div class="kv">
      <span class="k">Total time</span><span class="v">${r.elapsed_s.toFixed(1)} s (load ${(r.load_ms / 1000).toFixed(1)} s)</span>
      <span class="k">Model input</span><span class="v">${res} · ${r.crops.length} crop${r.crops.length === 1 ? "" : "s"}</span>
      <span class="k">Peak footprint</span><span class="v">${GB(jobPeak(cur).b)} (${jobPeak(cur).scope})</span>
      <span class="k">Outside mask</span><span class="v">${r.candidates.every((c) => c.preserved) ? "byte-identical ✓" : "CHECK FAILED"}</span>
    </div>${r.candidates.length > 1 ? `<div class="cands">${cands}</div><div class="note">Auto-selected: ${r.selection_rule}. Every candidate is kept; pick another to view it.</div>` : ""}`;
  out.querySelectorAll<HTMLButtonElement>("[data-cand]").forEach((b) => (b.onclick = () => { S.v3Cand.set(cur.id, parseInt(b.dataset.cand!, 10)); paintGenResult(); paintStage(); }));
}
function escapeHtml(t: string) { return t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]!)); }

async function runV3() {
  const sid = S.session?.session;
  const v = currentView();
  if (!sid || !v || jobActive()) return;
  const num = (id: string) => { const x = $<HTMLInputElement>(id).value.trim(); return x === "" ? null : parseInt(x, 10); };
  try {
    const body = await requestBody(sid, v.view_id, num);
    S.v3Job = await api.v3Submit(sid, v.view_id, body);
    if (S.v3Job.reused) toast(`Identical request (same pixels, mask, prompt, steps, strength, guidance, seed): showing the finished result of job ${S.v3Job.id}`, false, 6000);
    paintGen(); paintStatus();
    void watchJob(S.v3Job.id);
  } catch (e) { fail(e, "V3 generation"); }
}
let jobTimer: number | undefined;
async function watchJob(jid: string) {
  clearTimeout(jobTimer);
  try {
    const j = await api.v3Job(jid);
    S.v3Job = j;
    if (V3_TERMINAL.includes(j.state)) {
      if (j.state === "done") {
        S.v3Done.set(j.view_id, j);
        if (currentView()?.view_id === j.view_id && !j.stale) { setMode("ai"); toast(`V3 reconstruction finished in ${j.elapsed_s.toFixed(0)} s`); }
      } else if (j.state === "error") toast(`V3 failed (${j.error_kind}) — nothing substituted`, true, 7000);
      paintGen(); paintStatus(); paintCost(); paintRecon(); paintStage();
      return;
    }
  } catch (e) { fail(e, "V3 status"); return; }
  paintGen(); paintStatus();
  jobTimer = window.setTimeout(() => watchJob(jid), 500);
}
async function cancelV3() {
  const j = S.v3Job;
  if (!j || !jobActive()) return;
  try { S.v3Job = await api.v3Cancel(j.id); } catch (e) { fail(e, "Cancel"); }
  paintGen();
}

// ------------------------------------------------------------------------------- mask editor (V3.1)
// The edit map lives in TARGET-IMAGE pixels of one rendered view (S.edits[view_id]); it is uploaded as a
// PNG (PUT .../v3/edits, content-addressed) and the server's own mask stats are compared pixel-for-pixel
// with the editor's count, so what you see is what the model receives.
const ED = new MaskEditor($<HTMLCanvasElement>("#med"), {
  changed: (kind) => { if (kind !== "view") scheduleVerify(); paintMed(); },
  cursor: () => { /* cursor drawn by the editor */ },
});
const MODEL_GUIDANCE: Record<string, number> = { "sdxl-inpainting-0.1-fp16": 8.0, "sd15-inpainting-fp16": 7.5 };
const REL_INFO: Record<string, { name: string; colour: string; evidence: string }> = {
  tear_leak: { name: "Tear leak", colour: "#771B35", evidence: "far surface seen through a torn mesh · held-out: repair won 2 of 5 views (inconclusive)" },
  stretched: { name: "Stretched > 2×", colour: "#FFB82E", evidence: "smeared reprojection · held-out: LaMa repair better on 8 of 12 views (+0.38 dB)" },
  edge_source: { name: "Depth-edge source", colour: "#DCC8E0", evidence: "drawn from a depth edge in the photo · held-out: repair WORSE (−0.42 dB)" },
  fragment: { name: "Floating fragment", colour: "#A1AC59", evidence: "small detached piece · held-out: repair WORSE (−1.05 dB)" },
  grazing: { name: "Grazing surface", colour: "#171717", evidence: "seen edge-on · held-out: repair WORSE on 11 of 12 views (−1.72 dB)" },
};

function editFor(vid: string): EditState | null { return S.edits.get(vid) ?? null; }
function editorOn(): boolean { return S.tab === "mask" && S.maskView === "edit" && S.version === "v3" && !!currentView(); }
function catsKey(vid: string): string { return `${vid}|${S.scene?.version}|${S.v3Mode}|${S.v3Outpaint}`; }

let ensuring = "";
async function ensureEditor() {
  const sid = S.session?.session, v = currentView();
  if (!sid || !v) return;
  const key = catsKey(v.view_id) + "|" + S.medBase;
  if (ensuring === key || (ED.st?.viewId === v.view_id && S.medCats?.key === catsKey(v.view_id) && ED.base?.dataset.key === key)) return;
  ensuring = key;
  try {
    const reloadCats = S.medCats?.key !== catsKey(v.view_id);
    if (reloadCats) {
      const c = await loadChannel(v3MaskImg(sid, v.view_id, S.v3Mode, S.v3Outpaint, "auto"));
      S.medCats = { key: catsKey(v.view_id), data: c.data };
      let st = editFor(v.view_id);
      if (!st || st.w !== c.w || st.h !== c.h) { st = newState(v.view_id, c.w, c.h); S.edits.set(v.view_id, st); }
    }
    const base = new Image();
    base.src = S.medBase === "rel" ? reliabilityImg(sid, v.view_id, "view") : viewImg(sid, v.view_id, "raw");
    await base.decode();
    base.dataset.key = key;
    if (currentView()?.view_id !== v.view_id) return;
    ED.roiPad = parseInt($<HTMLInputElement>("#med-pad").value, 10) / 100;
    ED.set(editFor(v.view_id)!, S.medCats!.data, base);
    if (reloadCats) scheduleVerify();   // new automatic mask (view, mode or borders changed): check the server again
    if (!S.rel) void loadReliability();
    paintMed();
  } catch (e) { fail(e, "Mask editor"); }
  finally { ensuring = ""; }
}
function refreshEditorCats() {
  S.medCats = null; S.medServer = null; S.medVerify = "";
  if (editorOn()) void ensureEditor();
  else paintMed();
}

/** Upload the edit map if it changed since the last upload; returns the server's sha (content address). */
async function uploadEdits(sid: string, st: EditState): Promise<string> {
  if (st.uploaded && st.uploadedRev === st.rev) return st.uploaded;
  const rev = st.rev;
  const r = await api.v3PutEdits(sid, st.viewId, await editPng(st));
  if (st.rev === rev) { st.uploaded = r.edit; st.uploadedRev = rev; }
  return r.edit;
}
function checkServer(r: V3MaskStats, st: EditState) {
  if (!S.medCats || !S.medCats.key.startsWith(st.viewId)) return;
  const c = counts(S.medCats.data, st.edits);
  S.medServer = r;
  const same = r.eligible_pixels === c.final && (r.manual_repair_pixels ?? 0) === c.repair && (r.manual_protect_pixels ?? 0) === c.protect;
  S.medVerify = same ? "ok" : "bad";
  S.medVerifyMsg = same
    ? `server mask ${r.mask_sha} · ${r.eligible_pixels.toLocaleString()} px = editor count ✓ · edit ${r.edit}`
    : `MISMATCH: server ${r.eligible_pixels} px vs editor ${c.final} px (repair ${r.manual_repair_pixels}/${c.repair}, protect ${r.manual_protect_pixels}/${c.protect})`;
}
let verifyTimer: number | undefined;
function scheduleVerify() {
  clearTimeout(verifyTimer);
  S.medVerify = "pending"; S.medVerifyMsg = "checking with the server…";
  verifyTimer = window.setTimeout(() => void verifyNow(), 350);
}
async function verifyNow() {
  const sid = S.session?.session, v = currentView();
  const st = v ? editFor(v.view_id) : null;
  if (!sid || !v || !st) return;
  try {
    const rev = st.rev;
    const edit = hasEdits(st) ? await uploadEdits(sid, st) : null;
    const r = await api.v3Mask(sid, v.view_id, S.v3Mode, S.v3Outpaint, edit);
    if (st.rev !== rev || currentView()?.view_id !== v.view_id) return;   // edited again meanwhile: a newer check follows
    S.v3Mask = r;
    if (edit) checkServer(r, st);
    else { S.medServer = r; S.medVerify = "ok"; S.medVerifyMsg = `automatic mask ${r.mask_sha} · ${r.eligible_pixels.toLocaleString()} px · no edits`; }
  } catch (e) { S.medVerify = "error"; S.medVerifyMsg = e instanceof Error ? e.message : String(e); }
  paintMed(); paintGen();
}

async function loadReliability() {
  const sid = S.session?.session, v = currentView();
  if (!sid || !v) return;
  try {
    const r = await api.reliability(sid, v.view_id);
    if (currentView()?.view_id === r.view_id) { S.rel = r; paintMed(); }
  } catch (e) { fail(e, "Reliability"); }
}
async function acceptSuggestion(layer: string) {
  const sid = S.session?.session, v = currentView();
  if (!sid || !v || !ED.st) return;
  try {
    const m = await loadChannel(reliabilityImg(sid, v.view_id, layer));
    const n = ED.addRepair(m.data);
    toast(`${REL_INFO[layer]?.name ?? layer}: ${n.toLocaleString()} px added to REPAIR (undo with ⌘Z)`);
    paintMed(); scheduleVerify();
  } catch (e) { fail(e, "Suggestion"); }
}

function paintMed() {
  if (S.version !== "v3") return;
  const v = currentView();
  const st = v ? editFor(v.view_id) : null;
  const on = editorOn();
  $("#med-open").hidden = on;
  $("#med-close").hidden = !on;
  $("#med-view").textContent = v ? `view ${v.view_id.slice(0, 8)} · ${v.stats.size.join("×")} px` : "no view";
  $$<HTMLButtonElement>("#med-tools [data-tool-med]").forEach((b) => b.classList.toggle("active", b.dataset.toolMed === ED.tool));
  $$<HTMLButtonElement>("#med-zoom [data-mz]").forEach((b) => b.classList.toggle("active", parseFloat(b.dataset.mz!) === Math.round(ED.zoom)));
  $<HTMLButtonElement>("#med-undo").disabled = !st?.undo.length;
  $<HTMLButtonElement>("#med-redo").disabled = !st?.redo.length;
  $<HTMLButtonElement>("#med-reset").disabled = !hasEdits(st);
  const cats = S.medCats && v && S.medCats.key === catsKey(v.view_id) ? S.medCats.data : null;
  const metric = (k: string, val: string, m2 = "", cls = "") => `<div class="metric ${cls}"><div class="k">${k}</div><div class="v">${val}</div>${m2 ? `<div class="m">${m2}</div>` : ""}</div>`;
  if (cats && st) {
    const c = counts(cats, st.edits);
    const pct = (n: number) => `${(100 * n / c.frame).toFixed(2)} %`;
    $("#med-stats").innerHTML =
      metric("Authorized", pct(c.final), `${c.final.toLocaleString()} px · the model may change these`, "mustard") +
      metric("Automatic", pct(c.auto), `${S.v3Mode.toUpperCase()} rule`, "lilac") +
      metric("+ Repair", c.repair.toLocaleString(), "px painted in", "") +
      metric("− Protect", c.protect.toLocaleString(), c.protectIgnored ? `${c.protectIgnored.toLocaleString()} px ignored: no source pixels` : "px kept as rendered", "olive");
  } else $("#med-stats").innerHTML = on ? "" : `<div class="note" style="grid-column:1/-1">Open the editor to paint the authorized mask for this exact view.</div>`;
  const vf = $("#med-verify");
  vf.className = "med-verify mono" + (S.medVerify === "ok" ? " ok" : S.medVerify === "bad" || S.medVerify === "error" ? " bad" : "");
  vf.textContent = st && (hasEdits(st) || S.medVerify) ? S.medVerifyMsg : "";
  const roi = st?.roi;
  $("#med-roi").textContent = roi ? `region x ${roi[0]} · y ${roi[1]} · ${roi[2]}×${roi[3]} px (target image) · context ${$<HTMLInputElement>("#med-pad").value} %` : "No region selected · use REGION and drag a box on the frame.";
  $<HTMLButtonElement>("#med-roi-clear").disabled = !roi;
  $<HTMLInputElement>("#med-roi-only").disabled = !roi;
  // reliability suggestions
  const rel = S.rel && v && S.rel.view_id === v.view_id ? S.rel : null;
  $("#med-rel").innerHTML = !rel ? `<div class="mono">${on ? "measuring…" : "open the editor to measure this view"}</div>` :
    Object.entries(rel.layers).map(([k, L]) => `<div class="rl"><i class="sw" style="background:${REL_INFO[k]?.colour}"></i>
      <span><b>${REL_INFO[k]?.name ?? k}</b> · ${(100 * L.fraction).toFixed(2)} % · ${L.outside_strict_mask.toLocaleString()} px outside the V2 mask
      <span class="ev">${REL_INFO[k]?.evidence ?? ""}</span></span>
      <button class="btn" data-rel-add="${k}"${L.outside_strict_mask && on ? "" : " disabled"} title="Add these pixels to REPAIR (undoable)">Add</button></div>`).join("");
  $("#med-rel").querySelectorAll<HTMLButtonElement>("[data-rel-add]").forEach((b) => (b.onclick = () => void acceptSuggestion(b.dataset.relAdd!)));
  $("#med-legend").innerHTML = [
    ["#FFB82E", "", "Automatic · no source pixels (cannot be protected)"],
    ["#DCC8E0", "", "Automatic · rendered but unreliable (seam, stretched, adaptive)"],
    ["", "hatch-mustard", "Your REPAIR · authorized by hand"],
    ["", "hatch-olive", "Your PROTECT · kept exactly as rendered"],
    ["", "hatch-ox", "PROTECT on unsupported pixels · has no effect"],
    ...(S.v3Outpaint === "crop" ? [["#771B35", "", "Cropped away"]] : []),
  ].map(([c, cls, t]) => `<span><i class="${cls}"${c ? ` style="background:${c}"` : ""}></i>${t}</span>`).join("") + `<span class="note-inline">solid = automatic · hatched = painted by you · interface colours, not confidence</span>`;
}

function setMedTool(t: Tool) { ED.tool = t; paintMed(); ED.invalidate(); }
function wireMed() {
  $("#med-open").onclick = () => { if (!currentView()) { toast("Render a view first."); return; } S.maskView = "edit"; setTab("mask"); paintMed(); };
  $("#med-close").onclick = () => { S.maskView = "v3regions"; paintStage(); paintMed(); };
  $$<HTMLButtonElement>("#med-tools [data-tool-med]").forEach((b) => (b.onclick = () => setMedTool(b.dataset.toolMed as Tool)));
  const size = $<HTMLInputElement>("#med-size"), op = $<HTMLInputElement>("#med-opacity"), pad = $<HTMLInputElement>("#med-pad");
  size.oninput = () => { ED.size = parseInt(size.value, 10); $("#med-size-o").textContent = `${size.value} px`; ED.invalidate(); };
  op.oninput = () => { ED.opacity = parseInt(op.value, 10) / 100; $("#med-opacity-o").textContent = `${op.value} %`; ED.invalidate(); };
  pad.oninput = () => { ED.roiPad = parseInt(pad.value, 10) / 100; $("#med-pad-o").textContent = `${pad.value} %`; ED.invalidate(); paintMed(); };
  $("#med-undo").onclick = () => { if (ED.undo()) { paintMed(); scheduleVerify(); } };
  $("#med-redo").onclick = () => { if (ED.redo()) { paintMed(); scheduleVerify(); } };
  $("#med-reset").onclick = () => { ED.resetToAutomatic(); paintMed(); scheduleVerify(); };
  $$<HTMLButtonElement>("#med-zoom [data-mz]").forEach((b) => (b.onclick = () => { ED.setZoom(parseFloat(b.dataset.mz!)); paintMed(); }));
  $("#med-roi-clear").onclick = () => { if (ED.st) { ED.st.roi = null; $<HTMLInputElement>("#med-roi-only").checked = false; ED.invalidate(); paintMed(); } };
  $<HTMLInputElement>("#med-rel-show").onchange = (e) => { S.medBase = (e.target as HTMLInputElement).checked ? "rel" : "raw"; if (editorOn()) void ensureEditor(); };
  for (const id of ["#gen-steps", "#gen-strength", "#gen-guidance"]) $(id).addEventListener("input", () => { paintEff(); paintGenResult(); });
  for (const id of ["#gen-prompt", "#gen-neg", "#gen-seed", "#gen-cands", "#med-roi-only"]) $(id).addEventListener("input", () => paintGenResult());
  // editor keys (capture: they win over the camera keys only while the editor is on screen)
  window.addEventListener("keydown", (e) => {
    if (!editorOn()) return;
    const tgt = e.target as HTMLElement;
    if (tgt && (tgt.tagName === "INPUT" || tgt.tagName === "TEXTAREA" || tgt.tagName === "SELECT") && (tgt as HTMLInputElement).type !== "range") return;
    const k = e.key.toLowerCase();
    const stop = () => { e.preventDefault(); e.stopImmediatePropagation(); };
    if ((e.metaKey || e.ctrlKey) && k === "z") { stop(); if (e.shiftKey ? ED.redo() : ED.undo()) { paintMed(); scheduleVerify(); } return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tools: Record<string, Tool> = { b: "repair", n: "erase", k: "protect", o: "region", h: "pan" };
    if (tools[k]) { stop(); setMedTool(tools[k]); return; }
    if (k === "[" || k === "]") { stop(); const sz = $<HTMLInputElement>("#med-size"); sz.value = String(Math.max(2, Math.min(160, Math.round(ED.size * (k === "]" ? 1.25 : 0.8))))); sz.dispatchEvent(new Event("input")); return; }
    if (k === " ") e.preventDefault();
  }, true);
}

function presetInfo(): any { return (S.v3?.presets as any)?.[S.v3Preset] ?? {}; }
/** What GENERATE would send now (resolved like the server does, for display and change detection). */
function currentSettings() {
  const p = presetInfo();
  const f = (id: string) => { const x = $<HTMLInputElement>(id).value.trim(); return x === "" ? null : parseFloat(x); };
  const steps = f("#gen-steps") ?? p.steps, strength = f("#gen-strength") ?? p.strength ?? 1, guidance = f("#gen-guidance") ?? p.guidance ?? MODEL_GUIDANCE[p.model] ?? null;
  const v = currentView();
  const st = v ? editFor(v.view_id) : null;
  return { preset: S.v3Preset, mode: S.v3Mode, outpaint: S.v3Outpaint, steps, strength, guidance, effective: Math.max(1, Math.floor(steps * strength + 1e-9)),
    seed: f("#gen-seed") ?? 1234, candidates: f("#gen-cands") ?? p.candidates, prompt: $<HTMLTextAreaElement>("#gen-prompt").value.trim(),
    negative: $<HTMLTextAreaElement>("#gen-neg").value.trim(), edited: hasEdits(st), editRev: st ? `${st.rev}` : "", roi: st?.roi ?? null,
    roiPad: parseInt($<HTMLInputElement>("#med-pad").value, 10) / 100, roiOnly: !!st?.roi && $<HTMLInputElement>("#med-roi-only").checked };
}
function paintEff() {
  const c = currentSettings();
  $("#gen-eff").textContent = `${c.effective}`;
  $<HTMLInputElement>("#gen-steps").placeholder = String(presetInfo().steps ?? "");
  $<HTMLInputElement>("#gen-strength").placeholder = String(presetInfo().strength ?? "");
  $<HTMLInputElement>("#gen-guidance").placeholder = String(presetInfo().guidance ?? MODEL_GUIDANCE[presetInfo().model] ?? "");
  $("#gen-eff-note").textContent = `${c.steps} configured × strength ${c.strength} → ${c.effective} denoising steps per crop and candidate.`;
}
async function requestBody(sid: string, vid: string, num: (id: string) => number | null) {
  const flt = (id: string) => { const x = $<HTMLInputElement>(id).value.trim(); return x === "" ? null : parseFloat(x); };
  const st = editFor(vid);
  const c = currentSettings();
  const edit = hasEdits(st) ? await uploadEdits(sid, st!) : null;
  if (edit) S.medVerifyMsg = `submitted with edit ${edit}`;
  return { preset: S.v3Preset, mode: S.v3Mode, outpaint: S.v3Outpaint, prompt: $<HTMLTextAreaElement>("#gen-prompt").value,
    negative_prompt: $<HTMLTextAreaElement>("#gen-neg").value, seed: num("#gen-seed"), candidates: num("#gen-cands"), steps: num("#gen-steps"),
    strength: flt("#gen-strength"), guidance: flt("#gen-guidance"), edit,
    roi: c.roi, roi_pad: c.roi ? c.roiPad : null, roi_only: c.roi ? c.roiOnly : null };
}
/** Differences between a finished job and what GENERATE would send now. */
function settingsChanged(j: V3Job): string[] {
  const c = currentSettings(), s = j.settings ?? {};
  const v = currentView();
  const st = v ? editFor(v.view_id) : null;
  const curEdit = hasEdits(st) ? (st!.uploaded && st!.uploadedRev === st!.rev ? st!.uploaded : "unsaved") : null;
  const g = s.guidance ?? MODEL_GUIDANCE[s.model];
  const d: string[] = [];
  if (c.preset !== j.preset) d.push("preset");
  if (c.mode !== j.mode) d.push("mask mode");
  if (c.outpaint !== j.outpaint) d.push("borders");
  if (c.steps !== s.steps) d.push("steps");
  if (Math.abs(c.strength - (s.strength ?? 1)) > 1e-9) d.push("strength");
  if (c.guidance != null && g != null && Math.abs(c.guidance - g) > 1e-9) d.push("guidance");
  if (c.seed !== s.seed) d.push("seed");
  if (c.candidates !== s.candidates) d.push("candidates");
  if ((c.prompt || s.prompt) !== s.prompt) d.push("prompt");
  if (c.negative !== (s.negative_prompt ?? "")) d.push("negative prompt");
  if ((curEdit ?? null) !== (j.edit ?? null)) d.push("mask edits");
  if (JSON.stringify(c.roi) !== JSON.stringify(s.roi ?? null) || (c.roi && (c.roiOnly !== !!s.roi_only || Math.abs(c.roiPad - (s.roi_pad ?? 0.25)) > 1e-9))) d.push("region");
  return d;
}

// ------------------------------------------------------------------------------- cost panel
function paintCost() {
  if (S.version !== "v3") return;
  const sys = S.system, st = S.v3;
  const mid = presetModel();
  const m = st?.models?.[mid];
  const v = currentView();
  const j = v3ForView(v);
  const lamaBytes = S.modelsInfo?.models?.find((x: any) => x.role === "inpainting" && x.selected)?.bytes;
  const ai = v ? S.ai.get(v.view_id) : undefined;
  const pm = ((st?.presets as any)?.[S.v3Preset]?.measured ?? null) as { typical_s?: number; heldout_db?: number } | null;
  const metric = (k: string, val: string, m2 = "", cls = "") => `<div class="metric ${cls}"><div class="k">${k}</div><div class="v">${val}</div>${m2 ? `<div class="m">${m2}</div>` : ""}</div>`;
  $("#cost").innerHTML =
    metric("Machine", sys?.chip ?? "—", "verified via sysctl", "olive") +
    metric("Installed memory", sys ? `${sys.system_memory_gb}<small>GB</small>` : "—", "shared by macOS + every app", "olive") +
    metric("V3 model on disk", m ? `${(m.bytes / 1e9).toFixed(1)}<small>GB</small>` : "—", m?.name ?? "not installed", "lilac") +
    metric("Measured peak", jobPeak(j).b ? `${(jobPeak(j).b! / 2 ** 30).toFixed(1)}<small>GB</small>` : "—", j ? `V3 worker physical footprint, ${jobPeak(j).scope}` : "run V3 to measure", "lilac") +
    metric("V3 runtime", j ? `${j.elapsed_s.toFixed(0)}<small>s</small>` : pm ? `≈${pm.typical_s}<small>s</small>` : "—",
      j ? `${j.result!.candidates.length} candidate(s)` : pm ? "typical on this Mac (benchmark)" : "not run for this view", "mustard") +
    metric("Held-out accuracy", pm?.heldout_db ? `${pm.heldout_db}<small>dB</small>` : "—", "real Middlebury views; LaMa 16.17 dB", "olive") +
    metric("Processing res.", j ? j.result!.crops.map((c) => c.model_input.join("×")).join(" + ") : mid.startsWith("sdxl") ? "1024²" : "512²", j ? "model input per crop" : "preset default") +
    `<div class="cmp-row">V2 · LaMa ${lamaBytes ? (lamaBytes / 1e6).toFixed(0) + " MB" : "—"} · ${ai && !ai.skipped ? (ai.total_ms / 1000).toFixed(1) + " s for this view" : "not run for this view"}<br>
     V3 · ${m ? (m.bytes / 1e9).toFixed(1) + " GB" : "—"} · ${j ? j.elapsed_s.toFixed(0) + " s for this view" : "not run for this view"} · coverage ${S.v3Mask ? fmtPct(S.v3Mask.eligible_fraction) : "—"}<br>
     Measured on this machine. Not all installed memory is available to the model.</div>`;
}

// ------------------------------------------------------------------------------- comparison workspace
async function runCompare() {
  const sid = S.session?.session;
  if (!sid || !S.scene) return;
  busy("RECONSTRUCTING", "Rendering V1 and V2 at this exact camera");
  try { S.cmp = await api.compare(sid, { ...S.cam }); }
  catch (e) { fail(e, "Comparison"); }
  finally { busy(""); paintStage(); }
}
function paintSheet() {
  const c = cmpForView();
  const v = currentView();
  const j = v3ForView(v);
  $$<HTMLButtonElement>("#cmp-style [data-cs]").forEach((b) => b.classList.toggle("active", b.dataset.cs === S.cmpStyle));
  $("#split-pick").hidden = S.cmpStyle !== "split";
  $<HTMLSelectElement>("#split-a").value = S.splitA;
  $<HTMLSelectElement>("#split-b").value = S.splitB;
  $("#sheet-note").textContent = c ? c.camera_note : "V1 and V2 are rendered on request at the current camera (same photo, cached depth).";
  if (S.cmpStyle === "split") { paintCompare(); return; }
  const card = (cls: string, title: string, meta: string, img: { src: string } | null, empty: string, foot: string) =>
    `<div class="frame-card ${cls}"><div class="fc-head"><span class="fc-title">${title}</span><span class="fc-meta">${meta}</span></div>
      <div class="fc-img">${img ? `<img src="${img.src}" alt="${title}" data-lb="${title}" />` : `<div class="fc-empty">${empty}</div>`}</div><div class="fc-foot">${foot}</div></div>`;
  const vv = c?.versions;
  const sid = S.session!.session;
  $("#contact").innerHTML =
    card("orig", "ORIGINAL", S.session ? `${S.session.working_size.join("×")}` : "", { src: `/api/sessions/${sid}/original.jpg` }, "", "the photograph, untouched") +
    card("v1", VERSION_LABELS.v1.sheet, vv ? `${(vv.v1.repair_ms / 1000).toFixed(1)} s LaMa` : "", c ? { src: compareImg(c.id, "v1", "final_outline") } : null,
      "<b>Not rendered yet</b>Press “Render V1 + V2 at this camera”.", vv ? `missing ${fmtPct(vv.v1.coverage)} · outline = synthesized` : "—") +
    card("v2", VERSION_LABELS.v2.sheet, vv ? `${(vv.v2.repair_ms / 1000).toFixed(1)} s LaMa` : "", c ? { src: compareImg(c.id, "v2", "final_outline") } : null,
      "<b>Not rendered yet</b>Press “Render V1 + V2 at this camera”.", vv ? `missing ${fmtPct(vv.v2.coverage)} · outline = synthesized` : "—") +
    card("v3", VERSION_LABELS.v3.sheet, j ? `${j.elapsed_s.toFixed(0)} s ${j.result!.model_label.split(" (")[0]}` : "", j ? { src: v3CandImg(j.id, v3CandIdx(j), "outline") } : null,
      "<b>Not generated for this camera</b>Select V3 and press GENERATE RECONSTRUCTION.", j ? `authorized ${fmtPct(j.mask_stats.eligible_fraction)} · seed ${j.result!.candidates[v3CandIdx(j)].seed} · synthesized` : "—");
  $("#contact").querySelectorAll<HTMLImageElement>("img[data-lb]").forEach((im) => (im.onclick = () => openLightbox(im.src.replace("outline", "final").replace("final_final", "final"), im.dataset.lb!)));
  const mi = S.modelsInfo?.models ?? [];
  const depthB = mi.find((x: any) => x.role === "depth" && x.selected)?.bytes ?? 0;
  const lamaB = mi.find((x: any) => x.role === "inpainting" && x.selected)?.bytes ?? 0;
  const v3B = j ? S.v3?.models?.[j.settings.model]?.bytes ?? 0 : 0;
  const rss = S.system ? `server RSS ${S.system.process_rss_mb} MB (not per run)` : "—";
  const row = (k: string, a: string, b: string, c3: string) => `<tr><td>${k}</td><td>${a}</td><td>${b}</td><td>${c3}</td></tr>`;
  $("#sheet-table").innerHTML = `<tr><th></th><th>${VERSION_LABELS.v1.sheet}</th><th>${VERSION_LABELS.v2.sheet}</th><th>${VERSION_LABELS.v3.sheet}</th></tr>` +
    row("Model stack", "DA-V2 Small · v1 mesh · LaMa", "DA-V2 Small · v2 mesh · LaMa", j ? `DA-V2 Small · v2 mesh · ${j.result!.model_label}` : "—") +
    row("Model assets", `${((depthB + lamaB) / 1e6).toFixed(0)} MB`, `${((depthB + lamaB) / 1e6).toFixed(0)} MB`, j ? `${((depthB + v3B) / 1e9).toFixed(2)} GB` : "—") +
    row("Reconstruction time", vv ? `${(vv.v1.repair_ms / 1000).toFixed(2)} s` : "—", vv ? `${(vv.v2.repair_ms / 1000).toFixed(2)} s` : "—", j ? `${j.elapsed_s.toFixed(1)} s` : "—") +
    row("Mask coverage", vv ? fmtPct(vv.v1.coverage) : "—", vv ? fmtPct(vv.v2.coverage) : "—", j ? `${fmtPct(j.mask_stats.eligible_fraction)} (${j.mode})` : "—") +
    row("Memory", rss, rss, j ? `peak ${GB(jobPeak(j).b)} (${jobPeak(j).scope})` : "—") +
    row("Unmasked-pixel differences", vv ? (vv.v1.preserved ? "0 (bit-exact)" : "CHECK FAILED") : "—", vv ? (vv.v2.preserved ? "0 (bit-exact)" : "CHECK FAILED") : "—",
      j ? (j.result!.candidates.every((x) => x.preserved) ? "0 (byte-identical)" : "CHECK FAILED") : "—");
}

// ------------------------------------------------------------------------------- lightbox (enlarged inspection, no resampling tricks)
function openLightbox(src: string, title: string) {
  $<HTMLImageElement>("#lb-img").src = src;
  $("#lb-title").textContent = title;
  setLbZoom(1);
  $("#lightbox").hidden = false;
}
function setLbZoom(z: number) {
  const body = $("#lb-body"), im = $<HTMLImageElement>("#lb-img");
  body.classList.toggle("fit", z === 1);
  const apply = () => { im.style.width = z === 1 ? "" : `${im.naturalWidth * z / 2}px`; };  // 2x = native pixels, 4x = 2 screen px per image px
  if (im.complete) apply(); else im.onload = apply;
  $$<HTMLButtonElement>("#lb-zoom [data-z]").forEach((b) => b.classList.toggle("active", parseInt(b.dataset.z!, 10) === z));
}

// ------------------------------------------------------------------------------- recording mode (3-act flow)
const REC_STEPS: [string, () => Promise<void> | void][] = [
  ["Original photo", () => setTab("original")],
  ["V1 output", async () => { await selectVersion("v1", true); setTab("reconstructed"); await runAI(); }],
  ["V1 failure details", async () => { await selectVersion("v1", true); S.maskView = "categories"; setTab("mask"); }],
  ["Depth + geometry", () => setTab(S.tab === "depth" ? "geometry" : "depth")],
  ["V2 corrected output", async () => { await selectVersion("v2", true); setTab("reconstructed"); await runAI(); }],
  ["Raw missing regions", async () => { await selectVersion("v2", true); setTab("reconstructed"); setMode("raw"); }],
  ["V3 generative", async () => { await selectVersion("v3", true); setMode("ai"); if (!v3ForView(currentView())) toast("No V3 result for this exact view yet — generate it first (saved results are labelled)."); }],
  ["V2 vs V3", async () => { if (S.version !== "v3") await selectVersion("v3", true); if (currentView() && !S.ai.has(currentView()!.view_id)) await runAI(); S.cmpStyle = "split"; S.splitA = "v2lama"; S.splitB = "v3"; setTab("compare"); }],
  ["What it costs", async () => { if (S.version !== "v3") await selectVersion("v3", true); document.body.classList.add("cost-up"); paintCost(); }],
  ["Final photograph", async () => { $<HTMLInputElement>("#outline-ai").checked = false; setTab("reconstructed"); setMode("ai"); }],
];
function buildRec() {
  $("#rec-steps").innerHTML = REC_STEPS.map(([t], i) => `<button data-rec="${i + 1}"><span class="n">${String(i + 1).padStart(2, "0")}</span><span class="t">${t}</span></button>`).join("");
  $$<HTMLButtonElement>("#rec-steps [data-rec]").forEach((b) => (b.onclick = () => void setRec(parseInt(b.dataset.rec!, 10))));
}
async function setRec(n: number) {
  if (!S.scene && n > 1) { toast("Load a photo first."); return; }
  n = Math.max(1, Math.min(REC_STEPS.length, n));
  S.rec = n;
  document.body.classList.remove("cost-up");
  $$<HTMLButtonElement>("#rec-steps [data-rec]").forEach((b) => b.classList.toggle("active", parseInt(b.dataset.rec!, 10) === n));
  try { await REC_STEPS[n - 1][1](); } catch (e) { fail(e, "Recording step"); }
  paintRecStats();
}
function paintRecStats() {
  const v = currentView();
  const j = v3ForView(v);
  const ai = v ? S.ai.get(v.view_id) : undefined;
  const px = parallaxNow();
  const metric = (k: string, val: string, cls = "") => `<div class="metric ${cls}"><div class="k">${k}</div><div class="v">${val}</div></div>`;
  $("#rec-stats").innerHTML = !v ? "" : metric("Missing", fmtPct(v.stats.coverage), "lilac") + (px !== null ? metric("Parallax", `${(100 * px).toFixed(1)}%`, "olive") : "") +
    (ai && !ai.skipped ? metric(`${isV1Scene() ? "V1" : "V2"} LaMa`, `${(ai.total_ms / 1000).toFixed(1)} s`) : "") +
    (j ? metric("V3 time", `${j.elapsed_s.toFixed(0)} s`, "mustard") + metric("V3 peak", GB(jobPeak(j).b)) : "");
}
function toggleRecording(on = !document.body.classList.contains("recording")) {
  document.body.classList.toggle("recording", on);
  $("#rec-bar").hidden = !on;
  if (!on) { document.body.classList.remove("cost-up"); S.rec = 0; }
  else paintRecStats();
  layout();
}

// Test / automation hook (used by tests/e2e; read-only helpers plus camera control).
(window as any).__perspective = {
  state: () => ({ cam: S.cam, session: S.session, scene: S.scene, view: S.view, busy: S.busy, tab: S.tab, mode: S.mode, fps: S.fps, health: S.health,
    version: S.version, v3Job: S.v3Job, v3Mask: S.v3Mask, v3Status: S.v3, cmp: S.cmp, rec: S.rec, maskView: S.maskView }),
  setCamera: (c: Partial<CameraState>) => { cancelAnim(); setCam({ ...IDENTITY, ...c }); },
  snapshot: (c: CameraState, w: number, h: number, mode: "validity" | "photo" | "geometry" = "validity") => R.snapshot({ ...IDENTITY, ...c }, w, h, mode),
  settled: () => !!currentView() && !S.busy,
  identity: () => isIdentity(S.cam),
  med: () => { const st = ED.st; const c = st && S.medCats ? counts(S.medCats.data, st.edits) : null;
    return { tool: ED.tool, zoom: ED.zoom, size: ED.size, view: st?.viewId ?? null, w: st?.w, h: st?.h, rev: st?.rev, uploaded: st?.uploaded, uploadedRev: st?.uploadedRev,
      roi: st?.roi ?? null, counts: c, verify: S.medVerify, verifyMsg: S.medVerifyMsg, server: S.medServer, ready: !!(st && S.medCats && ED.base) }; },
  medToClient: (x: number, y: number) => ED.toClient(x, y),
  srcIntrinsics: () => (S.scene ? fromDiagonalFov(S.scene.intrinsics.width, S.scene.intrinsics.height, S.scene.intrinsics.diagonal_fov_deg) : null),
};

buildDepthControls();
buildCameraControls();
buildRec();
$("#series-name").textContent = BRAND.series;
$("#gen-title").textContent = BRAND.generativeLabTitle;
for (const v of ["v1", "v2", "v3"] as const) $(`[data-label="${v}"]`).textContent = VERSION_LABELS[v].title;
$<HTMLSelectElement>("#split-a").value = S.splitA;
$<HTMLSelectElement>("#split-b").value = S.splitB;
paintVersions();
buildPresets();
wire();
layout();
setTab("perspective");
paintStage();
paintRecon();
paintCameraControls();
pollHealth();
requestAnimationFrame(loop);
// arriving from the V4 studio's version cards (/?v=v1|v2|v3)
{
  const qv = new URLSearchParams(location.search).get("v");
  if (qv === "v1" || qv === "v2" || qv === "v3") void selectVersion(qv, true);
}
