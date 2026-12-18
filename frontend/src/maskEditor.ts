// V3.1 MASK EDITOR: paint which pixels the generative model may change, in TARGET-IMAGE pixels.
//
// Data model (mirrors backend/v3/masks.apply_edits):
//   cats   automatic categories of the rendered view (0 kept, 1-3 unsupported = no source pixels,
//          4 seam, 5 stretched boundary, 6 adaptive band, 7 protected near edge, 8 cropped away)
//   edits  0 none · 1 repair (authorize) · 2 protect (keep the reprojected pixel)
//   final  (auto | repair inside the frame) & ~(protect & auto & valid)
// Unsupported pixels cannot be protected (there is nothing to keep: the render is empty there); such
// strokes are kept in the edit map, drawn hatched in oxblood and counted, never silently dropped.

export type Tool = "repair" | "erase" | "protect" | "region" | "pan";
export const EDIT_NONE = 0, EDIT_REPAIR = 1, EDIT_PROTECT = 2;

export interface EditState {
  viewId: string;
  w: number; h: number;
  edits: Uint8Array;
  undo: Uint8Array[]; redo: Uint8Array[];
  roi: [number, number, number, number] | null;  // x, y, w, h in target-image pixels
  rev: number;                                     // bumped on every change of `edits`
  uploaded: string | null;                         // server sha of the uploaded edit map
  uploadedRev: number;                             // the `rev` that sha belongs to (-1 = never uploaded)
}

export interface Counts { auto: number; final: number; repair: number; protect: number; protectIgnored: number; frame: number }

const C = {
  mustard: [0xff, 0xb8, 0x2e], lilac: [0xdc, 0xc8, 0xe0], olive: [0xa1, 0xac, 0x59], ink: [0x17, 0x17, 0x17], ox: [0x77, 0x1b, 0x35],
};
const UNDO_MAX = 40;

export function isAuto(c: number): boolean { return c >= 1 && c <= 6; }
export function isValidPx(c: number): boolean { return !(c >= 1 && c <= 3); }   // categories 1-3 have no source pixel

export function hasEdits(st: EditState | null | undefined): boolean {
  if (!st) return false;
  for (let i = 0; i < st.edits.length; i++) if (st.edits[i]) return true;
  return false;
}

export function counts(cats: Uint8Array, edits: Uint8Array | null): Counts {
  let auto = 0, final = 0, repair = 0, protect = 0, ign = 0, frame = 0;
  for (let i = 0; i < cats.length; i++) {
    const c = cats[i], e = edits ? edits[i] : 0;
    if (c !== 8) frame++;
    const a = isAuto(c);
    if (a) auto++;
    if (!a && e === EDIT_REPAIR && c !== 8) { repair++; final++; continue; }
    if (a && e === EDIT_PROTECT) { if (isValidPx(c)) { protect++; continue; } ign++; }
    if (a) final++;
  }
  return { auto, final, repair, protect, protectIgnored: ign, frame };
}

/** The edit map as a PNG (grey values 0/1/2 in R=G=B, opaque): the backend reads it as mode L. */
export async function editPng(st: EditState): Promise<Blob> {
  const cv = document.createElement("canvas");
  cv.width = st.w; cv.height = st.h;
  const ctx = cv.getContext("2d")!;
  const id = ctx.createImageData(st.w, st.h);
  const d = id.data;
  for (let i = 0, j = 0; i < st.edits.length; i++, j += 4) { const v = st.edits[i]; d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255; }
  ctx.putImageData(id, 0, 0);
  return await new Promise<Blob>((res, rej) => cv.toBlob((b) => (b ? res(b) : rej(new Error("PNG encoding failed"))), "image/png"));
}

/** Decode a server PNG into one channel (R) at its natural size. */
export async function loadChannel(url: string): Promise<{ w: number; h: number; data: Uint8Array; img: HTMLImageElement }> {
  const img = new Image();
  img.decoding = "async";
  img.src = url;
  await img.decode();
  const cv = document.createElement("canvas");
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  const ctx = cv.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, cv.width, cv.height).data;
  const out = new Uint8Array(cv.width * cv.height);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = d[j];
  return { w: cv.width, h: cv.height, data: out, img };
}

export function newState(viewId: string, w: number, h: number): EditState {
  return { viewId, w, h, edits: new Uint8Array(w * h), undo: [], redo: [], roi: null, rev: 0, uploaded: null, uploadedRev: -1 };
}

export interface EditorHooks {
  changed(kind: "stroke" | "view" | "roi"): void;   // edits/ROI changed (stroke end), or the view transform changed
  cursor(x: number, y: number, inside: boolean): void;
}

/** Canvas widget: draws base image + overlay with zoom/pan; brush, eraser, protect, region tools. */
export class MaskEditor {
  readonly cv: HTMLCanvasElement;
  st: EditState | null = null;
  cats: Uint8Array | null = null;
  base: HTMLImageElement | null = null;
  tool: Tool = "repair";
  size = 24;             // brush DIAMETER in target-image pixels
  opacity = 0.6;
  zoom = 1;              // 1 = fit
  panX = 0; panY = 0;    // CSS px offset of the image's top-left from the fitted position
  private over: HTMLCanvasElement = document.createElement("canvas");
  private overDirty = true;
  private ptr: { x: number; y: number; inside: boolean } | null = null;
  private drag: null | { kind: "paint" | "pan" | "region"; lx: number; ly: number; sx: number; sy: number; px0: number; py0: number } = null;
  private space = false;
  private raf = 0;

  constructor(cv: HTMLCanvasElement, private hooks: EditorHooks) {
    this.cv = cv;
    cv.addEventListener("pointerdown", (e) => this.down(e));
    cv.addEventListener("pointermove", (e) => this.move(e));
    cv.addEventListener("pointerup", (e) => this.up(e));
    cv.addEventListener("pointercancel", (e) => this.up(e));
    cv.addEventListener("pointerleave", () => { this.ptr = null; this.draw(); });
    cv.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    window.addEventListener("keydown", (e) => { if (e.code === "Space" && this.visible()) { this.space = true; this.cv.style.cursor = "grab"; } });
    window.addEventListener("keyup", (e) => { if (e.code === "Space") { this.space = false; this.cv.style.cursor = ""; } });
    new ResizeObserver(() => this.draw()).observe(cv);
  }

  visible(): boolean { return this.cv.style.display !== "none" && !this.cv.hidden; }

  set(st: EditState, cats: Uint8Array, base: HTMLImageElement) {
    const sameView = this.st?.viewId === st.viewId;
    this.st = st; this.cats = cats; this.base = base;
    if (!sameView) { this.zoom = 1; this.panX = 0; this.panY = 0; }
    this.overDirty = true;
    this.draw();
  }
  setBase(img: HTMLImageElement) { this.base = img; this.draw(); }
  setCats(cats: Uint8Array) { this.cats = cats; this.overDirty = true; this.draw(); }
  invalidate() { this.overDirty = true; this.draw(); }

  // ---------------------------------------------------------------- geometry
  private fit(): { s: number; x0: number; y0: number } {
    const st = this.st!;
    const r = this.cv.getBoundingClientRect();
    const f = Math.min(r.width / st.w, r.height / st.h);
    const s = f * this.zoom;
    return { s, x0: (r.width - st.w * f) / 2 + this.panX - (st.w * (s - f)) / 2, y0: (r.height - st.h * f) / 2 + this.panY - (st.h * (s - f)) / 2 };
  }
  /** CSS px (relative to the canvas) -> target-image px (float). */
  toImage(cx: number, cy: number): [number, number] {
    const { s, x0, y0 } = this.fit();
    return [(cx - x0) / s, (cy - y0) / s];
  }
  /** target-image px -> viewport (client) px: for tests that drive real pointer events at known pixels. */
  toClient(ix: number, iy: number): [number, number] {
    const { s, x0, y0 } = this.fit();
    const r = this.cv.getBoundingClientRect();
    return [r.left + x0 + ix * s, r.top + y0 + iy * s];
  }
  private local(e: PointerEvent | WheelEvent): [number, number] {
    const r = this.cv.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }
  setZoom(z: number, cx?: number, cy?: number) {
    if (!this.st) return;
    const r = this.cv.getBoundingClientRect();
    cx ??= r.width / 2; cy ??= r.height / 2;
    const [ix, iy] = this.toImage(cx, cy);
    this.zoom = Math.min(16, Math.max(1, z));
    if (this.zoom === 1) { this.panX = 0; this.panY = 0; }
    else {  // keep the image point under (cx, cy) fixed
      const { s, x0, y0 } = this.fit();
      this.panX += cx - (x0 + ix * s);
      this.panY += cy - (y0 + iy * s);
    }
    this.draw();
    this.hooks.changed("view");
  }

  // ---------------------------------------------------------------- input
  private down(e: PointerEvent) {
    if (!this.st) return;
    const [cx, cy] = this.local(e);
    this.cv.setPointerCapture(e.pointerId);
    const pan = this.tool === "pan" || this.space || e.button === 1 || e.button === 2;
    if (pan) { this.drag = { kind: "pan", lx: cx, ly: cy, sx: cx, sy: cy, px0: this.panX, py0: this.panY }; return; }
    if (e.button !== 0) return;
    const [ix, iy] = this.toImage(cx, cy);
    if (this.tool === "region") { this.drag = { kind: "region", lx: ix, ly: iy, sx: ix, sy: iy, px0: 0, py0: 0 }; return; }
    this.pushUndo();
    this.drag = { kind: "paint", lx: ix, ly: iy, sx: ix, sy: iy, px0: 0, py0: 0 };
    this.stamp(ix, iy, ix, iy);
  }
  private move(e: PointerEvent) {
    if (!this.st) return;
    const [cx, cy] = this.local(e);
    const [ix, iy] = this.toImage(cx, cy);
    const inside = ix >= 0 && iy >= 0 && ix < this.st.w && iy < this.st.h;
    this.ptr = { x: ix, y: iy, inside };
    this.hooks.cursor(ix, iy, inside);
    const d = this.drag;
    if (d?.kind === "pan") { this.panX = d.px0 + cx - d.sx; this.panY = d.py0 + cy - d.sy; }
    else if (d?.kind === "paint") { this.stamp(d.lx, d.ly, ix, iy); d.lx = ix; d.ly = iy; }
    else if (d?.kind === "region") { d.lx = ix; d.ly = iy; }
    this.draw();
  }
  private up(e: PointerEvent) {
    const d = this.drag;
    this.drag = null;
    if (this.cv.hasPointerCapture(e.pointerId)) this.cv.releasePointerCapture(e.pointerId);
    if (!d || !this.st) return;
    if (d.kind === "paint") this.hooks.changed("stroke");
    else if (d.kind === "region") {
      const st = this.st;
      const x0 = Math.max(0, Math.round(Math.min(d.sx, d.lx))), y0 = Math.max(0, Math.round(Math.min(d.sy, d.ly)));
      const x1 = Math.min(st.w, Math.round(Math.max(d.sx, d.lx))), y1 = Math.min(st.h, Math.round(Math.max(d.sy, d.ly)));
      st.roi = x1 - x0 >= 8 && y1 - y0 >= 8 ? [x0, y0, x1 - x0, y1 - y0] : null;
      this.hooks.changed("roi");
    } else this.hooks.changed("view");
    this.draw();
  }
  private wheel(e: WheelEvent) {
    if (!this.st) return;
    e.preventDefault();
    const [cx, cy] = this.local(e);
    this.setZoom(this.zoom * Math.exp(-e.deltaY * 0.0015), cx, cy);
  }

  // ---------------------------------------------------------------- editing
  private pushUndo() {
    const st = this.st!;
    st.undo.push(st.edits.slice());
    if (st.undo.length > UNDO_MAX) st.undo.shift();
    st.redo.length = 0;
  }
  /** Paint a capsule from (ax, ay) to (bx, by) with the current tool, in target-image pixels. */
  private stamp(ax: number, ay: number, bx: number, by: number) {
    const st = this.st!;
    const v = this.tool === "repair" ? EDIT_REPAIR : this.tool === "protect" ? EDIT_PROTECT : EDIT_NONE;
    const r = this.size / 2;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - r)), x1 = Math.min(st.w - 1, Math.ceil(Math.max(ax, bx) + r));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by) - r)), y1 = Math.min(st.h - 1, Math.ceil(Math.max(ay, by) + r));
    const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;   // pixel centre
        let t = L2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / L2 : 0;
        t = Math.max(0, Math.min(1, t));
        const qx = ax + t * dx - px, qy = ay + t * dy - py;
        if (qx * qx + qy * qy <= r * r) st.edits[y * st.w + x] = v;
      }
    }
    st.rev++;
    this.overDirty = true;
  }
  undo(): boolean {
    const st = this.st;
    if (!st || !st.undo.length) return false;
    st.redo.push(st.edits);
    st.edits = st.undo.pop()!;
    st.rev++;
    this.overDirty = true; this.draw();
    return true;
  }
  redo(): boolean {
    const st = this.st;
    if (!st || !st.redo.length) return false;
    st.undo.push(st.edits);
    st.edits = st.redo.pop()!;
    st.rev++;
    this.overDirty = true; this.draw();
    return true;
  }
  resetToAutomatic() {
    const st = this.st;
    if (!st) return;
    this.pushUndo();
    st.edits = new Uint8Array(st.w * st.h);
    st.rev++;
    this.overDirty = true; this.draw();
  }
  /** Add a boolean layer (e.g. a reliability suggestion) to REPAIR, only where nothing was painted yet. */
  addRepair(layer: Uint8Array): number {
    const st = this.st;
    if (!st || layer.length !== st.edits.length) return 0;
    this.pushUndo();
    let n = 0;
    for (let i = 0; i < layer.length; i++) if (layer[i] > 127 && st.edits[i] === EDIT_NONE) { st.edits[i] = EDIT_REPAIR; n++; }
    st.rev++;
    this.overDirty = true; this.draw();
    return n;
  }

  // ---------------------------------------------------------------- drawing
  private buildOverlay() {
    const st = this.st!, cats = this.cats!;
    const o = this.over;
    if (o.width !== st.w || o.height !== st.h) { o.width = st.w; o.height = st.h; }
    const ctx = o.getContext("2d")!;
    const id = ctx.createImageData(st.w, st.h);
    const d = id.data;
    const put = (j: number, c: number[], a = 255) => { d[j] = c[0]; d[j + 1] = c[1]; d[j + 2] = c[2]; d[j + 3] = a; };
    for (let y = 0, i = 0; y < st.h; y++) {
      for (let x = 0; x < st.w; x++, i++) {
        const j = i * 4, c = cats[i], e = st.edits[i];
        const hatch = ((x + y) >> 2) & 1;  // 4 px diagonal stripes: HATCHED = painted by you, SOLID = automatic
        const a = isAuto(c);
        if (c === 8) { put(j, C.ox, 150); continue; }
        if (!a && e === EDIT_REPAIR) { put(j, hatch ? C.ink : C.mustard); continue; }
        if (a && e === EDIT_PROTECT) { if (isValidPx(c)) put(j, hatch ? C.ink : C.olive); else put(j, hatch ? C.ox : C.mustard); continue; }
        if (a) { put(j, isValidPx(c) ? C.lilac : C.mustard); continue; }
        if (e === EDIT_PROTECT) { put(j, C.olive, 70); continue; }      // protect painted over kept pixels: no effect, faint
        // kept pixels: transparent
      }
    }
    ctx.putImageData(id, 0, 0);
    this.overDirty = false;
  }

  draw() {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.paint(); });
  }
  private paint() {
    const cv = this.cv;
    const r = cv.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, Math.round(r.width * dpr)), H = Math.max(1, Math.round(r.height * dpr));
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#e9e1d4";
    ctx.fillRect(0, 0, W, H);
    const st = this.st;
    if (!st || !this.cats || !this.base) return;
    if (this.overDirty) this.buildOverlay();
    const { s, x0, y0 } = this.fit();
    ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * x0, dpr * y0);
    ctx.imageSmoothingEnabled = this.zoom < 2;   // zoomed in: show real pixels
    ctx.drawImage(this.base, 0, 0, st.w, st.h);
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = this.opacity;
    ctx.drawImage(this.over, 0, 0);
    ctx.globalAlpha = 1;
    // frame outline + ROI
    ctx.lineWidth = 1.5 / s;
    ctx.strokeStyle = "#171717";
    ctx.strokeRect(0, 0, st.w, st.h);
    const roiNow = this.drag?.kind === "region"
      ? [Math.min(this.drag.sx, this.drag.lx), Math.min(this.drag.sy, this.drag.ly), Math.abs(this.drag.lx - this.drag.sx), Math.abs(this.drag.ly - this.drag.sy)]
      : st.roi;
    if (roiNow) {
      const [rx, ry, rw, rh] = roiNow;
      const pad = this.roiPad;
      const px = Math.round(rw * pad), py = Math.round(rh * pad);
      ctx.setLineDash([6 / s, 4 / s]);
      ctx.strokeStyle = "#171717";
      ctx.lineWidth = 1.5 / s;
      ctx.strokeRect(Math.max(0, rx - px), Math.max(0, ry - py), Math.min(st.w, rx + rw + px) - Math.max(0, rx - px), Math.min(st.h, ry + rh + py) - Math.max(0, ry - py));
      ctx.setLineDash([]);
      ctx.lineWidth = 3 / s;
      ctx.strokeStyle = "#771B35";
      ctx.strokeRect(rx, ry, rw, rh);
    }
    // brush cursor
    const p = this.ptr;
    if (p && p.inside && this.tool !== "pan" && this.tool !== "region" && !this.space) {
      const col = this.tool === "repair" ? "#FFB82E" : this.tool === "protect" ? "#A1AC59" : "#DCC8E0";
      ctx.beginPath();
      ctx.arc(p.x, p.y, this.size / 2, 0, Math.PI * 2);
      ctx.lineWidth = 3 / s; ctx.strokeStyle = "#171717"; ctx.stroke();
      ctx.lineWidth = 1.5 / s; ctx.strokeStyle = col; ctx.stroke();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }
  roiPad = 0.25;
}
