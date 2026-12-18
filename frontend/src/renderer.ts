// Interactive WebGL preview of the textured depth mesh.
// The projection is done by hand in the vertex shader with the SAME pinhole model as the
// Python reference renderer (backend/geometry/visibility.py), so the preview and the final
// render agree pixel-for-pixel up to texture filtering (checked by tests/e2e).
import * as THREE from "three";
import { CameraState, Intrinsics, pose, scaled } from "./camera";
import { MeshData, STRETCH_MAX, rejectedAttributes } from "./mesh";

export interface StretchRule { max: number; relative: boolean }

export type ViewMode = "photo" | "geometry" | "validity";

const NEAR = 0.01, FAR = 200.0;

const COMMON = /* glsl */ `
precision highp float;
uniform mat3 uRt;      // R^T: world -> camera rotation
uniform vec3 uC;       // camera centre (world)
uniform vec4 uK;       // fx, fy, cx, cy in target pixels
uniform vec2 uSize;    // target width, height in pixels
vec3 toCam(vec3 X) { return uRt * (X - uC); }
vec4 clipOf(vec3 p) {
  // x_pix = fx*X/Z + cx ; ndc_x = 2*x_pix/W - 1 ; ndc_y = 1 - 2*y_pix/H ; written pre-divide (w = Z)
  float cxv = (2.0 * uK.x * p.x + (2.0 * uK.z - uSize.x) * p.z) / uSize.x;
  float cyv = (uSize.y * p.z - 2.0 * uK.y * p.y - 2.0 * uK.w * p.z) / uSize.y;
  float czv = (p.z * (${FAR.toFixed(1)} + ${NEAR}) - 2.0 * ${FAR.toFixed(1)} * ${NEAR}) / (${FAR.toFixed(1)} - ${NEAR});
  return vec4(cxv, cyv, czv, p.z);
}
vec2 pix(vec3 X) { vec3 p = toCam(X); return vec2(uK.x * p.x / p.z + uK.z, uK.y * p.y / p.z + uK.w); }
`;

const VERT_KEPT = /* glsl */ `
${COMMON}
in vec3 position; in vec2 uv;
out vec2 vUv; out vec3 vWorld; out float vStretched;
void main() { vUv = uv; vWorld = position; vStretched = 0.0; gl_Position = clipOf(toCam(position)); }
`;

const VERT_REJECTED = /* glsl */ `
${COMMON}
uniform float uFocalRatio;   // target fx / source fx
uniform float uStretchMax;   // scene params stretch_max
uniform int uRelative;       // 1: divide by the magnification a surface at that depth gets (Zsrc/Ztgt)^2
in vec3 position; in vec2 uv; in vec3 p0; in vec3 p1; in vec3 p2; in float srcArea;
out vec2 vUv; out vec3 vWorld; out float vStretched;
void main() {
  vUv = uv; vWorld = position;
  vec2 a = pix(p0), b = pix(p1), c = pix(p2);
  float area = 0.5 * abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
  float ratio = area / max(srcArea * uFocalRatio * uFocalRatio, 1e-12);
  if (uRelative == 1) {
    float zs = (p0.z + p1.z + p2.z) / 3.0;
    float zt = max((toCam(p0).z + toCam(p1).z + toCam(p2).z) / 3.0, 1e-6);
    ratio /= (zs / zt) * (zs / zt);
  }
  vStretched = ratio > uStretchMax ? 1.0 : 0.0;
  gl_Position = clipOf(toCam(position));
}
`;

const FRAG_SURFACE = /* glsl */ `
precision highp float;
uniform sampler2D uTex; uniform int uMode; uniform vec2 uGrid; uniform float uIsRejected;
in vec2 vUv; in vec3 vWorld; in float vStretched;
out vec4 frag;
void main() {
  if (vStretched > 0.5) discard;   // stretched discontinuity triangle: never textured
  vec3 tex = texture(uTex, vUv).rgb;
  if (uMode == 1) {                // geometry: lambert-shaded surface + lattice lines
    vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
    float l = 0.35 + 0.65 * abs(dot(n, normalize(vec3(-0.4, -0.6, -0.7))));
    vec3 base = mix(vec3(0.631, 0.675, 0.349), vec3(1.0, 0.973, 0.933), clamp(1.0 - (vWorld.z - 1.0) / 3.0, 0.0, 1.0) * 0.55);
    vec2 g = vUv * uGrid / 8.0;
    vec2 fw = fwidth(g);
    vec2 d = abs(fract(g - 0.5) - 0.5) / max(fw, vec2(1e-5));
    float line = 1.0 - min(min(d.x, d.y), 1.0);
    vec3 col = base * l;
    col = mix(col, vec3(0.090, 0.090, 0.090), line * 0.55);
    if (uIsRejected > 0.5) col = mix(col, vec3(1.0, 0.722, 0.180), 0.75);
    frag = vec4(col, 1.0);
  } else {
    frag = vec4(tex, 1.0);
  }
}
`;

const FRAG_GAP = /* glsl */ `
precision highp float;
uniform int uMode; uniform int uOverlay;
in vec2 vUv; in vec3 vWorld; in float vStretched;
out vec4 frag;
void main() {
  if (vStretched < 0.5) discard;   // only stretched discontinuity triangles mark disocclusion
  if (uMode == 2) { frag = vec4(0.0); return; }
  if (uOverlay == 1 || uMode == 1) { frag = vec4(1.0, 0.722, 0.180, 1.0); return; }   // disoccluded: Signal Mustard
  vec2 q = floor(gl_FragCoord.xy / 10.0);
  float k = mod(q.x + q.y, 2.0);
  frag = vec4(mix(vec3(0.914, 0.882, 0.831), vec3(0.820, 0.776, 0.710), k), 1.0);  // neutral checker = no source pixels
}
`;

const VERT_BG = /* glsl */ `
in vec3 position;
void main() { gl_Position = vec4(position.xy, 0.999, 1.0); }
`;
const FRAG_BG = /* glsl */ `
precision highp float;
uniform int uMode; uniform int uOverlay;
out vec4 frag;
void main() {
  if (uMode == 2) { frag = vec4(0.0); return; }
  if (uOverlay == 1 || uMode == 1) { frag = vec4(0.467, 0.106, 0.208, 1.0); return; }  // out of frame: Oxblood
  vec2 q = floor(gl_FragCoord.xy / 10.0);
  float k = mod(q.x + q.y, 2.0);
  frag = vec4(mix(vec3(0.914, 0.882, 0.831), vec3(0.820, 0.776, 0.710), k), 1.0);
}
`;

export class PreviewRenderer {
  readonly renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private cam = new THREE.Camera();
  private uniforms: Record<string, THREE.IUniform>;
  private kept?: THREE.Mesh;
  private rejOk?: THREE.Mesh;
  private rejGap?: THREE.Mesh;
  private bg: THREE.Mesh;
  private texture?: THREE.Texture;
  private src?: Intrinsics;
  mode: ViewMode = "photo";
  overlay = false;
  stats = { vertices: 0, triangles: 0, rejected: 0 };

  constructor(readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.autoClear = true;
    this.renderer.setClearColor(0x000000, 0);
    this.uniforms = {
      uRt: { value: new THREE.Matrix3() }, uC: { value: new THREE.Vector3() }, uK: { value: new THREE.Vector4() },
      uSize: { value: new THREE.Vector2(1, 1) }, uTex: { value: null }, uMode: { value: 0 }, uOverlay: { value: 0 },
      uGrid: { value: new THREE.Vector2(640, 427) }, uFocalRatio: { value: 1 }, uIsRejected: { value: 0 },
      uStretchMax: { value: STRETCH_MAX }, uRelative: { value: 1 },
    };
    const bgGeo = new THREE.BufferGeometry();
    bgGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    this.bg = new THREE.Mesh(bgGeo, this.material(VERT_BG, FRAG_BG, { depthTest: false, depthWrite: false }));
    this.bg.frustumCulled = false;
    this.bg.renderOrder = 0;
    this.scene.add(this.bg);
  }

  private material(vs: string, fs: string, opts: Partial<THREE.ShaderMaterialParameters> = {}, extra: Record<string, THREE.IUniform> = {}) {
    return new THREE.RawShaderMaterial({ vertexShader: vs, fragmentShader: fs, glslVersion: THREE.GLSL3,
      uniforms: { ...this.uniforms, ...extra }, side: THREE.DoubleSide, ...opts });
  }

  setScene(mesh: MeshData, image: HTMLImageElement | ImageBitmap, src: Intrinsics, grid: [number, number],
           rule: StretchRule = { max: STRETCH_MAX, relative: true }) {
    this.uniforms.uStretchMax.value = rule.max;
    this.uniforms.uRelative.value = rule.relative ? 1 : 0;
    for (const m of [this.kept, this.rejOk, this.rejGap]) {
      if (m) { this.scene.remove(m); m.geometry.dispose(); (m.material as THREE.Material).dispose(); }
    }
    this.texture?.dispose();
    const tex = new THREE.Texture(image as any);
    tex.flipY = false;                      // uv v=0 is the TOP row, as in the Python renderer
    tex.colorSpace = THREE.NoColorSpace;    // sample raw sRGB bytes, like the Python renderer
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    this.texture = tex;
    this.uniforms.uTex.value = tex;
    this.uniforms.uGrid.value.set(grid[0] - 1, grid[1] - 1);
    this.src = src;

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
    g.setAttribute("uv", new THREE.BufferAttribute(mesh.uvs, 2));
    g.setIndex(new THREE.BufferAttribute(mesh.triangles, 1));
    this.kept = new THREE.Mesh(g, this.material(VERT_KEPT, FRAG_SURFACE));
    this.kept.renderOrder = 2;

    const r = rejectedAttributes(mesh, src.width, src.height);
    const rg = new THREE.BufferGeometry();
    rg.setAttribute("position", new THREE.BufferAttribute(r.pos, 3));
    rg.setAttribute("uv", new THREE.BufferAttribute(r.uv, 2));
    rg.setAttribute("p0", new THREE.BufferAttribute(r.p0, 3));
    rg.setAttribute("p1", new THREE.BufferAttribute(r.p1, 3));
    rg.setAttribute("p2", new THREE.BufferAttribute(r.p2, 3));
    rg.setAttribute("srcArea", new THREE.BufferAttribute(r.area, 1));
    this.rejOk = new THREE.Mesh(rg, this.material(VERT_REJECTED, FRAG_SURFACE, {}, { uIsRejected: { value: 1 } }));
    this.rejOk.renderOrder = 2;
    this.rejGap = new THREE.Mesh(rg, this.material(VERT_REJECTED, FRAG_GAP, { depthTest: false, depthWrite: false }));
    this.rejGap.renderOrder = 1;   // drawn before (under) all valid geometry
    for (const m of [this.kept, this.rejOk, this.rejGap]) { m.frustumCulled = false; this.scene.add(m); }
    this.stats = { vertices: mesh.positions.length / 3, triangles: mesh.triangles.length / 3, rejected: mesh.rejected.length / 3 };
  }

  get ready() { return !!this.kept; }

  private setCamera(state: CameraState, w: number, h: number) {
    if (!this.src) return;
    const { R, C } = pose(state);
    const k = scaled(this.src, w, h, state.zoom);
    // Matrix3.set takes row-major input; we want R^T.
    (this.uniforms.uRt.value as THREE.Matrix3).set(R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]);
    (this.uniforms.uC.value as THREE.Vector3).set(C[0], C[1], C[2]);
    (this.uniforms.uK.value as THREE.Vector4).set(k.fx, k.fy, k.cx, k.cy);
    (this.uniforms.uSize.value as THREE.Vector2).set(w, h);
    this.uniforms.uFocalRatio.value = k.fx / this.src.fx;
    this.uniforms.uMode.value = this.mode === "photo" ? 0 : this.mode === "geometry" ? 1 : 2;
    this.uniforms.uOverlay.value = this.overlay ? 1 : 0;
  }

  resize(cssW: number, cssH: number) {
    this.renderer.setSize(cssW, cssH, true);
  }

  render(state: CameraState) {
    if (!this.ready) return;
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.setCamera(state, size.x, size.y);
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.scene, this.cam);
  }

  /** Off-screen render at an exact size, returned as a PNG data URL (used by tests/e2e to
   *  compare the preview with the Python reference renderer). */
  snapshot(state: CameraState, w: number, h: number, mode: ViewMode = "validity"): string {
    const prev = this.mode;
    this.mode = mode;
    const rt = new THREE.WebGLRenderTarget(w, h, { depthBuffer: true });
    this.setCamera(state, w, h);
    this.renderer.setRenderTarget(rt);
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.clear();
    this.renderer.render(this.scene, this.cam);
    const px = new Uint8Array(w * h * 4);
    this.renderer.readRenderTargetPixels(rt, 0, 0, w, h, px);
    this.renderer.setRenderTarget(null);
    rt.dispose();
    this.mode = prev;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) img.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4); // flip rows
    ctx.putImageData(img, 0, 0);
    return c.toDataURL("image/png");
  }

  dispose() {
    this.texture?.dispose();
    this.renderer.dispose();
  }
}
