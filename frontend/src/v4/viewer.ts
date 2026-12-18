// V4 Gaussian-splat viewer: Spark 2.4 (MIT) on three.js. Renders real 3D Gaussians (position, scale,
// orientation, opacity, colour) - not a point cloud. A point view of the Gaussian CENTRES is available
// separately (labelled as such) to show the representation.
// The camera is driven by an OpenCV world->camera V and pinhole K (cam.ts); the canvas is letterboxed to
// K's aspect so the browser shows exactly the framing an export at that camera produces.
import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { K3, M4, center, kScaled, threeProjection, threeWorldMatrix } from "./cam";
import type { PlyVertices } from "./ply";

export type ViewMode = "splats" | "centres" | "both";

export interface SourceCam { name: string; V: M4; k: K3; }

export class SplatViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera();
  readonly spark: SparkRenderer;
  private splat: SplatMesh | null = null;
  private points: THREE.Points | null = null;
  private frusta = new THREE.Group();
  private frustumPick: { name: string; obj: THREE.Object3D }[] = [];
  private mode: ViewMode = "splats";
  private V: M4 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  private k: K3 | null = null;
  private near = 0.01;
  private far = 1000;
  private frames: number[] = [];
  fps = 0;
  frameMs = 0;
  readonly extSplats: boolean;
  onFrame: (() => void) | null = null;

  constructor(private host: HTMLElement, opts: { blurAmount?: number } = {}) {
    this.renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.setClearColor(0x000000, 1);
    host.appendChild(this.renderer.domElement);
    this.renderer.domElement.className = "v4-canvas";
    // extended (higher-precision) splat encoding: the default packed encoding (float16 centres, 8-bit scales)
    // measurably softens some scenes (docs/BENCHMARKS.md, browser fidelity); ?packed=1 restores the default
    const ext = new URLSearchParams(location.search).get("packed") !== "1";
    this.extSplats = ext;
    this.spark = new SparkRenderer({ renderer: this.renderer, blurAmount: opts.blurAmount ?? 0.3, accumExtSplats: ext } as any);
    this.scene.add(this.spark);
    this.scene.add(this.frusta);
    this.camera.matrixAutoUpdate = false;
    new ResizeObserver(() => this.layout()).observe(host);
    const loop = (t: number) => {
      this.frames.push(t);
      while (this.frames.length && t - this.frames[0] > 1000) this.frames.shift();
      this.fps = this.frames.length;
      if (this.k) {
        const t0 = performance.now();
        this.renderer.render(this.scene, this.camera);
        this.frameMs = performance.now() - t0;
      }
      this.onFrame?.();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  get hasScene(): boolean { return !!this.splat; }

  async load(bytes: ArrayBuffer, blurAmount: number): Promise<{ loadMs: number; splats: number }> {
    this.clear();
    (this.spark as any).blurAmount = blurAmount;
    const t0 = performance.now();
    const mesh = new SplatMesh({ fileBytes: new Uint8Array(bytes), fileName: "scene.ply", extSplats: this.extSplats } as any);
    await mesh.initialized;
    this.splat = mesh;
    this.scene.add(mesh);
    this.applyMode();
    const n = (mesh as any).extSplats?.numSplats ?? (mesh as any).packedSplats?.numSplats ?? (mesh as any).numSplats ?? 0;
    return { loadMs: performance.now() - t0, splats: n };
  }

  setCentres(ply: PlyVertices | null): void {
    if (this.points) { this.scene.remove(this.points); this.points.geometry.dispose(); (this.points.material as THREE.Material).dispose(); this.points = null; }
    if (!ply) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(ply.positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(ply.colors, 3));
    this.points = new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, sizeAttenuation: false, vertexColors: true }));
    this.scene.add(this.points);
    this.applyMode();
  }

  clear(): void {
    if (this.splat) { this.scene.remove(this.splat); this.splat.dispose(); this.splat = null; }
    this.setCentres(null);
  }

  setMode(m: ViewMode): void { this.mode = m; this.applyMode(); }

  private applyMode(): void {
    if (this.splat) this.splat.visible = this.mode !== "centres";
    if (this.points) this.points.visible = this.mode !== "splats";
  }

  /** Draw source cameras as frustums (size in scene units); `active` is highlighted. */
  setSources(cams: SourceCam[], size: number, active: string | null): void {
    this.frusta.clear();
    this.frustumPick = [];
    for (const c of cams) {
      const W = center(c.V);
      const R = [0, 1, 2].map((i) => [c.V[0][i], c.V[1][i], c.V[2][i]]); // columns of R^T: camera axes in world
      const corner = (u: number, v: number) => {
        const x = (u - c.k.cx) / c.k.fx * size, y = (v - c.k.cy) / c.k.fy * size, z = size;
        return new THREE.Vector3(W[0] + R[0][0] * x + R[0][1] * y + R[0][2] * z,
                                 W[1] + R[1][0] * x + R[1][1] * y + R[1][2] * z,
                                 W[2] + R[2][0] * x + R[2][1] * y + R[2][2] * z);
      };
      const o = new THREE.Vector3(...W);
      const a = corner(0, 0), b = corner(c.k.width, 0), d = corner(c.k.width, c.k.height), e = corner(0, c.k.height);
      const pts = [o, a, o, b, o, d, o, e, a, b, b, d, d, e, e, a];
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const col = c.name === active ? 0xffb82e : 0xdcc8e0;
      const line = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: col, depthTest: false, transparent: true, opacity: 0.95 }));
      line.renderOrder = 10;
      this.frusta.add(line);
      // invisible pick target: the image plane quad
      const quad = new THREE.Mesh(new THREE.BufferGeometry().setFromPoints([a, b, d, a, d, e]),
        new THREE.MeshBasicMaterial({ visible: false, side: THREE.DoubleSide }));
      this.frusta.add(quad);
      this.frustumPick.push({ name: c.name, obj: quad });
    }
  }

  showSources(on: boolean): void { this.frusta.visible = on; }

  pickSource(clientX: number, clientY: number): string | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const hit = ray.intersectObjects(this.frustumPick.map((f) => f.obj), false)[0];
    return hit ? this.frustumPick.find((f) => f.obj === hit.object)?.name ?? null : null;
  }

  /** Set the camera. k is the NATIVE intrinsics of the camera (any size); the canvas is fitted to its aspect. */
  setView(V: M4, k: K3, near: number, far: number): void {
    this.V = V;
    this.k = k;
    this.near = near;
    this.far = far;
    this.layout();
  }

  /** Canvas size (CSS px) fitted inside the host at the camera's aspect. */
  fitted(): { w: number; h: number } {
    const hw = this.host.clientWidth, hh = this.host.clientHeight;
    if (!this.k || !hw || !hh) return { w: hw, h: hh };
    const a = this.k.width / this.k.height;
    return hw / hh > a ? { w: Math.round(hh * a), h: hh } : { w: hw, h: Math.round(hw / a) };
  }

  private layout(): void {
    if (!this.k) return;
    const { w, h } = this.fitted();
    if (w < 2 || h < 2) return;
    this.renderer.setSize(w, h, true);
    const kd = kScaled(this.k, w, h);
    this.camera.matrix.fromArray(threeWorldMatrix(this.V));
    this.camera.matrixWorldNeedsUpdate = true;
    this.camera.updateMatrixWorld(true);
    this.camera.projectionMatrix.fromArray(threeProjection(kd, this.near, this.far));
    this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
  }

  /** PNG of exactly what is on screen (browser render). */
  snapshot(): Promise<Blob> {
    this.renderer.render(this.scene, this.camera);
    return new Promise((res, rej) => this.renderer.domElement.toBlob((b) => (b ? res(b) : rej(new Error("snapshot failed"))), "image/png"));
  }
}
