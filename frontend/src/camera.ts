// Camera model — a line-for-line mirror of backend/geometry/camera.py.
// World = source camera frame, OpenCV convention: +x right, +y DOWN, +z forward.
// Continuous pixel coordinates: pixel i spans [i, i+1], its centre is i + 0.5.
// tests/camera.test.ts checks these functions against numbers produced by the Python code.

export interface CameraState {
  tx: number; ty: number; tz: number;
  yaw: number; pitch: number; roll: number;
  orbit_az: number; orbit_el: number;
  pivot_z: number; zoom: number;
}

export interface Intrinsics { fx: number; fy: number; cx: number; cy: number; width: number; height: number }

export type Mat3 = number[][]; // row-major 3x3
export type Vec3 = [number, number, number];

export const IDENTITY: CameraState = { tx: 0, ty: 0, tz: 0, yaw: 0, pitch: 0, roll: 0, orbit_az: 0, orbit_el: 0, pivot_z: 2, zoom: 1 };

export function isIdentity(s: CameraState): boolean {
  return ["tx", "ty", "tz", "yaw", "pitch", "roll", "orbit_az", "orbit_el"].every((k) => Math.abs((s as any)[k]) < 1e-9) && Math.abs(s.zoom - 1) < 1e-9;
}

const rad = (d: number) => (d * Math.PI) / 180;

export function rotX(deg: number): Mat3 {
  const c = Math.cos(rad(deg)), s = Math.sin(rad(deg));
  return [[1, 0, 0], [0, c, -s], [0, s, c]];
}
export function rotY(deg: number): Mat3 {
  const c = Math.cos(rad(deg)), s = Math.sin(rad(deg));
  return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
}
export function rotZ(deg: number): Mat3 {
  const c = Math.cos(rad(deg)), s = Math.sin(rad(deg));
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}

export function mul(a: Mat3, b: Mat3): Mat3 {
  return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
}
export function mulVec(a: Mat3, v: Vec3): Vec3 {
  return [0, 1, 2].map((i) => a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2]) as Vec3;
}

/** (R, C): R maps camera axes to world; C is the camera centre in world coordinates. */
export function pose(s: CameraState): { R: Mat3; C: Vec3 } {
  const pivot: Vec3 = [0, 0, s.pivot_z];
  const rOrbit = mul(rotY(-s.orbit_az), rotX(-s.orbit_el));
  const sw = mulVec(rOrbit, [-pivot[0], -pivot[1], -pivot[2]]);
  const c0: Vec3 = [pivot[0] + sw[0], pivot[1] + sw[1], pivot[2] + sw[2]];
  const lt = mulVec(rOrbit, [s.tx, -s.ty, s.tz]);
  const C: Vec3 = [c0[0] + lt[0], c0[1] + lt[1], c0[2] + lt[2]];
  const R = mul(mul(mul(rOrbit, rotY(s.yaw)), rotX(s.pitch)), rotZ(s.roll));
  return { R, C };
}

export function fromDiagonalFov(width: number, height: number, diagDeg: number): Intrinsics {
  const f = Math.hypot(width, height) / 2 / Math.tan(rad(diagDeg) / 2);
  return { fx: f, fy: f, cx: width / 2, cy: height / 2, width, height };
}

/** Same field of view at another output size; zoom multiplies the focal length. */
export function scaled(k: Intrinsics, width: number, height: number, zoom = 1): Intrinsics {
  const sx = width / k.width, sy = height / k.height;
  return { fx: k.fx * sx * zoom, fy: k.fy * sy * zoom, cx: k.cx * sx, cy: k.cy * sy, width, height };
}

export function worldToCamera(p: Vec3, R: Mat3, C: Vec3): Vec3 {
  const d: Vec3 = [p[0] - C[0], p[1] - C[1], p[2] - C[2]];
  // (X - C) @ R  ==  R^T (X - C)
  return [0, 1, 2].map((j) => d[0] * R[0][j] + d[1] * R[1][j] + d[2] * R[2][j]) as Vec3;
}

export function project(pc: Vec3, k: Intrinsics): Vec3 {
  const z = Math.abs(pc[2]) < 1e-9 ? 1e-9 : pc[2];
  return [k.fx * pc[0] / z + k.cx, k.fy * pc[1] / z + k.cy, pc[2]];
}

export function horizontalFovDeg(k: Intrinsics): number {
  return (2 * Math.atan(k.width / (2 * k.fx)) * 180) / Math.PI;
}

export function lerpState(a: CameraState, b: CameraState, t: number): CameraState {
  const out: any = {};
  for (const k of Object.keys(a) as (keyof CameraState)[]) out[k] = a[k] + (b[k] - a[k]) * t;
  return out as CameraState;
}

export function stateKey(s: CameraState): string {
  return (Object.keys(s) as (keyof CameraState)[]).sort().map((k) => `${k}=${s[k].toFixed(5)}`).join(",");
}

/** v1 presets (fixed values). Kept for the v1 engine: on a mug test photo
 *  'Subtle orbit' here meant 13.8 % parallax. v2 uses PRESET_SPECS, calibrated per photo. */
export const PRESETS_V1: Record<string, Partial<CameraState>> = {
  "Original": {},
  "Move left": { tx: -0.06 },
  "Move right": { tx: 0.06 },
  "Higher": { ty: 0.05, pitch: 1.5 },
  "Lower": { ty: -0.05, pitch: -1.5 },
  "Push in": { tz: 0.18 },
  "Pull back": { tz: -0.18 },
  "Subtle orbit": { orbit_az: 4, orbit_el: 1.5 },
};

export const LIMITS: Record<keyof CameraState, [number, number, number]> = {
  // [min, max, step] — UI range; always inside the server's validated bounds (backend/api/routes.py)
  tx: [-0.4, 0.4, 0.005], ty: [-0.4, 0.4, 0.005], tz: [-0.6, 0.6, 0.01],
  yaw: [-20, 20, 0.25], pitch: [-20, 20, 0.25], roll: [-20, 20, 0.25],
  orbit_az: [-20, 20, 0.25], orbit_el: [-12, 12, 0.25],
  pivot_z: [1, 6, 0.05], zoom: [0.6, 2.5, 0.01],
};

// ------------------------------------------------------------------ parallax (mirror of backend/geometry/parallax.py)
/** v2 presets: direction + target parallax (fraction of frame width); mirror of parallax.PRESET_SPECS. */
export const PRESET_SPECS: Record<string, [Partial<CameraState>, number]> = {
  "Original": [{}, 0],
  "Move left": [{ tx: -1 }, 0.02],
  "Move right": [{ tx: 1 }, 0.02],
  "Higher": [{ orbit_el: 1 }, 0.02],
  "Lower": [{ orbit_el: -1 }, 0.02],
  "Push in": [{ tz: 1 }, 0.03],
  "Pull back": [{ tz: -1 }, 0.03],
  "Subtle orbit": [{ orbit_az: 1, orbit_el: 0.375 }, 0.025],
  "Stress · experimental": [{ orbit_az: 1, orbit_el: 0.3 }, 0.09],
};
/** Thresholds on parallax as a fraction of frame width (see docs/ARCHITECTURE.md). */
export const CONSERVATIVE_MAX = 0.03;
export const EXPERIMENTAL_MIN = 0.06;
export type ParallaxLevel = "NONE" | "CONSERVATIVE" | "MODERATE" | "EXPERIMENTAL";

function percentile(sorted: Float64Array, p: number): number {
  // numpy 'linear' interpolation
  const pos = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Sample every k-th vertex (world xyz) so that about n points remain. */
export function samplePoints(positions: Float32Array, n = 4096): Vec3[] {
  const nv = positions.length / 3;
  const step = Math.max(1, Math.floor(nv / n));
  const out: Vec3[] = [];
  for (let i = 0; i < nv; i += step) out.push([positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]]);
  return out;
}

/** Image-space separation of near vs far caused by camera TRANSLATION (rotation cancels out). */
export function parallaxOf(pts: Vec3[], src: Intrinsics, s: CameraState, width: number, height: number): { fraction: number; px: number; behind: boolean } {
  const k = scaled(src, width, height, s.zoom);
  const { R, C } = pose(s);
  const dx: number[] = [], dy: number[] = [];
  for (const p of pts) {
    const pc = worldToCamera(p, R, C);
    const dc = worldToCamera(p, R, [0, 0, 0]);
    if (pc[2] <= 1e-3 || dc[2] <= 1e-6) continue;
    dx.push(k.fx * pc[0] / pc[2] - k.fx * dc[0] / dc[2]);
    dy.push(k.fy * pc[1] / pc[2] - k.fy * dc[1] / dc[2]);
  }
  const behind = dx.length < 0.9 * pts.length;
  if (dx.length < 8) return { fraction: 0, px: 0, behind: true };
  const sx = Float64Array.from(dx).sort(), sy = Float64Array.from(dy).sort();
  const spread = Math.hypot(percentile(sx, 99) - percentile(sx, 1), percentile(sy, 99) - percentile(sy, 1));
  return { fraction: spread / width, px: spread, behind };
}

export function parallaxLevel(f: number): ParallaxLevel {
  if (f <= 1e-4) return "NONE";
  if (f <= CONSERVATIVE_MAX) return "CONSERVATIVE";
  if (f < EXPERIMENTAL_MIN) return "MODERATE";
  return "EXPERIMENTAL";
}

/** Scale a preset direction so the move's parallax equals `target` (bisection, as in Python). */
export function scaleTo(direction: Partial<CameraState>, target: number, pts: Vec3[], src: Intrinsics, width: number, height: number,
                        pivotZ: number, hi = 64): CameraState {
  const state = (k: number): CameraState => {
    const s: any = { ...IDENTITY, pivot_z: pivotZ };
    for (const [key, v] of Object.entries(direction)) s[key] = (v as number) * k;
    return s as CameraState;
  };
  const above = (k: number) => { const m = parallaxOf(pts, src, state(k), width, height); return m.behind || m.fraction >= target; };
  let up = 1 / 1024;
  while (!above(up) && up < hi) up *= 2;      // grow the bracket from a tiny move
  let lo = up > 1 / 1024 ? up / 2 : 0;
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + up);
    if (above(mid)) up = mid; else lo = mid;
  }
  return state(0.5 * (lo + up));
}
