// V4 camera maths. Pure functions, no DOM - tests/v4cam.test.ts.
//
// One camera definition shared with the backend: a 4x4 world->camera matrix V in the OpenCV convention
// (+x right, +y down, +z forward) plus pinhole intrinsics K. The reference renderer (backend/v4/splat_render.py)
// and the exports use exactly this V and K; the browser converts it to three.js (OpenGL: +y up, -z forward).
//
// The interactive camera is the V1-V3 CameraState (camera.ts) applied RELATIVE to a base camera (the SHARP
// source photo), with lengths in units of the base camera's near depth
// (2nd percentile of Gaussian depth). So "tx = 0.1" moves 10 % of the nearest-surface distance in every
// version, exactly as V1/V2/V3 defined it.
import { CameraState, pose } from "../camera";

export type M4 = number[][]; // row-major 4x4
export type M3 = number[][];

export const I4 = (): M4 => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

export function mul4(a: M4, b: M4): M4 {
  return a.map((r) => [0, 1, 2, 3].map((j) => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j] + r[3] * b[3][j]));
}

/** Rigid inverse of a world->camera matrix. */
export function invRigid(V: M4): M4 {
  const R = [0, 1, 2].map((i) => [V[0][i], V[1][i], V[2][i]]); // R^T
  const t = [V[0][3], V[1][3], V[2][3]];
  const c = R.map((r) => -(r[0] * t[0] + r[1] * t[1] + r[2] * t[2]));
  return [[...R[0], c[0]], [...R[1], c[1]], [...R[2], c[2]], [0, 0, 0, 1]];
}

export function center(V: M4): [number, number, number] {
  const W = invRigid(V);
  return [W[0][3], W[1][3], W[2][3]];
}

export function forward(V: M4): [number, number, number] {
  return [V[2][0], V[2][1], V[2][2]];
}

/** Current world->camera from a CameraState relative to `base`, lengths scaled by `unit`. */
export function viewFromState(base: M4, s: CameraState, unit: number): M4 {
  const sc: CameraState = { ...s, tx: s.tx * unit, ty: s.ty * unit, tz: s.tz * unit, pivot_z: s.pivot_z * unit };
  const { R, C } = pose(sc); // R: camera axes -> base-camera frame, C: centre in base-camera frame
  const rel: M4 = [
    [R[0][0], R[1][0], R[2][0], -(R[0][0] * C[0] + R[1][0] * C[1] + R[2][0] * C[2])],
    [R[0][1], R[1][1], R[2][1], -(R[0][1] * C[0] + R[1][1] * C[1] + R[2][1] * C[2])],
    [R[0][2], R[1][2], R[2][2], -(R[0][2] * C[0] + R[1][2] * C[1] + R[2][2] * C[2])],
    [0, 0, 0, 1],
  ];
  return mul4(rel, base);
}

export interface K3 { fx: number; fy: number; cx: number; cy: number; width: number; height: number }

export function kFromMatrix(K: M3, width: number, height: number): K3 {
  return { fx: K[0][0], fy: K[1][1], cx: K[0][2], cy: K[1][2], width, height };
}

/** Same intrinsics at another output size, focal multiplied by zoom (principal point scaled). */
export function kScaled(k: K3, width: number, height: number, zoom = 1): K3 {
  const s = width / k.width, sy = height / k.height;
  return { fx: k.fx * s * zoom, fy: k.fy * sy * zoom, cx: k.cx * s, cy: k.cy * sy, width, height };
}

export function kMatrix(k: K3): M3 {
  return [[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]];
}

/** three.js camera world matrix (column-major array for Matrix4.fromArray) from an OpenCV world->camera V:
 *  camera-to-world(OpenGL) = inv(V) . diag(1, -1, -1, 1). */
export function threeWorldMatrix(V: M4): number[] {
  const W = invRigid(V);
  const G = W.map((r) => [r[0], -r[1], -r[2], r[3]]);
  return [0, 1, 2, 3].flatMap((j) => [G[0][j], G[1][j], G[2][j], G[3][j]]);
}

/** OpenGL projection (column-major) reproducing pinhole K exactly, principal point included.
 *  Pixel centres at i + 0.5 (same as the backend). */
export function threeProjection(k: K3, near: number, far: number): number[] {
  const { fx, fy, cx, cy, width: w, height: h } = k;
  const P = [
    [2 * fx / w, 0, 1 - 2 * cx / w, 0],
    [0, 2 * fy / h, 2 * cy / h - 1, 0],
    [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
    [0, 0, -1, 0],
  ];
  return [0, 1, 2, 3].flatMap((j) => [P[0][j], P[1][j], P[2][j], P[3][j]]);
}

/** Project a world point with (V, K) to pixels (OpenCV). */
export function projectPoint(V: M4, k: K3, X: [number, number, number]): [number, number, number] {
  const x = V[0][0] * X[0] + V[0][1] * X[1] + V[0][2] * X[2] + V[0][3];
  const y = V[1][0] * X[0] + V[1][1] * X[1] + V[1][2] * X[2] + V[1][3];
  const z = V[2][0] * X[0] + V[2][1] * X[1] + V[2][2] * X[2] + V[2][3];
  return [k.fx * x / z + k.cx, k.fy * y / z + k.cy, z];
}

// ---------------------------------------------------------------- interpolation between captured views
function quatFromR(R: M3): [number, number, number, number] {
  const t = R[0][0] + R[1][1] + R[2][2];
  let w, x, y, z;
  if (t > 0) {
    const s = Math.sqrt(t + 1) * 2; w = 0.25 * s; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s;
  } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
    const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = 0.25 * s; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s;
  } else if (R[1][1] > R[2][2]) {
    const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = 0.25 * s; z = (R[1][2] + R[2][1]) / s;
  } else {
    const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = 0.25 * s;
  }
  return [w, x, y, z];
}

function rFromQuat(q: [number, number, number, number]): M3 {
  const n = Math.hypot(...q); const [w, x, y, z] = q.map((v) => v / n);
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}

/** Interpolate two world->camera matrices: slerp of orientation, linear camera centre. */
export function interpolateView(A: M4, B: M4, t: number): M4 {
  const ra = [0, 1, 2].map((i) => [A[i][0], A[i][1], A[i][2]]);
  const rb = [0, 1, 2].map((i) => [B[i][0], B[i][1], B[i][2]]);
  let qa = quatFromR(ra), qb = quatFromR(rb);
  let d = qa.reduce((s, v, i) => s + v * qb[i], 0);
  if (d < 0) { qb = qb.map((v) => -v) as typeof qb; d = -d; }
  let q: [number, number, number, number];
  if (d > 0.9995) q = qa.map((v, i) => v + t * (qb[i] - v)) as typeof qa;
  else {
    const th = Math.acos(d), s = Math.sin(th);
    q = qa.map((v, i) => (Math.sin((1 - t) * th) * v + Math.sin(t * th) * qb[i]) / s) as typeof qa;
  }
  const R = rFromQuat(q);
  const ca = center(A), cb = center(B);
  const C = ca.map((v, i) => v + t * (cb[i] - v));
  return [[...R[0], -(R[0][0] * C[0] + R[0][1] * C[1] + R[0][2] * C[2])],
          [...R[1], -(R[1][0] * C[0] + R[1][1] * C[1] + R[1][2] * C[2])],
          [...R[2], -(R[2][0] * C[0] + R[2][1] * C[1] + R[2][2] * C[2])], [0, 0, 0, 1]];
}

export type ViewClass = "source" | "interpolated" | "extrapolated";

/** Heuristic, NOT a calibrated measure: where is the virtual camera relative to the captured cameras?
 *  source       - within 2 % of the camera span (or 1 % of `unit` for a single photo) and 2 deg of a captured view
 *  interpolated - centre inside the captured cameras' extent (PCA box, padded by 10 % of the span) and the
 *                 viewing direction within the cone of captured directions (+5 deg)
 *  extrapolated - anything else (one photo: every move away from the photo is extrapolation). */
export function classifyView(V: M4, sources: M4[], unit: number): { cls: ViewClass; nearest: number; distance: number; angle: number } {
  const c = center(V), f = forward(V);
  const cs = sources.map(center), fs = sources.map(forward);
  const ang = (a: number[], b: number[]) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * 180 / Math.PI;
  const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  let nearest = 0;
  cs.forEach((p, i) => { if (dist(p, c) < dist(cs[nearest], c)) nearest = i; });
  const distance = dist(cs[nearest], c), angle = ang(fs[nearest], f);
  let span = 0;
  for (let i = 0; i < cs.length; i++) for (let j = i + 1; j < cs.length; j++) span = Math.max(span, dist(cs[i], cs[j]));
  const tol = sources.length > 1 ? 0.02 * span : 0.01 * unit;
  if (distance <= tol && angle <= 2) return { cls: "source", nearest, distance, angle };
  if (sources.length < 2) return { cls: "extrapolated", nearest, distance, angle };
  // PCA box of camera centres
  const m = [0, 1, 2].map((k) => cs.reduce((s, p) => s + p[k], 0) / cs.length);
  const C3 = [0, 1, 2].map((a) => [0, 1, 2].map((b) => cs.reduce((s, p) => s + (p[a] - m[a]) * (p[b] - m[b]), 0) / cs.length));
  const axes = eigSym3(C3);
  const pad = 0.1 * span;
  const inside = axes.every((ax) => {
    const proj = cs.map((p) => (p[0] - m[0]) * ax[0] + (p[1] - m[1]) * ax[1] + (p[2] - m[2]) * ax[2]);
    const v = (c[0] - m[0]) * ax[0] + (c[1] - m[1]) * ax[1] + (c[2] - m[2]) * ax[2];
    return v >= Math.min(...proj) - pad && v <= Math.max(...proj) + pad;
  });
  const mf = [0, 1, 2].map((k) => fs.reduce((s, p) => s + p[k], 0));
  const n = Math.hypot(...mf) || 1;
  const mfu = mf.map((v) => v / n);
  const cone = Math.max(...fs.map((g) => ang(g, mfu)));
  const withinCone = ang(f, mfu) <= cone + 5;
  return { cls: inside && withinCone ? "interpolated" : "extrapolated", nearest, distance, angle };
}

/** Eigenvectors of a symmetric 3x3 (Jacobi). */
export function eigSym3(A: M3): number[][] {
  const a = A.map((r) => r.slice());
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let it = 0; it < 50; it++) {
    let p = 0, q = 1;
    for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) if (Math.abs(a[i][j]) > Math.abs(a[p][q])) { p = i; q = j; }
    if (Math.abs(a[p][q]) < 1e-15) break;
    const th = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]);
    const c = Math.cos(th), s = Math.sin(th);
    for (let k = 0; k < 3; k++) {
      const akp = a[k][p], akq = a[k][q];
      a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
    }
    for (let k = 0; k < 3; k++) {
      const apk = a[p][k], aqk = a[q][k];
      a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
    }
    for (let k = 0; k < 3; k++) {
      const vkp = v[k][p], vkq = v[k][q];
      v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
    }
  }
  return [0, 1, 2].map((j) => [v[0][j], v[1][j], v[2][j]]);
}
