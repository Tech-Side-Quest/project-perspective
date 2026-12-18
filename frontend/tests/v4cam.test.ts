import { describe, expect, it } from "vitest";
import { IDENTITY } from "../src/camera";
import {
  I4, M4, center, classifyView, interpolateView, invRigid, kFromMatrix, mul4, projectPoint, threeProjection,
  threeWorldMatrix, viewFromState,
} from "../src/v4/cam";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);

function rotY(deg: number): M4 {
  const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r);
  return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]];
}
function translate(x: number, y: number, z: number): M4 {
  return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]];
}
// column-major 4x4 times vec4
function apply(m: number[], v: number[]): number[] {
  return [0, 1, 2, 3].map((i) => m[i] * v[0] + m[4 + i] * v[1] + m[8 + i] * v[2] + m[12 + i] * v[3]);
}
function invertColMajor(m: number[]): number[] {
  // rigid only: [R t; 0 1] column-major
  const R = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]];
  const t = [m[12], m[13], m[14]];
  const Rt = [0, 1, 2].map((i) => [R[0][i], R[1][i], R[2][i]]);
  const ti = Rt.map((r) => -(r[0] * t[0] + r[1] * t[1] + r[2] * t[2]));
  return [Rt[0][0], Rt[1][0], Rt[2][0], 0, Rt[0][1], Rt[1][1], Rt[2][1], 0, Rt[0][2], Rt[1][2], Rt[2][2], 0, ti[0], ti[1], ti[2], 1];
}

describe("V4 camera maths", () => {
  const base = mul4(translate(0.3, -0.1, 0.5), rotY(20));
  const k = kFromMatrix([[1200, 0, 610], [0, 1180, 395], [0, 0, 1]], 1200, 800);

  it("identity state reproduces the base camera", () => {
    const V = viewFromState(base, IDENTITY, 2.5);
    V.forEach((r, i) => r.forEach((v, j) => close(v, base[i][j])));
  });

  it("tx moves the camera right by tx * unit in the base camera frame", () => {
    const V = viewFromState(I4(), { ...IDENTITY, tx: 0.1 }, 2.0);
    const c = center(V);
    close(c[0], 0.2); close(c[1], 0); close(c[2], 0);
  });

  it("three.js view + projection lands on the same pixel as the OpenCV (V, K) projection", () => {
    const V = viewFromState(base, { ...IDENTITY, tx: 0.07, ty: -0.03, orbit_az: 9, pivot_z: 2 }, 1.7);
    const X: [number, number, number] = [0.4, -0.2, 4.0];
    const [u, v] = projectPoint(V, k, X);
    const view = invertColMajor(threeWorldMatrix(V));
    const P = threeProjection(k, 0.01, 100);
    const clip = apply(P, apply(view, [...X, 1]));
    const ndc = [clip[0] / clip[3], clip[1] / clip[3]];
    const px = (ndc[0] + 1) / 2 * k.width;
    const py = (1 - ndc[1]) / 2 * k.height;   // OpenGL y up -> image y down
    close(px, u, 1e-6); close(py, v, 1e-6);
  });

  it("interpolateView hits both endpoints and keeps a valid rotation in between", () => {
    const A = base, B = mul4(translate(-0.4, 0.1, 0.2), rotY(-15));
    const a = interpolateView(A, B, 0), b = interpolateView(A, B, 1), m = interpolateView(A, B, 0.5);
    a.forEach((r, i) => r.forEach((v, j) => close(v, A[i][j], 1e-9)));
    b.forEach((r, i) => r.forEach((v, j) => close(v, B[i][j], 1e-9)));
    const R = [0, 1, 2].map((i) => m[i].slice(0, 3));
    const RtR = [0, 1, 2].map((i) => [0, 1, 2].map((j) => R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j]));
    RtR.forEach((r, i) => r.forEach((v, j) => close(v, i === j ? 1 : 0, 1e-9)));
    const cm = center(m), ca = center(A), cb = center(B);
    cm.forEach((v, i) => close(v, (ca[i] + cb[i]) / 2, 1e-9));
  });

  it("classifies source, interpolated and extrapolated cameras (heuristic)", () => {
    const sources = [0, 1, 2, 3, 4].map((i) => invRigid(translate(i * 0.3, 0, 0)));  // cameras along +x, looking +z
    expect(classifyView(sources[2], sources, 1).cls).toBe("source");
    expect(classifyView(invRigid(translate(0.45, 0, 0)), sources, 1).cls).toBe("interpolated");
    expect(classifyView(invRigid(translate(3.0, 0, 0)), sources, 1).cls).toBe("extrapolated");
    expect(classifyView(invRigid(mul4(translate(0.6, 0, 0), rotY(60))), sources, 1).cls).toBe("extrapolated");
    // one photo: any move is extrapolation
    expect(classifyView(invRigid(translate(0.05, 0, 0)), [I4()], 1).cls).toBe("extrapolated");
    expect(classifyView(I4(), [I4()], 1).cls).toBe("source");
  });
});
