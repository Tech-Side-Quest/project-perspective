// The browser preview and the Python reference renderer must share one camera model.
// tests/fixtures/camera_cases.json is produced by scripts/make_camera_fixture.py from backend/geometry/camera.py.
import { describe, expect, it } from "vitest";
import fixture from "../../tests/fixtures/camera_cases.json";
import { CameraState, IDENTITY, fromDiagonalFov, isIdentity, pose, project, scaled, stateKey, worldToCamera, LIMITS, PRESETS_V1,
  PRESET_SPECS, Vec3, parallaxOf, scaleTo } from "../src/camera";

describe("camera parity with backend/geometry/camera.py", () => {
  const k0 = fixture.intrinsics;
  it("intrinsics from diagonal FOV match", () => {
    const k = fromDiagonalFov(k0.width, k0.height, 60);
    expect(k.fx).toBeCloseTo(k0.fx, 9);
    expect(k.cx).toBe(k0.cx);
  });
  for (const [i, c] of fixture.cases.entries()) {
    it(`case ${i}: pose and projection`, () => {
      const s = c.state as CameraState;
      const { R, C } = pose(s);
      for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) expect(R[r][q]).toBeCloseTo(c.R[r][q], 12);
      for (let q = 0; q < 3; q++) expect(C[q]).toBeCloseTo(c.C[q], 12);
      const k = scaled(k0, 800, 533, s.zoom);
      expect(k.fx).toBeCloseTo(c.target.fx, 9);
      fixture.points.forEach((p: number[], j: number) => {
        const out = project(worldToCamera(p as any, R, C), k);
        expect(out[0]).toBeCloseTo(c.projected[j][0], 8);
        expect(out[1]).toBeCloseTo(c.projected[j][1], 8);
        expect(out[2]).toBeCloseTo(c.projected[j][2], 10);
      });
    });
  }
});

describe("camera helpers", () => {
  it("identity is identity", () => { expect(isIdentity(IDENTITY)).toBe(true); expect(isIdentity({ ...IDENTITY, tx: 0.01 })).toBe(false); });
  it("state key is stable and ordered like Python", () => {
    expect(stateKey(IDENTITY)).toBe("orbit_az=0.00000,orbit_el=0.00000,pitch=0.00000,pivot_z=2.00000,roll=0.00000,tx=0.00000,ty=0.00000,tz=0.00000,yaw=0.00000,zoom=1.00000");
  });
  it("v1 presets stay within UI limits", () => {
    for (const p of Object.values(PRESETS_V1)) for (const [k, v] of Object.entries(p)) {
      const [lo, hi] = LIMITS[k as keyof CameraState];
      expect(v).toBeGreaterThanOrEqual(lo); expect(v).toBeLessThanOrEqual(hi);
    }
  });
  it("moving right shifts near points left in the image", () => {
    const k = fromDiagonalFov(1000, 750, 60);
    const near = project(worldToCamera([0, 0, 1], pose({ ...IDENTITY, tx: 0.1 }).R, pose({ ...IDENTITY, tx: 0.1 }).C), k);
    const far = project(worldToCamera([0, 0, 4], pose({ ...IDENTITY, tx: 0.1 }).R, pose({ ...IDENTITY, tx: 0.1 }).C), k);
    expect(near[0]).toBeLessThan(far[0]);  // parallax: near moves more
    expect(far[0]).toBeLessThan(500);
  });
});

describe("parallax parity with backend/geometry/parallax.py", () => {
  const P = (fixture as any).parallax;
  const k0 = fixture.intrinsics;
  const pts = P.points as Vec3[];
  for (const [i, c] of (P.cases as any[]).entries()) {
    it(`case ${i}: parallax fraction`, () => {
      const r = parallaxOf(pts, k0, c.state as CameraState, 1024, 683);
      expect(r.fraction).toBeCloseTo(c.fraction, 4);
    });
  }
  it("pure rotation has no parallax", () => {
    expect(parallaxOf(pts, k0, { ...IDENTITY, yaw: 8, pitch: -4, roll: 3 }, 1024, 683).fraction).toBeLessThan(1e-9);
  });
  it("calibrated presets match Python and hit their targets", () => {
    for (const [name, st] of Object.entries(P.presets as Record<string, CameraState>)) {
      const [dir, target] = PRESET_SPECS[name];
      const ts = scaleTo(dir, target, pts, k0, 1024, 683, P.presets_pivot);
      for (const key of Object.keys(dir) as (keyof CameraState)[]) expect(Math.abs(ts[key] - st[key])).toBeLessThanOrEqual(1e-3 * Math.abs(st[key]) + 1e-9);
      expect(parallaxOf(pts, k0, ts, 1024, 683).fraction).toBeCloseTo(target, 5);
    }
  });
});
