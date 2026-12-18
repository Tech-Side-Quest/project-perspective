import { describe, expect, it } from "vitest";
import { parseMesh, rejectedAttributes } from "../src/mesh";
import { fmtPct, synthesisLevel } from "../src/format";

function payload(nv: number, nt: number, nr: number) {
  const buf = new ArrayBuffer(16 + nv * 12 + nv * 8 + nt * 12 + nr * 12);
  new Uint32Array(buf, 0, 4).set([nv, nt, nr, 7]);
  return buf;
}

describe("mesh payload", () => {
  it("parses the backend layout", () => {
    const buf = payload(4, 1, 1);
    const pos = new Float32Array(buf, 16, 12); pos.set([0, 0, 1, 1, 0, 1, 0, 1, 2, 1, 1, 2]);
    const uv = new Float32Array(buf, 16 + 48, 8); uv.set([0, 0, 1, 0, 0, 1, 1, 1]);
    new Uint32Array(buf, 16 + 48 + 32, 3).set([0, 2, 1]);
    new Uint32Array(buf, 16 + 48 + 32 + 12, 3).set([1, 2, 3]);
    const m = parseMesh(buf);
    expect(m.version).toBe(7);
    expect(Array.from(m.triangles)).toEqual([0, 2, 1]);
    const r = rejectedAttributes(m, 100, 50);
    expect(r.area[0]).toBeCloseTo(0.5 * 100 * 50, 3);   // source footprint in pixels
    expect(Array.from(r.p2.subarray(0, 3))).toEqual([1, 1, 2]);
  });
  it("rejects a truncated payload", () => {
    const buf = payload(4, 1, 0);
    expect(() => parseMesh(buf.slice(0, buf.byteLength - 4))).toThrow();
  });
});

describe("format", () => {
  it("synthesis thresholds mirror backend/geometry/masks.py", () => {
    expect(synthesisLevel(0.029)).toBe("LOW");
    expect(synthesisLevel(0.03)).toBe("MODERATE");
    expect(synthesisLevel(0.119)).toBe("MODERATE");
    expect(synthesisLevel(0.12)).toBe("HIGH");
  });
  it("percent formatting", () => { expect(fmtPct(0)).toBe("0%"); expect(fmtPct(0.0004)).toBe("<0.1%"); expect(fmtPct(0.1234)).toBe("12.3%"); });
});
