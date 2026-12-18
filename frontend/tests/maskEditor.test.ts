import { describe, expect, it } from "vitest";
import { counts, hasEdits, newState } from "../src/maskEditor";

// Mirrors backend/v3/masks.apply_edits: final = (auto | repair inside frame) & ~(protect & auto & valid).
describe("mask editor counts", () => {
  // categories: 0 kept, 1 disoccluded, 2 out of frame, 3 small gap, 4 seam, 5 boundary, 6 adaptive, 7 protected edge, 8 cropped
  const cats = Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 0]);
  it("automatic mask without edits", () => {
    const c = counts(cats, null);
    expect(c.auto).toBe(6);
    expect(c.final).toBe(6);
    expect(c.frame).toBe(9);           // cropped pixels are not part of the frame
  });
  it("repair adds kept and protected-edge pixels, never cropped ones; repair on automatic is a no-op", () => {
    const e = Uint8Array.from([1, 1, 0, 0, 0, 0, 0, 1, 1, 0]);
    const c = counts(cats, e);
    expect(c.repair).toBe(2);          // the kept pixel and the protected-edge pixel
    expect(c.final).toBe(8);
  });
  it("protect removes only valid automatic pixels; unsupported ones are counted as ignored", () => {
    const e = Uint8Array.from([2, 2, 2, 2, 2, 2, 2, 0, 0, 0]);
    const c = counts(cats, e);
    expect(c.protect).toBe(3);         // seam, boundary, adaptive
    expect(c.protectIgnored).toBe(3);  // disoccluded, out of frame, small gap
    expect(c.final).toBe(3);
  });
  it("hasEdits", () => {
    const st = newState("v", 2, 2);
    expect(hasEdits(st)).toBe(false);
    st.edits[3] = 1;
    expect(hasEdits(st)).toBe(true);
  });
});
