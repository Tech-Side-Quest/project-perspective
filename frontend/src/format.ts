// Formatting + honest copy shared by the UI.

export function fmtPct(x: number): string {
  if (x === 0) return "0%";
  if (x < 0.001) return "<0.1%";
  return `${(x * 100).toFixed(1)}%`;
}

/** Copy for the synthesis level. Coverage measures how much must be invented, not confidence. */
export function synthesisCopy(level: "LOW" | "MODERATE" | "HIGH"): string {
  if (level === "LOW") return "under 3% of the view has no source pixels";
  if (level === "MODERATE") return "3–12% of the view has no source pixels";
  return "over 12% of the view has no source pixels — expect visible invention";
}

export function synthesisLevel(coverage: number): "LOW" | "MODERATE" | "HIGH" {
  return coverage < 0.03 ? "LOW" : coverage < 0.12 ? "MODERATE" : "HIGH";
}
