// Configurable user-facing labels (the standalone-series name and the V3 label are not final).
// Change them here; nothing else in the app hard-codes them. Internally V3 is nicknamed
// "BALLS TO THE WALL" - that nickname is never shown in the interface.
export const BRAND = {
  series: "TECH SIDE QUEST",
  episode: "EP.004",
  generativeLabTitle: "GENERATIVE LAB",
};

export const VERSION_LABELS: Record<"v1" | "v2" | "v3", { title: string; sub: string; sheet: string }> = {
  v1: { title: "ORIGINAL.", sub: "Initial implementation.", sheet: "V1 — FIRST ATTEMPT" },
  v2: { title: "REFINED.", sub: "Lightweight reconstruction.", sheet: "V2 — BETTER ENGINEERING" },
  v3: { title: "MAX QUALITY.", sub: "Experimental generative reconstruction.", sheet: "V3 — MORE COMPUTE" },
};
