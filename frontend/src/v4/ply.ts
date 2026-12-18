// Minimal binary-little-endian PLY reader for Gaussian-splat files (SHARP and standard 3DGS exports).
// Reads the 'vertex' element by property NAME (some trainers write f_rest_* alphabetically; SHARP adds extra
// elements after the vertices). Spark renders the splats itself; this gives the studio the centres, base
// colours and opacities it needs for the near-depth unit, the point view and support statistics.

export interface PlyVertices {
  count: number;
  positions: Float32Array;   // xyz
  colors: Float32Array;      // base colour 0..1 from f_dc (SH_C0 * dc + 0.5, clamped)
  opacity: Float32Array;     // sigmoid(opacity logit)
  scaleMax: Float32Array;    // exp(max log-scale)
  properties: string[];
  elements: { name: string; count: number }[];
  comments: string[];
}

const SH_C0 = 0.28209479177387814;
const SIZES: Record<string, number> = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2,
  int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8, half: 2 };

export function parsePly(buf: ArrayBuffer, maxPoints = Infinity): PlyVertices {
  const bytes = new Uint8Array(buf);
  const marker = new TextEncoder().encode("end_header\n");
  let end = -1;
  for (let i = 0; i < Math.min(bytes.length, 1 << 16); i++) {
    let ok = true;
    for (let j = 0; j < marker.length; j++) if (bytes[i + j] !== marker[j]) { ok = false; break; }
    if (ok) { end = i + marker.length; break; }
  }
  if (end < 0) throw new Error("not a PLY file (no end_header)");
  const header = new TextDecoder().decode(bytes.subarray(0, end)).split("\n");
  if (header[0].trim() !== "ply") throw new Error("not a PLY file");
  const elements: { name: string; count: number; props: { name: string; type: string; offset: number }[]; stride: number }[] = [];
  const comments: string[] = [];
  for (const line of header) {
    const p = line.trim().split(/\s+/);
    if (p[0] === "format" && p[1] !== "binary_little_endian") throw new Error(`unsupported PLY format ${p[1]}`);
    if (p[0] === "comment") comments.push(line.slice(8));
    if (p[0] === "element") elements.push({ name: p[1], count: parseInt(p[2], 10), props: [], stride: 0 });
    if (p[0] === "property") {
      if (p[1] === "list") throw new Error("PLY list properties are not supported");
      const el = elements[elements.length - 1];
      if (!(p[1] in SIZES)) throw new Error(`unknown PLY type ${p[1]}`);
      el.props.push({ name: p[2], type: p[1], offset: el.stride });
      el.stride += SIZES[p[1]];
    }
  }
  const v = elements.find((e) => e.name === "vertex");
  if (!v) throw new Error("PLY has no vertex element");
  let base = end;
  for (const e of elements) { if (e === v) break; base += e.count * e.stride; }
  const dv = new DataView(buf);
  const off = (n: string) => v.props.find((p) => p.name === n);
  const need = ["x", "y", "z"].map(off);
  if (need.some((p) => !p || p.type !== "float")) throw new Error("PLY vertex positions must be float x, y, z");
  const dc = ["f_dc_0", "f_dc_1", "f_dc_2"].map(off);
  const op = off("opacity");
  const sc = ["scale_0", "scale_1", "scale_2"].map(off);
  const step = Math.max(1, Math.ceil(v.count / maxPoints));
  const n = Math.ceil(v.count / step);
  const positions = new Float32Array(n * 3), colors = new Float32Array(n * 3), opacity = new Float32Array(n), scaleMax = new Float32Array(n);
  for (let i = 0, k = 0; i < v.count && k < n; i += step, k++) {
    const o = base + i * v.stride;
    for (let a = 0; a < 3; a++) positions[k * 3 + a] = dv.getFloat32(o + need[a]!.offset, true);
    for (let a = 0; a < 3; a++) {
      const d = dc[a];
      colors[k * 3 + a] = d ? Math.min(1, Math.max(0, dv.getFloat32(o + d.offset, true) * SH_C0 + 0.5)) : 0.7;
    }
    opacity[k] = op ? 1 / (1 + Math.exp(-dv.getFloat32(o + op.offset, true))) : 1;
    scaleMax[k] = sc.every(Boolean) ? Math.exp(Math.max(...sc.map((p) => dv.getFloat32(o + p!.offset, true)))) : 0;
  }
  return { count: v.count, positions, colors, opacity, scaleMax, properties: v.props.map((p) => p.name),
           elements: elements.map((e) => ({ name: e.name, count: e.count })), comments };
}

/** q-quantile of camera-space depth of the centres for world->camera V (ignores points behind the camera). */
export function depthQuantile(pos: Float32Array, V: number[][], q: number): number {
  const z: number[] = [];
  for (let i = 0; i < pos.length; i += 3) {
    const d = V[2][0] * pos[i] + V[2][1] * pos[i + 1] + V[2][2] * pos[i + 2] + V[2][3];
    if (d > 1e-6) z.push(d);
  }
  if (!z.length) return 1;
  z.sort((a, b) => a - b);
  return z[Math.min(z.length - 1, Math.max(0, Math.floor(q * (z.length - 1))))];
}
