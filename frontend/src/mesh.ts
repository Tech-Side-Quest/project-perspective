// Parses the mesh produced by backend/geometry/reconstruction.py (GET /api/sessions/:id/mesh.bin)
// and prepares the per-triangle data the WebGL preview needs to apply the SAME
// discontinuity rule as backend/geometry/visibility.py (stretch ratio <= STRETCH_MAX).

export const STRETCH_MAX = 1.6;

export interface MeshData {
  version: number;
  positions: Float32Array; // nv * 3
  uvs: Float32Array;       // nv * 2
  triangles: Uint32Array;  // nt * 3, kept
  rejected: Uint32Array;   // nr * 3, discontinuity triangles
}

export function parseMesh(buf: ArrayBuffer): MeshData {
  const head = new Uint32Array(buf, 0, 4);
  const [nv, nt, nr, version] = [head[0], head[1], head[2], head[3]];
  let off = 16;
  const take = <T>(ctor: new (b: ArrayBuffer, o: number, n: number) => T, n: number, bytes: number): T => {
    const a = new ctor(buf, off, n);
    off += n * bytes;
    return a;
  };
  const positions = take(Float32Array, nv * 3, 4);
  const uvs = take(Float32Array, nv * 2, 4);
  const triangles = take(Uint32Array, nt * 3, 4);
  const rejected = take(Uint32Array, nr * 3, 4);
  if (off !== buf.byteLength) throw new Error(`mesh payload size mismatch (${off} vs ${buf.byteLength})`);
  return { version, positions, uvs, triangles, rejected };
}

/** Non-indexed attributes for the rejected triangles: each vertex carries all three corners
 *  of its triangle (so the vertex shader can measure the projected area) and the triangle's
 *  area in the source photo, in source pixels. */
export function rejectedAttributes(m: MeshData, srcW: number, srcH: number) {
  const n = m.rejected.length / 3;
  const pos = new Float32Array(n * 9), uv = new Float32Array(n * 6);
  const p0 = new Float32Array(n * 9), p1 = new Float32Array(n * 9), p2 = new Float32Array(n * 9);
  const area = new Float32Array(n * 3);
  for (let t = 0; t < n; t++) {
    const ids = [m.rejected[t * 3], m.rejected[t * 3 + 1], m.rejected[t * 3 + 2]];
    const P = ids.map((i) => [m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2]]);
    const U = ids.map((i) => [m.uvs[i * 2] * srcW, m.uvs[i * 2 + 1] * srcH]);
    const a = 0.5 * Math.abs((U[1][0] - U[0][0]) * (U[2][1] - U[0][1]) - (U[2][0] - U[0][0]) * (U[1][1] - U[0][1]));
    for (let k = 0; k < 3; k++) {
      const v = t * 3 + k;
      pos.set(P[k], v * 3);
      uv.set([m.uvs[ids[k] * 2], m.uvs[ids[k] * 2 + 1]], v * 2);
      p0.set(P[0], v * 3); p1.set(P[1], v * 3); p2.set(P[2], v * 3);
      area[v] = a;
    }
  }
  return { pos, uv, p0, p1, p2, area };
}
