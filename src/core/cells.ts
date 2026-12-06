/**
 * Splits an indexed triangle mesh into cells of a polar grid round a centre (azimuth sectors times
 * geometric rings), each with its own index list and a tight bounding sphere, so a renderer can
 * frustum-cull the parts of a large ring- or disc-shaped mesh that are out of view. No three.js.
 */

export interface Cell {
  /** Triangle indices of this cell, into the original vertex arrays. */
  index: Uint32Array;
  center: [number, number, number];
  radius: number;
}

export interface CellOptions {
  /** Azimuth sectors round the centre. */
  sectors: number;
  /** Rings, spaced geometrically from `innerRadius` out to the furthest triangle. */
  rings: number;
  /** Triangles closer than this to the centre all go in the first ring, m. */
  innerRadius?: number;
  /** Centre of the grid in the xz plane. */
  centerX?: number;
  centerZ?: number;
  /** Added to every sphere radius: room for vertices that move in the shader (sway), m. */
  margin?: number;
}

/** Cell of a point: sector-major, ring-minor. */
function cellOf(x: number, z: number, edges: number[], sectors: number, rings: number): number {
  const angle = Math.atan2(x, -z) + Math.PI;
  const sector = Math.min(Math.floor((angle / (2 * Math.PI)) * sectors), sectors - 1);
  const r = Math.hypot(x, z);
  let ring = 0;
  while (ring < rings - 1 && r >= edges[ring]!) ring++;
  return sector * rings + ring;
}

export function splitIntoCells(positions: ArrayLike<number>, index: ArrayLike<number>, options: CellOptions): Cell[] {
  const { sectors, rings, innerRadius = 2, centerX = 0, centerZ = 0, margin = 0 } = options;
  const triangles = Math.floor(index.length / 3);
  const centroidX = (t: number): number => {
    const a = index[t * 3]!, b = index[t * 3 + 1]!, c = index[t * 3 + 2]!;
    return (positions[a * 3]! + positions[b * 3]! + positions[c * 3]!) / 3 - centerX;
  };
  const centroidZ = (t: number): number => {
    const a = index[t * 3]!, b = index[t * 3 + 1]!, c = index[t * 3 + 2]!;
    return (positions[a * 3 + 2]! + positions[b * 3 + 2]! + positions[c * 3 + 2]!) / 3 - centerZ;
  };

  let outer = innerRadius;
  for (let t = 0; t < triangles; t++) outer = Math.max(outer, Math.hypot(centroidX(t), centroidZ(t)));
  // Ring k ends at innerRadius * (outer / innerRadius)^((k + 1) / rings); the last is open.
  const edges = Array.from({ length: rings }, (_, k) => innerRadius * (outer / innerRadius) ** ((k + 1) / rings));

  const cellCount = sectors * rings;
  const of = new Uint32Array(triangles);
  const counts = new Uint32Array(cellCount);
  for (let t = 0; t < triangles; t++) {
    const c = cellOf(centroidX(t), centroidZ(t), edges, sectors, rings);
    of[t] = c;
    counts[c]! += 1;
  }
  const lists = Array.from(counts, (n) => new Uint32Array(n * 3));
  const filled = new Uint32Array(cellCount);
  for (let t = 0; t < triangles; t++) {
    const c = of[t]!;
    const list = lists[c]!;
    const at = filled[c]! * 3;
    list[at] = index[t * 3]!;
    list[at + 1] = index[t * 3 + 1]!;
    list[at + 2] = index[t * 3 + 2]!;
    filled[c]! += 1;
  }

  const cells: Cell[] = [];
  for (const list of lists) {
    if (list.length === 0) continue;
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const v of list) {
      const x = positions[v * 3]!, y = positions[v * 3 + 1]!, z = positions[v * 3 + 2]!;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    const center: [number, number, number] = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
    let r2 = 0;
    for (const v of list) {
      const dx = positions[v * 3]! - center[0], dy = positions[v * 3 + 1]! - center[1], dz = positions[v * 3 + 2]! - center[2];
      r2 = Math.max(r2, dx * dx + dy * dy + dz * dz);
    }
    cells.push({ index: list, center, radius: Math.sqrt(r2) + margin });
  }
  return cells;
}
