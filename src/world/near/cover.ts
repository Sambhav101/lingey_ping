/**
 * The village's ground plan as a map the near ground's surface reads (one texture fetch): RGBA,
 * COVER.size texels square over the near ground. R the narrow earth footpaths, G the stone-paved
 * paths, B the swept yards round the houses, A the sunlight left by the shadows of the houses and
 * the village's trees (255 here; villageBuild.ts casts them). Paths are bells about a texel and a
 * half wide (as hills.ts draws its tracks): the surface cuts them at a level, so their edges are
 * clean when magnified and they thin to nothing when small. Pure; also asked by the builders of
 * grass and trees where the ground is trodden.
 */
import { type Line, lineDistance } from './hamlet';
import { type House, NEAR_RADIUS, PATHS, pathDistance, village } from './layout';

export const COVER = { size: 1280, half: NEAR_RADIUS, texel: (2 * NEAR_RADIUS) / 1280 } as const;
/** Bell widths, m: a footpath's bare line is about 0.7 m wide, a paved path 1.3 m. */
const FOOT_SIGMA = 0.55;
const PAVED_SIGMA = 0.8;
/** A yard's edge fades over this far, m. */
const YARD_EDGE = 2.5;

const CHANNEL = { foot: 0, paved: 1, yard: 2, sun: 3 } as const;

/** Texel column (or row) whose centre is nearest to a world x (or z), unclamped. */
export const coverIndex = (v: number): number => Math.round((v + COVER.half) / COVER.texel - 0.5);
/** World x (or z) of a texel's centre. */
export const coverCentre = (i: number): number => (i + 0.5) * COVER.texel - COVER.half;
const clamp = (i: number): number => Math.min(Math.max(i, 0), COVER.size - 1);

/**
 * Calls `fn` for every texel of the map in the box between world x0..x1 and z0..z1 (either way
 * round), clamped to the map, row by row: the texel's number (its bytes start at 4 times it) and
 * its centre.
 */
export function forTexels(x0: number, x1: number, z0: number, z1: number, fn: (texel: number, x: number, z: number) => void): void {
  const i0 = clamp(coverIndex(Math.min(x0, x1)));
  const i1 = clamp(coverIndex(Math.max(x0, x1)));
  const j1 = clamp(coverIndex(Math.max(z0, z1)));
  for (let j = clamp(coverIndex(Math.min(z0, z1))); j <= j1; j++) {
    const z = coverCentre(j);
    for (let i = i0; i <= i1; i++) fn(j * COVER.size + i, coverCentre(i), z);
  }
}

function stamp(map: Uint8Array, channel: number, line: Line, sigma: number): void {
  const reach = sigma * 3;
  for (let s = 0; s < line.length - 1; s++) {
    const [ax, az] = line[s]!;
    const [bx, bz] = line[s + 1]!;
    const dx = bx - ax;
    const dz = bz - az;
    const l2 = dx * dx + dz * dz || 1;
    forTexels(Math.min(ax, bx) - reach, Math.max(ax, bx) + reach, Math.min(az, bz) - reach, Math.max(az, bz) + reach, (texel, x, z) => {
      const t = Math.min(Math.max(((x - ax) * dx + (z - az) * dz) / l2, 0), 1);
      const d2 = (x - ax - dx * t) ** 2 + (z - az - dz * t) ** 2;
      const v = Math.round(255 * Math.exp(-d2 / (2 * sigma * sigma)));
      const at = texel * 4 + channel;
      if (v > map[at]!) map[at] = v;
    });
  }
}

/** 0..1 inside a house's yard at (x, z): the swept earth before its door and round its ends, fading at the edge. */
function yardAt(h: House, x: number, z: number): number {
  const dx = x - h.x;
  const dz = z - h.z;
  const c = Math.cos(h.yaw);
  const s = Math.sin(h.yaw);
  // In the house's own frame; the yard lies mostly in front (+z).
  const qx = Math.abs(c * dx - s * dz) - (h.width / 2 + 2.6);
  const qz = Math.abs(s * dx + c * dz - 2.4) - (h.depth / 2 + 2.2);
  const outside = Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0);
  return Math.min(Math.max(1 - outside / YARD_EDGE, 0), 1);
}

let cached: Uint8Array | undefined;

/** The map with its paths and yards (shadows not yet cast). Built once; do not write to it. */
export function coverMap(): Uint8Array {
  if (cached) return cached;
  const map = new Uint8Array(COVER.size * COVER.size * 4);
  for (let i = 3; i < map.length; i += 4) map[i] = 255;
  const plan = village();
  for (const line of plan.footpaths) stamp(map, CHANNEL.foot, line, FOOT_SIGMA);
  for (const line of plan.paved) stamp(map, CHANNEL.paved, line, PAVED_SIGMA);
  // The hand-laid paths meander (layout.ts `pathDistance`): measured texel by texel near their lines.
  for (const line of PATHS) {
    const xs = line.map((p) => p[0]);
    const zs = line.map((p) => p[1]);
    forTexels(Math.min(...xs) - 4, Math.max(...xs) + 4, Math.min(...zs) - 4, Math.max(...zs) + 4, (texel, x, z) => {
      if (lineDistance(x, z, line) > 3.6) return;
      const d = pathDistance(x, z);
      const v = Math.round(255 * Math.exp((-d * d) / (2 * PAVED_SIGMA * PAVED_SIGMA)));
      const at = texel * 4 + CHANNEL.paved;
      if (v > map[at]!) map[at] = v;
    });
  }
  for (const h of plan.houses) {
    const reach = Math.hypot(h.width / 2 + 2.6, h.depth / 2 + 4.6) + YARD_EDGE;
    forTexels(h.x - reach, h.x + reach, h.z - reach, h.z + reach, (texel, x, z) => {
      const v = Math.round(255 * yardAt(h, x, z));
      const at = texel * 4 + CHANNEL.yard;
      if (v > map[at]!) map[at] = v;
    });
  }
  cached = map;
  return map;
}

/** 0..1 how trodden the ground at (x, z) is: 1 on a path's line or in a yard, 0 a metre or two off them. */
export function trodden(x: number, z: number): number {
  const i = coverIndex(x);
  const j = coverIndex(z);
  if (i < 0 || j < 0 || i >= COVER.size || j >= COVER.size) return 0;
  const map = coverMap();
  const at = (j * COVER.size + i) * 4;
  return Math.max(map[at]!, map[at + 1]!, map[at + 2]!) / 255;
}
