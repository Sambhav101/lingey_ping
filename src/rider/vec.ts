/** Plain-object 3-vector helpers for the rider's CPU-side shaping (no three.js). */
import type { Vec3 } from '../sim/pose';

export const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
export const norm = (a: Vec3): Vec3 => {
  const l = Math.hypot(a.x, a.y, a.z) || 1;
  return { x: a.x / l, y: a.y / l, z: a.z / l };
};
export const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });

/** Distance from `p` to the segment from `a` to `b`. */
export function toSegment(p: Vec3, a: Vec3, b: Vec3): number {
  const ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
  const t = Math.min(Math.max(((p.x - a.x) * ex + (p.y - a.y) * ey + (p.z - a.z) * ez) / (ex * ex + ey * ey + ez * ez || 1), 0), 1);
  return Math.hypot(p.x - a.x - ex * t, p.y - a.y - ey * t, p.z - a.z - ez * t);
}

/** Distance from `p` to a chain of segments. */
export function toLine(p: Vec3, line: readonly Vec3[]): number {
  let best = Infinity;
  for (let i = 0; i + 1 < line.length; i++) best = Math.min(best, toSegment(p, line[i]!, line[i + 1]!));
  return best;
}
