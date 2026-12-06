/**
 * The shadows fingers throw on each other, on the palm and from the rope. The sun's shadow map has
 * texels of about 5 mm and is offset by 15 mm against acne, so nothing the size of a finger shades
 * its neighbour in it; here each digit segment and the rope is a capsule, and a point of skin is
 * shaded by those its ray to the sun passes through. This is the CPU twin of the shader
 * (materials.ts, fingerShadow) and holds its numbers. Pure; no three.js.
 */
import { clamp, smoothstep } from '../core/math';
import type { Vec3 } from '../sim/pose';
import type { Capsule } from './anchors';
import { toSegment } from './vec';

/** What shades the skin: a capsule, and whether some of the skin is its own (a digit's; never the rope's). */
export interface Shade extends Capsule {
  digit: boolean;
}

export const FINGER_SHADOW = {
  /** The penumbra: from this far inside the capsule's surface (m) to as far outside, wider by `spread` per metre along the ray. */
  edge: 0.0019,
  spread: 0.13,
  /** An occluder counts only this far toward the sun from the point (m). */
  from: 0.0015,
  to: 0.0045,
  /**
   * And never the digit the point is the skin of (within this of its surface, m): a digit's own
   * far side is shaded by the lighting itself, and by the light wrapping round it (materials.ts),
   * which a shadow would switch off and leave the skin grey.
   */
  own: [0.0016, 0.0042],
} as const;

/** How much of the sun reaches `p` past one capsule, 0..1; `l` is the unit direction to the sun. */
export function lightPast(p: Vec3, l: Vec3, c: Shade): number {
  const ux = c.b.x - c.a.x, uy = c.b.y - c.a.y, uz = c.b.z - c.a.z;
  const wx = p.x - c.a.x, wy = p.y - c.a.y, wz = p.z - c.a.z;
  const lu = l.x * ux + l.y * uy + l.z * uz;
  const uu = ux * ux + uy * uy + uz * uz;
  const lw = l.x * wx + l.y * wy + l.z * wz;
  const uw = ux * wx + uy * wy + uz * wz;
  // (The rope shades the skin that grips it: only a digit has skin of its own to pass over.)
  const other = c.digit ? smoothstep(FINGER_SHADOW.own[0], FINGER_SHADOW.own[1], toSegment(p, c.a, c.b) - c.r) : 1;
  // The closest approach of the ray to the sun and the capsule's axis.
  const along = clamp((uw - lu * lw) / Math.max(uu - lu * lu, 1e-9), 0, 1);
  const t = Math.max(lu * along - lw, 0);
  const s = clamp((uw + lu * t) / uu, 0, 1);
  const gap = Math.hypot(wx + l.x * t - ux * s, wy + l.y * t - uy * s, wz + l.z * t - uz * s) - c.r;
  const lit = smoothstep(-FINGER_SHADOW.edge, FINGER_SHADOW.edge + FINGER_SHADOW.spread * t, gap);
  return 1 - (1 - lit) * smoothstep(FINGER_SHADOW.from, FINGER_SHADOW.to, t) * other;
}
