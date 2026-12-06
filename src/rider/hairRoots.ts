/**
 * Where the render strands of the hair grow and which lock each belongs to. Roots lie on the
 * hair cap's own surface (body.ts), so the hairline and the parting are hair and not a bare cap;
 * each guide's strands gather into three locks set round its root on the scalp; each lock is cut
 * to its own length, most of its hairs run all of it and a few stop short, so its end thins to a
 * point. Head-local frame of hairSim.ts (origin at the skull centre). Pure; no three.js.
 */
import { createRandom } from '../core/random';
import type { Vec3 } from '../sim/pose';
import { collidersFromFrames, createColliders } from './anchors';
import { hairCapShape } from './body';
import { PARTING_HEIGHT, SCALP_CENTRE, SCALP_RADII, scalpPoint, type HairSim } from './hairSim';
import { createEvaluator } from './sdf';
import { bindFrames } from './skeleton';

export const LOCKS_PER_GUIDE = 3;
/** Half the width of the centre parting on top of the head, m: no strand roots there. */
export const PARTING = 0.0013;
const TAU = Math.PI * 2;

export interface StrandLayout {
  count: number;
  /** The guide each strand follows. */
  guide: Uint16Array;
  /** Root on the cap, head-local (3 per strand), and the same relative to its guide's root. */
  root: Float32Array;
  offset: Float32Array;
  /** Its lock's centre relative to the guide's root (3 per strand) and the lock's own random number. */
  lock: Float32Array;
  lockSeed: Float32Array;
  /** Fraction of its guide's length that it runs. */
  length: Float32Array;
  /** 0 = under the others at the root, 1 = on top. */
  layer: Float32Array;
  /** 1 = a short broken hair standing off its lock. */
  fly: Uint8Array;
  /** 1 = stays visible from the rider's own eyes: whole locks by the cheeks, never single hairs. */
  keep: Uint8Array;
  /** Two random numbers per strand. */
  random: Float32Array;
}

/** Distance (m) from a head-local point to the hair cap's surface at the bind pose; negative inside. */
export function createCapDistance(): (x: number, y: number, z: number) => number {
  const bind = bindFrames().frames;
  const cap = createEvaluator(hairCapShape(bind));
  const h = collidersFromFrames(bind, createColliders()).head;
  return (x, y, z) =>
    cap.evaluate(
      h.origin.x + h.x.x * x + h.y.x * y + h.z.x * z,
      h.origin.y + h.x.y * x + h.y.y * y + h.z.y * z,
      h.origin.z + h.x.z * x + h.y.z * y + h.z.z * z,
    );
}

/**
 * Where the ray from the scalp's centre along the unit direction `dir` leaves the cap (fills
 * `at`); false where no hair grows. The cap's surface lies near the scalp ellipsoid (k = 1): a
 * ray still inside at k = 1.3 has run into the cut at the neck, and one outside at k = 0.88 into
 * the face or a wall cut for it.
 */
export function capRoot(distance: (x: number, y: number, z: number) => number, dir: Readonly<Vec3>, at: Vec3): boolean {
  const along = (k: number): number => distance(SCALP_CENTRE.x + SCALP_RADII.x * dir.x * k, SCALP_CENTRE.y + SCALP_RADII.y * dir.y * k, SCALP_CENTRE.z + SCALP_RADII.z * dir.z * k);
  let inside = 0.88, outside = 1.3;
  if (along(outside) < 0 || along(inside) >= 0) return false;
  for (let i = 0; i < 7; i++) {
    const mid = (inside + outside) / 2;
    if (along(mid) < 0) inside = mid;
    else outside = mid;
  }
  at.x = SCALP_CENTRE.x + SCALP_RADII.x * dir.x * outside;
  at.y = SCALP_CENTRE.y + SCALP_RADII.y * dir.y * outside;
  at.z = SCALP_CENTRE.z + SCALP_RADII.z * dir.z * outside;
  return true;
}

export function layoutStrands(sim: Pick<HairSim, 'guides' | 'points' | 'rootLocal' | 'segment'>, count: number, seed = 9137, flyFraction = 0.045): StrandLayout {
  const G = sim.guides, P = sim.points;
  const random = createRandom(seed);
  const distance = createCapDistance();
  const d = { x: 0, y: 0, z: 0 };
  const p = { x: 0, y: 0, z: 0 };
  const n = { x: 0, y: 0, z: 0 };
  const q = { x: 0, y: 0, z: 0 };

  // Guides by direction from the scalp's centre, and each one's three locks: set round its root
  // along the scalp, each with its own length (no two locks end at the same height).
  const guideDir = new Float32Array(G * 3);
  const lockAt = new Float32Array(G * LOCKS_PER_GUIDE * 3);
  const lockLength = new Float32Array(G * LOCKS_PER_GUIDE);
  const lockSeed = new Float32Array(G * LOCKS_PER_GUIDE);
  const lockKept = new Uint8Array(G * LOCKS_PER_GUIDE);
  for (let g = 0; g < G; g++) {
    d.x = guideDir[g * 3] = (sim.rootLocal[g * 3]! - SCALP_CENTRE.x) / SCALP_RADII.x;
    d.y = guideDir[g * 3 + 1] = (sim.rootLocal[g * 3 + 1]! - SCALP_CENTRE.y) / SCALP_RADII.y;
    d.z = guideDir[g * 3 + 2] = (sim.rootLocal[g * 3 + 2]! - SCALP_CENTRE.z) / SCALP_RADII.z;
    scalpPoint(d, p, n);
    // Two directions along the scalp at the guide's root: n x (an axis not along n), and n x that.
    const upright = Math.abs(n.y) < 0.9;
    let e1x = upright ? -n.z : 0, e1y = upright ? 0 : n.z, e1z = upright ? n.x : -n.y;
    const l = Math.hypot(e1x, e1y, e1z) || 1;
    e1x /= l;
    e1y /= l;
    e1z /= l;
    const e2x = n.y * e1z - n.z * e1y, e2y = n.z * e1x - n.x * e1z, e2z = n.x * e1y - n.y * e1x;
    const turn = random() * TAU;
    for (let j = 0; j < LOCKS_PER_GUIDE; j++) {
      const a = turn + ((j + (random() - 0.5) * 0.5) * TAU) / LOCKS_PER_GUIDE;
      const reach = 0.0085 * (0.8 + 0.4 * random());
      const k = g * LOCKS_PER_GUIDE + j;
      lockAt[k * 3] = (e1x * Math.cos(a) + e2x * Math.sin(a)) * reach;
      lockAt[k * 3 + 1] = (e1y * Math.cos(a) + e2y * Math.sin(a)) * reach;
      lockAt[k * 3 + 2] = (e1z * Math.cos(a) + e2z * Math.sin(a)) * reach;
      lockLength[k] = 0.82 + 0.18 * random();
      lockSeed[k] = random();
      lockKept[k] = random() < 0.14 ? 1 : 0;
    }
  }

  const out: StrandLayout = {
    count,
    guide: new Uint16Array(count),
    root: new Float32Array(count * 3),
    offset: new Float32Array(count * 3),
    lock: new Float32Array(count * 3),
    lockSeed: new Float32Array(count),
    length: new Float32Array(count),
    layer: new Float32Array(count),
    fly: new Uint8Array(count),
    keep: new Uint8Array(count),
    random: new Float32Array(count * 2),
  };
  for (let s = 0; s < count; s++) {
    // A random point of the cap, clear of the centre parting on top.
    for (;;) {
      const z = random() * 2 - 1, a = random() * TAU, r = Math.sqrt(1 - z * z);
      d.x = Math.cos(a) * r;
      d.y = z;
      d.z = Math.sin(a) * r;
      if (capRoot(distance, d, p) && !(Math.abs(p.x) < PARTING && d.y > PARTING_HEIGHT.clear && d.z < 0.35)) break;
    }
    let best = 0, bestDot = -2;
    for (let g = 0; g < G; g++) {
      const c = guideDir[g * 3]! * d.x + guideDir[g * 3 + 1]! * d.y + guideDir[g * 3 + 2]! * d.z;
      if (c > bestDot) {
        bestDot = c;
        best = g;
      }
    }
    const layer = random();
    const front = Math.max(-d.z, 0);
    // (Flyaways on the crown and round the back; at the front they stood off as a lit fan.)
    // (Not off the very top: there one looped out beside the parting like a loose wire.)
    const fly = random() < flyFraction && front < 0.1 && d.y < PARTING_HEIGHT.noFly ? 1 : 0;
    // Inner strands sit closer to the scalp (lifted along the scalp's own normal).
    scalpPoint(d, q, n);
    const lift = layer * 0.007 + 0.0005;
    const ox = p.x + n.x * lift - sim.rootLocal[best * 3]!;
    const oy = p.y + n.y * lift - sim.rootLocal[best * 3 + 1]!;
    const oz = p.z + n.z * lift - sim.rootLocal[best * 3 + 2]!;
    // Its lock: the nearest of its guide's three.
    let lock = best * LOCKS_PER_GUIDE, near = Infinity;
    for (let j = 0; j < LOCKS_PER_GUIDE; j++) {
      const k = best * LOCKS_PER_GUIDE + j;
      const dist = Math.hypot(ox - lockAt[k * 3]!, oy - lockAt[k * 3 + 1]!, oz - lockAt[k * 3 + 2]!);
      if (dist < near) {
        near = dist;
        lock = k;
      }
    }
    // Tips end near mid-back: roots low on the head grow shorter (fraction of the guide).
    const reach = (0.52 - 0.14 * (1 - d.y) - 0.1 * front) / (sim.segment[best]! * (P - 1));
    out.guide[s] = best;
    out.root.set([p.x, p.y, p.z], s * 3);
    out.offset.set([ox, oy, oz], s * 3);
    out.lock.set([lockAt[lock * 3]!, lockAt[lock * 3 + 1]!, lockAt[lock * 3 + 2]!], s * 3);
    out.lockSeed[s] = lockSeed[lock]!;
    out.length[s] = Math.min(fly ? 0.12 + 0.4 * random() : reach * lockLength[lock]! * (1 - 0.32 * random() ** 2.5), 1);
    out.layer[s] = layer;
    out.fly[s] = fly;
    out.keep[s] = (Math.abs(d.x) > 0.55 || front > 0.2) && lockKept[lock] ? 1 : 0;
    out.random.set([random(), random()], s * 2);
  }
  return out;
}

/** Locks drawn as ribbons round each guide (hair.ts). */
export const RIBBONS_PER_GUIDE = 5;

export interface LockLayout {
  count: number;
  /** The guide each lock follows. */
  guide: Uint16Array;
  /** Root on the cap relative to its guide's root, head-local (3 per lock). */
  offset: Float32Array;
  /** Fraction of its guide's length that it runs. */
  length: Float32Array;
  /** Width across the lock where it hangs, m. */
  width: Float32Array;
  /** 0 = under the others at the root, 1 = on top. */
  layer: Float32Array;
  /** 1 = stays visible from the rider's own eyes (whole locks by the cheeks). */
  keep: Uint8Array;
  /** Two random numbers per lock. */
  random: Float32Array;
}

/**
 * The hair's locks, each drawn as a ribbon a centimetre or two across that holds many strands:
 * `perGuide` set round each guide's root on the cap, every one cut to its own length (one in five
 * a shorter, layered lock), so the ends fall ragged and the mass parts into locks of differing
 * width instead of hanging as one curtain.
 */
export function layoutLocks(sim: Pick<HairSim, 'guides' | 'points' | 'rootLocal' | 'segment'>, perGuide = RIBBONS_PER_GUIDE, seed = 5527): LockLayout {
  const G = sim.guides, P = sim.points;
  const count = G * perGuide;
  const random = createRandom(seed);
  const distance = createCapDistance();
  const out: LockLayout = {
    count,
    guide: new Uint16Array(count),
    offset: new Float32Array(count * 3),
    length: new Float32Array(count),
    width: new Float32Array(count),
    layer: new Float32Array(count),
    keep: new Uint8Array(count),
    random: new Float32Array(count * 2),
  };
  const d = { x: 0, y: 0, z: 0 };
  const p = { x: 0, y: 0, z: 0 };
  const n = { x: 0, y: 0, z: 0 };
  const q = { x: 0, y: 0, z: 0 };
  for (let g = 0; g < G; g++) {
    const rx = sim.rootLocal[g * 3]!, ry = sim.rootLocal[g * 3 + 1]!, rz = sim.rootLocal[g * 3 + 2]!;
    d.x = (rx - SCALP_CENTRE.x) / SCALP_RADII.x;
    d.y = (ry - SCALP_CENTRE.y) / SCALP_RADII.y;
    d.z = (rz - SCALP_CENTRE.z) / SCALP_RADII.z;
    scalpPoint(d, p, n);
    const upright = Math.abs(n.y) < 0.9;
    let e1x = upright ? -n.z : 0, e1y = upright ? 0 : n.z, e1z = upright ? n.x : -n.y;
    const l = Math.hypot(e1x, e1y, e1z) || 1;
    e1x /= l;
    e1y /= l;
    e1z /= l;
    const e2x = n.y * e1z - n.z * e1y, e2y = n.z * e1x - n.x * e1z, e2z = n.x * e1y - n.y * e1x;
    const turn = random() * TAU;
    for (let j = 0; j < perGuide; j++) {
      const k = g * perGuide + j;
      const a = turn + ((j + (random() - 0.5) * 0.6) * TAU) / perGuide;
      const reach = 0.012 * Math.sqrt(random());
      let cx = rx + (e1x * Math.cos(a) + e2x * Math.sin(a)) * reach;
      const cy = ry + (e1y * Math.cos(a) + e2y * Math.sin(a)) * reach;
      const cz = rz + (e1z * Math.cos(a) + e2z * Math.sin(a)) * reach;
      // A lock stays on its guide's side of the parting: rooted across it, it crossed over the top.
      if (ry - SCALP_CENTRE.y > PARTING_HEIGHT.ownSide * SCALP_RADII.y && cx * rx < 0) cx = -cx;
      // Onto the cap along the ray from the scalp's centre (the guide's own root where that misses).
      let dx = (cx - SCALP_CENTRE.x) / SCALP_RADII.x, dy = (cy - SCALP_CENTRE.y) / SCALP_RADII.y, dz = (cz - SCALP_CENTRE.z) / SCALP_RADII.z;
      const dl = Math.hypot(dx, dy, dz) || 1;
      d.x = dx /= dl;
      d.y = dy /= dl;
      d.z = dz /= dl;
      const on = capRoot(distance, d, q);
      scalpPoint(d, p, n);
      // Each of a guide's locks on its own level, so none share a depth.
      const layer = (j + 0.2 + 0.6 * random()) / perGuide;
      const lift = 0.0008 + layer * 0.004;
      out.guide[k] = g;
      out.offset[k * 3] = (on ? q.x : cx) + n.x * lift - rx;
      out.offset[k * 3 + 1] = (on ? q.y : cy) + n.y * lift - ry;
      out.offset[k * 3 + 2] = (on ? q.z : cz) + n.z * lift - rz;
      // Tips near mid-back, shorter from roots low on the head; one lock in five a layered, shorter one.
      const front = Math.max(-dz, 0);
      // (Longest down the middle of the back, so the ends fall in a soft U, not a straight cut.)
      const full = ((0.53 - 0.14 * (1 - dy) - 0.1 * front) * (1 - 0.14 * Math.abs(dx))) / (sim.segment[g]! * (P - 1));
      const cut = random() < 0.25 ? 0.45 + 0.35 * random() : 0.72 + 0.28 * random();
      out.length[k] = Math.min(full * cut, 1);
      out.width[k] = 0.008 + 0.009 * random();
      out.layer[k] = layer;
      out.keep[k] = (Math.abs(dx) > 0.55 || front > 0.2) && random() < 0.18 ? 1 : 0;
      out.random[k * 2] = random();
      out.random[k * 2 + 1] = random();
    }
  }
  return out;
}
