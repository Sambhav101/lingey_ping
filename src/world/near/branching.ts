/**
 * Plant skeletons as plain numbers: a broadleaf tree (trunk splitting into limbs and twigs, leaf
 * clusters at the twig ends) and a bamboo clump (arching culms with feathery leaf sprays). Every
 * plant comes from its own seed, so no two are alike. Pure, unit tested.
 */
import { createRandom, type Random } from '../../core/random';

export type V3 = [number, number, number];

export interface Branch {
  /** Start, control and end points of a quadratic curve. */
  a: V3;
  b: V3;
  c: V3;
  r0: number;
  r1: number;
  depth: number;
}

export interface Leaf {
  /** Centre of the leaf. */
  p: V3;
  /** Unit direction the leaf blade points (base to tip). */
  along: V3;
  /** Unit normal of the leaf's face. */
  face: V3;
  length: number;
  width: number;
  /** 0 (deep in the crown, shaded) .. 1 (outer sunlit shell). */
  exposure: number;
  tone: number;
}

export interface Skeleton {
  branches: Branch[];
  leaves: Leaf[];
  /** Crown centre and radius, for shading. */
  crown: V3;
  crownRadius: number;
}

const add = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const randomUnit = (random: Random): V3 => {
  const z = random() * 2 - 1;
  const t = random() * Math.PI * 2;
  const s = Math.sqrt(1 - z * z);
  return [s * Math.cos(t), z, s * Math.sin(t)];
};

/** Point on a branch's curve at t. */
export function along(b: Branch, t: number): V3 {
  const u = 1 - t;
  return [
    u * u * b.a[0] + 2 * u * t * b.b[0] + t * t * b.c[0],
    u * u * b.a[1] + 2 * u * t * b.b[1] + t * t * b.c[1],
    u * u * b.a[2] + 2 * u * t * b.b[2] + t * t * b.c[2],
  ];
}

/** The hand-built near trees' leaves: more and larger than the defaults, so their crowns close up instead of showing sky through. */
export const NEAR_LEAVES = { density: 1.35, size: 1.3 } as const;

/** Broadleaf tree of `height` m standing at the origin. `density` scales the leaf count, `leafSize` their size. */
export function growTree(seed: number, height: number, density = 1, leafSize = 1): Skeleton {
  const random = createRandom(seed);
  const branches: Branch[] = [];
  const tips: { p: V3; dir: V3; depth: number }[] = [];
  // The crown fills an oval envelope, widest about half way up, rounded top and bottom. The trunk
  // carries on up through it as a leader and limbs leave it all the way up (the lowest the longest and
  // flattest, the highest short and steep), so the whole is a round tree and not a fan from one point.
  const trunkTop = height * (0.26 + random() * 0.06);
  const crownTop = height * (0.95 + random() * 0.03);
  const crownBottom = trunkTop * 0.9;
  const crownHalfHeight = (crownTop - crownBottom) / 2;
  const crownRadius = height * (0.3 + random() * 0.08);
  const lean: V3 = norm([(random() - 0.5) * 0.22, 1, (random() - 0.5) * 0.22]);
  const trunkRadius = height * 0.022;
  const leaderLength = (crownTop * 0.9) / lean[1];
  const sway = randomUnit(random);
  const leader: Branch = {
    a: [0, 0, 0],
    b: [lean[0] * leaderLength * 0.5 + sway[0] * leaderLength * 0.05, lean[1] * leaderLength * 0.5, lean[2] * leaderLength * 0.5 + sway[2] * leaderLength * 0.05],
    c: [lean[0] * leaderLength, lean[1] * leaderLength, lean[2] * leaderLength],
    r0: trunkRadius,
    r1: trunkRadius * 0.3,
    depth: 0,
  };
  branches.push(leader);
  const crownY = (crownTop + crownBottom) / 2;
  const crownAt = along(leader, Math.min(1, crownY / leader.c[1]));
  const crown: V3 = [crownAt[0], crownY, crownAt[2]];
  /** How far `p` is out in the envelope: 1 on its surface. */
  const inside = (p: V3): number => Math.hypot((p[0] - crown[0]) / crownRadius, (p[1] - crown[1]) / crownHalfHeight, (p[2] - crown[2]) / crownRadius);

  function grow(start: V3, dir: V3, length: number, radius: number, depth: number): void {
    const bendDir = norm(add(randomUnit(random), [0, depth > 1 ? -0.15 : 0.3, 0]));
    const mid = add(add(start, dir, length * 0.5), bendDir, length * 0.12);
    // Limbs turn up toward the light; outer twigs hold level.
    const endDir = norm(add(dir, [0, depth < 2 ? 0.25 : depth < 4 ? 0.1 : -0.1, 0]));
    const end = add(mid, endDir, length * 0.5);
    const r1 = radius * 0.55;
    const self: Branch = { a: start, b: mid, c: end, r0: radius, r1, depth };
    branches.push(self);
    // Clusters all along the outer branches, one per tuft-width, so neighbouring tufts overlap into one
    // leafy bough instead of standing alone on a twig too thin to see.
    if (depth >= 1) {
      const count = Math.max(1, Math.round(length / (height * 0.04)));
      for (let k = 0; k < count; k++) tips.push({ p: along(self, (k + 0.5) / count), dir: endDir, depth });
    }
    // Leafy shoots along the limbs too, so the crown is not hollow.
    if (depth >= 1) tips.push({ p: along(self, 0.6), dir: endDir, depth });
    // A twig ends at the last order, or where it reaches the envelope's surface.
    if (depth >= 4 || inside(end) > 1.05) {
      tips.push({ p: end, dir: endDir, depth });
      return;
    }
    const children = depth === 3 ? 2 : 2 + Math.floor(random() * 2);
    const spin = random() * Math.PI * 2;
    for (let k = 0; k < children; k++) {
      const angle = spin + (k / children) * Math.PI * 2 + (random() - 0.5) * 0.8;
      const spread = 0.7 + random() * 0.35;
      const side: V3 = [Math.cos(angle), 0, Math.sin(angle)];
      const from = along(self, 0.55 + random() * 0.45);
      // Children fan out and, the further out the crown they start, bend back toward its middle: the
      // boughs fill the oval and stop at its edge.
      const toCentre = norm(add(crown, from, -1));
      const child = norm(add(add(add(endDir, side, Math.tan(spread)), toCentre, 0.5 * Math.max(0, inside(from) - 0.45)), [0, 0.1, 0]));
      grow(from, child, length * 0.7 * (0.8 + random() * 0.4), r1 * 0.8, depth + 1);
    }
  }
  // The primary limbs spiral up the leader.
  const limbs = 8 + Math.floor(random() * 3);
  const spiral = random() * Math.PI * 2;
  const lowest = Math.min(0.5, crownBottom / leader.c[1]);
  for (let k = 0; k < limbs; k++) {
    const f = (k + 0.5 + (random() - 0.5) * 0.4) / limbs;
    const t = lowest + (0.94 - lowest) * f;
    const from = along(leader, t);
    const u = Math.min(1, Math.max(0, (from[1] - crownBottom) / (crownTop - crownBottom)));
    const az = spiral + k * 2.39996;
    const up = 0.3 + 1.1 * u * u;
    const dir = norm([Math.cos(az), up, Math.sin(az)]);
    const across = crownRadius * Math.sqrt(Math.max(0.06, 1 - ((from[1] - crownY) / crownHalfHeight) ** 2));
    let length = (across * (0.95 + random() * 0.25)) / Math.max(0.45, Math.hypot(dir[0], dir[2]));
    // No limb reaches past the envelope.
    for (let i = 0; i < 8 && inside(add(from, dir, length)) > 1; i++) length *= 0.9;
    grow(from, dir, length, (leader.r0 + (leader.r1 - leader.r0) * t) * 0.62, 1);
  }

  // The crown: a lobed envelope round the limbs, filled with leaves thickest toward its shell,
  // so it reads as one mass with bays and bulges rather than separate balls.
  const lobeSeed = random() * 100;
  const lobes = (d: V3): number =>
    1 + 0.22 * Math.sin(d[0] * 3.1 + lobeSeed) * Math.cos(d[2] * 2.7 - lobeSeed) + 0.14 * Math.sin(d[1] * 4.3 + d[0] * 2.2 + lobeSeed * 1.7);
  const leaves: Leaf[] = [];
  const total = Math.round(height * height * 170 * density);
  // Leaves gather in masses round the limb and twig ends, so the crown is a heap of separate
  // boughs with sky and shadow between them, held inside the lobed envelope.
  const clump = height * 0.085;
  for (let n = 0; n < total; n++) {
    const tip = tips[Math.floor(random() * tips.length)]!;
    const d = randomUnit(random);
    const spread = clump * (tip.depth >= 4 ? 0.7 : 0.6) * Math.cbrt(random()) * (0.75 + 0.5 * random());
    // Leaves hang round and below their twig; little of the tuft rises above it into empty air.
    const rise = d[1] > 0 ? 0.3 : 0.7;
    const p: V3 = [tip.p[0] + d[0] * spread * 1.25, tip.p[1] + d[1] * spread * rise - clump * 0.1, tip.p[2] + d[2] * spread * 1.25];
    // How far out in the whole crown this leaf sits: outer leaves catch the light.
    const out: V3 = [(p[0] - crown[0]) / crownRadius, (p[1] - crown[1]) / crownHalfHeight, (p[2] - crown[2]) / crownRadius];
    const shell = Math.min(Math.hypot(out[0], out[1], out[2]) / lobes(norm(out)), 1.2);
    const face = norm(add(add(d, norm(out), 0.6), randomUnit(random), 0.9));
    const along = norm(cross(face, norm(add(randomUnit(random), [0, -0.6, 0]))));
    leaves.push({
      p,
      along,
      face,
      length: (0.13 + random() * 0.09) * leafSize,
      width: (0.065 + random() * 0.045) * leafSize,
      exposure: Math.min(1, Math.max(0, (shell - 0.35) / 0.6)) * (0.55 + 0.45 * Math.min(1, Math.max(0, out[1] * 0.6 + 0.55))),
      tone: random(),
    });
  }
  return { branches, leaves, crown, crownRadius };
}

/** Bamboo clump of culms up to `height` m, standing at the origin. */
export function growBamboo(seed: number, height: number): Skeleton {
  const random = createRandom(seed);
  const branches: Branch[] = [];
  const leaves: Leaf[] = [];
  const culms = 22 + Math.floor(random() * 14);
  for (let k = 0; k < culms; k++) {
    const a = random() * Math.PI * 2;
    const rr = Math.sqrt(random()) * 0.9;
    const base: V3 = [Math.cos(a) * rr, 0, Math.sin(a) * rr];
    const h = height * (0.55 + random() * 0.45);
    // Arching outward from the clump, heavier tops bowing further.
    const outward: V3 = norm([Math.cos(a) + (random() - 0.5) * 0.6, 0, Math.sin(a) + (random() - 0.5) * 0.6]);
    const arch = 0.18 + random() * 0.32;
    const b = add(add(base, [0, h * 0.55, 0]), outward, h * arch * 0.25);
    const c = add(add(base, [0, h * (0.95 - arch * 0.45), 0]), outward, h * arch);
    const r0 = 0.03 + random() * 0.018;
    const culm: Branch = { a: base, b, c, r0, r1: r0 * 0.35, depth: 0 };
    branches.push(culm);
    // Feathery sprays of narrow leaves hanging from the upper half.
    const sprays = 30 + Math.floor(random() * 16);
    for (let s = 0; s < sprays; s++) {
      const t = 0.3 + random() * 0.7;
      const p0 = along(culm, t);
      const sideA = random() * Math.PI * 2;
      const side: V3 = [Math.cos(sideA), -0.1, Math.sin(sideA)];
      const sprayLength = 0.4 + random() * 0.5;
      const count = 10 + Math.floor(random() * 8);
      for (let n = 0; n < count; n++) {
        const u = n / count;
        const p = add(add(p0, side, u * sprayLength), [0, -u * u * 0.25, 0]);
        const droop = norm(add(add(side, [0, -0.9 - random() * 0.6, 0]), randomUnit(random), 0.45));
        const face = norm(cross(droop, norm(add(randomUnit(random), [0, 0.8, 0]))));
        leaves.push({
          p: add(p, droop, 0.09),
          along: droop,
          face,
          length: 0.2 + random() * 0.1,
          width: 0.026 + random() * 0.014,
          exposure: 0.45 + 0.55 * t,
          tone: random(),
        });
      }
    }
  }
  return { branches, leaves, crown: [0, height * 0.6, 0], crownRadius: height * 0.5 };
}
