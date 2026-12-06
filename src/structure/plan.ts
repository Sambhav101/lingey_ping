/**
 * Where the swing frame's pieces go: four crooked, tapering, noded bamboo poles in two crossed
 * pairs, the crossbar resting in the upper V of each pair, and the convex loops a lashing cord
 * takes round touching cylinders. Pure geometry (Vector3 maths only), unit-tested.
 *
 * World frame (src/core/layout.ts): +y up, the swing moves in y-z, the crossbar runs along x at
 * PIVOT_HEIGHT.
 */
import * as THREE from 'three/webgpu';
import { CROSSBAR_HALF, PIVOT_HEIGHT, POLE_FOOT_X, POLE_FOOT_Y, POLE_FOOT_Z } from '../core/layout';
import { createRandom, noise3 } from '../core/random';

export const BAR_RADIUS = 0.068;
/** The crossbar overhangs each crossing by this much. */
export const BAR_OVERHANG = 0.5;
export const POLE_FOOT_RADIUS = 0.06;
/** The two poles of a pair pass each other this far apart in x at the crossing (centre to centre). */
const PASS_GAP = 0.105;

/** One bamboo culm: a crooked centreline, its nodes and its taper. */
export interface Culm {
  /** Total length along the centreline, metres. */
  length: number;
  /** Distance from the foot at which it passes through its crossing. */
  crossingAt: number;
  /** Distances of the nodes from the foot, metres, increasing. */
  nodes: number[];
  /** Radius at distance s from the foot (before node rings). */
  radiusAt(s: number): number;
  /** Centreline point at distance s from the foot. */
  pointAt(s: number, out: THREE.Vector3): THREE.Vector3;
  /** Straight-line direction from foot to tip, unit. */
  axis: THREE.Vector3;
  /** Randoms for weathering, 0..1. */
  tone: number;
}

export interface CulmOptions {
  seed: number;
  foot: THREE.Vector3;
  /** A point the culm must pass through exactly (the crossing), and how far past it to run. */
  through: THREE.Vector3;
  overrun: number;
  footRadius: number;
  /** Fraction of the foot radius left at the tip. */
  tipFraction: number;
  /** Internode length range, metres. */
  internode: [number, number];
  /** Kink per node, radians (standard size). */
  kink: number;
  /** How much the free top bows over under its own weight past the crossing, 1/m (0 = none). */
  tipBow?: number;
}

export function createCulm(o: CulmOptions): Culm {
  const random = createRandom(o.seed);
  const axis = o.through.clone().sub(o.foot);
  const toThrough = axis.length();
  axis.normalize();
  const length = toThrough + o.overrun;

  const nodes: number[] = [];
  // The foot is buried a little, so the first visible node is part way along an internode.
  let s = -random() * o.internode[0];
  while (s < length) {
    const along = Math.max(s, 0) / length;
    // Internodes are shorter at the base of a culm.
    const span = o.internode[0] + (o.internode[1] - o.internode[0]) * (0.45 + 0.55 * along) * (0.7 + 0.3 * random());
    s += span;
    if (s < length - 0.05) nodes.push(s);
  }

  // Lateral deviation: a random kink at each node (integrated twice), then corrected so the culm
  // still starts at the foot and passes exactly through `through`.
  const side = new THREE.Vector3(Math.abs(axis.y) < 0.9 ? 0 : 1, Math.abs(axis.y) < 0.9 ? 1 : 0, 0);
  const u = new THREE.Vector3().crossVectors(axis, side).normalize();
  const v = new THREE.Vector3().crossVectors(axis, u).normalize();
  const knots = [0, ...nodes, length];
  const du: number[] = [0];
  const dv: number[] = [0];
  let su = 0;
  let sv = 0;
  // Bamboo bows a little overall too (sun-seeking growth), plus node kinks.
  let au = (random() - 0.5) * 0.008;
  let av = (random() - 0.5) * 0.008;
  for (let i = 1; i < knots.length; i++) {
    const span = knots[i]! - knots[i - 1]!;
    su += au * span;
    sv += av * span;
    du.push(su);
    dv.push(sv);
    au += (random() - 0.5) * 2 * o.kink;
    av += (random() - 0.5) * 2 * o.kink;
  }
  const lateral = (k: number[], at: number): number => {
    for (let i = 1; i < knots.length; i++) {
      if (at <= knots[i]!) {
        const f = (at - knots[i - 1]!) / Math.max(knots[i]! - knots[i - 1]!, 1e-6);
        return k[i - 1]! + (k[i]! - k[i - 1]!) * f;
      }
    }
    return k[k.length - 1]!;
  };
  const fixU = lateral(du, toThrough) / toThrough;
  const fixV = lateral(dv, toThrough) / toThrough;
  const seed = o.seed * 0.137;
  // Past the crossing nothing holds the culm: it bows over toward the ground, more the thinner it gets.
  const down = new THREE.Vector3(0, -1, 0).addScaledVector(axis, axis.y);
  if (down.lengthSq() > 1e-8) down.normalize();
  const bow = o.tipBow ?? 0;

  return {
    length,
    crossingAt: toThrough,
    nodes,
    axis,
    tone: random(),
    radiusAt(at) {
      const f = Math.min(Math.max(at / length, 0), 1);
      // Slow taper over most of the culm, then quicker toward the tip.
      const taper = 1 - (1 - o.tipFraction) * Math.pow(f, 1.7);
      return o.footRadius * taper * (1 + 0.025 * noise3(at * 0.6, seed));
    },
    pointAt(at, out) {
      const a = Math.min(Math.max(at, 0), length);
      const lu = lateral(du, a) - fixU * a;
      const lv = lateral(dv, a) - fixV * a;
      const free = Math.max(a - toThrough, 0);
      return out
        .copy(o.foot)
        .addScaledVector(axis, a - 0.5 * bow * bow * free * free * free)
        .addScaledVector(u, lu)
        .addScaledVector(v, lv)
        .addScaledVector(down, bow * free * free);
    },
  };
}

/**
 * Raised node ring and the slight swelling above it, as a multiplier on the radius, for a point
 * `d` metres from the nearest node (positive = above it).
 */
export function nodeSwelling(d: number): number {
  // (At 5.5% the ring was a painted line on a pipe: a living culm's node stands proud as a ridge
  // you can feel, with the sheath's scar a little below it and the wall swelling just above.)
  const ring = Math.exp(-(d * d) / (2 * 0.0045 * 0.0045));
  const scar = Math.exp(-((d + 0.011) * (d + 0.011)) / (2 * 0.003 * 0.003));
  const above = d > 0 ? Math.exp(-d / 0.035) * 0.034 : Math.exp(d / 0.012) * -0.016;
  return 1 + 0.085 * ring + 0.03 * scar + above;
}

/** Distance from s to the nearest node, signed (positive = s is above the node). */
export function nearestNode(nodes: readonly number[], s: number): number {
  let best = Infinity;
  for (const n of nodes) if (Math.abs(s - n) < Math.abs(best)) best = s - n;
  return best;
}

/**
 * Distances along a culm at which to put rings of vertices: dense round each node so the ring
 * reads, sparse between where the silhouette is straight.
 */
export function culmStations(culm: Culm, between = 2): number[] {
  const out: number[] = [0];
  const marks = [-0.03, -0.012, -0.005, 0, 0.005, 0.012, 0.035];
  const all = [0, ...culm.nodes, culm.length];
  for (let i = 1; i < all.length; i++) {
    const a = all[i - 1]!;
    const b = all[i]!;
    for (let k = 1; k <= between; k++) out.push(a + ((b - a) * k) / (between + 1));
    if (i < all.length - 1) for (const m of marks) out.push(b + m);
  }
  out.push(culm.length);
  return [...new Set(out.map((x) => Math.round(Math.min(Math.max(x, 0), culm.length) * 1e5) / 1e5))].sort(
    (x, y) => x - y,
  );
}

/** The crossing of one pair: where the two poles pass and the crossbar sits above them. */
export interface Pair {
  side: -1 | 1;
  /** Where the two pole axes pass each other (mid-point between them). */
  crossing: THREE.Vector3;
  poles: [Culm, Culm];
}

/** Distance between two infinite lines (point + unit direction). */
export function lineDistance(p1: THREE.Vector3, d1: THREE.Vector3, p2: THREE.Vector3, d2: THREE.Vector3): number {
  const n = new THREE.Vector3().crossVectors(d1, d2);
  const len = n.length();
  const w = p2.clone().sub(p1);
  if (len < 1e-9) return w.sub(d1.clone().multiplyScalar(w.dot(d1))).length();
  return Math.abs(w.dot(n)) / len;
}

/**
 * Build both pairs. The crossing is dropped below the crossbar just far enough that the bar rests
 * on both poles of the pair (axis distance = bar radius + pole radius).
 */
export function planFrame(seed = 11): Pair[] {
  const pairs: Pair[] = [];
  for (const side of [-1, 1] as const) {
    const make = (drop: number): [Culm, Culm] =>
      ([-1, 1] as const).map((end, i) => {
        // Sunk 0.38 m into its footing; all four stand in the one level hilltop (end -1 is the pair ahead).
        const foot = new THREE.Vector3(side * POLE_FOOT_X, POLE_FOOT_Y - 0.38, end * POLE_FOOT_Z);
        const through = new THREE.Vector3(side * CROSSBAR_HALF + end * side * PASS_GAP * 0.5, PIVOT_HEIGHT - drop, 0);
        return createCulm({
          seed: seed * 131 + (side + 1) * 7 + i * 3,
          foot,
          through,
          // The tops are left on: two to four metres of thinning, bowing culm above the crossbar.
          overrun: 2.5 + 1.6 * createRandom(seed + side * 5 + i)(),
          tipBow: 0.03 + 0.03 * createRandom(seed * 7 + side * 3 + i)(),
          footRadius: POLE_FOOT_RADIUS * (0.95 + 0.1 * createRandom(seed * 3 + i + side)()),
          tipFraction: 0.2,
          internode: [0.26, 0.44],
          kink: 0.016,
        });
      }) as [Culm, Culm];
    // Bisection on the drop: the bar must clear both poles by exactly their radii.
    let lo = 0.05;
    let hi = 0.8;
    const barPoint = new THREE.Vector3(0, PIVOT_HEIGHT, 0);
    const barDir = new THREE.Vector3(1, 0, 0);
    for (let iter = 0; iter < 40; iter++) {
      const mid = (lo + hi) / 2;
      const poles = make(mid);
      // Straight foot-to-crossing line as the estimate (the kinks are millimetres there).
      const clear = poles.every((pole) => {
        const foot = pole.pointAt(0, new THREE.Vector3());
        const r = pole.radiusAt(pole.crossingAt);
        return lineDistance(foot, pole.axis, barPoint, barDir) >= BAR_RADIUS + r + 0.004;
      });
      if (clear) hi = mid;
      else lo = mid;
    }
    pairs.push({
      side,
      crossing: new THREE.Vector3(side * CROSSBAR_HALF, PIVOT_HEIGHT - hi, 0),
      poles: make(hi),
    });
  }
  return pairs;
}

/** The crossbar: a thick culm lying along x, straight where the ropes hang from it. */
export function planBar(seed = 5): Culm {
  const half = CROSSBAR_HALF + BAR_OVERHANG;
  return createCulm({
    seed,
    foot: new THREE.Vector3(-half, PIVOT_HEIGHT, 0),
    through: new THREE.Vector3(half, PIVOT_HEIGHT, 0),
    overrun: 0,
    footRadius: BAR_RADIUS * 1.04,
    tipFraction: 0.86,
    internode: [0.3, 0.42],
    kink: 0.002,
  });
}

/** A cylinder seen by a lashing: a point on its axis, unit axis and radius. */
export interface Cylinder {
  point: THREE.Vector3;
  axis: THREE.Vector3;
  radius: number;
}

/**
 * The loop a tight cord takes round several cylinders, in the plane through `origin` with normal
 * `normal`: the convex hull of their cross-section ellipses, pushed out by `cord` (the cord's
 * radius). Writes `count` points, evenly spread by outward-normal angle. Cylinders nearly parallel
 * to the plane are skipped.
 */
export function lashingLoop(
  cylinders: readonly Cylinder[],
  origin: THREE.Vector3,
  normal: THREE.Vector3,
  cord: number,
  count: number,
): THREE.Vector3[] {
  const n = normal.clone().normalize();
  const e1 = new THREE.Vector3(Math.abs(n.x) < 0.9 ? 1 : 0, Math.abs(n.x) < 0.9 ? 0 : 1, 0);
  e1.addScaledVector(n, -e1.dot(n)).normalize();
  const e2 = new THREE.Vector3().crossVectors(n, e1);
  const sections = cylinders
    .filter((c) => Math.abs(c.axis.dot(n)) > 0.25)
    .map((c) => {
      // Axis meets plane.
      const t = origin.clone().sub(c.point).dot(n) / c.axis.dot(n);
      const centre = c.point.clone().addScaledVector(c.axis, t);
      // Square to the plane the section is a circle and n x axis vanishes: any in-plane pair will do.
      const minor = new THREE.Vector3().crossVectors(n, c.axis);
      if (minor.lengthSq() < 1e-10) minor.copy(e1);
      minor.normalize();
      const major = new THREE.Vector3().crossVectors(n, minor).normalize();
      minor.multiplyScalar(c.radius);
      major.multiplyScalar(c.radius / Math.abs(c.axis.dot(n)));
      return { centre, minor, major };
    });
  const out: THREE.Vector3[] = [];
  const d = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    const angle = (i / count) * Math.PI * 2;
    d.copy(e1).multiplyScalar(Math.cos(angle)).addScaledVector(e2, Math.sin(angle));
    let best = -Infinity;
    const point = new THREE.Vector3();
    for (const s of sections) {
      const a = s.major.dot(d);
      const b = s.minor.dot(d);
      const h = Math.hypot(a, b);
      const support = s.centre.dot(d) + h;
      if (support > best) {
        best = support;
        point
          .copy(s.centre)
          .addScaledVector(s.major, a / Math.max(h, 1e-9))
          .addScaledVector(s.minor, b / Math.max(h, 1e-9));
      }
    }
    out.push(point.addScaledVector(d, cord));
  }
  return out;
}
