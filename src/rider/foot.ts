/**
 * The right foot, bare, as distance primitives in the bind pose (the left is its mirror image),
 * and what it wears: a chappal (a shaped, layered sole and a padded V strap from a toe post) and
 * a fine chain anklet with small bells, as an ordinary mesh. Pure; no three.js.
 *
 * Foot frame (skeleton.ts): origin at the ankle joint, +y to the toes, +z up through the instep,
 * +x outward (the big toe is at -x). The sole of the foot is the plane z = SOLE_Z; the footbed's
 * top is that plane, so the foot stands on it with no gap.
 *
 * The strap is draped, not placed: along its line the foot's top is sampled from the distance
 * field and the strap takes the upper convex hull of that profile (a taut band lies on skin where
 * the foot is convex and bridges straight to its anchor where it is not), settling most of the way
 * into the dips beyond its first touch; each edge has its own line, so the band twists to lie flat. The anklet is the convex hull of the ankle's
 * section in a slightly tilted plane: a snug chain resting on the ankle bones, the instep and the
 * heel cord.
 */
import type { Vec3 } from '../sim/pose';
import { at, axes, cone, ell } from './body';
import { displaceAlongNormals } from './build';
import { boneSpace } from './hand';
import { box, createEvaluator, ellipsoid, type MeshData, type Prim, type Shape } from './sdf';
import { BIG_TOE_BUILD, TOE_BUILD, digit, type Nail, type SkinJoint, type SkinModel, type V3 } from './skin';
import { BONE, type BoneFrame } from './skeleton';

/** Foot-frame height of the sole of the foot and the top of the footbed, m. */
export const SOLE_Z = -0.073;
/**
 * Strap: half width over the foot, at the toe post and where it enters the sole, thickness, how far
 * it beds into the skin (m); `slack` = how much of a taut strap's bridge over a dip it keeps, for
 * dips up to `dip` deep (m), `lift` = how far it stands off the toes where it meets the post (m).
 */
export const STRAP = { halfWidth: 0.0062, halfWidthPost: 0.0031, plug: 0.0024, thickness: 0.0026, bed: 0.0005, slack: 0.4, dip: 0.0045, lift: 0.0017 } as const;
/** Chain radius of the anklet, m. */
export const CHAIN_RADIUS = 0.0009;
/** Sole thickness under the toes and under the heel, m. */
const SOLE_THICK: readonly [number, number] = [0.01, 0.0135];

interface Toe {
  pts: V3[];
  radii: number[];
  wide: number[];
  /** Nail half length and half width, m. */
  nail: [number, number];
}

/** Where each toe's nail is centred along its last phalanx (0 the joint, 1 the tip). */
const NAIL_AT = 0.72;
// Big toe first. The second toe is nearly as long as the big one; the rest step back and curl
// down a little, each with a raised middle knuckle. Each toe tapers from its knuckle to a rounded
// tip, the lesser toes narrower one after another and leaning in toward the big toe at their tips;
// the nails are broad (about two thirds of the toe's width) and reach far toward the tip.
const TOES: Toe[] = [
  { pts: [[-0.0305, 0.118, -0.0605], [-0.0302, 0.149, -0.0624], [-0.0294, 0.1715, -0.064]], radii: [0.0098, 0.0092, 0.0072], wide: [0.0022, 0.0025, 0.0019], nail: [0.0078, 0.0068] },
  { pts: [[-0.0096, 0.124, -0.0626], [-0.0094, 0.1423, -0.0622], [-0.0093, 0.1538, -0.0655], [-0.0094, 0.1647, -0.0681]], radii: [0.0076, 0.007, 0.0061, 0.0052], wide: [0.001, 0.0011, 0.0009, 0.0007], nail: [0.0052, 0.0045] },
  { pts: [[0.006, 0.121, -0.0628], [0.0064, 0.1375, -0.061], [0.0066, 0.1478, -0.0658], [0.0066, 0.1561, -0.0682]], radii: [0.0071, 0.0067, 0.0057, 0.0049], wide: [0.001, 0.001, 0.0009, 0.0007], nail: [0.0047, 0.0041] },
  { pts: [[0.0202, 0.1145, -0.064], [0.0208, 0.1289, -0.0626], [0.0208, 0.1378, -0.0666], [0.0206, 0.1456, -0.0686]], radii: [0.0067, 0.0062, 0.0054, 0.0046], wide: [0.0009, 0.0009, 0.0008, 0.0006], nail: [0.0041, 0.0037] },
  { pts: [[0.033, 0.1045, -0.0652], [0.0338, 0.1171, -0.064], [0.0336, 0.1248, -0.067], [0.0331, 0.1312, -0.0688]], radii: [0.0062, 0.0056, 0.0049, 0.0043], wide: [0.0008, 0.0008, 0.0007, 0.0005], nail: [0.0036, 0.0031] },
];
const UP = (): V3 => [0, 0, 1];
/** Where each toe leaves the foot (x, y in the foot frame), big toe first: its cord on the instep runs here. */
export const TOE_ROOTS: readonly (readonly [number, number])[] = TOES.map((toe) => [toe.pts[0]![0], toe.pts[0]![1]]);

/**
 * The bare right foot with the ankle and the end of the shin (under the suruwal's hem): heel and
 * heel cord, ankle bones (the inner one higher and further forward), a high instep running to the
 * big toe, a raised inner arch, the ball of the foot, five toes with nails.
 */
export function buildFoot(fr: BoneFrame[]): SkinModel {
  const D = fr[BONE.foot]!;
  const N = fr[BONE.shin]!;
  const space = boneSpace(D);
  const f = { bone: BONE.foot, blend: 0.04, k: 0.012 };
  const n = { bone: BONE.shin, blend: 0.05, k: 0.014 };
  const prims: Prim[] = [
    // Shin end, slim above the ankle bones; the bones; the soft back of the leg narrowing to the
    // heel cord, which stands behind the ankle with a hollow either side (the shin's -z is its
    // back). Up inside the suruwal the cord is kept within 33 mm of the bone, shallower than a
    // real leg, so the leg of the trouser covers it; lower, it flares out to the heel.
    // (Blended tightly: 14-16 mm blends filled the hollows round the cord and swelled the ankle
    // and heel into one soft ball.)
    cone(N, [0, 0.3, 0], N, [0, 0.405, 0.001], 0.0296, 0.0256, { ...n, k: 0.01 }),
    // (Blended into the ankle: standing free of it they showed as balls stuck on once the wide
    // hems left the ankle bare.)
    ell(N, [0.0245, 0.4145, -0.0055], [0.009, 0.0145, 0.0106], { ...n, k: 0.006 }),
    ell(N, [-0.0242, 0.4055, 0.0035], [0.0094, 0.0148, 0.0114], { ...n, k: 0.006 }),
    cone(N, [0, 0.3, -0.006], N, [0, 0.41, -0.0142], 0.025, 0.0134, { ...n, k: 0.01 }),
    cone(N, [0, 0.31, -0.017], N, [0, 0.402, -0.0248], 0.0085, 0.0074, { ...n, k: 0.006 }),
    cone(N, [0, 0.402, -0.0248], D, [0.001, -0.046, -0.036], 0.0074, 0.0076, { ...n, k: 0.006 }),
    // Ankle block, the heel bone (an egg pointing back and down) and its pad, the instep's ridge,
    // the outer and inner midfoot.
    ell(D, [0, 0.004, -0.015], [0.0226, 0.03, 0.0232], { ...f, k: 0.009 }),
    ell(D, [0.001, -0.0245, -0.047], [0.0246, 0.0308, 0.0266], { ...f, k: 0.008 }),
    ell(D, [0.001, -0.018, -0.063], [0.0272, 0.0315, 0.012], { ...f, k: 0.009 }),
    cone(D, [-0.004, 0.012, -0.02], D, [-0.012, 0.096, -0.0495], 0.0275, 0.0195, f),
    ell(D, [0.0118, 0.058, -0.056], [0.0235, 0.068, 0.0165], f),
    ell(D, [-0.0125, 0.062, -0.046], [0.0175, 0.062, 0.017], f),
    // The tendon to the big toe, standing on the instep (tibialis anterior and the long extensor).
    cone(D, [-0.006, 0.018, -0.008], D, [-0.027, 0.104, -0.0505], 0.0026, 0.002, { ...f, k: 0.004 }),
    // The ball of the foot, higher at the big toe's joint than at the little toe's.
    ell(D, [-0.002, 0.099, -0.0605], [0.0335, 0.041, 0.013], f),
    ell(D, [-0.0295, 0.108, -0.0585], [0.0105, 0.029, 0.0145], { ...f, k: 0.012 }),
    // The little toe's side: a straight taper from its knuckle back into the midfoot, no shoulder behind the toe.
    cone(D, [0.0295, 0.1, -0.0622], D, [0.0225, 0.05, -0.0575], 0.0085, 0.0125, { ...f, k: 0.012 }),
  ];
  const joints: SkinJoint[] = [];
  const nails: Nail[] = [];
  TOES.forEach((toe, i) => {
    const big = i === 0;
    const d = digit(
      {
        pts: toe.pts,
        radii: toe.radii,
        wide: toe.wide,
        back: UP,
        pad: toe.pts.slice(1).map((_, j, all) => (j === all.length - 1 ? (big ? 0.003 : 0.0018) : 0.001)),
        bone: BONE.foot,
        group: i + 1,
        creases: toe.pts.slice(2).map((_, j) => (j === 0 ? 0.8 : 0.4)),
        nail: { at: NAIL_AT, hl: toe.nail[0], hw: toe.nail[1] },
        build: big ? BIG_TOE_BUILD : TOE_BUILD,
      },
      space,
    );
    prims.push(...d.prims);
    joints.push(...d.joints);
    nails.push(d.nail);
  });
  prims.push(
    // The inner arch, off the ground; the sole pressed flat on the footbed.
    ellipsoid(at(D, -0.046, 0.036, -0.08), axes(D), { x: 0.027, y: 0.045, z: 0.0235 }, { bone: BONE.foot, subtract: true, k: 0.012 }),
    box(at(D, 0, 0.06, SOLE_Z - 0.03), axes(D), { x: 0.09, y: 0.2, z: 0.03 }, 0.0005, { bone: BONE.foot, subtract: true, k: 0.003 }),
    // The hollows either side of the heel cord, between it and the ankle bones.
    ell(N, [0.0212, 0.39, -0.0188], [0.0044, 0.026, 0.0042], { ...n, subtract: true, k: 0.007 }),
    ell(N, [-0.0212, 0.386, -0.0182], [0.0044, 0.026, 0.0042], { ...n, subtract: true, k: 0.007 }),
  );
  return { shape: { prims, groupK: [0, 0.0013, 0.0013, 0.0013, 0.0013, 0.0013], mirror: false, bake: true }, joints, nails };
}

/** What a vertex of the footwear is, in aAcc.x (see materials.ts, createFootwearMaterial). */
export const ACC = { sole: 0, strap: 1, chain: 2, bell: 3 } as const;

export interface Footwear {
  /** Right side, seat (bind) frame, rigid on the foot bone. */
  mesh: MeshData;
  /**
   * Four values per vertex: what it is (ACC), then for the sole (distance in from the rim (m), cos
   * and sin of the way round the rim), for a strap (across -1..1, metres along, 1 on the boss
   * over the toe post), for the chain (0, metres along, 0).
   */
  acc: Float32Array;
  /** Strap centre lines on the skin (seat frame), for the contact shade under and beside them. */
  straps: Vec3[][];
  /** The anklet's chain (seat frame, closed). */
  anklet: Vec3[];
}

// The sole's outline, anticlockwise from the back of the heel (x outward, y to the toes), m.
const OUTLINE: readonly (readonly [number, number])[] = [
  [0.002, -0.0615], [0.022, -0.055], [0.0325, -0.036], [0.0355, -0.008], [0.0395, 0.03], [0.0475, 0.066], [0.0495, 0.1],
  [0.048, 0.126], [0.0415, 0.148], [0.031, 0.166], [0.016, 0.1795], [-0.002, 0.187], [-0.02, 0.1895], [-0.035, 0.1845],
  [-0.0445, 0.168], [-0.048, 0.142], [-0.048, 0.114], [-0.0455, 0.082], [-0.041, 0.05], [-0.035, 0.018], [-0.0325, -0.014],
  [-0.029, -0.04], [-0.018, -0.0565],
];
/** Where the toe post stands and where the straps go into the sole (x, y), m. */
const POST: readonly [number, number] = [-0.0177, 0.149];
const ANCHORS: readonly (readonly [number, number])[] = [[0.0445, 0.066], [-0.0385, 0.06]];

/** Upper convex hull of a profile h over s, evaluated back at every s. */
export function upperHull(s: readonly number[], h: readonly number[]): number[] {
  const hull: number[] = [];
  for (let i = 0; i < s.length; i++) {
    while (hull.length >= 2) {
      const a = hull[hull.length - 2]!, b = hull[hull.length - 1]!;
      // Drop b if it lies on or under the chord from a to i.
      if ((s[b]! - s[a]!) * (h[i]! - h[a]!) - (h[b]! - h[a]!) * (s[i]! - s[a]!) >= 0) hull.pop();
      else break;
    }
    hull.push(i);
  }
  const out: number[] = [];
  let k = 0;
  for (let i = 0; i < s.length; i++) {
    while (k + 1 < hull.length - 1 && s[hull[k + 1]!]! <= s[i]!) k++;
    const a = hull[k]!, b = hull[Math.min(k + 1, hull.length - 1)]!;
    const t = b === a ? 0 : (s[i]! - s[a]!) / (s[b]! - s[a]!);
    out.push(h[a]! + (h[b]! - h[a]!) * t);
  }
  return out;
}

/** Convex hull of 2D points (monotone chain), anticlockwise. */
function convexHull(points: [number, number][]): [number, number][] {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const turn = (o: [number, number], a: [number, number], b: [number, number]): number => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (list: [number, number][]): [number, number][] => {
    const out: [number, number][] = [];
    for (const q of list) {
      while (out.length >= 2 && turn(out[out.length - 2]!, out[out.length - 1]!, q) <= 0) out.pop();
      out.push(q);
    }
    out.pop();
    return out;
  };
  return [...half(p), ...half(p.reverse())];
}

/** A closed polyline resampled to `count` points evenly spaced along it, with its total length. */
function resampleClosed<T extends number[]>(points: T[], count: number): { points: T[]; length: number } {
  const n = points.length;
  const cum = [0];
  for (let i = 0; i < n; i++) {
    const a = points[i]!, b = points[(i + 1) % n]!;
    cum.push(cum[i]! + Math.hypot(...a.map((v, k) => b[k]! - v)));
  }
  const total = cum[n]!;
  const out: T[] = [];
  let seg = 0;
  for (let i = 0; i < count; i++) {
    const d = (i / count) * total;
    while (cum[seg + 1]! < d) seg++;
    const a = points[seg]!, b = points[(seg + 1) % n]!;
    const t = (d - cum[seg]!) / (cum[seg + 1]! - cum[seg]! || 1);
    out.push(a.map((v, k) => v + (b[k]! - v) * t) as T);
  }
  return { points: out, length: total };
}

/** Closed Catmull-Rom through 2D points, `per` samples a span. */
function closedSpline(points: readonly (readonly [number, number])[], per: number): [number, number][] {
  const n = points.length;
  const out: [number, number][] = [];
  const cr = (a: number, b: number, c: number, d: number, t: number): number =>
    0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
  for (let i = 0; i < n; i++) {
    const q = [points[(i + n - 1) % n]!, points[i]!, points[(i + 1) % n]!, points[(i + 2) % n]!] as const;
    for (let k = 0; k < per; k++) {
      const t = k / per;
      out.push([cr(q[0][0], q[1][0], q[2][0], q[3][0], t), cr(q[0][1], q[1][1], q[2][1], q[3][1], t)]);
    }
  }
  return out;
}

/** Collects closed surfaces made of rings of points; each is wound outward by its own volume. */
class Surfaces {
  readonly pos: number[] = [];
  readonly acc: number[] = [];
  readonly idx: number[] = [];

  /** Rows of `cols` points each, closed round every row; consecutive rows are joined. */
  add(rows: V3[][], accOf: (row: number, col: number) => [number, number, number, number]): void {
    const cols = rows[0]!.length;
    const base = this.pos.length / 3;
    const first = this.idx.length;
    const c: V3 = [0, 0, 0];
    rows.forEach((row, r) =>
      row.forEach((p, k) => {
        this.pos.push(p[0], p[1], p[2]);
        this.acc.push(...accOf(r, k));
        for (let a = 0; a < 3; a++) c[a] = c[a]! + p[a]! / (rows.length * cols);
      }),
    );
    for (let r = 0; r + 1 < rows.length; r++) {
      for (let k = 0; k < cols; k++) {
        const a = base + r * cols + k, b = base + r * cols + ((k + 1) % cols);
        this.idx.push(a, b, b + cols, a, b + cols, a + cols);
      }
    }
    let volume = 0;
    const q = (i: number, a: number): number => this.pos[i * 3 + a]! - c[a]!;
    for (let t = first; t < this.idx.length; t += 3) {
      const i = this.idx[t]!, j = this.idx[t + 1]!, k = this.idx[t + 2]!;
      volume += q(i, 0) * (q(j, 1) * q(k, 2) - q(j, 2) * q(k, 1)) + q(i, 1) * (q(j, 2) * q(k, 0) - q(j, 0) * q(k, 2)) + q(i, 2) * (q(j, 0) * q(k, 1) - q(j, 1) * q(k, 0));
    }
    if (volume < 0) {
      for (let t = first; t < this.idx.length; t += 3) {
        const swap = this.idx[t + 1]!;
        this.idx[t + 1] = this.idx[t + 2]!;
        this.idx[t + 2] = swap;
      }
    }
  }
}

const ring = (count: number, point: (angle: number, k: number) => V3): V3[] => Array.from({ length: count }, (_, k) => point((k / count) * Math.PI * 2, k));
const same = (count: number, p: V3): V3[] => Array.from({ length: count }, () => p);

/** The chappal and the anklet of the right foot. `foot` is buildFoot's shape. */
export function buildFootwear(fr: BoneFrame[], foot: Shape): Footwear {
  const D = fr[BONE.foot]!;
  const space = boneSpace(D);
  const ev = createEvaluator(foot);
  const inside = (x: number, y: number, z: number): number => {
    const p = space.L(x, y, z);
    return ev.evaluate(p.x, p.y, p.z);
  };
  /** Height of the foot's top over a point of the footbed (the footbed itself where there is no foot). */
  const top = (x: number, y: number): number => {
    // March down (at least a millimetre a step: the field is small all the way down a flank the
    // ray only passes), then close in on the crossing.
    let above = 0.03, z = above;
    while (z > SOLE_Z) {
      const d = inside(x, y, z);
      if (d < 0) break;
      above = z;
      z -= Math.max(d * 0.9, 0.001);
    }
    if (z <= SOLE_Z) return SOLE_Z;
    for (let i = 0; i < 8; i++) {
      const m = (above + z) / 2;
      if (inside(x, y, m) < 0) z = m;
      else above = m;
    }
    return above;
  };
  const out = new Surfaces();

  // --- Sole: footbed, a layered wall, a bevelled tread; thicker under the heel. ---
  const outline = resampleClosed(closedSpline(OUTLINE, 6), 96);
  const K = outline.points.length;
  const rim = outline.points.map((p, k) => {
    const a = outline.points[(k + K - 1) % K]!, b = outline.points[(k + 1) % K]!;
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    // Anticlockwise outline: outward is to the right of travel.
    return { x: p[0], y: p[1], ox: (b[1] - a[1]) / l, oy: -(b[0] - a[0]) / l, turn: (k / K) * Math.PI * 2 };
  });
  const heel = (y: number): number => Math.min(Math.max((0.08 - y) / 0.1, 0), 1);
  const under = (y: number): number => SOLE_Z - (SOLE_THICK[0] + (SOLE_THICK[1] - SOLE_THICK[0]) * heel(y));
  // (inset from the rim, depth below the footbed or -1 = at the tread, +bevel) down the wall.
  const profile: [number, number][] = [[0.006, 0], [0.0018, 0], [0.0005, 0.0005], [0, 0.0018], [0, 0.0034], [0, 0.0052], [0, -0.0015], [0.0012, -1], [0.008, -1]];
  const centre: V3 = [0.002, 0.065, SOLE_Z];
  const soleRows: V3[][] = [same(K, centre)];
  for (const [inset, depth] of profile) {
    soleRows.push(rim.map((r) => [r.x - r.ox * inset, r.y - r.oy * inset, depth === -1 ? under(r.y) : depth < 0 ? under(r.y) - depth : SOLE_Z - depth]));
  }
  soleRows.push(rim.map(() => [centre[0], centre[1], under(centre[1])]));
  out.add(soleRows, (row, k) => {
    const inset = row === 0 || row === soleRows.length - 1 ? 0.03 : profile[row - 1]![0];
    return [ACC.sole, inset, Math.cos(rim[k]!.turn), Math.sin(rim[k]!.turn)];
  });

  // --- Straps: each from its anchor at the sole's edge, over the foot, to the toe post. ---
  const straps: Vec3[][] = [];
  const stations = 44;
  let postTop = SOLE_Z;
  for (const nominal of ANCHORS) {
    // The anchor stands clear of the foot (moved out toward the rim by up to 3 mm if it must).
    const anchor: [number, number] = [nominal[0], nominal[1]];
    const away = Math.hypot(POST[0] - anchor[0], POST[1] - anchor[1]);
    for (let i = 0; i < 3 && top(anchor[0], anchor[1]) > SOLE_Z + 0.0005; i++) {
      anchor[0] -= ((POST[0] - nominal[0]) / away) * 0.001;
      anchor[1] -= ((POST[1] - nominal[1]) / away) * 0.001;
    }
    const dx = POST[0] - anchor[0], dy = POST[1] - anchor[1];
    const length = Math.hypot(dx, dy);
    const px = -dy / length, py = dx / length;
    const s = Array.from({ length: stations + 1 }, (_, i) => (i / stations) * length);
    // Full width over the foot; narrower to the toe post; gathered to a plug where it enters the sole.
    const half = s.map((v) => {
      const full = STRAP.halfWidth + (STRAP.halfWidthPost - STRAP.halfWidth) * Math.min(Math.max((v / length - 0.6) / 0.4, 0), 1);
      const t = Math.min(v / 0.014, 1);
      return STRAP.plug + (full - STRAP.plug) * t * t * (3 - 2 * t);
    });
    const line = (side: number): { x: number[]; y: number[]; h: number[] } => {
      const x = s.map((v, i) => anchor[0] + (dx * v) / length + px * side * half[i]!);
      const y = s.map((v, i) => anchor[1] + (dy * v) / length + py * side * half[i]!);
      // Taut from the anchor up to where it first meets the foot; from there on a soft padded
      // strap settles most of the way into the shallow dips a taut one would bridge.
      const skin = x.map((xx, i) => top(xx, y[i]!));
      const hull = upperHull(s, skin);
      const met = hull.findIndex((v, i) => i > 0 && v - skin[i]! < 0.0003);
      // (Over the instep only: toward the post it is pulled taut across the toes' tops, and a
      // line let down beside a toe would take the band under the toe's crown.)
      const lie = hull.map((v, i) => {
        if (met < 0 || i <= met) return v;
        const t = Math.min(Math.max((s[i]! / length - 0.62) / 0.18, 0), 1);
        return v - Math.min(v - skin[i]!, STRAP.dip) * (1 - STRAP.slack) * (1 - t * t * (3 - 2 * t));
      });
      // (Eased along the strap: a hull's corners would kink the band.)
      const eased = lie.map((v, i) => (i < 1 || i > stations - 1 ? v : (lie[i - 1]! + 2 * v + lie[i + 1]!) / 4));
      // (Lifted a little toward the post: where it rides over the toes' shoulders, their flanks must not break through its edges.)
      const h = eased.map((v, i) => {
        const t = Math.min(Math.max((s[i]! / length - 0.55) / 0.3, 0), 1);
        return v + STRAP.lift * t * t * (3 - 2 * t);
      });
      return { x, y, h };
    };
    const left = line(-1), mid = line(0), right = line(1);
    // Toward the post the band lies flat across, on a smoothed profile: a height per edge kinked it where one edge rode a toe and the other a cleft.
    const flat = s.map((_, i) => Math.max(left.h[i]!, mid.h[i]!, right.h[i]!));
    let soft = flat;
    for (let pass = 0; pass < 8; pass++) soft = soft.map((v, i) => (i < 1 || i > stations - 1 ? v : (soft[i - 1]! + 2 * v + soft[i + 1]!) / 4));
    s.forEach((v, i) => {
      const w = Math.min(Math.max((v / length - 0.45) / 0.25, 0), 1);
      const target = Math.max(soft[i]!, flat[i]! - 0.0004);
      for (const l of [left, mid, right]) l.h[i] = l.h[i]! + Math.min(target - l.h[i]!, 0.001) * w * w * (3 - 2 * w);
    });
    const centreLine: V3[] = s.map((_, i) => [mid.x[i]!, mid.y[i]!, Math.max(mid.h[i]!, (left.h[i]! + right.h[i]!) / 2)]);
    postTop = Math.max(postTop, centreLine[stations]![2]);
    const rows: V3[][] = [];
    const along: number[] = [];
    let run = 0;
    for (let i = 0; i <= stations; i++) {
      const c = centreLine[i]!;
      const a = centreLine[Math.max(i - 1, 0)]!, b = centreLine[Math.min(i + 1, stations)]!;
      const tl = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1;
      const t: V3 = [(b[0] - a[0]) / tl, (b[1] - a[1]) / tl, (b[2] - a[2]) / tl];
      const e: V3 = [right.x[i]! - left.x[i]!, right.y[i]! - left.y[i]!, right.h[i]! - left.h[i]!];
      const el = Math.hypot(e[0], e[1], e[2]) || 1;
      const ac: V3 = [e[0] / el, e[1] / el, e[2] / el];
      let nn: V3 = [ac[1] * t[2] - ac[2] * t[1], ac[2] * t[0] - ac[0] * t[2], ac[0] * t[1] - ac[1] * t[0]];
      // Away from the middle of the foot.
      if (nn[0] * (c[0] + 0.002) + nn[2] * (c[2] + 0.05) < 0) nn = [-nn[0], -nn[1], -nn[2]];
      if (i > 0) run += Math.hypot(c[0] - centreLine[i - 1]![0], c[1] - centreLine[i - 1]![1], c[2] - centreLine[i - 1]![2]);
      along.push(run);
      rows.push(
        ring(12, (angle) => {
          const cx = Math.sign(Math.cos(angle)) * Math.abs(Math.cos(angle)) ** 0.55;
          const cy = Math.sign(Math.sin(angle)) * Math.abs(Math.sin(angle)) ** 0.7;
          const up = (cy * 0.5 + 0.5) * STRAP.thickness - STRAP.bed;
          return [c[0] + ac[0] * half[i]! * cx + nn[0] * up, c[1] + ac[1] * half[i]! * cx + nn[1] * up, c[2] + ac[2] * half[i]! * cx + nn[2] * up];
        }),
      );
    }
    // The anchor end goes down into the sole; both ends are closed.
    const down: V3[] = rows[0]!.map((p) => [p[0], p[1], Math.min(p[2], SOLE_Z) - 0.003]);
    const capA = same(12, [anchor[0], anchor[1], SOLE_Z - 0.004]);
    const capB = same(12, centreLine[stations]!);
    const all = [capA, down, ...rows, capB];
    out.add(all, (row, k) => {
      const i = Math.min(Math.max(row - 2, 0), stations);
      const angle = (k / 12) * Math.PI * 2;
      return [ACC.strap, Math.sign(Math.cos(angle)) * Math.abs(Math.cos(angle)) ** 0.55, along[i]!, 0];
    });
    straps.push(centreLine.map((c) => space.L(c[0], c[1], c[2])));
  }
  // The toe post up from the footbed, and a small boss where the straps meet over it.
  const post = (z: number, r: number): V3[] => ring(10, (angle) => [POST[0] + Math.cos(angle) * r, POST[1] + Math.sin(angle) * r, z]);
  out.add([same(10, [POST[0], POST[1], SOLE_Z - 0.002]), post(SOLE_Z - 0.002, 0.002), post(postTop, 0.002), same(10, [POST[0], POST[1], postTop])], () => [ACC.strap, 0, 0, 0]);
  const bossZ = postTop + STRAP.thickness - STRAP.bed;
  const boss = [0, 0.5, 0.85, 1].map((v) => ring(12, (angle): V3 => [POST[0] + Math.cos(angle) * 0.0046 * Math.sqrt(1 - v * v), POST[1] + Math.sin(angle) * 0.0046 * Math.sqrt(1 - v * v), bossZ - 0.0004 + v * 0.0016]));
  out.add([same(12, [POST[0], POST[1], bossZ - 0.0012]), ...boss], () => [ACC.strap, 0, 0, 1]);

  // --- Anklet: a snug chain round the ankle in a plane tilted a little down toward the front. ---
  const tilt = (6 * Math.PI) / 180;
  // (It settles a little below the ankle bones' crowns, where the slimmed ankle widens to the heel.)
  const origin: V3 = [0, -0.008, 0.0015];
  const e2: V3 = [0, Math.cos(tilt), -Math.sin(tilt)];
  const normal: V3 = [0, Math.sin(tilt), Math.cos(tilt)];
  const onPlane = (u: number, v: number): V3 => [origin[0] + u, origin[1] + e2[1] * v, origin[2] + e2[2] * v];
  const section: [number, number][] = [];
  for (let k = 0; k < 96; k++) {
    const a = (k / 96) * Math.PI * 2;
    const c = Math.cos(a), sn = Math.sin(a);
    let hi = 0.085, lo = 0.085;
    while (lo > 0.004 && inside(...onPlane(c * lo, sn * lo)) > 0) {
      hi = lo;
      lo -= 0.0015;
    }
    for (let i = 0; i < 10; i++) {
      const m = (lo + hi) / 2;
      if (inside(...onPlane(c * m, sn * m)) > 0) hi = m;
      else lo = m;
    }
    section.push([c * hi, sn * hi]);
  }
  const loop = resampleClosed(convexHull(section), 144);
  const M = loop.points.length;
  // Round the hull's corners a little, then stand the chain off the skin by its own radius.
  const eased = loop.points.map((_, i) => {
    let x = 0, y = 0;
    for (let d = -2; d <= 2; d++) {
      const q = loop.points[(i + d + M) % M]!;
      x += q[0] / 5;
      y += q[1] / 5;
    }
    return [x, y] as [number, number];
  });
  const chain: V3[] = eased.map((q, i) => {
    const a = eased[(i + M - 1) % M]!, b = eased[(i + 1) % M]!;
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const off = CHAIN_RADIUS + 0.0009;
    return onPlane(q[0] + ((b[1] - a[1]) / l) * off, q[1] - ((b[0] - a[0]) / l) * off);
  });
  const step = loop.length / M;
  out.add(
    [...chain, chain[0]!].map((c, i) => {
      const a = chain[(i + M - 1) % M]!, b = chain[(i + 1) % M]!;
      const t: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const tl = Math.hypot(t[0], t[1], t[2]) || 1;
      const side: V3 = [(t[1] * normal[2] - t[2] * normal[1]) / tl, (t[2] * normal[0] - t[0] * normal[2]) / tl, (t[0] * normal[1] - t[1] * normal[0]) / tl];
      return ring(6, (angle): V3 => {
        const cu = Math.cos(angle) * CHAIN_RADIUS, cv = Math.sin(angle) * CHAIN_RADIUS;
        return [c[0] + side[0] * cu + normal[0] * cv, c[1] + side[1] * cu + normal[1] * cv, c[2] + side[2] * cu + normal[2] * cv];
      });
    }),
    (row) => [ACC.chain, 0, row * step, 0],
  );
  // Small bells hanging from the chain, a centimetre apart.
  const bells = Math.round(loop.length / 0.0105);
  for (let b = 0; b < bells; b++) {
    const c = chain[Math.round((b / bells) * M) % M]!;
    const o: V3 = [c[0] * 1.012, c[1], c[2] - 0.0027];
    const r = 0.0015;
    out.add(
      [-1, -0.6, 0, 0.6, 1].map((v) => ring(7, (angle): V3 => [o[0] + Math.cos(angle) * r * Math.sqrt(1 - v * v), o[1] + Math.sin(angle) * r * Math.sqrt(1 - v * v), o[2] + v * r])),
      () => [ACC.bell, 0, 0, 0],
    );
  }

  // To the seat frame, with smooth normals from the faces.
  const count = out.pos.length / 3;
  const positions = new Float32Array(count * 3);
  for (let v = 0; v < count; v++) {
    const p = space.L(out.pos[v * 3]!, out.pos[v * 3 + 1]!, out.pos[v * 3 + 2]!);
    positions.set([p.x, p.y, p.z], v * 3);
  }
  const mesh: MeshData = { positions, normals: new Float32Array(count * 3), indices: new Uint32Array(out.idx) };
  displaceAlongNormals(mesh, () => 0);
  return { mesh, acc: new Float32Array(out.acc), straps, anklet: chain.map((c) => space.L(c[0], c[1], c[2])) };
}
