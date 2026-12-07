/**
 * What the bare-skin parts (hands, feet) share: a digit built as jointed, flattened phalanges with
 * pads and a nail, and the per-vertex masks their material reads. Pure; no three.js.
 *
 * A digit is wider than it is deep (two round cones side by side per phalanx), with a soft pad
 * under its tip (a toe's under every phalanx). A toe is waisted between its joints and has a nail plate let into the back of its
 * last phalanx; a finger is a smooth taper (hand.ts) and its nail is only drawn. Nails and
 * joint creases are finer than the mesh, so they are drawn per pixel from
 * coordinates stored at the vertices (a nail's own u, v; metres along the digit from a joint):
 * these interpolate exactly, so the outlines stay crisp at any distance.
 */
import type { Vec3 } from '../sim/pose';
import type { PartMesh } from './build';
import { ellipsoid, roundCone, type P3, type Prim, type Shape } from './sdf';
import { toLine } from './vec';

/** Surface region tags written by the mesher (PartMesh.tags). */
export const TAG = {
  none: 0,
  nail: 1,
  rib: 2,
} as const;

export type V3 = [number, number, number];

/** A nail plate: its centre (x, y, z), the directions along the digit, across it and out of it, half sizes (m). */
export interface Nail extends Vec3 {
  /** Its digit's joint centres from the root to the tip: which skin is this nail's to be drawn on. */
  bones: Vec3[];
  /** A thumbnail: broader, and drawn with a rounder end and a curved free edge (materials.ts). */
  thumb?: boolean;
  t: Vec3;
  b: Vec3;
  n: Vec3;
  hl: number;
  hw: number;
}

/** A joint whose skin creases: centre, direction along the digit, direction out of its back, strength. */
export interface SkinJoint {
  p: Vec3;
  axis: Vec3;
  out: Vec3;
  strength: number;
  /** The digit it is a joint of (the index of its nail); absent for creases any skin near may take (the wrist's). */
  digit?: number;
}

export interface SkinModel {
  shape: Shape;
  joints: SkinJoint[];
  nails: Nail[];
}

/** A limb's own frame: points and directions in it, as seat-frame vectors. */
export interface Space {
  L: (x: number, y: number, z: number) => P3;
  dirL: (x: number, y: number, z: number) => P3;
}

export const add3 = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mix3 = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const dot3 = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit3 = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
/** `v` with its part along the unit vector `t` removed, normalised. */
export const across3 = (v: V3, t: V3): V3 => unit3(add3(v, t, -dot3(v, t)));

export interface DigitSpec {
  /** Joint centres from the knuckle to the centre of the tip, in the limb's own frame, m. */
  pts: V3[];
  /** Half thickness (back to pad) at each joint, m. */
  radii: number[];
  /** Extra half width at each joint, m. */
  wide: number[];
  /** Which way the back (nail side) faces near a point of the digit. */
  back: (at: V3) => V3;
  /** How far each phalanx's pad stands toward the palm side of its centre line, m. */
  pad: number[];
  bone: number;
  group: number;
  /** Crease strength at each joint between two phalanges. */
  creases: number[];
  /** The nail: its centre as a fraction of the last phalanx, half length, half width (m). */
  nail: { at: number; hl: number; hw: number };
  /** How the digit is built where it is not a toe's (TOE_BUILD). */
  build?: DigitBuild;
}

/** The shape of a digit between and at its joints, in shares of its half thickness. */
export interface DigitBuild {
  /** The shaft's thickness against its joints'. */
  shaft: number;
  /**
   * What stands out at a joint: how far its two condyles stand apart and their radius, and the knuckle
   * on its back (how far out its centre is, its half width and height). Null: the phalanges just meet.
   */
  joint: { spread: number; condyle: number; knob: { out: number; wide: number; high: number; blend: number } } | null;
  /**
   * The pad under each phalanx but the last: its half length as a share of the phalanx, and how much
   * wider than the digit it is, m (as the tip's is). Null: only the tip has one (DigitSpec.pad's last).
   */
  pad: { long: number; proud: number } | null;
  /** Whether the nail plate is also pushed into the mesh (it is always drawn). */
  plate: boolean;
}

/**
 * A toe: a phalanx's shaft is slimmer than its joints (the bone is waisted between its heads), so
 * the short digit still reads as jointed segments. Fingers are built smooth (hand.ts): built like
 * this they read as strings of beads and blobs.
 */
export const TOE_BUILD: DigitBuild = { shaft: 0.96, joint: { spread: 0.28, condyle: 0.62, knob: { out: 0.5, wide: 0.5, high: 0.3, blend: 0.003 } }, pad: { long: 0.36, proud: 0.0003 }, plate: true };
/** The big toe: two thick phalanges with no waist or knuckle knobs, so its outline runs smooth from the tip to the ball. */
export const BIG_TOE_BUILD: DigitBuild = { ...TOE_BUILD, shaft: 1, joint: null };

export function digit(s: DigitSpec, sp: Space): { prims: Prim[]; joints: SkinJoint[]; nail: Nail } {
  const built = s.build ?? TOE_BUILD;
  const o = { bone: s.bone, blend: 0.03, group: s.group };
  const n = s.pts.length - 1;
  const P = (v: V3): P3 => sp.L(v[0], v[1], v[2]);
  const D = (v: V3): P3 => sp.dirL(v[0], v[1], v[2]);
  const t: V3[] = [], back: V3[] = [], lat: V3[] = [];
  for (let j = 0; j < n; j++) {
    const a = s.pts[j]!, b = s.pts[j + 1]!;
    const d = unit3(sub3(b, a));
    const bk = across3(s.back(mix3(a, b, 0.5)), d);
    t.push(d);
    back.push(bk);
    lat.push(cross3(d, bk));
  }
  const prims: Prim[] = [];
  const joints: SkinJoint[] = [];
  for (let j = 0; j < n; j++) {
    const a = s.pts[j]!, b = s.pts[j + 1]!;
    const ra = s.radii[j]!, rb = s.radii[j + 1]!;
    const wa = s.wide[j]!, wb = s.wide[j + 1]!;
    // (The last phalanx keeps its full width at the tip: a fingertip is blunt, not waisted.)
    const last = j === n - 1;
    for (const side of [-1, 1]) {
      prims.push(roundCone(P(add3(a, lat[j]!, side * wa)), P(add3(b, lat[j]!, side * wb)), ra * built.shaft, rb * (last ? 0.97 : built.shaft), { ...o, k: 0.0016 }));
    }
    // The pad under the phalanx (the pulp of the fingertip on the last one, fuller and further out).
    const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    // (A smooth digit's tip pad sits just inside its width, so the tip does not swell.)
    const padded = last ? { long: 0.44, proud: built.pad?.proud ?? -0.0003 } : built.pad;
    if (padded) {
      const mid = add3(mix3(a, b, last ? 0.6 : 0.5), back[j]!, -s.pad[j]!);
      const r = last ? ra + (rb - ra) * 0.6 : (ra + rb) / 2;
      prims.push(
        ellipsoid(P(mid), [D(t[j]!), D(lat[j]!), D(back[j]!)], { x: len * padded.long, y: r + (wa + wb) / 2 + padded.proud, z: r * 0.93 }, { ...o, k: 0.0022 }),
      );
    }
    if (j === 0) continue;
    const tb = unit3(add3(t[j - 1]!, t[j]!));
    const ob = across3(add3(back[j - 1]!, back[j]!), tb);
    joints.push({ p: P(a), axis: D(tb), out: D(ob), strength: s.creases[j - 1]!, digit: s.group - 1 });
    const joint = built.joint;
    if (!joint) continue;
    // The joint: the two condyles of the bone's head under the skin, so the knuckle is broader
    // than the shafts it joins and nearly flat across its top, with the faintest dip between.
    const lb = cross3(tb, ob);
    // (Each condyle is drawn out along the bone, a short barrel: round balls drew dog bones.)
    for (const side of [-1, 1]) {
      const c = add3(add3(a, ob, ra * 0.22), lb, side * (ra * joint.spread + wa));
      prims.push(roundCone(P(add3(c, tb, -ra * 0.32)), P(add3(c, tb, ra * 0.32)), ra * joint.condyle, ra * joint.condyle, { ...o, k: 0.0026 }));
    }
    // The bony knuckle on the back of the joint, standing proud under thin skin: the corner a
    // bent toe turns at, which a tube cannot show.
    const knob = joint.knob;
    prims.push(ellipsoid(P(add3(a, ob, ra * knob.out)), [D(tb), D(lb), D(ob)], { x: ra * 0.52, y: ra * knob.wide, z: ra * knob.high }, { ...o, k: knob.blend }));
  }
  // The nail: on the back of the last phalanx; on a toe also a plate in the mesh, 0.3 mm proud.
  const j = n - 1;
  const a = s.pts[j]!, b = s.pts[j + 1]!;
  const at = mix3(a, b, s.nail.at);
  const r = s.radii[j]! * built.shaft + (s.radii[j + 1]! * 0.97 - s.radii[j]! * built.shaft) * s.nail.at;
  if (built.plate) {
    prims.push(
      ellipsoid(P(add3(at, back[j]!, r - 0.001)), [D(t[j]!), D(back[j]!), D(lat[j]!)], { x: s.nail.hl + 0.0005, y: 0.0013, z: s.nail.hw + 0.0004 }, { ...o, k: 0.001, tag: TAG.nail }),
    );
  }
  const nail: Nail = { ...P(add3(at, back[j]!, r + 0.0003)), t: D(t[j]!), b: D(lat[j]!), n: D(back[j]!), hl: s.nail.hl, hw: s.nail.hw, bones: s.pts.map(P) };
  return { prims, joints, nail };
}

export interface SkinMasks {
  /** Palm or sole side, 0..1. */
  palmar(p: Vec3, n: Vec3): number;
  /** Pressed against something (the rope, the sole, a strap), 0..1. */
  contact(p: Vec3, n: Vec3): number;
  /** The part's own zone (the hands' wrist, the feet's dust), 0..1. */
  zone(p: Vec3, n: Vec3): number;
}

/** How far from a joint its creases reach, m. */
const CREASE_REACH = 0.014;
const clamp01 = (v: number): number => Math.min(Math.max(v, 0), 1);
const ramp = (e0: number, e1: number, x: number): number => {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};

/**
 * Per-vertex inputs of the skin material (materials.ts, createSkinMaterial), right side and its
 * mirror copy alike:
 *   aSkin  = (palmar, metres along the digit from the nearest joint, crease strength, openness)
 *   aSkin2 = (contact, fingertip, zone, thinness)
 *   aSkin3 = (nail u, nail v, nail gate, thumb): u along and v across its own digit's nail in half sizes,
 *            so the plate is |u|, |v| < 1; the gate is 1 on the back of that digit's last phalanx,
 *            and 0 on any triangle that reaches into another digit, where u and v jump to another
 *            nail's frame; thumb is 1 on the thumb, whose nail is drawn its own way.
 * Openness and thinness come baked from the distance field (PartMesh.bake).
 */
export function skinAttributes(part: PartMesh, model: SkinModel, masks: SkinMasks): { aSkin: Float32Array; aSkin2: Float32Array; aSkin3: Float32Array } {
  const count = part.positions.length / 3;
  const aSkin = new Float32Array(count * 4);
  const aSkin2 = new Float32Array(count * 4);
  const aSkin3 = new Float32Array(count * 4);
  const p = { x: 0, y: 0, z: 0 };
  const n = { x: 0, y: 0, z: 0 };
  const { rightCount, indices } = part;
  /** Which digit each vertex is on, so which nail its (u, v) are measured from. */
  const owner = new Int8Array(rightCount);
  // (The right side only: the left is its mirror image, vertex for vertex, and takes the same values.)
  for (let v = 0; v < rightCount; v++) {
    p.x = part.positions[v * 3]!; p.y = part.positions[v * 3 + 1]!; p.z = part.positions[v * 3 + 2]!;
    n.x = part.normals[v * 3]!; n.y = part.normals[v * 3 + 1]!; n.z = part.normals[v * 3 + 2]!;
    aSkin[v * 4] = masks.palmar(p, n);
    // The nail and the joints of the digit the vertex belongs to, not whichever is nearest it:
    // across the seam between two fingers those are the neighbour's, whose nail plate was drawn
    // half on each and whose knuckle colour drew bands across the finger.
    let mine = -1, nearest = Infinity;
    model.nails.forEach((nail, i) => {
      const d = toLine(p, nail.bones);
      if (d < nearest) {
        nearest = d;
        mine = i;
      }
    });
    owner[v] = mine;
    let best = CREASE_REACH;
    for (const j of model.joints) {
      if (j.digit !== undefined && j.digit !== mine) continue;
      const ex = p.x - j.p.x, ey = p.y - j.p.y, ez = p.z - j.p.z;
      const d = Math.hypot(ex, ey, ez);
      if (d >= best) continue;
      best = d;
      aSkin[v * 4 + 1] = ex * j.axis.x + ey * j.axis.y + ez * j.axis.z;
      const facing = n.x * j.out.x + n.y * j.out.y + n.z * j.out.z;
      aSkin[v * 4 + 2] = j.strength * clamp01(facing * 1.4 + 0.1) * (1 - d / CREASE_REACH);
    }
    aSkin[v * 4 + 3] = part.bake ? part.bake[v * 2]! : 1;
    aSkin2[v * 4] = masks.contact(p, n);
    let tip = 0;
    for (const nail of model.nails) tip = Math.max(tip, Math.exp(-((Math.hypot(p.x - nail.x, p.y - nail.y, p.z - nail.z) / 0.011) ** 2)));
    const nail = model.nails[mine];
    if (nail) {
      const ex = p.x - nail.x, ey = p.y - nail.y, ez = p.z - nail.z;
      const u = (ex * nail.t.x + ey * nail.t.y + ez * nail.t.z) / nail.hl;
      const w = (ex * nail.b.x + ey * nail.b.y + ez * nail.b.z) / nail.hw;
      const h = ex * nail.n.x + ey * nail.n.y + ez * nail.n.z;
      aSkin3[v * 4] = Math.min(Math.max(u, -3), 3);
      aSkin3[v * 4 + 1] = Math.min(Math.max(w, -3), 3);
      aSkin3[v * 4 + 2] = (1 - ramp(1.12, 1.45, Math.abs(w))) * (1 - ramp(1.25, 1.8, Math.abs(u))) * ramp(-0.4 * nail.hw - 0.0026, -0.4 * nail.hw - 0.0012, h);
      aSkin3[v * 4 + 3] = nail.thumb ? 1 : 0;
    }
    aSkin2[v * 4 + 1] = tip;
    aSkin2[v * 4 + 2] = masks.zone(p, n);
    aSkin2[v * 4 + 3] = part.bake ? part.bake[v * 2 + 1]! : 0;
  }
  // A triangle with corners measured from different nails would sweep (u, v) through a false plate
  // between them (a small triangle of nail on a neighbouring finger): no nail on such a triangle.
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i]!, b = indices[i + 1]!, c = indices[i + 2]!;
    if (a >= rightCount || b >= rightCount || c >= rightCount || (owner[a] === owner[b] && owner[b] === owner[c])) continue;
    aSkin3[a * 4 + 2] = aSkin3[b * 4 + 2] = aSkin3[c * 4 + 2] = 0;
  }
  if (count > rightCount) {
    aSkin.copyWithin(rightCount * 4, 0, rightCount * 4);
    aSkin2.copyWithin(rightCount * 4, 0, rightCount * 4);
    aSkin3.copyWithin(rightCount * 4, 0, rightCount * 4);
  }
  return { aSkin, aSkin2, aSkin3 };
}
