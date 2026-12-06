/**
 * The right hand closed round its rope, as distance primitives in the seat (bind) frame. The left
 * hand is its mirror image. Pure; no three.js.
 *
 * Built in the hand frame of skeleton.ts (origin on the rope centre at the grip, +y up the rope,
 * +z toward the elbow, +x toward the palm). It is an oblique power grip on a thin rope: the
 * knuckle row runs up the rope, each finger leaves its knuckle bent about 60 degrees, turns about
 * 65 at the middle joint and 55 to 60 at the last, so the first phalanx lies on the far side of the rope
 * from the elbow, the middle one across the side away from the palm and the fingertip comes on
 * round toward the elbow, short of the palm (the fingers are short). Each phalanx is tangent to the rope (bones are straight, so a fist round
 * a cylinder is a polygon, not an arc) and pressed into it, the fingertip pad most; the rope is
 * then carved out of the hand, so every pad lies exactly on the rope surface with no gap and no
 * overlap. The thumb wraps the other way round and comes down over the index finger.
 */
import { DEG } from '../core/math';
import { ROPE_RADIUS, ropeCentre } from '../core/rope';
import { SEAT, type Vec3 } from '../sim/pose';
import type { Shade } from './handShadow';
import { box, ellipsoid, roundCone, type P3, type Prim, type PrimOptions } from './sdf';
import { add3, cross3, digit, mix3, sub3, unit3, type DigitBuild, type Nail, type SkinJoint, type SkinModel, type V3 } from './skin';
import { BONE, WRIST_LOCAL, toSeat, type BoneFrame } from './skeleton';

interface Finger {
  /** Height of the finger on the rope, m. */
  y: number;
  /** Knuckle (MCP) centre: distance from the rope surface (m) and angle round the rope from +x (degrees). */
  reach: number;
  theta: number;
  scale: number;
  lengths: [number, number, number];
  /**
   * Height change per metre of finger (negative = down toward the wrist): the palm the tips curl
   * into lies below the knuckles, so each finger winds a little down the rope, the upper ones more
   * steeply than the lower, which draws the tips together.
   */
  pitch: number;
}

// Index to little. Phalanges about 0.48 / 0.29 / 0.23 of each finger; the middle finger longest,
// the little finger about 0.75 of it and set lower. The knuckles step back round the rope from
// index to little (the cascade of a fist). Neighbours press together along their length, by less
// than a millimetre: more welded them into ridges, and a gap let the rope show between them.
const FINGERS: Finger[] = [
  { y: 0.019, reach: 0.0161, theta: -9, scale: 0.96, lengths: [0.031, 0.0185, 0.0155], pitch: -0.12 },
  { y: 0.0022, reach: 0.018, theta: -8, scale: 1.0, lengths: [0.0338, 0.021, 0.0166], pitch: -0.085 },
  { y: -0.0141, reach: 0.0163, theta: -14, scale: 0.93, lengths: [0.0319, 0.0196, 0.0159], pitch: -0.062 },
  { y: -0.0285, reach: 0.0124, theta: -21, scale: 0.8, lengths: [0.025, 0.0146, 0.014], pitch: -0.052 },
];
/**
 * Finger half thickness at the knuckle, middle joint, last joint and tip (scaled per finger), and
 * the extra half width there: a slim woman's finger, 16 mm wide and 15 deep at the knuckle,
 * tapering to 11 by 10 at the tip (kept short, with nothing standing out at the joints).
 */
export const FINGER_RADII: readonly number[] = [0.0075, 0.0068, 0.0059, 0.005];
const FINGER_WIDE: readonly number[] = [0.00065, 0.0007, 0.0005, 0.0005];
/** A finger between and at its joints (skin.ts): one smooth taper, nothing standing out at a joint. */
const FINGER_BUILD: DigitBuild = { shaft: 1, joint: null, pad: null, plate: false };
/** How far each phalanx's centre line is pressed toward the rope before the rope is carved out (flesh flattening), m. */
export const PRESS: readonly number[] = [0.001, 0.0014, 0.0019];
/** The fingers close toward this height as they curl, m. */
const CONVERGE_Y = 0.004;

export interface HandModel extends SkinModel {
  palm: PalmLines;
  /** Each digit segment, the thumb's metacarpal and the rope, to shade the skin with (handShadow.ts). */
  shades: Shade[];
}

/**
 * The creases of the palm (drawn, not meshed: finer than the mesh): the flat of the palm as an
 * origin at the wrist with the directions along the hand and toward the thumb (seat, bind frame),
 * and each crease as points (metres along, metres toward the thumb).
 */
export interface PalmLines {
  origin: Vec3;
  along: Vec3;
  radial: Vec3;
  /** Out of the back of the hand: the palm is where this coordinate is negative. */
  dorsal: Vec3;
  /**
   * Where the back of the hand's veins run out, m along from the wrist: whole up to the first, gone
   * by the second, short of the knuckles (index to ring; across a finger they read as rings).
   */
  veins: readonly [number, number];
}

/** The crease round the ball of the thumb, and the two that cross the palm below the fingers. */
export const PALM_CREASES: readonly (readonly (readonly [number, number])[])[] = [
  [[0.074, 0.021], [0.06, 0.009], [0.043, 0.001], [0.021, 0.001]],
  [[0.067, -0.025], [0.07, -0.008], [0.066, 0.006], [0.073, 0.018]],
  [[0.077, -0.025], [0.083, -0.01], [0.087, 0.002]],
];

/** Next joint of a chain tangent to a circle of radius rho round the y axis, clockwise (dir -1) or not. */
export function tangentStep(x: number, z: number, length: number, rho: number, dir: number): [number, number] {
  const d = Math.hypot(x, z);
  const phi = Math.atan2(z, x);
  let tx: number;
  let tz: number;
  if (d <= rho + 1e-5) {
    // Already on the circle: carry on along its tangent.
    tx = dir < 0 ? Math.sin(phi) : -Math.sin(phi);
    tz = dir < 0 ? -Math.cos(phi) : Math.cos(phi);
  } else {
    const pt = phi + dir * Math.acos(rho / d);
    tx = rho * Math.cos(pt) - x;
    tz = rho * Math.sin(pt) - z;
    const l = Math.hypot(tx, tz);
    tx /= l;
    tz /= l;
  }
  return [x + tx * length, z + tz * length];
}

/** Points, directions and orthonormal axes given in a bone's own frame, as seat-frame vectors. */
export function boneSpace(hand: BoneFrame): {
  L: (x: number, y: number, z: number) => P3;
  dirL: (x: number, y: number, z: number) => P3;
  axesL: (a: [number, number, number], b: [number, number, number]) => [P3, P3, P3];
} {
  const L = (x: number, y: number, z: number): P3 => toSeat(hand, x, y, z, { x: 0, y: 0, z: 0 });
  const dirL = (x: number, y: number, z: number): P3 => {
    const o = toSeat(hand, 0, 0, 0, { x: 0, y: 0, z: 0 });
    const p = toSeat(hand, x, y, z, { x: 0, y: 0, z: 0 });
    const l = Math.hypot(p.x - o.x, p.y - o.y, p.z - o.z) || 1;
    return { x: (p.x - o.x) / l, y: (p.y - o.y) / l, z: (p.z - o.z) / l };
  };
  const axesL = (a: [number, number, number], b: [number, number, number]): [P3, P3, P3] => {
    // Orthonormal axes from a primary (local) direction a and a hint b.
    const e1 = dirL(...a);
    let e2 = dirL(...b);
    const d = e1.x * e2.x + e1.y * e2.y + e1.z * e2.z;
    e2 = { x: e2.x - d * e1.x, y: e2.y - d * e1.y, z: e2.z - d * e1.z };
    const l = Math.hypot(e2.x, e2.y, e2.z);
    e2 = { x: e2.x / l, y: e2.y / l, z: e2.z / l };
    const e3 = { x: e1.y * e2.z - e1.z * e2.y, y: e1.z * e2.x - e1.x * e2.z, z: e1.x * e2.y - e1.y * e2.x };
    return [e1, e2, e3];
  };
  return { L, dirL, axesL };
}

/**
 * The wrist and the start of the forearm, from the wrist point toward the elbow, each radius
 * grown by `ease`: with ease 0 it is the arm itself; with a few millimetres it is a sleeve cuff
 * that follows the arm's flattened, bony cross-section instead of a round tube standing off it.
 * `bone` overrides the bones (the cuff moves with the forearm only). `along(t)` is the point t
 * metres up the arm from the wrist; `axes` are (along, radial-ulnar, dorsal-palmar).
 */
export function wristPrims(hand: BoneFrame, elbow: Vec3, ease = 0, override: Partial<PrimOptions> = {}): {
  prims: Prim[];
  along: (t: number) => P3;
  axes: [P3, P3, P3];
} {
  const { L, axesL } = boneSpace(hand);
  const W = WRIST_LOCAL;
  const ex = (elbow.x - hand.o.x) * hand.x.x + (elbow.y - hand.o.y) * hand.x.y + (elbow.z - hand.o.z) * hand.x.z;
  const ey = (elbow.x - hand.o.x) * hand.y.x + (elbow.y - hand.o.y) * hand.y.y + (elbow.z - hand.o.z) * hand.y.z;
  const ez = (elbow.x - hand.o.x) * hand.z.x + (elbow.y - hand.o.y) * hand.z.y + (elbow.z - hand.o.z) * hand.z.z;
  const ux = ex - W.x, uy = ey - W.y, uz = ez - W.z;
  const ul = Math.hypot(ux, uy, uz);
  const u: [number, number, number] = [ux / ul, uy / ul, uz / ul];
  const along = (t: number): P3 => L(W.x + u[0] * t, W.y + u[1] * t, W.z + u[2] * t);
  const axes = axesL(u, [0, 1, 0]);
  const e = (t: number, r: [number, number, number], o: PrimOptions): Prim =>
    ellipsoid(along(t), axes, { x: r[0] + ease, y: r[1] + ease, z: r[2] + ease }, { ...o, ...override });
  const prims = [
    e(-0.004, [0.022, 0.025, 0.0165], { bone: BONE.hand, blend: 0.035, k: 0.014 }),
    e(0.03, [0.03, 0.0275, 0.0185], { bone: BONE.forearm, blend: 0.035, k: 0.016 }),
    e(0.075, [0.035, 0.03, 0.0215], { bone: BONE.forearm, blend: 0.03, k: 0.016 }),
    // Radial styloid: the bony point on the thumb side of the wrist.
    e(0.006, [0.009, 0.024, 0.011], { bone: BONE.forearm, blend: 0.035, k: 0.008 }),
    // Ulnar head: the small bump on the pinky side of the wrist.
    e(0.012, [0.008, 0.03, 0.012], { bone: BONE.forearm, blend: 0.035, k: 0.008 }),
  ];
  return { prims, along, axes };
}

/** Which way the back of a digit faces: straight out from the rope's axis. */
const fromRope = (at: V3): V3 => unit3([at[0], 0, at[2]]);

export function buildHand(hand: BoneFrame, elbow: Vec3): HandModel {
  const R = ROPE_RADIUS;
  const prims: Prim[] = [];
  const joints: SkinJoint[] = [];
  const nails: Nail[] = [];
  const shades: Shade[] = [];
  const space = boneSpace(hand);
  const { L, dirL, axesL } = space;
  const P = (v: V3): P3 => L(v[0], v[1], v[2]);
  const H = { bone: BONE.hand, blend: 0.03 };

  // Finger chains: knuckle, middle joint, last joint, tip centre.
  const chains = FINGERS.map((f) => {
    const radii = FINGER_RADII.map((v) => v * f.scale);
    const d0 = R + f.reach;
    let x = d0 * Math.cos(f.theta * DEG), z = d0 * Math.sin(f.theta * DEG), y = f.y;
    const pts: V3[] = [[x, y, z]];
    for (let j = 0; j < 3; j++) {
      const rho = R + (radii[j]! + radii[j + 1]!) / 2 - PRESS[j]!;
      const len = f.lengths[j]!;
      const dy = (CONVERGE_Y - f.y) * 0.06 + f.pitch * len;
      [x, z] = tangentStep(x, z, Math.sqrt(len * len - dy * dy), rho, -1);
      y += dy;
      pts.push([x, y, z]);
    }
    return { f, radii, pts };
  });

  // The hand's own directions: along it from the wrist to the middle knuckle, toward the thumb
  // side, and out of its back.
  const W: V3 = [WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z];
  const along = unit3(sub3(chains[1]!.pts[0]!, W));
  const radial = unit3(cross3([1, 0, 0], along));
  const dorsal = cross3(along, radial);
  /** A point `a` m along the hand from the wrist, `b` toward the thumb side, `c` out of the back. */
  const Q = (a: number, b: number, c: number): V3 => add3(add3(add3(W, along, a), radial, b), dorsal, c);
  const handAxes = axesL(along, radial);

  // Carpus, then the four metacarpals fanning to the knuckles with the flesh between them. The
  // back of the hand is bony, not a padded dome: a flattened carpus, slim metacarpal shafts with
  // the interossei sunk between them, each knuckle head standing proud, and an extensor tendon
  // running over every metacarpal to its knuckle. (Kept clear of the forearm and blended tightly:
  // the sleeve's cuff is cut to the wrist alone.)
  prims.push(ellipsoid(P(Q(0.022, 0.001, -0.0012)), handAxes, { x: 0.016, y: 0.021, z: 0.0112 }, { ...H, k: 0.007 }));
  const bases: V3[] = [Q(0.027, 0.014, 0.0055), Q(0.027, 0.0045, 0.006), Q(0.027, -0.0045, 0.0055), Q(0.026, -0.013, 0.0045)];
  chains.forEach(({ f, pts }, i) => {
    const s = f.scale;
    const mcp = pts[0]!;
    prims.push(roundCone(P(bases[i]!), P(mcp), 0.0063, 0.0067 * s, { ...H, k: 0.0055 }));
    if (i > 0) {
      const a = mix3(bases[i - 1]!, bases[i]!, 0.5);
      const b = add3(mix3(mix3(chains[i - 1]!.pts[0]!, mcp, 0.5), a, 0.12), dorsal, -0.0036);
      prims.push(roundCone(P(add3(a, dorsal, -0.0012)), P(b), 0.0066, 0.0064, { ...H, k: 0.006 }));
    }
    // The knuckle: the head of the metacarpal, standing proud where the finger turns down.
    const out0 = fromRope(mix3(mcp, pts[1]!, 0.5));
    const proud = unit3(add3([1, 0, 0], out0));
    prims.push(ellipsoid(P(add3(mcp, proud, 0.001)), axesL([1, 0, 0], [0, 1, 0]), { x: 0.0063 * s, y: 0.007 * s, z: 0.0066 * s }, { ...H, k: 0.006 }));
    // Extensor tendon: a cord from under the back of the wrist over the metacarpal to the knuckle.
    const head = add3(mcp, proud, 0.001 + 0.0062 * s);
    prims.push(roundCone(P(Q(0.013, (i - 1.5) * -0.0044, 0.0112)), P(head), 0.0016, 0.0015, { ...H, k: 0.0026 }));
    joints.push({ p: P(mcp), axis: dirL(...unit3(add3(unit3(sub3(pts[1]!, mcp)), along))), out: dirL(...proud), strength: 0.55, digit: i });
  });
  // Palm side: the pad under the knuckles (it is what the rope lies against), the hollow's flesh,
  // the heel of the hand on the little-finger side (short of the wrist, and blended tightly: a
  // wide blend there swelled the forearm through the sleeve's cuff).
  prims.push(ellipsoid(L(R + 0.0075, -0.006, 0.002), axesL([1, 0, 0], [0, 1, 0]), { x: 0.0085, y: 0.031, z: 0.011 }, { ...H, k: 0.007 }));
  prims.push(ellipsoid(P(Q(0.052, -0.002, -0.007)), handAxes, { x: 0.027, y: 0.021, z: 0.0085 }, { ...H, k: 0.008 }));
  prims.push(ellipsoid(P(Q(0.034, -0.022, -0.009)), handAxes, { x: 0.02, y: 0.01, z: 0.01 }, { ...H, k: 0.006 }));

  // The wrist's own creases, across its back (the hand is bent back a little) and its inside.
  for (const side of [-1, 1]) {
    for (const b of [-0.016, 0, 0.016]) {
      joints.push({ p: P(Q(0.001, b, side * 0.0155)), axis: dirL(...along), out: dirL(dorsal[0] * side, dorsal[1] * side, dorsal[2] * side), strength: 0.5 });
    }
  }

  // Wrist and the start of the forearm (into the sleeve), skinned to the forearm.
  const wrist = wristPrims(hand, elbow);
  const { along: upArm, axes: wristAxes } = wrist;
  prims.push(...wrist.prims);

  // Fingers.
  chains.forEach(({ f, radii, pts }, i) => {
    const s = f.scale;
    const d = digit(
      {
        pts,
        radii,
        wide: FINGER_WIDE.map((v) => v * s),
        back: fromRope,
        pad: [0.0022 * s, 0.0024 * s, 0.0018 * s],
        bone: BONE.hand,
        group: i + 1,
        creases: [0.8, 0.45],
        // (To the very tip: short of it a rim of bare flesh showed round the nail.)
        nail: { at: 0.93, hl: 0.0058 * s, hw: 0.0049 * s },
        build: FINGER_BUILD,
      },
      space,
    );
    prims.push(...d.prims);
    joints.push(...d.joints);
    nails.push(d.nail);
    for (let j = 0; j < 3; j++) shades.push({ a: P(pts[j]!), b: P(pts[j + 1]!), r: (radii[j]! + radii[j + 1]!) / 2, digit: true });
    // The palm also takes the root of the finger, for a web at the knuckle (tight: a wide blend
    // there smoothed the knuckles away).
    prims.push(roundCone(P(pts[0]!), P(mix3(pts[0]!, pts[1]!, 0.18)), radii[0]! * 0.97, radii[0]! * 0.93, { ...H, k: 0.0045 }));
    // The web of skin to the finger above, a little way up the first phalanx: on the palm's side
    // of both (blended through them it swelled each finger into a band across its back).
    const above = chains[i - 1];
    if (above) {
      const under = (of: readonly V3[]): P3 => {
        const at = mix3(of[0]!, of[1]!, 0.22);
        return P(add3(at, fromRope(at), -0.0032));
      };
      prims.push(roundCone(under(above.pts), under(pts), 0.0028, 0.0026, { ...H, k: 0.0022 }));
    }
  });

  // Thumb: its metacarpal, the thenar muscles on its palm side, the first dorsal interosseous
  // swelling the web toward the index knuckle (it bunches in a grip), the long extensor tendon
  // from the back of the wrist to the thumb's knuckle; then two phalanges, the last wrapping the
  // rope the other way round from the fingers, its tip coming to rest above the index finger.
  {
    const cmc: V3 = [0.022, -0.028, 0.06];
    const mcp: V3 = [0.0145, 0.007, 0.0375];
    // (It lies down over the index finger, locking the fist.)
    const ip: V3 = [-0.0045, 0.0215, 0.0222];
    // (Thickest at its root and slimmer to the tip all the way: a swelling at the joint with a thin
    // end past it read as a muscle after the nail that tapers a lot after the joint.)
    const radii = [0.0073, 0.0067, 0.0059];
    // (The tip's line decides how the nail faces the rider: pressed less, it turns away and shows a
    // short nail in a round end.)
    const rho = R + (radii[1]! + radii[2]!) / 2 - 0.0016;
    const [tx, tz] = tangentStep(ip[0], ip[2], 0.0215, rho, 1);
    const tip: V3 = [tx, 0.023, tz];
    const ray = unit3(sub3(mcp, cmc));
    prims.push(roundCone(P(cmc), P(mcp), 0.0084, 0.0079, { ...H, k: 0.0065 }));
    const indexKnuckle = chains[0]!.pts[0]!;
    // Thenar eminence: on the palm side of the metacarpal (toward the rope), not round it.
    // (Fills the palm side of the metacarpal; the fingertips stop short of it.)
    prims.push(ellipsoid(P(add3(mix3(cmc, mcp, 0.42), [-0.0065, -0.001, -0.007])), axesL(ray, [1, 0, 0]), { x: 0.0215, y: 0.01, z: 0.0102 }, { ...H, k: 0.0115 }));
    // First dorsal interosseous: the bulge in the web between thumb and index on the back.
    const webMid = mix3(mix3(cmc, mcp, 0.62), mix3(bases[0]!, indexKnuckle, 0.55), 0.5);
    prims.push(ellipsoid(P(add3(webMid, [0.0035, 0, 0])), axesL(unit3(sub3(indexKnuckle, cmc)), [1, 0, 0]), { x: 0.016, y: 0.0062, z: 0.0066 }, { ...H, k: 0.0075 }));
    // The web of skin from the thumb to the index knuckle.
    prims.push(roundCone(P(mix3(mcp, indexKnuckle, 0.2)), P(mix3(mcp, indexKnuckle, 0.85)), 0.0047, 0.0045, { ...H, k: 0.006 }));
    // The thumb's knuckle, and the long extensor's cord to it from the back of the wrist.
    prims.push(ellipsoid(P(mcp), axesL(ray, [1, 0, 0]), { x: 0.007, y: 0.0066, z: 0.007 }, { ...H, k: 0.0055 }));
    const back = fromRope(mcp);
    prims.push(roundCone(P(Q(0.006, 0.009, 0.0108)), P(add3(mcp, back, 0.0078)), 0.0017, 0.0015, { ...H, k: 0.003 }));
    const d = digit(
      {
        pts: [mcp, ip, tip],
        radii,
        wide: [0.0006, 0.001, 0.0016],
        back: fromRope,
        pad: [0.001, 0.0012],
        bone: BONE.hand,
        group: 5,
        creases: [0.5],
        // (Its free edge at the very end of the thumb: short of it a bulb of bare tip showed past it.)
        nail: { at: 0.9, hl: 0.0078, hw: 0.0067 },
        build: FINGER_BUILD,
      },
      space,
    );
    prims.push(...d.prims);
    joints.push(...d.joints);
    nails.push({ ...d.nail, thumb: true });
    shades.push({ a: P(cmc), b: P(mcp), r: 0.0082, digit: true }, { a: P(mcp), b: P(ip), r: radii[0]!, digit: true }, { a: P(ip), b: P(tip), r: (radii[1]! + radii[2]!) / 2, digit: true });
    joints.push({ p: P(mcp), axis: dirL(...ray), out: dirL(...fromRope(mcp)), strength: 0.6, digit: 4 });
  }

  shades.push({ a: ropeCentre(1, SEAT.gripY - 0.06, { x: 0, y: 0, z: 0 }), b: ropeCentre(1, SEAT.gripY + 0.06, { x: 0, y: 0, z: 0 }), r: R * 0.9, digit: false });

  // Carve the rope out of the hand: pads end exactly on the rope surface.
  const c0: Vec3 = { x: 0, y: 0, z: 0 };
  const c1: Vec3 = { x: 0, y: 0, z: 0 };
  for (let i = 0; i < 10; i++) {
    ropeCentre(1, SEAT.gripY - 0.15 + i * 0.03, c0);
    ropeCentre(1, SEAT.gripY - 0.15 + (i + 1) * 0.03, c1);
    prims.push(roundCone({ ...c0 }, { ...c1 }, R, R, { bone: BONE.hand, subtract: true, k: 0.0035 }));
  }
  // Cut the forearm stub off squarely inside the sleeve.
  const cutAt = upArm(0.118);
  prims.push(box(cutAt, wristAxes, { x: 0.025, y: 0.06, z: 0.06 }, 0.002, { bone: BONE.forearm, subtract: true, k: 0.002 }));

  // (Fingers meet each other with a tight blend, so a real crease runs between them.)
  const palm: PalmLines = { origin: P(W), along: dirL(...along), radial: dirL(...radial), dorsal: dirL(...dorsal), veins: [0.062, 0.078] };
  return { shape: { prims, groupK: [0, 0.0007, 0.0007, 0.0007, 0.0007, 0.0012], mirror: false, bake: true }, joints, nails, palm, shades };
}
