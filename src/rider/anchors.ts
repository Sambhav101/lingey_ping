/**
 * What other parts may hold on to, all in the SEAT frame (src/sim/pose.ts) and all solved from
 * the same bones that skin the body, so they follow it exactly. Pure; no three.js.
 *
 * The hair (src/rider/hair.ts) makes one set with createColliders() and, every frame, refills it
 * with collidersFromFrames() from the bones it has already solved; riderColliders() solves the
 * bones itself (for callers without frames, such as the tests).
 * `head` is the anchor: origin at the skull centre, x = rider's right, y = up through the crown,
 * z = toward the back of the head. The scalp is close to the ellipsoid HEAD_RADII about it.
 * Collision shapes are spheres and capsules (a, b, radius), already inflated to the skin/cloth
 * surface: keep hair outside them.
 */
import { BODY, type RiderPose, type Vec3 } from '../sim/pose';
import { BONE, createFrames, frameMatrix, solveBones, toSeat, type BoneFrame, SHOULDER_RISE } from './skeleton';

/** Scalp ellipsoid half-axes about the head anchor (x right, y up, z back), metres. */
export const HEAD_RADII: Readonly<Vec3> = { x: 0.076, y: 0.1, z: 0.098 };
/** Head anchor in the head bone's frame (origin at the neck joint). */
const HEAD_CENTRE = { x: 0, y: 0.215, z: 0.012 };

export interface Sphere {
  c: Vec3;
  r: number;
}
export interface Capsule {
  a: Vec3;
  b: Vec3;
  r: number;
}

export interface RiderColliders {
  head: { origin: Vec3; x: Vec3; y: Vec3; z: Vec3 };
  /** Skull: three spheres filling HEAD_RADII (crown, centre, back). */
  skull: Sphere[];
  neck: Capsule;
  /** [left, right]: base of the neck to the outside of the shoulder, over the top of the top. */
  shoulders: [Capsule, Capsule];
  /** Upper back across the shoulder blades, and the lower back: both cloth surfaces. */
  back: Capsule[];
}

const v = (): Vec3 => ({ x: 0, y: 0, z: 0 });
const cap = (): Capsule => ({ a: v(), b: v(), r: 0 });

export function createColliders(): RiderColliders {
  return {
    head: { origin: v(), x: v(), y: v(), z: v() },
    skull: [{ c: v(), r: 0 }, { c: v(), r: 0 }, { c: v(), r: 0 }],
    neck: cap(),
    shoulders: [cap(), cap()],
    back: [cap(), cap()],
  };
}

const frames = createFrames();

function setCap(c: Capsule, fa: BoneFrame, a: [number, number, number], fb: BoneFrame, b: [number, number, number], r: number): void {
  toSeat(fa, a[0], a[1], a[2], c.a);
  toSeat(fb, b[0], b[1], b[2], c.b);
  c.r = r;
}

/** Fills `out` for this pose. No allocation. */
export function riderColliders(pose: Readonly<RiderPose>, out: RiderColliders): RiderColliders {
  solveBones(pose, frames);
  return collidersFromFrames(frames, out);
}

export function collidersFromFrames(fr: readonly BoneFrame[], out: RiderColliders): RiderColliders {
  const H = fr[BONE.head]!;
  const S = fr[BONE.spine]!;
  toSeat(H, HEAD_CENTRE.x, HEAD_CENTRE.y, HEAD_CENTRE.z, out.head.origin);
  Object.assign(out.head.x, H.x);
  Object.assign(out.head.y, H.y);
  Object.assign(out.head.z, H.z);
  toSeat(H, 0, HEAD_CENTRE.y + 0.02, HEAD_CENTRE.z, out.skull[0]!.c);
  out.skull[0]!.r = 0.077;
  toSeat(H, 0, HEAD_CENTRE.y - 0.03, HEAD_CENTRE.z + 0.03, out.skull[1]!.c);
  out.skull[1]!.r = 0.072;
  toSeat(H, 0, HEAD_CENTRE.y - 0.01, HEAD_CENTRE.z - 0.025, out.skull[2]!.c);
  out.skull[2]!.r = 0.074;
  setCap(out.neck, S, [0, 0.42, 0.012], H, [0, 0.1, 0.008], 0.047);
  const reach = BODY.shoulderHalfWidth + 0.007;
  // (These 2 mm and the hair's own capsule 3 mm slimmer than before the head came forward and
  // down: pinched between them, a lock never settled; tests/hair.test.ts.)
  setCap(out.shoulders[0], S, [-0.03, 0.453 + SHOULDER_RISE, 0.014], S, [-reach, 0.437 + SHOULDER_RISE, 0.004], 0.05);
  setCap(out.shoulders[1], S, [0.03, 0.453 + SHOULDER_RISE, 0.014], S, [reach, 0.437 + SHOULDER_RISE, 0.004], 0.05);
  // Over the upper back (topShape's), with the hair's chest capsule (hairShapes) under it: down the
  // middle within 1 cm of the kurta from y 0.32 and within 4 mm from 0.36 to 0.42; at most 1.4 cm
  // inside it, 1.8 cm off it at the outer edge where the back narrows. (Narrower, x ±0.06, hair at the edge sank 5.5 cm at y 0.32.)
  setCap(out.back[0]!, S, [-0.075, 0.375, 0.032], S, [0.075, 0.375, 0.032], 0.082);
  setCap(out.back[1]!, S, [-0.04, 0.17, 0.02], S, [0.04, 0.17, 0.02], 0.1);
  return out;
}

/** Skinning matrices (column-major, 16 per bone): current frame times inverse bind frame. */
export function skinMatrices(current: BoneFrame[], bindInverse: Float32Array, out: Float32Array): Float32Array {
  const m = scratch;
  for (let b = 0; b < current.length; b++) {
    frameMatrix(current[b]!, m, 0);
    multiply(m, 0, bindInverse, b * 16, out, b * 16);
  }
  return out;
}
const scratch = new Float32Array(16);

/** Inverse of each (rigid, unscaled) bind frame. */
export function bindInverses(bind: BoneFrame[]): Float32Array {
  const out = new Float32Array(bind.length * 16);
  bind.forEach((f, b) => {
    const o = b * 16;
    // Rotation transposed; translation -Rᵀo.
    const r = [f.x, f.y, f.z];
    for (let i = 0; i < 3; i++) {
      out[o + i * 4] = r[0]![(['x', 'y', 'z'] as const)[i]!];
      out[o + i * 4 + 1] = r[1]![(['x', 'y', 'z'] as const)[i]!];
      out[o + i * 4 + 2] = r[2]![(['x', 'y', 'z'] as const)[i]!];
      out[o + i * 4 + 3] = 0;
    }
    out[o + 12] = -(f.x.x * f.o.x + f.x.y * f.o.y + f.x.z * f.o.z);
    out[o + 13] = -(f.y.x * f.o.x + f.y.y * f.o.y + f.y.z * f.o.z);
    out[o + 14] = -(f.z.x * f.o.x + f.z.y * f.o.y + f.z.z * f.o.z);
    out[o + 15] = 1;
  });
  return out;
}

function multiply(a: Float32Array, ao: number, b: Float32Array, bo: number, out: Float32Array, oo: number): void {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[oo + c * 4 + r] =
        a[ao + r]! * b[bo + c * 4]! +
        a[ao + 4 + r]! * b[bo + c * 4 + 1]! +
        a[ao + 8 + r]! * b[bo + c * 4 + 2]! +
        a[ao + 12 + r]! * b[bo + c * 4 + 3]!;
    }
  }
}
