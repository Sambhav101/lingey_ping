/**
 * The rider's bones as frames in the seat frame, solved from src/sim/pose.ts every frame. The
 * mesh is modelled once in the bind pose (lean BIND_LEAN) and skinned to these. Pure; no three.js.
 *
 * Each frame: origin at the bone's first joint, +y along the bone, x/z completing a right-handed
 * basis, `scale` stretching along y (only the forearm stretches, by a few millimetres, because
 * the hand turns round the rope while the IK hand point stays on the rope centre).
 */
import { DEG } from '../core/math';
import { ropeCentre } from '../core/rope';
import { SEAT, createPose, poseFromLean, type Limb, type RiderPose, type Vec3 } from '../sim/pose';

export const BIND_LEAN = 0.5;

export const BONE = {
  pelvis: 0,
  spine: 1,
  head: 2,
  upperArm: 3,
  forearm: 4,
  hand: 5,
  thigh: 6,
  shin: 7,
  foot: 8,
} as const;
/** Right-side bones are 3..8, left are 9..14. */
export const BONE_COUNT = 15;
export const LEFT = 6;
export const mirrorBone = (bone: number): number => (bone >= 3 && bone <= 8 ? bone + LEFT : bone);

export interface BoneFrame {
  o: Vec3;
  x: Vec3;
  y: Vec3;
  z: Vec3;
  scale: number;
}

/**
 * The wrist joint in the hand's own frame (origin on the rope centre at the grip, +y up the
 * rope, +z toward the elbow, +x toward the palm). Shared with hand.ts.
 */
export const WRIST_LOCAL: Vec3 = { x: 0.03, y: -0.052, z: 0.062 };
/** How much of the forearm's swing round the rope the hand follows; the wrist bends the rest. */
export const HAND_FOLLOW = 0.8;

const v = (x = 0, y = 0, z = 0): Vec3 => ({ x, y, z });
const sub = (a: Vec3, b: Vec3, out: Vec3): Vec3 => ((out.x = a.x - b.x), (out.y = a.y - b.y), (out.z = a.z - b.z), out);
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const len = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);
const normalize = (a: Vec3): Vec3 => {
  const l = len(a) || 1;
  a.x /= l;
  a.y /= l;
  a.z /= l;
  return a;
};
const cross = (a: Vec3, b: Vec3, out: Vec3): Vec3 => {
  const x = a.y * b.z - a.z * b.y;
  const y = a.z * b.x - a.x * b.z;
  const z = a.x * b.y - a.y * b.x;
  out.x = x;
  out.y = y;
  out.z = z;
  return out;
};
const copy = (a: Vec3, out: Vec3): Vec3 => ((out.x = a.x), (out.y = a.y), (out.z = a.z), out);

export function createFrames(): BoneFrame[] {
  return Array.from({ length: BONE_COUNT }, () => ({ o: v(), x: v(1), y: v(0, 1), z: v(0, 0, 1), scale: 1 }));
}

/** origin, +y toward `dir`, +x as close to `xRef` as possible. */
function frameFrom(f: BoneFrame, origin: Vec3, dir: Vec3, xRef: Vec3, scale = 1): void {
  copy(origin, f.o);
  normalize(copy(dir, f.y));
  const d = dot(xRef, f.y);
  f.x.x = xRef.x - d * f.y.x;
  f.x.y = xRef.y - d * f.y.y;
  f.x.z = xRef.z - d * f.y.z;
  normalize(f.x);
  cross(f.x, f.y, f.z);
  f.scale = scale;
}

/** Point of a frame's local coordinates in the seat frame (no scale). */
export function toSeat(f: BoneFrame, x: number, y: number, z: number, out: Vec3): Vec3 {
  out.x = f.o.x + f.x.x * x + f.y.x * y * f.scale + f.z.x * z;
  out.y = f.o.y + f.x.y * x + f.y.y * y * f.scale + f.z.y * z;
  out.z = f.o.z + f.x.z * x + f.y.z * y * f.scale + f.z.z * z;
  return out;
}

// The rope's centre and direction where the right hand holds it (constant in the seat frame).
const GRIP = ropeCentre(1, SEAT.gripY, v());
const TANGENT = (() => {
  const a = ropeCentre(1, SEAT.gripY - 0.01, v());
  const b = ropeCentre(1, SEAT.gripY + 0.01, v());
  return normalize(sub(b, a, v()));
})();
const LATERAL = normalize(v(1 - TANGENT.x * TANGENT.x, -TANGENT.x * TANGENT.y, -TANGENT.x * TANGENT.z));
const AHEAD = cross(TANGENT, LATERAL, v());

/** Azimuth of the elbow round the rope at the grip, right side. */
function elbowAzimuth(elbow: Vec3): number {
  const d = sub(elbow, GRIP, scratchA);
  return Math.atan2(dot(d, AHEAD), dot(d, LATERAL));
}

const scratchA = v();
const scratchB = v();
const scratchC = v();
const headOrigin = v();
const headUp = v();

/**
 * How far below the sim's neck point the head turns and sits, along the sim's neck-to-head line, m.
 * The head is modelled up from its frame's origin, the chin some 10 cm above it. With no drop (and
 * the head laid along that line) the chin stood 14 cm over the notch of the breastbone and the neck
 * read as a long stalk; kept short: now 7 cm, 8.4 upright at rest.
 * (Hair resting on the shoulders limits how low: tests/hair.test.ts.) The eyes view's camera does
 * not move: it follows the sim's eye point.
 */
export const HEAD_DROP = 0.045;
/**
 * The chin tucked this far from the sim's neck-to-head line, rad. Laid straight along it the head
 * tipped back (7 degrees at rest): the underside of the nose showed and the raised chin made the
 * neck long. The head turns about a point `HEAD_PIVOT` up its frame, level
 * with the ears, which stays where the line put it.
 */
const HEAD_NOD = 9.5 * DEG;
const HEAD_PIVOT = 0.17;
/**
 * How far the shoulder line stands above where the collarbones and the kurta were first built, m:
 * with the head as low as hair resting on the shoulders allows, the neck still read as long,
 * so the shoulders, collarbones, neckline, dupatta and hair colliders came
 * up to it.
 */
export const SHOULDER_RISE = 0.02;
const scratchN = v();
const mirrored: Limb = {
  shoulder: v(), elbow: v(), hand: v(), hip: v(), knee: v(), ankle: v(), toe: v(),
};
const X = v(1, 0, 0);
const tmp = createFrames();

interface Bind {
  azimuth: number;
  forearm: number;
}
let bind: Bind | null = null;

function bindInfo(): Bind {
  if (bind) return bind;
  const pose = poseFromLean(BIND_LEAN, createPose());
  bind = { azimuth: elbowAzimuth(pose.right.elbow), forearm: 0 };
  const frames = createFrames();
  solveBones(pose, frames);
  bind.forearm = Math.hypot(
    wristScratch.x - pose.right.elbow.x,
    wristScratch.y - pose.right.elbow.y,
    wristScratch.z - pose.right.elbow.z,
  );
  return bind;
}
const wristScratch = v();

/** Hand frame for the right side: origin on the rope centre, rotated round the rope by `twist`. */
function handFrame(f: BoneFrame, azimuth: number): void {
  copy(GRIP, f.o);
  copy(TANGENT, f.y);
  // +z (toward the elbow) points along `azimuth` round the rope.
  const c = Math.cos(azimuth);
  const s = Math.sin(azimuth);
  f.z.x = LATERAL.x * c + AHEAD.x * s;
  f.z.y = LATERAL.y * c + AHEAD.y * s;
  f.z.z = LATERAL.z * c + AHEAD.z * s;
  cross(f.y, f.z, f.x);
  f.scale = 1;
}

/**
 * Writes the right-side limb frames (indices 3..8) into `out` from a right-side limb, and leaves
 * the wrist in wristScratch (bindInfo reads it).
 */
function solveLimb(limb: Limb, out: BoneFrame[], info: Bind): void {
  const az = elbowAzimuth(limb.elbow);
  const twist = info.azimuth + (az - info.azimuth) * HAND_FOLLOW;
  const hand = out[BONE.hand]!;
  handFrame(hand, twist);
  const wrist = toSeat(hand, WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z, wristScratch);
  // Elbow plane normal: keeps upper arm and forearm twist consistent.
  cross(sub(limb.elbow, limb.shoulder, scratchA), sub(wrist, limb.elbow, scratchB), scratchN);
  normalize(scratchN);
  frameFrom(out[BONE.upperArm]!, limb.shoulder, scratchA, scratchN);
  const reach = len(scratchB);
  frameFrom(out[BONE.forearm]!, limb.elbow, scratchB, scratchN, info.forearm > 0 ? reach / info.forearm : 1);
  frameFrom(out[BONE.thigh]!, limb.hip, sub(limb.knee, limb.hip, scratchC), X);
  frameFrom(out[BONE.shin]!, limb.knee, sub(limb.ankle, limb.knee, scratchC), X);
  frameFrom(out[BONE.foot]!, limb.ankle, sub(limb.toe, limb.ankle, scratchC), X);
}

const mirror = (a: Vec3, out: Vec3): Vec3 => ((out.x = -a.x), (out.y = a.y), (out.z = a.z), out);

/** All bone frames for a pose. Left limbs are solved as mirrored right limbs, then mirrored back. */
export function solveBones(pose: Readonly<RiderPose>, out: BoneFrame[]): BoneFrame[] {
  const info = bindInfo();
  const p = pose.pelvis;
  frameFrom(out[BONE.pelvis]!, p, v(0, 1, 0), X);
  frameFrom(out[BONE.spine]!, p, sub(pose.neck, p, scratchC), X);
  // (The sim's neck and head stand on the midline, so its line leans only fore and aft.)
  const line = normalize(sub(pose.head, pose.neck, scratchC));
  const lean = Math.atan2(line.z, line.y) - HEAD_NOD;
  headUp.y = Math.cos(lean);
  headUp.z = Math.sin(lean);
  const along = HEAD_PIVOT - HEAD_DROP;
  headOrigin.x = pose.neck.x;
  headOrigin.y = pose.neck.y + line.y * along - headUp.y * HEAD_PIVOT;
  headOrigin.z = pose.neck.z + line.z * along - headUp.z * HEAD_PIVOT;
  frameFrom(out[BONE.head]!, headOrigin, headUp, X);
  solveLimb(pose.right, out, info);
  const l = pose.left;
  mirror(l.shoulder, mirrored.shoulder);
  mirror(l.elbow, mirrored.elbow);
  mirror(l.hand, mirrored.hand);
  mirror(l.hip, mirrored.hip);
  mirror(l.knee, mirrored.knee);
  mirror(l.ankle, mirrored.ankle);
  mirror(l.toe, mirrored.toe);
  solveLimb(mirrored, tmp, info);
  for (let i = 3; i <= 8; i++) {
    const s = tmp[i]!;
    const f = out[i + LEFT]!;
    mirror(s.o, f.o);
    // Mirror, then flip x so the basis stays right-handed: M_left = S · M_right · S.
    f.x.x = s.x.x; f.x.y = -s.x.y; f.x.z = -s.x.z;
    mirror(s.y, f.y);
    mirror(s.z, f.z);
    f.scale = s.scale;
  }
  return out;
}

/** Column-major 4x4 of a frame (with its stretch), as three.js Matrix4.fromArray reads it. */
export function frameMatrix(f: BoneFrame, out: Float32Array | number[], offset = 0): void {
  const s = f.scale;
  out[offset] = f.x.x; out[offset + 1] = f.x.y; out[offset + 2] = f.x.z; out[offset + 3] = 0;
  out[offset + 4] = f.y.x * s; out[offset + 5] = f.y.y * s; out[offset + 6] = f.y.z * s; out[offset + 7] = 0;
  out[offset + 8] = f.z.x; out[offset + 9] = f.z.y; out[offset + 10] = f.z.z; out[offset + 11] = 0;
  out[offset + 12] = f.o.x; out[offset + 13] = f.o.y; out[offset + 14] = f.o.z; out[offset + 15] = 1;
}

/** Bind-pose frames (forearm stretch is 1 by construction). */
export function bindFrames(): { pose: RiderPose; frames: BoneFrame[] } {
  bindInfo();
  const pose = poseFromLean(BIND_LEAN, createPose());
  return { pose, frames: solveBones(pose, createFrames()) };
}
