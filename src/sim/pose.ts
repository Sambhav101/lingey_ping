/**
 * Seated rider pose as a pure function of `lean`. No three.js: the physics and the renderer both
 * read this, so the body you see is the body that pumps the swing.
 *
 * Seat frame: origin at the centre of the plank top, +x rider's right, +y up the rope toward the
 * pivot, +z backward (the rider faces -z). Metres.
 */
import { DEG } from '../core/math';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/** One side of the body. */
export interface Limb {
  shoulder: Vec3;
  elbow: Vec3;
  hand: Vec3;
  hip: Vec3;
  knee: Vec3;
  ankle: Vec3;
  toe: Vec3;
}

export interface RiderPose {
  lean: number;
  /** Torso angle from the rope axis, radians, positive = leaning back. */
  torsoAngle: number;
  pelvis: Vec3;
  chest: Vec3;
  neck: Vec3;
  head: Vec3;
  /** Midpoint between the eyes. */
  eye: Vec3;
  left: Limb;
  right: Limb;
}

export const BODY = {
  trunk: 0.5,
  neckLength: 0.09,
  headOffset: 0.2,
  // (Shorter arms with the narrower shoulders: the hands keep their place on the ropes.)
  upperArm: 0.285,
  forearm: 0.255,
  thigh: 0.43,
  shin: 0.42,
  foot: 0.19,
  // (A young woman's: with the sleeves, some 40 cm across the shoulders.)
  shoulderHalfWidth: 0.158,
  hipHalfWidth: 0.087,
  // (The knees nearly together, the feet a little apart.)
  kneeHalfWidth: 0.092,
  ankleHalfWidth: 0.095,
  toeHalfWidth: 0.1,
} as const;

/**
 * The plank and ropes. Each rope runs from the plank end (±ropeHalfSpacing, 0, 0) through the hand
 * at (±gripX, gripY, gripZ) and up to the crossbar at (±ropeHalfSpacing, ropeLength, 0): the
 * rider's arms pull it forward and in a little, which also keeps the hands in their own view.
 */
export const SEAT = {
  ropeHalfSpacing: 0.245,
  gripX: 0.235,
  gripY: 0.62,
  gripZ: -0.12,
  width: 0.54,
  depth: 0.17,
  thickness: 0.04,
} as const;

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const vec = (): Vec3 => ({ x: 0, y: 0, z: 0 });
const set = (v: Vec3, x: number, y: number, z: number): void => {
  v.x = x;
  v.y = y;
  v.z = z;
};

function createLimb(): Limb {
  return {
    shoulder: vec(),
    elbow: vec(),
    hand: vec(),
    hip: vec(),
    knee: vec(),
    ankle: vec(),
    toe: vec(),
  };
}

export function createPose(): RiderPose {
  const pose: RiderPose = {
    lean: 0,
    torsoAngle: 0,
    pelvis: vec(),
    chest: vec(),
    neck: vec(),
    head: vec(),
    eye: vec(),
    left: createLimb(),
    right: createLimb(),
  };
  return poseFromLean(NEUTRAL_LEAN, pose);
}

/**
 * Two-bone inverse kinematics: place the elbow so both bone lengths hold, bending toward `pole`.
 * If the target is out of reach the chain is straightened toward it.
 */
export function solveElbow(
  root: Vec3,
  target: Vec3,
  upper: number,
  lower: number,
  pole: Vec3,
  out: Vec3,
): Vec3 {
  const dx = target.x - root.x;
  const dy = target.y - root.y;
  const dz = target.z - root.z;
  const raw = Math.hypot(dx, dy, dz) || 1e-6;
  const dist = Math.min(Math.max(raw, Math.abs(upper - lower) + 1e-6), upper + lower - 1e-6);
  const ux = dx / raw;
  const uy = dy / raw;
  const uz = dz / raw;
  const along = (upper * upper - lower * lower + dist * dist) / (2 * dist);
  const height = Math.sqrt(Math.max(upper * upper - along * along, 0));
  // Component of the pole direction perpendicular to the root->target line.
  const dot = pole.x * ux + pole.y * uy + pole.z * uz;
  let px = pole.x - dot * ux;
  let py = pole.y - dot * uy;
  let pz = pole.z - dot * uz;
  const pl = Math.hypot(px, py, pz) || 1;
  px /= pl;
  py /= pl;
  pz /= pl;
  set(out, root.x + ux * along + px * height, root.y + uy * along + py * height, root.z + uz * along + pz * height);
  return out;
}

const elbowPole = vec();

/** The lean of a rider sitting at rest (not pumping). */
export const NEUTRAL_LEAN = 0.35;

/** lean 0 = sitting up with legs tucked under; 1 = lying back with legs stretched forward. */
export function poseFromLean(lean: number, out: RiderPose): RiderPose {
  const t = Math.min(Math.max(lean, 0), 1);
  const torso = lerp(-4, 42, t) * DEG;
  out.lean = t;
  out.torsoAngle = torso;

  set(out.pelvis, 0, 0.1, 0.06);
  const up = Math.cos(torso);
  const back = Math.sin(torso);
  const p = out.pelvis;
  set(out.chest, 0, p.y + BODY.trunk * 0.62 * up, p.z + BODY.trunk * 0.62 * back);
  set(out.neck, 0, p.y + BODY.trunk * up, p.z + BODY.trunk * back);
  // The head stays closer to upright than the torso does.
  const headAngle = torso * 0.55;
  set(
    out.head,
    0,
    out.neck.y + BODY.headOffset * Math.cos(headAngle),
    out.neck.z + BODY.headOffset * Math.sin(headAngle),
  );
  set(out.eye, 0, out.head.y + 0.02, out.head.z - 0.085);

  const thighAngle = lerp(0, 13, t) * DEG; // above horizontal
  const shinAngle = lerp(-24, 76, t) * DEG; // forward of straight down
  for (const side of [-1, 1] as const) {
    const limb = side < 0 ? out.left : out.right;
    set(limb.shoulder, side * BODY.shoulderHalfWidth, out.neck.y - 0.045 * up, out.neck.z - 0.045 * back);
    set(limb.hand, side * SEAT.gripX, SEAT.gripY, SEAT.gripZ);
    // Elbows hang low and near the sides: held out they drew a figure twice as broad.
    set(elbowPole, side * 0.45, -1, 0.3);
    solveElbow(limb.shoulder, limb.hand, BODY.upperArm, BODY.forearm, elbowPole, limb.elbow);

    set(limb.hip, side * BODY.hipHalfWidth, p.y, p.z);
    set(
      limb.knee,
      side * BODY.kneeHalfWidth,
      p.y + BODY.thigh * Math.sin(thighAngle),
      p.z - BODY.thigh * Math.cos(thighAngle),
    );
    set(
      limb.ankle,
      side * BODY.ankleHalfWidth,
      limb.knee.y - BODY.shin * Math.cos(shinAngle),
      limb.knee.z - BODY.shin * Math.sin(shinAngle),
    );
    // The foot stays roughly square to the shin, toes slightly pointed.
    const footAngle = shinAngle + 80 * DEG;
    set(
      limb.toe,
      side * BODY.toeHalfWidth,
      limb.ankle.y - BODY.foot * Math.cos(footAngle),
      limb.ankle.z - BODY.foot * Math.sin(footAngle),
    );
  }
  return out;
}

export interface PointMass {
  mass: number;
  y: number;
  z: number;
}

export const RIDER_MASS = 65;
export const PLANK_MASS = 3;

/** Segment mass fractions of body mass (approximate textbook anthropometry; they sum to 1). */
const FRACTION = {
  head: 0.081,
  trunk: 0.497,
  upperArm: 0.028,
  forearmHand: 0.022,
  thigh: 0.1,
  shank: 0.0465,
  foot: 0.0145,
} as const;

/** Head, trunk (2), five limb segments per side (2 each), plank. */
export const MASS_COUNT = 1 + 2 + 5 * 2 * 2 + 1;

/** Two half masses here reproduce a uniform rod's mass, centre and moment of inertia exactly. */
const ROD_POINTS = [0.5 - 0.5 / Math.sqrt(3), 0.5 + 0.5 / Math.sqrt(3)] as const;

export function createMasses(): PointMass[] {
  return Array.from({ length: MASS_COUNT }, () => ({ mass: 0, y: 0, z: 0 }));
}

/** The pose reduced to point masses in the swing plane (the physics ignores x). */
export function massesFromPose(pose: RiderPose, out: PointMass[]): PointMass[] {
  let i = 0;
  const put = (mass: number, a: Vec3, b: Vec3): void => {
    for (const t of ROD_POINTS) {
      const m = out[i++]!;
      m.mass = mass / 2;
      m.y = a.y + (b.y - a.y) * t;
      m.z = a.z + (b.z - a.z) * t;
    }
  };
  const head = out[i++]!;
  head.mass = RIDER_MASS * FRACTION.head;
  head.y = pose.head.y;
  head.z = pose.head.z;
  put(RIDER_MASS * FRACTION.trunk, pose.pelvis, pose.neck);
  for (const limb of [pose.left, pose.right]) {
    put(RIDER_MASS * FRACTION.upperArm, limb.shoulder, limb.elbow);
    put(RIDER_MASS * FRACTION.forearmHand, limb.elbow, limb.hand);
    put(RIDER_MASS * FRACTION.thigh, limb.hip, limb.knee);
    put(RIDER_MASS * FRACTION.shank, limb.knee, limb.ankle);
    put(RIDER_MASS * FRACTION.foot, limb.ankle, limb.toe);
  }
  const plank = out[i]!;
  plank.mass = PLANK_MASS;
  plank.y = -SEAT.thickness / 2;
  plank.z = 0;
  return out;
}
