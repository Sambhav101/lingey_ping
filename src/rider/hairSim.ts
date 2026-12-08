/**
 * Long-hair guide strands, simulated in the SEAT frame (src/sim/pose.ts). Pure; no three.js.
 *
 * Each guide is a chain of particles rooted on the scalp. Two root particles ride the head; the
 * rest fall along the apparent gravity of the swinging seat and are dragged by the air felt by
 * the rider (src/sim/breeze.ts). Length is kept exactly by follow-the-leader projection with its
 * velocity correction (Müller et al. 2012, "Fast Simulation of Inextensible Hair and Fur"), and
 * particles are pushed out of the head and body shapes each substep.
 *
 * Head-local frame (src/rider/anchors.ts): origin at the skull centre, x = rider's right,
 * y = up through the crown, z = toward the back of the head.
 */
import { clamp } from '../core/math';
import { noise3, createRandom } from '../core/random';
import type { RiderPose, Vec3 } from '../sim/pose';
import type { Capsule, RiderColliders, Sphere } from './anchors';
import { BONE, toSeat, type BoneFrame } from './skeleton';

/** Scalp ellipsoid the hair grows from (head-local; the shell of the body's hair cap). */
export const SCALP_CENTRE: Readonly<Vec3> = { x: 0, y: 0.013, z: 0.006 };
export const SCALP_RADII: Readonly<Vec3> = { x: 0.083, y: 0.106, z: 0.105 };
/** Particles keep this far outside every body shape (hair thickness), metres. */
export const HAIR_MARGIN = 0.005;

export interface HeadFrame {
  origin: Vec3;
  x: Vec3;
  y: Vec3;
  z: Vec3;
}

export interface HairInput {
  head: HeadFrame;
  /** Apparent gravity at the seat origin, seat frame, m/s². */
  gravity: Vec3;
  /** Swing angular velocity and acceleration, rad/s, rad/s² (apparent gravity varies with height). */
  omega: number;
  alpha: number;
  /** Air velocity felt by the rider, seat frame, m/s. */
  wind: Vec3;
  /** Simulation time, s (drives turbulence; repeatable). */
  time: number;
  /** Body shapes (seat frame), already at the cloth/skin surface. */
  capsules: Capsule[];
  spheres: Sphere[];
  /** Strength of per-strand turbulence, 0 = smooth air. */
  turbulence: number;
}

export interface HairSim {
  readonly guides: number;
  readonly points: number;
  /** Root on the scalp, head-local, 3 per guide. */
  readonly rootLocal: Float32Array;
  /** Direction of the first segment, head-local, 3 per guide. */
  readonly rootDir: Float32Array;
  /** Segment length per guide, m. */
  readonly segment: Float32Array;
  /** Particle positions, seat frame, (guide * points + i) * 3. */
  readonly position: Float32Array;
  readonly velocity: Float32Array;
  /** Advance by dt seconds (fixed substeps; dt = 0 does nothing). */
  step(input: HairInput, dt: number): void;
  /** Lay every strand straight along the current forces (used on the first frame). */
  reset(input: HairInput): void;
}

const SUBSTEP = 1 / 120;
const MAX_SUBSTEPS = 8;
/**
 * Air drag on a lock of hair: linear and quadratic parts, 1/s and 1/m. A lock about 1 cm across
 * holds some 30 g of hair per metre; a cylinder that wide (Cd ~1.1 at Re ~1000) takes
 * 0.5 * 1.2 * 1.1 * 0.01 / 0.03 ~ 0.2 v^2 m/s^2 [calc]. So a 2-4 m/s valley breeze swings it only
 * 5-20 degrees off the vertical, while the 10 m/s of the swing's bottom streams it back.
 */
export const DRAG_LINEAR = 0.1;
export const DRAG_QUADRATIC = 0.19;
/**
 * Eddies in the air round the hair, as fractions of the air speed. With the air from ahead the
 * hair hangs in the wake of the head and back, where vortices shed from either side swing the air
 * across the flow more than they gust along it. Large eddies (`size` apart over the scalp, so
 * neighbouring locks share them) pass at `rate + rateGain * speed` per second, near the half to
 * one hertz a hanging lock swings at, so whole groups of locks stir and swing; small ones (`fine`)
 * stir each lock on its own. noise3 has an RMS of 0.37, so the air across is about a third of
 * its speed (my estimate for a near wake, not measured). Round 7: one fast noise per lock at 0.3 of
 * the air speed (RMS 11%, time scale 0.3 s, well above a lock's swing) moved the tips across the
 * view some 2 cm/s at rest, and the hair read as one stiff curtain.
 */
export const EDDY = { across: 0.9, along: 0.45, up: 0.3, fine: 0.3, size: 0.05, rate: 0.4, rateGain: 0.15 } as const;
/** Follow-the-leader velocity correction (0 = none, 1 = full). */
const FTL_DAMP = 0.9;
/** Fraction of velocity a particle in contact keeps each substep. */
const CONTACT_KEEP = 0.7;
/** Hair-to-hair friction, 1/s. */
const HAIR_FRICTION = 0.8;

/** Unit direction (head-local) is on the hair-covered part of the scalp. */
export function onScalp(d: Readonly<Vec3>): boolean {
  const front = -d.z;
  if (front > 0) return d.y > 0.2 + 0.5 * front;
  // Above and behind the ears.
  if (Math.abs(d.x) > 0.75 && front > -0.3) return d.y > 0.12;
  return d.y > -0.55 + 0.3 * Math.abs(d.x);
}

/** Scalp point and outward normal for a unit direction, head-local. */
export function scalpPoint(d: Readonly<Vec3>, out: Vec3, normal?: Vec3): Vec3 {
  out.x = SCALP_CENTRE.x + SCALP_RADII.x * d.x;
  out.y = SCALP_CENTRE.y + SCALP_RADII.y * d.y;
  out.z = SCALP_CENTRE.z + SCALP_RADII.z * d.z;
  if (normal) {
    const nx = d.x / SCALP_RADII.x, ny = d.y / SCALP_RADII.y, nz = d.z / SCALP_RADII.z;
    const l = Math.hypot(nx, ny, nz);
    normal.x = nx / l;
    normal.y = ny / l;
    normal.z = nz / l;
  }
  return out;
}

/**
 * Heights on the scalp (the y of the unit direction from its centre) for the centre parting: above
 * `clear` no hair roots in it, above `comb` (from the crown back) hair is combed out to its side, above `ownSide` a lock
 * stays on its guide's side of it, above `noFly` no flyaway stands off.
 */
export const PARTING_HEIGHT = { clear: 0.3, comb: 0.45, ownSide: 0.5, noFly: 0.55 } as const;
/**
 * How far back the parting runs (the z of the unit direction): hair beside it is combed out to its
 * side up to `full` and not at all from `gone`, about where the cap's painted parting fades out
 * (materials.ts). A real centre parting ends at the crown; behind it the hair falls over the back.
 */
export const PARTING_BACK = { full: 0.2, gone: 0.55 } as const;

/** Combed direction at a root: away from a centre parting, down and back, lifted a little. */
export function combDirection(d: Readonly<Vec3>, n: Readonly<Vec3>, out: Vec3): Vec3 {
  const front = Math.max(-d.z, 0);
  // (Behind the crown the hair falls rather than being combed out backward; at the temples it is
  // swept back behind the ears, which leaves the cheeks clear.)
  // (On top, hair beside the parting is combed out to its own side: straight back along the
  // midline, the two sides met behind the crown and twisted into a knot.)
  // (Only from the crown back: at the front it swept the hair off both sides of the parting and
  // left the cap bare there.)
  // (And only as far back as the parting runs: combed out all the way down the back of the head,
  // the two sides left a bare strip 2-3 cm wide from the crown down, seen from above or behind
  // at a high swing. Owner, 2026-12-08.)
  const behind = clamp((PARTING_BACK.gone - d.z) / (PARTING_BACK.gone - PARTING_BACK.full), 0, 1);
  const parted = Math.max(d.y - PARTING_HEIGHT.comb, 0) * 1.6 * Math.max(1 - Math.abs(d.x) / 0.45, 0) * clamp((d.z + 0.35) / 0.4, 0, 1) * behind;
  // From the front of the top, hair goes back over the head, a little to its side. (Aimed down and
  // back, flattening that onto the scalp there left only its sideways part: nothing covered the
  // top of the head behind the hairline.)
  const overTop = Math.min(Math.max((front - 0.2) / 0.4, 0), 1) * Math.min(Math.max((d.y - PARTING_HEIGHT.comb) / 0.3, 0), 1);
  let x = d.x * 1.5 + (d.x < 0 ? -1 : 1) * (parted + 0.35 * overTop), y = -0.9 + 1.55 * overTop, z = 0.12 + 1.6 * front + 0.6 * Math.max(Math.abs(d.x) - 0.45, 0);
  const k = x * n.x + y * n.y + z * n.z;
  x -= k * n.x;
  y -= k * n.y;
  z -= k * n.z;
  const l = Math.hypot(x, y, z) || 1;
  out.x = (x / l) + n.x * 0.12;
  out.y = (y / l) + n.y * 0.12;
  out.z = (z / l) + n.z * 0.12;
  const m = Math.hypot(out.x, out.y, out.z);
  out.x /= m;
  out.y /= m;
  out.z /= m;
  return out;
}

/** Evenly spread unit directions over the scalp (Fibonacci sphere, filtered). */
export function scalpDirections(count: number): Vec3[] {
  // Oversample the sphere until `count` land on the scalp.
  let total = count * 2;
  for (;;) {
    const out: Vec3[] = [];
    const golden = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < total; i++) {
      const y = 1 - (2 * (i + 0.5)) / total;
      const r = Math.sqrt(1 - y * y);
      const a = golden * i;
      const d = { x: Math.cos(a) * r, y, z: Math.sin(a) * r };
      if (onScalp(d)) out.push(d);
    }
    if (out.length >= count) return out.slice(0, count);
    total = Math.ceil(total * 1.15);
  }
}

/**
 * Guides set along the front hairline, either side of the parting: the evenly spread ones start a
 * few centimetres back from it, which left bare cap from the hairline up.
 */
export function hairlineDirections(): Vec3[] {
  return [0.07, 0.2, 0.34, 0.48].flatMap((x) => [1, -1].map((side) => ({ x: side * x, y: 0.6, z: -Math.sqrt(1 - x * x - 0.36) })));
}

/**
 * Guides along both edges of the centre parting, from the hairline back to the crown. A lock
 * is drawn as its guide moved across the guide's own direction (hair.ts), so hair combed out from
 * the parting starts no nearer to it than its guide's root: with only the evenly spread guides,
 * 0.5-1.2 cm off it on one side, the parting showed as a bare band 1-2.5 cm wide. (Not past
 * z = 0.34: a pair at the crown itself, combed down, swung out in loops across the back at a peak.)
 */
export function partingDirections(): Vec3[] {
  return [-0.6, -0.36, -0.12, 0.12, 0.34].flatMap((z) => [1, -1].map((side) => ({ x: side * 0.035, y: Math.sqrt(1 - 0.035 * 0.035 - z * z), z })));
}

/** Guides of the full head of hair: 120 spread evenly, the rest along the hairline and the parting. */
export const HAIR_GUIDES = 120 + hairlineDirections().length + partingDirections().length;

export interface HairOptions {
  guides?: number;
  points?: number;
  seed?: number;
}

export function createHairSim(options: HairOptions = {}): HairSim {
  const guides = options.guides ?? HAIR_GUIDES;
  const points = options.points ?? 18;
  const random = createRandom(options.seed ?? 4021);
  const rootLocal = new Float32Array(guides * 3);
  const rootDir = new Float32Array(guides * 3);
  const segment = new Float32Array(guides);
  const drag = new Float32Array(guides);
  const position = new Float32Array(guides * points * 3);
  const velocity = new Float32Array(guides * points * 3);
  const previous = new Float32Array(points * 3);
  const correction = new Float32Array(points * 3);
  const touching = new Uint8Array(points);
  const bend = new Float32Array(points * 3);
  const turbulence = new Float32Array(guides * points * 3);

  const p: Vec3 = { x: 0, y: 0, z: 0 };
  const n: Vec3 = { x: 0, y: 0, z: 0 };
  const c: Vec3 = { x: 0, y: 0, z: 0 };
  // (Only a full head of hair takes the hairline's and the parting's: the small sims the tests run
  // stay evenly spread.)
  const edges = guides >= 64 ? [...hairlineDirections(), ...partingDirections()] : [];
  [...scalpDirections(guides - edges.length), ...edges].forEach((d, g) => {
    scalpPoint(d, p, n);
    combDirection(d, n, c);
    rootLocal.set([p.x, p.y, p.z], g * 3);
    rootDir.set([c.x, c.y, c.z], g * 3);
    // Mid-back length, a little shorter round the face; locks catch the air differently.
    const front = Math.max(-d.z, 0);
    // Tips reach mid-back: roots low on the head need less length.
    const length = 0.54 + 0.04 * random() - 0.14 * (1 - d.y) - 0.1 * front;
    segment[g] = length / (points - 1);
    // (Light locks fly out and heavy ones hang back: they part in the wind instead of moving as a sheet.)
    drag[g] = 0.6 + 0.75 * random();
  });

  // Seat-frame position of a head-local point.
  const toHead = (h: HeadFrame, x: number, y: number, z: number, o: number, out: Float32Array): void => {
    out[o] = h.origin.x + h.x.x * x + h.y.x * y + h.z.x * z;
    out[o + 1] = h.origin.y + h.x.y * x + h.y.y * y + h.z.y * z;
    out[o + 2] = h.origin.z + h.x.z * x + h.y.z * y + h.z.z * z;
  };
  const rootSeat = (h: HeadFrame, g: number, out: Float32Array, o: number): void => {
    const r = g * 3;
    toHead(h, rootLocal[r]!, rootLocal[r + 1]!, rootLocal[r + 2]!, o, out);
    const s = segment[g]!;
    toHead(h, rootLocal[r]! + rootDir[r]! * s, rootLocal[r + 1]! + rootDir[r + 1]! * s, rootLocal[r + 2]! + rootDir[r + 2]! * s, o + 3, out);
  };

  // --- Collision: push the particle at `o` out of the head ellipsoid and every body shape. ---
  function collide(input: HairInput, h: HeadFrame, o: number): boolean {
    let hit = false;
    // Head ellipsoid (inflated), in head-local coordinates scaled to a unit sphere.
    const dx = position[o]! - h.origin.x, dy = position[o + 1]! - h.origin.y, dz = position[o + 2]! - h.origin.z;
    const lx = dx * h.x.x + dy * h.x.y + dz * h.x.z - SCALP_CENTRE.x;
    const ly = dx * h.y.x + dy * h.y.y + dz * h.y.z - SCALP_CENTRE.y;
    const lz = dx * h.z.x + dy * h.z.y + dz * h.z.z - SCALP_CENTRE.z;
    const rx = SCALP_RADII.x + HAIR_MARGIN, ry = SCALP_RADII.y + HAIR_MARGIN, rz = SCALP_RADII.z + HAIR_MARGIN;
    const e = Math.hypot(lx / rx, ly / ry, lz / rz);
    if (e < 1 && e > 1e-6) {
      const k = 1 / e - 1;
      const ox = lx * k, oy = ly * k, oz = lz * k;
      position[o] = position[o]! + h.x.x * ox + h.y.x * oy + h.z.x * oz;
      position[o + 1] = position[o + 1]! + h.x.y * ox + h.y.y * oy + h.z.y * oz;
      position[o + 2] = position[o + 2]! + h.x.z * ox + h.y.z * oy + h.z.z * oz;
      hit = true;
    }
    // Shapes overlap (back, chest, shoulders): leaving one can enter another, so repeat.
    for (let pass = 0; pass < 3; pass++) {
      let moved = false;
      for (const s of input.spheres) moved = pushOut(o, s.c, s.c, s.r + HAIR_MARGIN) || moved;
      for (const cap of input.capsules) moved = pushOut(o, cap.a, cap.b, cap.r + HAIR_MARGIN) || moved;
      if (!moved) break;
      hit = true;
    }
    return hit;
  }

  function pushOut(o: number, a: Vec3, b: Vec3, r: number): boolean {
    const px = position[o]!, py = position[o + 1]!, pz = position[o + 2]!;
    const abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
    const ab2 = abx * abx + aby * aby + abz * abz;
    let t = ab2 > 0 ? ((px - a.x) * abx + (py - a.y) * aby + (pz - a.z) * abz) / ab2 : 0;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const qx = px - (a.x + abx * t), qy = py - (a.y + aby * t), qz = pz - (a.z + abz * t);
    const d2 = qx * qx + qy * qy + qz * qz;
    if (d2 >= r * r) return false;
    const d = Math.sqrt(d2);
    if (d < 1e-9) return false;
    const k = r / d - 1;
    position[o] = px + qx * k;
    position[o + 1] = py + qy * k;
    position[o + 2] = pz + qz * k;
    return true;
  }

  /** Place particle o exactly one segment from particle o - 3; returns nothing. */
  function follow(o: number, s: number): void {
    const ax = position[o - 3]!, ay = position[o - 2]!, az = position[o - 1]!;
    const dx = position[o]! - ax, dy = position[o + 1]! - ay, dz = position[o + 2]! - az;
    const l = Math.hypot(dx, dy, dz);
    if (l < 1e-9) {
      position[o + 1] = ay - s;
      return;
    }
    const k = s / l;
    position[o] = ax + dx * k;
    position[o + 1] = ay + dy * k;
    position[o + 2] = az + dz * k;
  }

  function substep(input: HairInput, head: HeadFrame, hdt: number): void {
    const gx = input.gravity.x, gy0 = input.gravity.y, gz0 = input.gravity.z;
    const w2 = input.omega * input.omega, al = input.alpha;
    for (let g = 0; g < guides; g++) {
      const base = g * points * 3;
      rootSeat(head, g, position, base);
      for (let k = 0; k < 6; k++) velocity[base + k] = 0;
      const s = segment[g]!;
      const dg = drag[g]!;
      // Integrate forces.
      for (let i = 2; i < points; i++) {
        const o = base + i * 3;
        const j = i * 3;
        previous[j] = position[o]!;
        previous[j + 1] = position[o + 1]!;
        previous[j + 2] = position[o + 2]!;
        const vx = velocity[o]!, vy = velocity[o + 1]!, vz = velocity[o + 2]!;
        const ax = input.wind.x + turbulence[o]! - vx;
        const ay = input.wind.y + turbulence[o + 1]! - vy;
        const az = input.wind.z + turbulence[o + 2]! - vz;
        const sp = Math.hypot(ax, ay, az);
        // Lighter, freer tips catch more air than the roots.
        const kd = dg * (DRAG_LINEAR + DRAG_QUADRATIC * sp) * (0.55 + 0.45 * (i / (points - 1)));
        const y = position[o + 1]!;
        let nvx = vx + (gx + kd * ax) * hdt;
        let nvy = vy + (gy0 + y * w2 + kd * ay) * hdt;
        let nvz = vz + (gz0 - y * al + kd * az) * hdt;
        // Implicit-ish drag clamp: never overshoot the air velocity in one step.
        if (kd * hdt > 1) {
          nvx = input.wind.x;
          nvy = input.wind.y;
          nvz = input.wind.z;
        }
        position[o] = position[o]! + nvx * hdt;
        position[o + 1] = position[o + 1]! + nvy * hdt;
        position[o + 2] = position[o + 2]! + nvz * hdt;
        // A little bending stiffness near the root: pull toward the straight continuation.
        const stiff = 0.1 * Math.pow(1 - i / points, 2);
        const p1 = o - 3, p2 = o - 6;
        // (A shape correction, not a force: it is kept out of the velocity, or it feeds energy in.)
        bend[j] = stiff * (2 * position[p1]! - position[p2]! - position[o]!);
        bend[j + 1] = stiff * (2 * position[p1 + 1]! - position[p2 + 1]! - position[o + 1]!);
        bend[j + 2] = stiff * (2 * position[p1 + 2]! - position[p2 + 2]! - position[o + 2]!);
        position[o] = position[o]! + bend[j]!;
        position[o + 1] = position[o + 1]! + bend[j + 1]!;
        position[o + 2] = position[o + 2]! + bend[j + 2]!;
        // Keep out of the body, then restore length from the particle before (twice).
        // Only the length correction feeds the velocity fix-up (a resting contact must not).
        correction[j] = correction[j + 1] = correction[j + 2] = 0;
        touching[i] = 0;
        for (let pass = 0; pass < 2; pass++) {
          if (collide(input, head, o)) touching[i] = 1;
          const bx = position[o]!, by = position[o + 1]!, bz = position[o + 2]!;
          follow(o, s);
          correction[j] = correction[j]! + position[o]! - bx;
          correction[j + 1] = correction[j + 1]! + position[o + 1]! - by;
          correction[j + 2] = correction[j + 2]! + position[o + 2]! - bz;
        }
      }
      // Velocities from the motion, with the follow-the-leader correction of the next particle.
      for (let i = 2; i < points; i++) {
        const o = base + i * 3;
        const j = i * 3;
        for (let a = 0; a < 3; a++) {
          // Skip the fix-up where the next particle rests on the body: there the length
          // correction only undoes the contact push and would read as motion.
          const next = i + 1 < points && !touching[i + 1] && !touching[i] ? correction[j + 3 + a]! : 0;
          velocity[o + a] = (position[o + a]! - previous[j + a]! - bend[j + a]! - FTL_DAMP * next) / hdt;
        }
        // Friction between neighbouring hairs slows any motion relative to the head a little.
        const keep = 1 - HAIR_FRICTION * hdt;
        velocity[o] = velocity[o]! * keep;
        velocity[o + 1] = velocity[o + 1]! * keep;
        velocity[o + 2] = velocity[o + 2]! * keep;
        // Hair resting on the body grips the cloth a little (friction).
        if (touching[i]) {
          velocity[o] = velocity[o]! * CONTACT_KEEP;
          velocity[o + 1] = velocity[o + 1]! * CONTACT_KEEP;
          velocity[o + 2] = velocity[o + 2]! * CONTACT_KEEP;
        }
      }
    }
  }

  // The head at the end of the last step, and between it and this one's, for each substep.
  const lastHead = createHeadFrame();
  const head = createHeadFrame();
  let headKnown = false;

  // Phase of the large eddies, advanced with the air speed (they pass faster in faster air).
  let eddyPhase = 0;
  // Weights of the root's and the tip's large eddy down a lock, blended so their sum keeps its
  // strength (a plain blend of two unrelated eddies is half as strong in the middle).
  const eddyMix = new Float32Array(points * 2);
  for (let i = 2; i < points; i++) {
    const k = (i - 2) / (points - 3);
    const w = 1 / Math.hypot(1 - k, k);
    eddyMix[i * 2] = (1 - k) * w;
    eddyMix[i * 2 + 1] = k * w;
  }

  function updateTurbulence(input: HairInput, dt: number): void {
    const w = input.wind;
    const speed = Math.hypot(w.x, w.y, w.z);
    // Eddies scale with the air speed: still air at a peak leaves the hair to float, not scatter.
    const amount = input.turbulence * speed;
    eddyPhase += dt * (EDDY.rate + EDDY.rateGain * speed);
    // Level directions along the air and across it (seat frame).
    const level = Math.hypot(w.x, w.z);
    const lx = level > 1e-6 ? w.x / level : 0;
    const lz = level > 1e-6 ? w.z / level : 1;
    for (let g = 0; g < guides; g++) {
      // Locks rooted close together hang close together and share the large eddies. Those are
      // taken at the root (the head's wake) and at the tip (the back's), and blended between, so a
      // lock bends instead of swinging as a straight rod.
      const r = g * 3;
      const ex = rootLocal[r]! / EDDY.size, ey = rootLocal[r + 1]! / EDDY.size;
      const s = eddyPhase + rootLocal[r + 2]! / EDDY.size;
      const across0 = EDDY.across * noise3(s, ex, ey), across1 = EDDY.across * noise3(s + 0.9, ex, ey);
      const along0 = EDDY.along * noise3(s + 31.7, ex, ey + 17.3), along1 = EDDY.along * noise3(s + 32.6, ex, ey + 17.3);
      const up0 = EDDY.up * noise3(s + 63.1, ex + 9.1, ey), up1 = EDDY.up * noise3(s + 64, ex + 9.1, ey);
      for (let i = 2; i < points; i++) {
        const o = (g * points + i) * 3;
        const m0 = eddyMix[i * 2]!, m1 = eddyMix[i * 2 + 1]!;
        // The small eddies travel down the lock, so neighbouring particles move together, guides apart.
        const u = input.time * 3.1 - i * 0.35 + g * 7.13;
        const across = amount * (across0 * m0 + across1 * m1 + EDDY.fine * noise3(u, g * 1.71, 0.5));
        const along = amount * (along0 * m0 + along1 * m1 + EDDY.fine * 0.8 * noise3(u, g * 1.71, 17.5));
        turbulence[o] = lz * across + lx * along;
        turbulence[o + 1] = amount * (up0 * m0 + up1 * m1 + EDDY.fine * 0.6 * noise3(u, g * 1.71, 9.5));
        turbulence[o + 2] = lz * along - lx * across;
      }
    }
  }

  return {
    guides,
    points,
    rootLocal,
    rootDir,
    segment,
    position,
    velocity,
    step(input, dt) {
      if (!(dt > 0)) return;
      updateTurbulence(input, dt);
      const count = Math.min(Math.ceil(dt / SUBSTEP - 1e-6), MAX_SUBSTEPS);
      const h = Math.min(dt / count, SUBSTEP * 1.5);
      if (!headKnown) copyHead(input.head, lastHead);
      headKnown = true;
      // The head moves through the frame, not all at its first substep: a jump there and a stop
      // for the rest yanked the hair each frame, and at a peak (little gravity or air to straighten
      // it) the yanks folded the strands into zig-zags as the rider sat up (owner, 2026-12-08).
      for (let k = 0; k < count; k++) {
        blendHead(lastHead, input.head, (k + 1) / count, head);
        substep(input, head, h);
      }
      copyHead(input.head, lastHead);
    },
    reset(input) {
      copyHead(input.head, lastHead);
      headKnown = true;
      velocity.fill(0);
      turbulence.fill(0);
      eddyPhase = 0;
      // Straight along gravity plus drag at rest (the direction a lock would settle toward).
      const kd = (DRAG_LINEAR + DRAG_QUADRATIC * Math.hypot(input.wind.x, input.wind.y, input.wind.z)) * 0.8;
      let fx = input.gravity.x + kd * input.wind.x;
      let fy = input.gravity.y + kd * input.wind.y;
      let fz = input.gravity.z + kd * input.wind.z;
      const l = Math.hypot(fx, fy, fz) || 1;
      fx /= l;
      fy /= l;
      fz /= l;
      for (let g = 0; g < guides; g++) {
        const base = g * points * 3;
        rootSeat(input.head, g, position, base);
        for (let i = 2; i < points; i++) {
          const o = base + i * 3;
          position[o] = position[o - 3]! + fx * segment[g]!;
          position[o + 1] = position[o - 2]! + fy * segment[g]!;
          position[o + 2] = position[o - 1]! + fz * segment[g]!;
          collide(input, input.head, o);
          follow(o, segment[g]!);
        }
      }
    },
  };
}

const createHeadFrame = (): HeadFrame => ({ origin: { x: 0, y: 0, z: 0 }, x: { x: 1, y: 0, z: 0 }, y: { x: 0, y: 1, z: 0 }, z: { x: 0, y: 0, z: 1 } });
const HEAD_KEYS = ['origin', 'x', 'y', 'z'] as const;

function copyHead(from: Readonly<HeadFrame>, to: HeadFrame): void {
  for (const key of HEAD_KEYS) Object.assign(to[key], from[key]);
}

/** `out` = the head part way (f = 0..1) from `a` to `b`; the axes are blended, not renormalised (they turn little in a frame). */
function blendHead(a: Readonly<HeadFrame>, b: Readonly<HeadFrame>, f: number, out: HeadFrame): void {
  for (const key of HEAD_KEYS) {
    out[key].x = a[key].x + (b[key].x - a[key].x) * f;
    out[key].y = a[key].y + (b[key].y - a[key].y) * f;
    out[key].z = a[key].z + (b[key].z - a[key].z) * f;
  }
}

/** Storage for `hairShapes`: 11 capsules. */
export function createHairShapes(): Capsule[] {
  return Array.from({ length: 11 }, () => ({ a: { x: 0, y: 0, z: 0 }, b: { x: 0, y: 0, z: 0 }, r: 0 }));
}

function copyCapsule(dst: Capsule, src: Capsule): void {
  Object.assign(dst.a, src.a);
  Object.assign(dst.b, src.b);
  dst.r = src.r;
}

function limbCapsule(dst: Capsule, from: Vec3, to: Vec3, r: number): void {
  Object.assign(dst.a, from);
  Object.assign(dst.b, to);
  dst.r = r;
}

/**
 * Body shapes for the hair: the rider's own colliders plus the torso and both upper arms, all
 * in the seat frame. Fills `out` (length 11) without allocating.
 */
export function hairShapes(pose: Readonly<RiderPose>, frames: readonly BoneFrame[], rc: RiderColliders, out: Capsule[]): Capsule[] {
  copyCapsule(out[0]!, rc.neck);
  copyCapsule(out[1]!, rc.shoulders[0]);
  copyCapsule(out[2]!, rc.shoulders[1]);
  copyCapsule(out[3]!, rc.back[0]!);
  copyCapsule(out[4]!, rc.back[1]!);
  const S = frames[BONE.spine]!;
  // Chest and belly (front of the top).
  toSeat(S, 0, 0.14, -0.02, out[5]!.a);
  toSeat(S, 0, 0.33, -0.02, out[5]!.b);
  out[5]!.r = 0.125;
  limbCapsule(out[6]!, pose.left.shoulder, pose.left.elbow, 0.042);
  limbCapsule(out[7]!, pose.right.shoulder, pose.right.elbow, 0.042);
  limbCapsule(out[8]!, pose.left.elbow, pose.left.hand, 0.035);
  limbCapsule(out[9]!, pose.right.elbow, pose.right.hand, 0.035);
  // The hair's own body: a lock cannot pack tighter round the neck than the hair under it.
  Object.assign(out[10]!.a, rc.head.origin);
  Object.assign(out[10]!.b, rc.neck.a);
  out[10]!.r = 0.082;
  return out;
}

/** Face and jaw spheres in head-local coordinates (the scalp ellipsoid covers the skull). */
export const FACE_SPHERES_LOCAL: ReadonlyArray<Readonly<Sphere>> = [
  { c: { x: 0, y: -0.06, z: -0.035 }, r: 0.06 },
  { c: { x: 0, y: -0.01, z: -0.05 }, r: 0.065 },
];
