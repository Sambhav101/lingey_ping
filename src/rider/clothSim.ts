/**
 * The slow part of cloth in the wind: a hanging panel or scarf end as a damped pendulum in the
 * SEAT frame (src/sim/pose.ts), pushed by the air the rider moves through and falling along the
 * swing's apparent gravity, so it is light and floats at the top of the arc and hangs heavy at
 * the bottom. The fast part (ripples running to the hems) is drawn on top of this by the cloth
 * materials. Pure; no three.js.
 */
import { noise3 } from '../core/random';
import type { Vec3 } from '../sim/pose';
import { clamp, smoothstep } from '../core/math';

export interface Sway {
  /** Angle off the hang, rad: sideways (+ = toward the rider's right) and backward (+ = behind). */
  x: number;
  z: number;
  /** Their rates, rad/s. */
  vx: number;
  vz: number;
}

export interface SwayOptions {
  /** Hinge to hem, m. */
  length: number;
  /** Air drag per unit mass, 1/m (acceleration = drag * speed²): light cloth has more. */
  drag: number;
  /** Damping ratio of the cloth's own friction (the air adds its own). */
  damping: number;
  /** How far it can swing forward, rad: the plank and the body are in the way there. */
  forward: number;
  /** How far it can swing back, rad (default SWAY_LIMIT): the chest is behind the dupatta's loop. */
  backward?: number;
  /** How far behind true down it can trail, rad (no limit if unset), however the swing tilts the ropes (if they lean further, it hangs along them). */
  level?: number;
  /** Its share of the eddies in the air (0 = smooth air) and which ones (any number). */
  gusts: number;
  seed: number;
}

/**
 * Where the dupatta's ends start to swing, in metres of cloth from the middle of the chest
 * (dupatta.ts metric): just past the top of the shoulder (0.32 m), so all of it down the back
 * swings off it with its pendulum (materials.ts createDupattaMaterial), and only what lies over the
 * shoulder stays put. (Its inner edge, down the back, swings out from under the hair: held there,
 * the strip stayed stuck to the back.)
 */
export const SCARF_HINGE_ALONG = 0.33;

/** How far the dupatta's ends may trail behind true down, rad (46 degrees): further, they read as streaming out level. */
export const SCARF_TRAIL = 0.8;

/**
 * The kurta's back panel (cotton, short) and the two ends of the dupatta (voile, long: from the
 * hinge to the hems, which are 1.25 and 1.16 m of cloth from the middle of the chest, dupatta.ts; the
 * back is in front of them, so they do not swing forward). The ends' drag is set low, so at the bottom
 * of a high swing they trail at an angle (20 to 40 degrees off the ropes), not level as a light voile
 * in an 11 m/s wind would, and never past SCARF_TRAIL. The eddies are strong (gusts near the ground swing a third or more
 * either way of the mean): with weak ones a hanging panel just leaned back in the breeze and stood still there.
 */
export const PANEL_SWAY: SwayOptions = { length: 0.15, drag: 0.28, damping: 0.22, forward: 0.05, gusts: 0.5, seed: 3.1 };
export const SCARF_SWAY: readonly [SwayOptions, SwayOptions] = [
  { length: 1.25 - SCARF_HINGE_ALONG, drag: 0.14, damping: 0.16, forward: 0, level: SCARF_TRAIL, gusts: 0.6, seed: 11.7 },
  { length: 1.16 - SCARF_HINGE_ALONG, drag: 0.15, damping: 0.16, forward: 0, level: SCARF_TRAIL, gusts: 0.6, seed: 23.9 },
];
/**
 * The flared ends of the sleeves and trouser legs (flare.ts) sway with a pendulum of their own: the
 * one the dupatta's right end had before its hinge was raised (the ends' new one is slower and
 * stopped by the back), so they move as before.
 */
export const FLARE_SWAY: SwayOptions = { length: 0.4, drag: 0.42, damping: 0.16, forward: 0.1, gusts: 0.6, seed: 11.7 };
/**
 * The dupatta's loop across the chest, hanging from the shoulders: the wind behind it lifts it off
 * the chest and swings it from side to side; it can never swing back into the chest.
 */
export const LOOP_SWAY: SwayOptions = { length: 0.17, drag: 0.5, damping: 0.2, forward: 0.9, backward: 0, gusts: 0.8, seed: 31.3 };

/** No cloth swings past this, rad. */
export const SWAY_LIMIT = 1.3;
const SUBSTEP = 1 / 120;
const MAX_SUBSTEPS = 12;
/** The eddies' quicker second octave, relative to the first. */
const EDDY2 = 0.5;
/** Apparent gravity never counts as less than this, m/s² (a slack rope would leave cloth with no "down"). */
const MIN_WEIGHT = 1.2;

export const createSway = (): Sway => ({ x: 0, z: 0, vx: 0, vz: 0 });

/**
 * Advance one pendulum by dt seconds (dt = 0 does nothing). `wind` is the air felt by the rider
 * and `gravity` the apparent gravity, both in the seat frame; `time` picks the eddies, so the
 * same times give the same motion. `tilt` is how far true down leans behind the ropes (Breeze.tilt).
 */
export function stepSway(s: Sway, o: Readonly<SwayOptions>, wind: Readonly<Vec3>, gravity: Readonly<Vec3>, time: number, dt: number, tilt = 0): void {
  if (!(dt > 0)) return;
  const backward = o.level === undefined ? o.backward ?? SWAY_LIMIT : clamp(o.level + tilt, 0, o.backward ?? SWAY_LIMIT);
  const count = Math.min(Math.ceil(dt / SUBSTEP - 1e-6), MAX_SUBSTEPS);
  const h = Math.min(dt / count, SUBSTEP * 1.5);
  const speed = Math.hypot(wind.x, wind.y, wind.z);
  const wx = wind.x + o.gusts * speed * (noise3(time * 1.7, o.seed, 0.5) + EDDY2 * noise3(time * 4.3, o.seed, 3.5));
  const wz = wind.z + o.gusts * speed * (noise3(time * 1.3, o.seed, 7.5) + EDDY2 * noise3(time * 3.7, o.seed, 9.5));
  const down = Math.max(-gravity.y, MIN_WEIGHT);
  const friction = 2 * o.damping * Math.sqrt(down / o.length);
  for (let k = 0; k < count; k++) {
    s.vx += h * turn(s.x, s.vx, wx, gravity.x, down, friction, o);
    s.vz += h * turn(s.z, s.vz, wz, gravity.z, down, friction, o);
    s.x += h * s.vx;
    s.z += h * s.vz;
    // Stops: the plank ahead (it does not bounce off cloth), and nothing wraps over the top.
    if (s.z < -o.forward) {
      s.z = -o.forward;
      if (s.vz < 0) s.vz = 0;
    }
    if (s.z > backward) {
      s.z = backward;
      if (s.vz > 0) s.vz = 0;
    }
    if (Math.abs(s.x) > SWAY_LIMIT) {
      s.x = Math.sign(s.x) * SWAY_LIMIT;
      if (s.vx * s.x > 0) s.vx = 0;
    }
  }
}

/** Angular acceleration about one axis: drag on the hem's own motion through the air, weight, friction. */
function turn(angle: number, rate: number, air: number, sideways: number, down: number, friction: number, o: Readonly<SwayOptions>): number {
  const c = Math.cos(angle);
  // The air relative to the hem; cloth turned edge-on to it catches less (the second cosine).
  const rel = air - o.length * rate * c;
  return (o.drag * Math.abs(rel) * rel * c * Math.abs(c) - down * Math.sin(angle) + sideways * c) / o.length - friction * rate;
}

/**
 * Where a hem at `lever` metres below its hinge goes for the sway (x, z): out along the swing and
 * up, as a length that turns about the hinge. Mirrors the materials' own formula (tests compare).
 */
export function swayOffset(s: Readonly<Sway>, lever: number, out: Vec3): Vec3 {
  out.x = Math.sin(s.x) * lever;
  out.y = (1 - Math.cos(s.x) * Math.cos(s.z)) * lever;
  out.z = Math.sin(s.z) * lever;
  return out;
}

/** The ripples carried over fitted cloth with the air wrap at this length, m (see materials.ts). */
export const DRIFT_WRAP = 1.2;
/** Cloth flutter, Hz: slow in a breath of air, quicker at full swing speed, never a buzz. */
export const flutterHz = (airSpeed: number): number => Math.min(1.5 + 0.38 * airSpeed, 5.5);
/** Speed the fine ripples are carried at, m/s: a fraction of the air's, levelling off. */
export const driftSpeed = (airSpeed: number): number => (0.07 * airSpeed) / (1 + airSpeed / 8);
/** Cloth weighs less (floats, billows more) where the swing's apparent gravity is low. */
export const lightness = (downward: number, gravity: number): number => Math.min(Math.max(gravity / Math.max(downward, 3), 0.55), 2);

/** Height (seat frame) where the kurta's back panel leaves the seat and hangs free. */
export const PANEL_HINGE = 0.035;

/**
 * The kurta's back panel hangs behind the plank. It is meshed as a slab (a surface needs some
 * thickness to be meshed at all): flatten it toward its back face to a third, so it hangs and
 * swings as cloth and not as a pad. Returns where it is: in front of it, and its hem's height.
 */
export function thinBackPanel(positions: Float32Array): { front: number; back: number; hem: number } {
  let front = Infinity, back = -Infinity, hem = Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    // Below the plank's top and behind the hips the kurta is nothing but this panel.
    if (positions[i + 1]! > -0.03 || positions[i + 2]! < 0.05) continue;
    front = Math.min(front, positions[i + 2]!);
    back = Math.max(back, positions[i + 2]!);
    hem = Math.min(hem, positions[i + 1]!);
  }
  if (!(back > front)) return { front: Infinity, back: Infinity, hem: PANEL_HINGE - 0.1 };
  for (let i = 0; i < positions.length; i += 3) {
    if (positions[i + 2]! < front - 0.01) continue;
    const k = 0.65 * (1 - smoothstep(PANEL_HINGE - 0.03, PANEL_HINGE + 0.03, positions[i + 1]!));
    positions[i + 2] = positions[i + 2]! + (back - positions[i + 2]!) * k;
  }
  return { front: front - 0.01, back, hem };
}

/**
 * The hem ripples' phase wraps here (rad), and the trains drawn from it run at these multiples of
 * it: each times 1000 is a whole number, so every train is whole at the wrap and it never shows.
 */
export const FLUTTER_WRAP = 2 * Math.PI * 1000;
export const FLUTTER_RATES = { second: 1.37, twist: 0.61, travel: 0.25 } as const;

/** How full the air makes loose cloth: 0 in still air, about 1 in a gale, overshooting in gusts. */
export interface Puff {
  x: number;
  v: number;
}
export interface PuffOptions {
  /** The cloth's own quickness, Hz, and damping ratio: light voile is quick and lively, cotton slower and heavier. */
  hz: number;
  damping: number;
  /** Air speed (m/s) that fills it half way: light cloth answers a breath of air, and it still grows (and still varies) at swing speed. */
  half: number;
  /** Its share of the eddies, and which ones. */
  gusts: number;
  seed: number;
}
export const KURTA_PUFF: PuffOptions = { hz: 1.3, damping: 0.4, half: 5, gusts: 0.55, seed: 5.3 };
export const LEG_PUFF: PuffOptions = { hz: 1.1, damping: 0.45, half: 6, gusts: 0.5, seed: 8.9 };
export const SCARF_PUFF: PuffOptions = { hz: 2.3, damping: 0.25, half: 4, gusts: 0.55, seed: 14.2 };
export const createPuff = (): Puff => ({ x: 0, v: 0 });

/**
 * Advance a puff by dt seconds (dt = 0 does nothing): a damped spring chasing the pressure of the
 * air in its eddies, so cloth fills and falls back with the gusts, a little behind them and past
 * them, instead of standing at the mean.
 */
export function stepPuff(p: Puff, o: Readonly<PuffOptions>, airSpeed: number, time: number, dt: number): void {
  if (!(dt > 0)) return;
  const v = airSpeed * Math.max(1 + o.gusts * (noise3(time * 1.9, o.seed, 2.5) + EDDY2 * noise3(time * 4.7, o.seed, 6.5)), 0);
  const target = v / (v + o.half);
  const w = 2 * Math.PI * o.hz;
  const count = Math.min(Math.ceil(dt / SUBSTEP - 1e-6), MAX_SUBSTEPS);
  const h = Math.min(dt / count, SUBSTEP * 1.5);
  for (let k = 0; k < count; k++) {
    p.v += h * (w * w * (target - p.x) - 2 * o.damping * w * p.v);
    p.x += h * p.v;
    if (p.x < 0) {
      p.x = 0;
      if (p.v < 0) p.v = 0;
    }
  }
}
