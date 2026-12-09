/**
 * Cloth in moving air, the fast part: the numbers the cloth materials share (materials.ts
 * clothWind, createDupattaMaterial) and a CPU copy of their displacement, so tests can measure how
 * far each garment moves in millimetres and check that it stays clear of the body. The copy warps
 * its wave fronts with core/random's noise where the shaders use MaterialX noise: the same sizes
 * and speeds, not the same pattern. Pure; no three.js.
 */
import { noise3 } from '../core/random';
import type { Vec3 } from '../sim/pose';
import type { Breeze } from '../sim/breeze';
import { GRAVITY } from '../sim/swing';
import { BONE, LEFT, type BoneFrame, SHOULDER_RISE } from './skeleton';
import {
  createPuff,
  createSway,
  driftSpeed,
  FLARE_SWAY,
  DRIFT_WRAP,
  flutterHz,
  FLUTTER_RATES,
  FLUTTER_WRAP,
  KURTA_PUFF,
  LEG_PUFF,
  lightness,
  LOOP_SWAY,
  PANEL_SWAY,
  SCARF_PUFF,
  SCARF_SWAY,
  stepPuff,
  stepSway,
  type Puff,
  type Sway,
} from './clothSim';

const TAU = Math.PI * 2;

/**
 * Wave vectors of the fine ripples carried over fitted cloth with the air, as whole multiples of
 * 2π / DRIFT_WRAP (so the drift can wrap unseen): about 4.4 and 5.7 cm long, and the 22 cm
 * patches they come in.
 */
export const DRIFT_WAVES = [
  [7, 16, 21],
  [-13, 9, 14],
  [2, -3, 4],
] as const;
/** The slow bulges of loose cloth filling with air, carried the same way: about 29 and 27 cm. */
export const BILLOW_WAVES = [
  [2, 3, -2],
  [-3, 1, 3],
] as const;

/**
 * Kurta and suruwal, m (times the cloth's looseness `lift`, the air's fill `puff` and its
 * lightness): how far loose cloth billows out on the lee side, how far it is pressed in on the
 * windward side, how far it slides along the body with the air, and the ripples' amplitude
 * (constant, per unit puff; plus 1 mm on any cloth): small over fitted cloth (wrinkles carried over
 * it), large at the hems (flaps). The bulges and the slide carry the sway.
 */
export const CLOTH_GAIN = { billow: 0.048, pressed: 0.002, slide: 0.02, ripple: [0.005, 0.016], hem: [0.006, 0.03] } as const;
/**
 * The fine ripples are wrinkles over fitted cloth: past this looseness they grow no more (on the
 * loose body of the kurta its slack folds instead, FOLD_WAVES).
 */
export const RIPPLE_LIFT = 0.6;
/**
 * The slack of loose cloth (the kurta's body below the bust, down its sides under the arms, the
 * sleeves; the suruwal where it is full) is pushed by the air into soft folds a hand's breadth
 * apart, about 14 and 15 cm, that travel with it, so their light moves across the cloth.
 */
export const FOLD_WAVES = [
  [4, 6, -5],
  [-6, 3, 5],
] as const;
/**
 * Their height per unit lift, m (constant, per unit puff; troughs shallower than crests by `trough`,
 * as cloth over a body rises off it more than it sinks in), and how far the cloth glides along the
 * body as each fold passes (relative to its height), so its print shifts back and forth.
 */
export const FOLD_GAIN = { height: [0.012, 0.012], trough: 0.25, glide: 0.8, windward: 0.5 } as const;

/**
 * How loose the kurta's body is at a bind point `p` (seat frame, m), given its drape's looseness
 * `loose` (0.35 over the bust .. 1 from the waist down): it hangs from the shoulders and lies over
 * the bust, and has its ease from the waist down, down the sides under the arms and at the side
 * slits by the hips. The lift of the wind rig (before what lies on it holds it: index.ts).
 */
export function torsoLift(p: Readonly<Vec3>, loose: number): number {
  const side = ss(0.09, 0.13, Math.abs(p.x));
  const slit = ss(0.1, 0.14, Math.abs(p.x)) * (1 - ss(0.08, 0.16, p.y));
  return 0.1 + 0.85 * loose + 0.25 * side * (1 - ss(0.3, 0.38, p.y)) + 0.3 * slit;
}
/** The sleeves' lift per unit looseness: a kurta's sleeve has ease all along the arm. */
export const SLEEVE_LIFT = 1.4;
/**
 * A sleeve is a close tube: the air cannot fill it as it fills the kurta's body (filled alike, it
 * ballooned into a ball at the elbow). `fill`: the share of the steady billow
 * it keeps; `fold`: its travelling folds, a little higher than the body's, so that it sways as much
 * without the fill (they and the ripples run its whole length); `calm`, `gust`: up to the
 * breeze's own fill (`calm`) a sleeve moves like the rest; of a fast swing's extra only `gust`
 * reaches it, which grew folds and ripples near as deep as the arm is thick. Told apart by where it lies in the bind pose (seat frame): out beyond the torso (|x|, eased over
 * `out`) and above the lap (y, eased over `up`).
 */
export const SLEEVE = { out: [0.14, 0.19], up: [0.3, 0.38], fill: 0.15, fold: 1.15, calm: 0.45, gust: 0.25 } as const;
/** The kurta's fill as a sleeve feels it: the breeze's whole, of a fast swing's extra only SLEEVE.gust. */
export const sleeveFill = (fill: number): number => Math.min(fill, SLEEVE.calm) + Math.max(fill - SLEEVE.calm, 0) * SLEEVE.gust;
/** 0..1: how much of a sleeve the kurta is at bind point `p` (materials.ts clothWind mirrors it). */
const sleeveness = (p: Readonly<Vec3>): number => ss(SLEEVE.out[0], SLEEVE.out[1], Math.abs(p.x)) * ss(SLEEVE.up[0], SLEEVE.up[1], p.y);
/**
 * The flared ends of the sleeves and trouser legs (flare.ts), which hang free: how far the hem
 * trails downwind per m/s of air across the limb (`most` m), the flaps that run down to it (m, and
 * more per m/s, up to `flapMost`), how far it swings with its pendulum (clothSim.ts FLARE_SWAY,
 * `lever` m), and how much the gusts' passing waves change the trail.
 */
export const FLARE_GAIN = { trail: 0.0048, most: 0.024, flap: [0.0032, 0.0007], flapMost: 0.01, lever: 0.06, gust: 0.4 } as const;

/**
 * Dupatta, m: where it lies on the body it lifts off it (the middle and, more, the edges) and slides
 * on it; its free ends ripple (constant, per unit puff), `long` times as long as a hem's ripples and
 * twisting by `twist` of them (short, deep and twisting they read as gymnast's ribbons). What the
 * swing carries off the back ripples as the free ends do, all of it once `fly[1]` m out (none
 * within `fly[0]`, so never into the back: the ripples are far smaller than the gap).
 */
export const SCARF_GAIN = { lift: 0.03, edge: 0.045, slide: 0.018, end: [0.002, 0.022], long: 1.8, twist: 0.45, fly: [0.02, 0.12] } as const;
/** Cloth sliding a distance s over the body rides up over its curves by about s² / RIDE_UP, m. */
export const RIDE_UP = 0.05;
/** Height (seat frame, m) of the shoulders' front, where the dupatta's loop across the chest hangs from. */
export const LOOP_TOP = 0.5 + SHOULDER_RISE;

const ss = (a: number, b: number, x: number): number => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
const dot = (a: Readonly<Vec3>, b: readonly number[]): number => a.x * b[0]! + a.y * b[1]! + a.z * b[2]!;

/**
 * Where the hair lies down the back (seat frame, m): from `HAIR_BACK[0]` behind the shoulders' plane
 * (all of it by `HAIR_BACK[1]`), out to `HAIR_SIDE[0]` either side of the spine (none past
 * `HAIR_SIDE[1]`). (Wider, the dupatta behind each shoulder stays out of the locks, but then the part
 * of it near the head stops moving, which is unwanted: kept as it was.)
 */
export const HAIR_BACK = [0.02, 0.06] as const;
export const HAIR_SIDE = [0.075, 0.1] as const;
/** The cloth under the hair must not lift through it (1 under the hair). */
export const underHair = (p: Readonly<Vec3>): number =>
  ss(HAIR_BACK[0], HAIR_BACK[1], p.z) * (1 - ss(HAIR_SIDE[0], HAIR_SIDE[1], Math.abs(p.x))) * ss(0.3, 0.36, p.y);

/** The air and the cloth's slow parts at one instant (the materials' uniforms). */
export interface ClothAir {
  /** Relative wind, seat frame, m/s, and the cloth's lightness. */
  wind: Vec3;
  light: number;
  flutter: number;
  drift: Vec3;
  /** Fill of the kurta, the suruwal and the dupatta (clothSim.ts stepPuff). */
  puff: [number, number, number];
  /** Back panel (x, z) and the dupatta's chest loop (x, z), rad. */
  sway: [number, number, number, number];
  /** Dupatta ends: right (x, z), left (x, z), rad. */
  scarf: [number, number, number, number];
  /** The flares' own sway (x, z), rad. */
  flare: [number, number];
}

/** Ripples running toward a free edge, -1..1 (materials.ts hemWaves). */
export function hemWaves(along: number, across: number, flutter: number, warp: number): number {
  const a = along * (TAU / 0.21) + across * 11 - flutter + warp;
  const b = along * (TAU / 0.118) - across * 17 - flutter * FLUTTER_RATES.second + warp * 1.6;
  return Math.sin(a) * 0.62 + Math.sin(b) * 0.38;
}

function skinWaves(p: Readonly<Vec3>, drift: Readonly<Vec3>, warp: number): number {
  const q = [((p.x - drift.x) * TAU) / DRIFT_WRAP, ((p.y - drift.y) * TAU) / DRIFT_WRAP, ((p.z - drift.z) * TAU) / DRIFT_WRAP];
  const k = (w: readonly number[]): number => q[0]! * w[0]! + q[1]! * w[1]! + q[2]! * w[2]!;
  const [k1, k2, k3] = DRIFT_WAVES;
  const patch = Math.sin(k(k3) + warp * 0.7) * 0.45 + 0.55;
  return (Math.sin(k(k1) + warp) * 0.6 + Math.sin(k(k2) + warp * 1.5) * 0.4) * patch;
}

/**
 * The slack's folds at `p` (FOLD_WAVES): their height, -FOLD_GAIN.trough..1, and their quadrature
 * (where along the fold the cloth is, -1..1: it glides with the passing fold). Mirrors materials.ts.
 */
export function slackFolds(p: Readonly<Vec3>, drift: Readonly<Vec3>, flutter: number, warp: number, out: { h: number; t: number }): { h: number; t: number } {
  const q = { x: ((p.x - drift.x) * TAU) / DRIFT_WRAP, y: ((p.y - drift.y) * TAU) / DRIFT_WRAP, z: ((p.z - drift.z) * TAU) / DRIFT_WRAP };
  const [f1, f2] = FOLD_WAVES;
  const a1 = dot(q, f1) + warp * 0.8 + flutter * FLUTTER_RATES.travel;
  const a2 = dot(q, f2) + warp * 1.3 - flutter * FLUTTER_RATES.travel;
  const h = Math.sin(a1) * 0.6 + Math.sin(a2) * 0.4;
  out.h = Math.max(h, 0) + Math.min(h, 0) * FOLD_GAIN.trough;
  out.t = Math.cos(a1) * 0.6 + Math.cos(a2) * 0.4;
  return out;
}
const foldScratch = { h: 0, t: 0 };

/** A length `lever` turned about its hinge by sway angles (x, z) (clothSim.ts swayOffset). */
function swung(ax: number, az: number, lever: number, out: Vec3): Vec3 {
  out.x = Math.sin(ax) * lever;
  out.y = (1 - Math.cos(ax) * Math.cos(az)) * lever;
  out.z = Math.sin(az) * lever;
  return out;
}

/** A direction turned as `swung` turns the hanging cloth: back by az, then out to the side by ax (materials.ts turnedWith). */
function turnedWith(v: Readonly<Vec3>, ax: number, az: number, out: Vec3): Vec3 {
  const cx = Math.cos(ax), sx = Math.sin(ax), cz = Math.cos(az), sz = Math.sin(az);
  const y = v.y * cz + v.z * sz;
  out.z = v.z * cz - v.y * sz;
  out.x = v.x * cx - y * sx;
  out.y = v.x * sx + y * cx;
  return out;
}
const turnedScratch = { x: 0, y: 0, z: 0 };

const dirOf = (w: Readonly<Vec3>): Vec3 => {
  const s = Math.max(Math.hypot(w.x, w.y, w.z), 0.05);
  return { x: w.x / s, y: w.y / s, z: w.z / s };
};

/** How much of the cloth's own normal offBody adds to the bones' blend (materials.ts offBody). */
export const OFF_BODY_NORMAL = 0.02;
/**
 * Within this distance of a bone's axis, m, offBody's outward direction turns to the axis (the
 * way the cloth faces along it). On the axis the outward direction is undefined: it spins all the
 * way round between neighbouring vertices where an axis runs on past its joint out through the cloth
 * (the top of a bent knee on the shin's, the elbows, the seat on the pelvis's) and across the
 * garments' closed ends (cuffs, waist, neck), and cloth displaced centimetres along it tore there.
 */
export const OFF_BODY_CORE = 0.03;

/** One bone's outward direction at `p` (cloth normal `n`), unit outside OFF_BODY_CORE (materials.ts offBody `away`). */
function awayFrom(p: Readonly<Vec3>, n: Readonly<Vec3>, f: BoneFrame, thigh: boolean, out: Vec3): Vec3 {
  const dx = p.x - f.o.x, dy = p.y - f.o.y, dz = p.z - f.o.z;
  const t = dx * f.y.x + dy * f.y.y + dz * f.y.z;
  const rx = dx - f.y.x * t, ry = dy - f.y.y * t, rz = dz - f.y.z * t;
  const l = Math.hypot(rx, ry, rz);
  const r = Math.max(l, OFF_BODY_CORE);
  const core = Math.max(1 - l / OFF_BODY_CORE, 0) * (n.x * f.y.x + n.y * f.y.y + n.z * f.y.z);
  out.x = rx / r + f.y.x * core;
  out.y = ry / r + f.y.y * core + (thigh ? 2 : 0);
  out.z = rz / r + f.y.z * core;
  if (thigh) {
    const s = Math.hypot(out.x, out.y, out.z);
    out.x /= s;
    out.y /= s;
    out.z /= s;
  }
  return out;
}

const awayScratch = { x: 0, y: 0, z: 0 };

/**
 * The way loose cloth stands off the body at vertex `v` (position `p`, normal `n`, skinned to
 * `skinIndex`/`skinWeight`, four per vertex, posed by `frames`), unit: materials.ts offBody on the
 * CPU, the `n` clothOffset is given.
 */
export function offBody(
  p: Readonly<Vec3>,
  n: Readonly<Vec3>,
  skinIndex: ArrayLike<number>,
  skinWeight: ArrayLike<number>,
  v: number,
  frames: readonly BoneFrame[],
  out: Vec3,
): Vec3 {
  out.x = n.x * OFF_BODY_NORMAL;
  out.y = n.y * OFF_BODY_NORMAL;
  out.z = n.z * OFF_BODY_NORMAL;
  for (let j = 0; j < 4; j++) {
    const w = skinWeight[v * 4 + j]!;
    if (w === 0) continue;
    const i = skinIndex[v * 4 + j]!;
    const a = awayFrom(p, n, frames[i]!, i === BONE.thigh || i === BONE.thigh + LEFT, awayScratch);
    out.x += a.x * w;
    out.y += a.y * w;
    out.z += a.z * w;
  }
  const s = Math.hypot(out.x, out.y, out.z);
  out.x /= s;
  out.y /= s;
  out.z /= s;
  return out;
}

/**
 * Kurta or suruwal (`legs`): the displacement of a point `p` (bind position) whose cloth stands off
 * the body along `n` (offBody above, as materials.ts offBody: away from the bones under it, not the folds' own normal)
 * and its wind rig (aSeam: swing lever, lift, held), m. Mirrors materials.ts clothWind.
 */
export function clothOffset(p: Readonly<Vec3>, n: Readonly<Vec3>, lever: number, lift: number, held: number, air: Readonly<ClothAir>, legs: boolean, out: Vec3): Vec3 {
  const panel = ss(0, 0.004, lever);
  const hemness = ss(0, 0.06, held);
  const body = Math.min(lift, 1) * (1 - panel);
  const warp = noise3(p.x * 7 + 3.3, p.y * 7 + 3.3, p.z * 7 + 3.3) * 2.2;
  const dir = dirOf(air.wind);
  const facing = n.x * dir.x + n.y * dir.y + n.z * dir.z;
  const lee = ss(-0.35, 0.45, facing);
  const sleeve = legs ? 0 : sleeveness(p);
  // (On a sleeve, little of a fast swing's extra fill: SLEEVE.gust.)
  const full = air.puff[legs ? 1 : 0];
  const puff = mix(full, sleeveFill(full), sleeve);
  const q = { x: ((p.x - air.drift.x) * TAU) / DRIFT_WRAP, y: ((p.y - air.drift.y) * TAU) / DRIFT_WRAP, z: ((p.z - air.drift.z) * TAU) / DRIFT_WRAP };
  const [b1, b2] = BILLOW_WAVES;
  const bulge = Math.sin(dot(q, b1) + warp * 0.6 + air.flutter * FLUTTER_RATES.travel) * 0.32 + Math.sin(dot(q, b2) + warp - air.flutter * FLUTTER_RATES.twist) * 0.18 + 0.5;
  const steady = body * puff * (air.light * mix(0.25, 1, lee) * bulge * CLOTH_GAIN.billow * mix(1, SLEEVE.fill, sleeve) - Math.max(-facing, 0) * CLOTH_GAIN.pressed);
  const amp = (mix(Math.min(lift, RIPPLE_LIFT), lift, hemness) * air.light * mix(CLOTH_GAIN.ripple[0] + CLOTH_GAIN.ripple[1] * puff, CLOTH_GAIN.hem[0] + CLOTH_GAIN.hem[1] * puff, hemness) + 0.001) * mix(0.55, 1, lee);
  const r0 = mix(skinWaves(p, air.drift, warp) * 0.75, Math.max((hemWaves(held, p.x, air.flutter, warp) + 0.75) * 0.8, -0.05), hemness);
  const ripple = Math.max(r0, 0) + Math.min(r0, 0) * mix(0.25, 0.5, lee);
  // The slack's folds: on the body's loose cloth (the hems have their own waves), flattened on
  // the windward side where the air holds the cloth to the body.
  const fold = body * (1 - hemness) * air.light * (FOLD_GAIN.height[0] + FOLD_GAIN.height[1] * puff) * mix(FOLD_GAIN.windward, 1, lee) * mix(1, SLEEVE.fold, sleeve);
  const f = slackFolds(p, air.drift, air.flutter, warp, foldScratch);
  const slide = body * puff * air.light * CLOTH_GAIN.slide * (0.4 + 1.2 * bulge) + fold * FOLD_GAIN.glide * f.t;
  const h = steady + amp * ripple + fold * f.h;
  swung(air.sway[0], air.sway[1], lever, out);
  const ax = mix(n.x, 0, panel), ay = mix(n.y, 0, panel), az = mix(n.z, 1, panel);
  out.x += ax * h + (dir.x - n.x * facing) * slide;
  out.y += ay * h + (dir.y - n.y * facing) * slide;
  out.z += az * h + (dir.z - n.z * facing) * slide;
  return out;
}

/**
 * A flare's displacement at a point `t` of the way down it (0 where it is sewn on), standing `gap` m
 * outside what is under it, at `angle` round a limb of direction `axis`; `radial` is the unit
 * direction out from the limb there; `motion` the share of the movement it takes (flare.ts). m.
 * Mirrors materials.ts flareWind.
 */
export function flareOffset(t: number, gap: number, angle: number, axis: Readonly<Vec3>, radial: Readonly<Vec3>, air: Readonly<ClothAir>, out: Vec3, motion = 1): Vec3 {
  const w = air.wind;
  const speed = Math.hypot(w.x, w.y, w.z);
  const along = w.x * axis.x + w.y * axis.y + w.z * axis.z;
  const ax = w.x - axis.x * along, ay = w.y - axis.y * along, az = w.z - axis.z * along;
  const across = Math.hypot(ax, ay, az);
  // Only the air across the limb carries the cloth off it.
  const trail = (Math.min(speed * FLARE_GAIN.trail, FLARE_GAIN.most) * Math.min(across / Math.max(speed, 0.05), 1) * t ** 1.5) / Math.max(across, 0.3);
  const gust = 1 + FLARE_GAIN.gust * Math.sin(air.flutter * FLUTTER_RATES.travel + angle - t * 3);
  const flap =
    Math.min(FLARE_GAIN.flap[0] + FLARE_GAIN.flap[1] * speed, FLARE_GAIN.flapMost) * t * t * (Math.sin(air.flutter - t * 9 + angle * 3) * 0.65 + Math.sin(air.flutter * FLUTTER_RATES.second - t * 13 - angle * 5) * 0.35);
  swung(air.flare[0], air.flare[1], t * FLARE_GAIN.lever, out);
  out.x = (out.x + ax * trail * gust + radial.x * flap) * motion;
  out.y = (out.y + ay * trail * gust + radial.y * flap) * motion;
  out.z = (out.z + az * trail * gust + radial.z * flap) * motion;
  // The windward side is pressed to the limb, never through it.
  const inward = out.x * radial.x + out.y * radial.y + out.z * radial.z;
  const push = Math.max(-gap - inward, 0);
  out.x += radial.x * push;
  out.y += radial.y * push;
  out.z += radial.z * push;
  return out;
}

/**
 * The dupatta: the displacement of a point `p` (bind position) with normal `n`, aRibbon (across
 * 0..1, free) and aRibbonM (across, along, to the edge; m), m. `hinge` is how far along the cloth the ends swing
 * from (clothSim.ts SCARF_HINGE_ALONG). Mirrors materials.ts createDupattaMaterial.
 */
export function scarfOffset(p: Readonly<Vec3>, n: Readonly<Vec3>, across01: number, free: number, m: Readonly<Vec3>, hinge: number, air: Readonly<ClothAir>, out: Vec3): Vec3 {
  const warp = noise3(p.x * 6 + 1.3, p.y * 6 + 1.3, p.z * 6 + 1.3) * 2.0;
  const nearEdge = ss(0.035, 0, m.z);
  const upper = 1 - free;
  const puff = air.puff[2];
  const dir = dirOf(air.wind);
  const facing = n.x * dir.x + n.y * dir.y + n.z * dir.z;
  const lee = ss(-0.35, 0.45, facing);
  const rippling = hemWaves(m.y / SCARF_GAIN.long, m.x, air.flutter, warp);
  const twist = (across01 - 0.5) * 2 * Math.sin(m.y * (TAU / 0.33) - air.flutter * FLUTTER_RATES.twist + 1.3);
  const waves = (SCARF_GAIN.end[0] + SCARF_GAIN.end[1] * puff) * air.light * (rippling * (1 + 0.6 * nearEdge) + twist * SCARF_GAIN.twist);
  // On the body the waves run on across the middle of the chest from one half to the other:
  // mirrored there, they folded it into a crease down the middle.
  const run = p.x >= 0 ? m.y : -m.y;
  const bulge = Math.sin(run * (TAU / 0.26) - air.flutter * FLUTTER_RATES.travel + warp) * 0.45 + 0.55;
  const edge = nearEdge * (0.65 + 0.35 * hemWaves(run, m.x, air.flutter, warp));
  const hairFree = 1 - underHair(p);
  const slide = upper * puff * air.light * SCARF_GAIN.slide * (0.4 + 1.2 * bulge);
  const ride = (slide * slide * (1 - facing * facing)) / RIDE_UP;
  const lifted = upper * hairFree * puff * air.light * mix(0.35, 1, lee) * (bulge * SCARF_GAIN.lift + edge * SCARF_GAIN.edge) + ride;
  const drop = Math.max(m.y - hinge, 0);
  const ax = air.scarf[p.x >= 0 ? 0 : 2], az = air.scarf[p.x >= 0 ? 1 : 3];
  swung(ax, az, (drop * drop) / (drop + 0.05), out);
  const loop = swung(air.sway[2], air.sway[3], Math.max(LOOP_TOP - p.y, 0) * (1 - ss(0.18, 0.27, m.y)), { x: 0, y: 0, z: 0 });
  // What lies on the body is never swung into it.
  const away = (out.x + loop.x) * n.x + (out.y + loop.y) * n.y + (out.z + loop.z) * n.z;
  const into = Math.max(-away, 0) * upper;
  out.x += n.x * into;
  out.y += n.y * into;
  out.z += n.z * into;
  // It flutters as a free end where it hangs free and wherever the swing has carried it off the back,
  // its ripples turned with it.
  const fly = Math.max(free, ss(SCARF_GAIN.fly[0], SCARF_GAIN.fly[1], away + into));
  const w = turnedWith(n, ax * fly, az * fly, turnedScratch);
  const ripple = fly * waves;
  out.x += loop.x + w.x * ripple + n.x * lifted + (dir.x - n.x * facing) * slide;
  out.y += loop.y + w.y * ripple + n.y * lifted + (dir.y - n.y * facing) * slide;
  out.z += loop.z + w.z * ripple + n.z * lifted + (dir.z - n.z * facing) * slide;
  return out;
}

/** The cloth's slow parts with memory: the back panel, the chest loop, the two ends, the flares, and the three fills. */
export interface ClothMemory {
  panel: Sway;
  loop: Sway;
  ends: [Sway, Sway];
  flare: Sway;
  puffs: [Puff, Puff, Puff];
}
export const createClothMemory = (): ClothMemory => ({ panel: createSway(), loop: createSway(), ends: [createSway(), createSway()], flare: createSway(), puffs: [createPuff(), createPuff(), createPuff()] });
export const createClothAir = (): ClothAir => ({ wind: { x: 0, y: 0, z: 0 }, light: 1, flutter: 0, drift: { x: 0, y: 0, z: 0 }, puff: [0, 0, 0], sway: [0, 0, 0, 0], scarf: [0, 0, 0, 0], flare: [0, 0] });

const wrapDrift = (v: number): number => v - Math.floor(v / DRIFT_WRAP) * DRIFT_WRAP;

/**
 * Advance the cloth by dt seconds in the air the rider feels (seat frame) and write what the
 * materials read into `air`: the wind and the cloth's lightness (it floats at the top of the arc and
 * is pressed down at the bottom, but only where its weight counts against the air: in the gale at
 * the bottom the air's pressure, 60 Pa, is many times any cloth's weight and it streams), the pendulums, the fills, and the phases (both wrap where every wave drawn from them is
 * whole). With dt = 0 nothing moves.
 */
export function stepCloth(memory: ClothMemory, air: ClothAir, breeze: Readonly<Breeze>, time: number, dt: number): void {
  const rel = breeze.relative, weight = breeze.apparentGravity;
  air.wind.x = rel.x;
  air.wind.y = rel.y;
  air.wind.z = rel.z;
  air.light = lightness(-weight.y, GRAVITY) ** (6 / (6 + 0.6 * breeze.airSpeed * breeze.airSpeed));
  stepSway(memory.panel, PANEL_SWAY, rel, weight, time, dt);
  stepSway(memory.ends[0], SCARF_SWAY[0], rel, weight, time, dt, breeze.tilt);
  stepSway(memory.ends[1], SCARF_SWAY[1], rel, weight, time, dt, breeze.tilt);
  stepSway(memory.flare, FLARE_SWAY, rel, weight, time, dt);
  stepSway(memory.loop, LOOP_SWAY, rel, weight, time, dt);
  const fills = [KURTA_PUFF, LEG_PUFF, SCARF_PUFF] as const;
  for (let i = 0; i < 3; i++) {
    stepPuff(memory.puffs[i]!, fills[i]!, breeze.airSpeed, time, dt);
    air.puff[i] = memory.puffs[i]!.x;
  }
  air.sway[0] = memory.panel.x;
  air.sway[1] = memory.panel.z;
  air.sway[2] = memory.loop.x;
  air.sway[3] = memory.loop.z;
  air.scarf[0] = memory.ends[0].x;
  air.scarf[1] = memory.ends[0].z;
  air.scarf[2] = memory.ends[1].x;
  air.scarf[3] = memory.ends[1].z;
  air.flare[0] = memory.flare.x;
  air.flare[1] = memory.flare.z;
  air.flutter = (air.flutter + dt * 2 * Math.PI * flutterHz(breeze.airSpeed)) % FLUTTER_WRAP;
  const carried = (dt * driftSpeed(breeze.airSpeed)) / Math.max(breeze.airSpeed, 1e-6);
  air.drift.x = wrapDrift(air.drift.x + rel.x * carried);
  air.drift.y = wrapDrift(air.drift.y + rel.y * carried);
  air.drift.z = wrapDrift(air.drift.z + rel.z * carried);
}
