/**
 * The suruwal's static drape over the bent knee, in the seat (bind) frame for the right leg (the
 * left folds onto it by |x|). Pure; no three.js.
 */
import { noise3 } from '../core/random';
import type { Vec3 } from '../sim/pose';
import { cross, dot, norm, sub } from './vec';

/** Rounded fold profile (0.5 + 0.5 cos)^2 - 3/8: mean zero, no cusp. */
const soft = (phase: number): number => (0.5 + 0.5 * Math.cos(phase)) ** 2 - 0.375;

/**
 * Knee fold depths (m) and the ring period (m): cotton over a bent knee makes a few broad, round
 * folds. Deeper or narrower ones drew crumpled paper and cast jagged self-shadows; at about twice
 * these the leg read as lumpy, with two small peaks on each knee.
 */
export const KNEE_FOLDS = { drag: 0.0035, ring: 0.0015, ringPeriod: 0.036, hang: 0.004, whisker: 0.001, pipe: 0.001, pipePeriod: 0.034 } as const;

export function kneeDrape(r: { hip: Vec3; knee: Vec3; ankle: Vec3 }, kneeIn: Vec3): { fold: (x: number, y: number, z: number) => number; taut: (x: number, y: number, z: number) => number } {
  // The suruwal over the bent knee (in the seat frame, right leg; the left is folded onto it):
  // the cap presses the cotton taut, drag folds fan from it up the top of the thigh, the slack
  // bunches in rings on the inside of the bend, and the loose leg hangs from the knee in a few
  // long folds down the shin.
  const tDir = norm(sub(r.knee, r.hip));
  const sDir = norm(sub(r.ankle, r.knee));
  const ortho = (a: Vec3, d: Vec3): Vec3 => norm({ x: a.x - d.x * dot(a, d), y: a.y - d.y * dot(a, d), z: a.z - d.z * dot(a, d) });
  const upT = ortho({ x: 0, y: 1, z: 0 }, tDir);
  const latT = cross(tDir, upT);
  const frontS = ortho({ x: 0, y: 0, z: -1 }, sDir);
  const latS = cross(sDir, frontS);
  const band01 = (t: number, a: number, b: number, c: number, d: number): number => {
    const up = Math.min(Math.max((t - a) / (b - a), 0), 1);
    const down = 1 - Math.min(Math.max((t - c) / (d - c), 0), 1);
    return up * up * (3 - 2 * up) * down * down * (3 - 2 * down);
  };
  // The cap is in front of the joint, between the thigh's top and the shin's front; `capOver` runs
  // over it from the thigh to the shin.
  const c = { x: (upT.x + frontS.x) * 0.035, y: (upT.y + frontS.y) * 0.035, z: (upT.z + frontS.z) * 0.035 };
  const capOver = cross(latT, norm(c));
  const kneeCap = (x: number, y: number, z: number): number => {
    const rel = sub({ x: Math.abs(x), y, z }, r.knee);
    const d = Math.hypot(rel.x - c.x, rel.y - c.y, rel.z - c.z);
    return Math.exp(-((d / 0.03) ** 2));
  };
  const kneeCloth = (x: number, y: number, z: number): number => {
    const rel = sub({ x: Math.abs(x), y, z }, r.knee);
    // Slow wander only (12 cm scale): the folds bend and vary in depth, the surface stays smooth.
    const wob = noise3(x * 8 + 4.1, y * 8, z * 8);
    // Drag folds on the thigh, fanning from the cap toward the hip: a few broad rounded ridges.
    const t = -dot(rel, tDir);
    const up = dot(rel, upT);
    // Leaning toward the crotch the further they run from the knee.
    const fan = Math.atan2(dot(rel, latT) + 0.35 * Math.max(t, 0), t + 0.05);
    const drag = soft(fan * 5 + wob * 1.2) * (0.75 + 0.5 * wob);
    const dragAmt = drag * KNEE_FOLDS.drag * band01(t, -0.02, 0.02, 0.14, 0.26) * Math.min(Math.max((up + 0.05) / 0.06, 0), 1);
    // Two or three soft rolls bunched on the inside of the bend.
    const dist = Math.hypot(rel.x, rel.y, rel.z);
    const inner = Math.max(0, dot(norm(rel), kneeIn) - 0.1);
    const rings = soft(dist * ((Math.PI * 2) / KNEE_FOLDS.ringPeriod) + wob * 1.5) * KNEE_FOLDS.ring * inner * band01(dist, 0.03, 0.06, 0.1, 0.15);
    // Long folds hanging from the knee down the front and sides of the shin.
    const sAlong = dot(rel, sDir);
    const phi = Math.atan2(dot(rel, latS), dot(rel, frontS));
    const hang = soft(phi * 3 + 0.6 + wob * 1.0 + sAlong * 4) * KNEE_FOLDS.hang * band01(sAlong, 0.03, 0.1, 0.17, 0.26);
    // Round the cap the cotton is pulled, not smooth: short tension folds fan from it down either
    // side of the knee, and the thigh's slack runs up to it in a few narrow pipe folds along the
    // top of the thigh (along, not across: the low sun comes from the side and lights those).
    const cx = rel.x - c.x, cy = rel.y - c.y, cz = rel.z - c.z;
    const side = cx * latT.x + cy * latT.y + cz * latT.z;
    const over = cx * capOver.x + cy * capOver.y + cz * capOver.z;
    const dc = Math.hypot(side, over) + 1e-6;
    const whisker = soft(Math.atan2(over, side) * 6 + wob * 1.6) * KNEE_FOLDS.whisker * band01(dc, 0.02, 0.04, 0.075, 0.11) * (side / dc) ** 2;
    const lat = dot(rel, latT);
    const onTop = Math.min(Math.max((up + 0.015) / 0.04, 0), 1);
    const pipes = soft(lat * ((Math.PI * 2) / KNEE_FOLDS.pipePeriod) + wob * 2.5 + t * 7) * KNEE_FOLDS.pipe * band01(t, -0.04, 0.0, 0.17, 0.25) * onTop;
    return dragAmt + rings + hang + whisker + pipes;
  };
  return { fold: kneeCloth, taut: kneeCap };
}
