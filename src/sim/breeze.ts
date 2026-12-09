/**
 * One wind for everything: hair, cloth, grass, flags, drag and sound read these, so what you hear
 * matches what moves. No three.js.
 *
 * World frame: +y up, the swing moves in y-z, the rider faces -z.
 */
import { GRAVITY, type SwingState } from './swing';
import type { Vec3 } from './pose';
import { smoothstep } from '../core/math';

export interface Breeze {
  /** Ambient wind velocity in the world, m/s. */
  wind: Vec3;
  /** 0..1, how strong the current gust is. */
  gust: number;
  /** Air velocity felt by the rider, seat frame, m/s (+z = blowing from front to back). */
  relative: Vec3;
  /** Apparent gravity in the seat frame, m/s²: what hair and loose cloth fall along. */
  apparentGravity: Vec3;
  /** Length of `relative`, m/s. */
  airSpeed: number;
  /** How far true down leans behind the ropes (toward +z of the seat frame), rad: the swing's angle. */
  tilt: number;
}

export function createBreeze(): Breeze {
  return {
    wind: { x: 0, y: 0, z: 0 },
    gust: 0,
    relative: { x: 0, y: 0, z: 0 },
    apparentGravity: { x: 0, y: -GRAVITY, z: 0 },
    airSpeed: 0,
    tilt: 0,
  };
}

/** Smooth, repeatable gust strength in 0..1 from three unrelated slow waves. */
export function gustAt(time: number): number {
  const wave =
    0.5 * Math.sin(time * 0.37) + 0.3 * Math.sin(time * 0.91 + 1.7) + 0.2 * Math.sin(time * 2.3 + 4.1);
  return smoothstep(0, 1, 0.5 + 0.5 * wave);
}

/** Ambient wind: a light valley breeze coming up toward the rider from ahead and the left. */
export function windAt(time: number, out: Vec3): Vec3 {
  const speed = 1.2 + 2.6 * gustAt(time);
  const heading = 0.45 + 0.25 * Math.sin(time * 0.21 + 0.6);
  out.x = Math.sin(heading) * speed;
  out.y = 0.15 * Math.sin(time * 0.77) * speed;
  out.z = Math.cos(heading) * speed;
  return out;
}

export function updateBreeze(
  time: number,
  swing: Readonly<SwingState>,
  ropeLength: number,
  out: Breeze,
): Breeze {
  windAt(time, out.wind);
  out.gust = gustAt(time);

  const sin = Math.sin(swing.theta);
  const cos = Math.cos(swing.theta);

  // Wind rotated into the seat frame, minus the seat's own velocity (0, 0, -L θ').
  const w = out.wind;
  out.relative.x = w.x;
  out.relative.y = cos * w.y + sin * w.z;
  out.relative.z = -sin * w.y + cos * w.z + ropeLength * swing.omega;
  out.airSpeed = Math.hypot(out.relative.x, out.relative.y, out.relative.z);

  // g - a_seat, expressed in the seat frame.
  out.apparentGravity.x = 0;
  out.apparentGravity.y = -GRAVITY * cos - ropeLength * swing.omega * swing.omega;
  out.apparentGravity.z = GRAVITY * sin + ropeLength * swing.alpha;
  out.tilt = swing.theta;
  return out;
}
