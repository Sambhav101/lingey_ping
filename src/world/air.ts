/**
 * The air's own motion (so clouds and fog move too): how far the wind
 * has carried each layer of cloud and each bank of mist. Every one of them is read from the one
 * tileable noise texture, so a layer's travel is an offset into it and a shell of mist going round
 * the swing is an angle. Both are worked out here from the time alone, once a frame, and wrapped
 * (to one tile, to one turn): exact however long the page stays open, the same in a still taken
 * at the same instant, and independent of the frame rate.
 */
import * as THREE from 'three/webgpu';
import { uniform, vec2 } from 'three/tsl';
import type { N } from '../render/tsl';

/**
 * Where the wind aloft carries the cloud, as a unit vector in (x, z): the valley breeze's own mean
 * heading (src/sim/breeze.ts: 0.45 rad from +z toward +x), up the hill and to the rider's right.
 */
const WIND = { x: Math.sin(0.45), z: Math.cos(0.45) } as const;

export interface Air {
  /** An offset into the noise that grows by (u, v) tiles a second. */
  drift(u: number, v: number): N;
  /**
   * The offset for a layer whose noise coordinate is `m` (a 2 x 2 matrix, by rows) times its place
   * on a flat deck, carried by the wind `speed` deck units a second, `veer` radians off the wind's line.
   */
  carried(m: readonly [number, number, number, number], speed: number, veer?: number): N;
  /** (cos, sin) of an angle that grows by `rate` radians a second; see `turnBack`. */
  turn(rate: number): N;
  /** Call once a frame with the simulation time, s. */
  update(time: number): void;
}

export function createAir(): Air {
  const drifts: { value: THREE.Vector2; u: number; v: number }[] = [];
  const turns: { value: THREE.Vector2; rate: number }[] = [];
  const air: Air = {
    drift(u, v) {
      const value = new THREE.Vector2();
      drifts.push({ value, u, v });
      return uniform(value);
    },
    carried(m, speed, veer = 0) {
      const wx = (WIND.x * Math.cos(veer) - WIND.z * Math.sin(veer)) * speed;
      const wz = (WIND.x * Math.sin(veer) + WIND.z * Math.cos(veer)) * speed;
      // (The pattern goes downwind, so the place it is read from goes upwind.)
      return air.drift(-(m[0] * wx + m[1] * wz), -(m[2] * wx + m[3] * wz));
    },
    turn(rate) {
      const value = new THREE.Vector2(1, 0);
      turns.push({ value, rate });
      return uniform(value);
    },
    update(time) {
      for (const d of drifts) d.value.set(wrap(d.u * time, 1), wrap(d.v * time, 1));
      for (const t of turns) {
        const angle = wrap(t.rate * time, 2 * Math.PI);
        t.value.set(Math.cos(angle), Math.sin(angle));
      }
    },
  };
  return air;
}

/** x modulo `period`, in 0..period. */
export function wrap(x: number, period: number): number {
  return x - Math.floor(x / period) * period;
}

/**
 * A bearing `u` (a point of the unit circle in x, z) turned back by the angle of `by` (from
 * `Air.turn`): what is laid out by the turned bearing travels round the swing to the right as seen
 * looking ahead (toward +x from -z), as the wind goes.
 */
export function turnBack(u: N, by: N): N {
  return vec2(u.x.mul(by.x).add(u.y.mul(by.y)), u.y.mul(by.x).sub(u.x.mul(by.y)));
}
