/**
 * One sway for every plant: grass, flowers, leaves and bamboo bend with frame.breeze. The sway is
 * evaluated twice, now and one frame ago, so TRAA's motion vectors see the plants move (TRAP 1 in
 * docs/three-webgpu-notes.md). Shots freeze time, so both match and stills stay sharp.
 */
import * as THREE from 'three/webgpu';
import { Fn, attribute, float, normalLocal, positionLocal, positionPrevious, sin, step, uniform, vec2, vec3 } from 'three/tsl';
import type { Frame } from '../../core/types';
import type { N } from '../../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

export interface WindState {
  time: N;
  wind: N;
  gust: N;
  previousTime: N;
  previousWind: N;
  previousGust: N;
  update(frame: Frame): void;
}

export function createWind(): WindState {
  const state = {
    time: uniform(0),
    wind: uniform(new THREE.Vector2()),
    gust: uniform(0),
    previousTime: uniform(0),
    previousWind: uniform(new THREE.Vector2()),
    previousGust: uniform(0),
    update(frame: Frame): void {
      state.previousTime.value = state.time.value;
      (state.previousWind.value as THREE.Vector2).copy(state.wind.value as THREE.Vector2);
      state.previousGust.value = state.gust.value;
      state.time.value = frame.time;
      (state.wind.value as THREE.Vector2).set(frame.breeze.wind.x, frame.breeze.wind.z);
      state.gust.value = frame.breeze.gust;
    },
  };
  return state;
}

/**
 * Horizontal sway offset (m) of a point `lift` metres above its anchor `root` (world xz), for a
 * plant of `stiffness` (bigger = stiffer) and its own `phase`. Gusts travel across the ground as
 * waves along the wind, so neighbours move together and the field never waves in lockstep.
 */
const swayOffset = Fn(([root, lift, stiffness, phase, t, wind, gust]: N[]) => {
  const speed = wind.length().max(0.001);
  const dir = wind.div(speed);
  const along = root.dot(dir);
  const across = root.dot(vec2(dir.y, dir.x.negate()));
  // Travelling gust front (about 6 m wavelength, moving with the wind) and a slower swell.
  const front = sin(along.mul(1.05).sub(t.mul(speed).mul(1.1)).add(sin(across.mul(0.37)).mul(1.4))).mul(0.5).add(0.5);
  const swell = sin(along.mul(0.21).sub(t.mul(0.9)).add(across.mul(0.13))).mul(0.5).add(0.5);
  const push = speed.mul(float(0.25).add(front.mul(front).mul(gust.mul(0.9).add(0.25))).add(swell.mul(0.2)));
  // Each plant also nods on its own (1.5-3 Hz), more in gusts.
  const nod = sin(t.mul(float(9.5).add(phase.mul(7))).add(phase.mul(40))).mul(gust.mul(0.6).add(0.25));
  const bend = lift.mul(lift).div(stiffness);
  const offset = dir.mul(push.mul(bend)).add(vec2(dir.y, dir.x.negate()).mul(nod.mul(bend).mul(0.35)));
  return vec3(offset.x, offset.length().mul(offset.length()).mul(-0.5).div(lift.max(0.02)), offset.y);
});

/**
 * What a leaf does on top of its tree's sway: its bough swings slowly (period 2-4 s, boughs a few
 * metres apart out of step: `bough` varies smoothly through the crown), and each leaf flaps about
 * its stalk, more toward its tip (`weight`, 0 on bark), quicker and wider in gusts. Metres.
 */
const flutterOffset = Fn(([weight, own, bough, lift, normal, t, wind, gust]: N[]) => {
  const speed = wind.length();
  const dir = wind.div(speed.max(0.001));
  const energy = float(0.2).add(speed.mul(0.1)).add(gust.mul(0.5)).min(1.2);
  const attached = step(0.001, weight);
  const swing = sin(t.mul(float(1.6).add(bough.mul(1.2))).add(bough.mul(25)));
  const height = lift.div(6).min(1.2);
  const boughMove = vec3(dir.x, 0.15, dir.y).mul(swing.mul(energy).mul(height).mul(0.06).mul(attached));
  const flap = sin(t.mul(float(6).add(own.mul(6))).add(own.mul(50))).mul(0.6).add(sin(t.mul(float(11).add(own.mul(5))).add(own.mul(17))).mul(0.4));
  const flapMove = normal.mul(weight.mul(energy).mul(flap).mul(0.05)).add(vec3(dir.x, 0, dir.y).mul(weight.mul(energy).mul(flap.mul(flap)).mul(0.018)));
  return boughMove.add(flapMove);
});

/**
 * positionNode for a static merged mesh in world space with attribute `aSway` =
 * (rootX, rootZ, lift above root in m, phase 0..1). `stiffness` scales how far it bends.
 *
 * `carrier`, if given, is the stiffness of something that sways under the plant (the free top of a
 * bamboo pole under its leaves): the mesh then also has `aCarry` = (lift along the carrier at the
 * plant's foot in m, the carrier's phase), and the plant rides the carrier's sway there as well as
 * bending itself. The carrier's own mesh takes the same sway from its `aSway`.
 */
export function swayPosition(wind: WindState, stiffness: number, carrier?: number, flutter = false): N {
  return Fn(() => {
    const sway = attribute('aSway', 'vec4');
    const root = vec2(sway.x, sway.y);
    const k = float(stiffness);
    const before = swayOffset(root, sway.z, k, sway.w, wind.previousTime, wind.previousWind, wind.previousGust).toVar();
    const now = swayOffset(root, sway.z, k, sway.w, wind.time, wind.wind, wind.gust).toVar();
    if (carrier !== undefined) {
      const carry = attribute('aCarry', 'vec2');
      before.addAssign(swayOffset(root, carry.x, float(carrier), carry.y, wind.previousTime, wind.previousWind, wind.previousGust));
      now.addAssign(swayOffset(root, carry.x, float(carrier), carry.y, wind.time, wind.wind, wind.gust));
    }
    if (flutter) {
      const leaf = attribute('aFlutter', 'vec2');
      const both = (t: N, w: N, g: N): N => flutterOffset(leaf.x, leaf.y, sway.w, sway.z, normalLocal, t, w, g);
      before.addAssign(both(wind.previousTime, wind.previousWind, wind.previousGust));
      now.addAssign(both(wind.time, wind.wind, wind.gust));
    }
    positionPrevious.addAssign(before);
    return positionLocal.add(now);
  })();
}
