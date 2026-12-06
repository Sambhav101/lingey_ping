import * as THREE from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { ROPE_LENGTH } from '../src/core/layout';
import { createRandom, fbm, noise3 } from '../src/core/random';
import { ROPE_RADIUS, ropeCentre } from '../src/core/rope';
import { createTube } from '../src/core/tube';
import { SEAT } from '../src/sim/pose';

describe('random', () => {
  it('repeats for a seed and stays in range', () => {
    const a = createRandom(7);
    const b = createRandom(7);
    for (let i = 0; i < 1000; i++) {
      const value = a();
      expect(value).toBe(b());
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(1);
    }
  });

  it('gives smooth bounded noise', () => {
    for (let i = 0; i < 500; i++) {
      const x = i * 0.137;
      expect(Math.abs(noise3(x, 2.3, 1.1))).toBeLessThanOrEqual(1);
      expect(Math.abs(fbm(x, -x))).toBeLessThanOrEqual(1);
      expect(Math.abs(noise3(x + 0.001, 0.4) - noise3(x, 0.4))).toBeLessThan(0.02);
    }
  });
});

describe('tube', () => {
  const straight = (t: number, out: THREE.Vector3): void => {
    out.set(0, t * 2, 0);
  };

  it('builds a surface at the asked radius with outward faces', () => {
    const tube = createTube({ segments: 4, sides: 8, radius: () => 0.1, caps: true }, straight);
    const position = tube.geometry.getAttribute('position');
    const uv = tube.geometry.getAttribute('uv');
    expect(Math.hypot(position.getX(0), position.getZ(0))).toBeCloseTo(0.1, 6);
    expect(uv.getY(4 * 9)).toBeCloseTo(2, 6);

    const index = tube.geometry.getIndex()!;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const c = new THREE.Vector3();
    const centre = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < index.count; i += 3) {
      a.fromBufferAttribute(position, index.getX(i));
      b.fromBufferAttribute(position, index.getX(i + 1));
      c.fromBufferAttribute(position, index.getX(i + 2));
      const middle = a.clone().add(b).add(c).divideScalar(3).sub(centre);
      const facing = b.sub(a).cross(c.sub(a));
      expect(facing.dot(middle)).toBeGreaterThan(0);
    }
  });

  it('rewrites the same buffers when the path moves', () => {
    const tube = createTube({ segments: 3, sides: 6, radius: () => 0.05 }, straight);
    const before = tube.geometry.getAttribute('position').array;
    tube.update((t, out) => out.set(t, 0, 0));
    expect(tube.geometry.getAttribute('position').array).toBe(before);
    expect(tube.geometry.boundingSphere!.center.x).toBeCloseTo(0.5, 2);
  });
});

describe('rope path', () => {
  const at = (side: -1 | 1, y: number) => ropeCentre(side, y, { x: 0, y: 0, z: 0 });

  it('joins the plank, the hand and the crossbar', () => {
    for (const side of [-1, 1] as const) {
      expect(at(side, 0)).toEqual({ x: side * SEAT.ropeHalfSpacing, y: 0, z: -0 });
      expect(at(side, ROPE_LENGTH).x).toBeCloseTo(side * SEAT.ropeHalfSpacing, 9);
      expect(at(side, ROPE_LENGTH).z).toBeCloseTo(0, 9);
      // The rounded bend passes within a rope radius of the hand.
      const grip = at(side, SEAT.gripY);
      expect(Math.hypot(grip.x - side * SEAT.gripX, grip.z - SEAT.gripZ)).toBeLessThan(ROPE_RADIUS);
    }
  });

  it('has no jumps', () => {
    let previous = at(1, 0);
    for (let y = 0.005; y < 1.4; y += 0.005) {
      const now = at(1, y);
      expect(Math.abs(now.z - previous.z)).toBeLessThan(0.0015);
      previous = { ...now };
    }
  });
});
