/** Seeded randomness and value noise, so every visit builds the same world. No three.js. */

export type Random = () => number;

/** mulberry32: small, fast, good enough for placing things. */
export function createRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 0..1 from three integers: the lattice of the value noise below, and anything else needing its own dice. */
export function hash(x: number, y: number, z: number): number {
  let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(z | 0, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1103515245);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

const fade = (t: number): number => t * t * (3 - 2 * t);
const mix = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Smooth 3D value noise in -1..1. */
export function noise3(x: number, y: number, z = 0): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const u = fade(x - xi);
  const v = fade(y - yi);
  const w = fade(z - zi);
  const plane = (k: number): number =>
    mix(
      mix(hash(xi, yi, k), hash(xi + 1, yi, k), u),
      mix(hash(xi, yi + 1, k), hash(xi + 1, yi + 1, k), u),
      v,
    );
  return mix(plane(zi), plane(zi + 1), w) * 2 - 1;
}

/** Fractal sum of `noise3`, in about -1..1. */
export function fbm(x: number, y: number, z = 0, octaves = 4, gain = 0.5): number {
  let sum = 0;
  let amplitude = 1;
  let norm = 0;
  let frequency = 1;
  for (let i = 0; i < octaves; i++) {
    sum += amplitude * noise3(x * frequency + i * 17.31, y * frequency + i * 5.77, z * frequency);
    norm += amplitude;
    amplitude *= gain;
    frequency *= 2.03;
  }
  return sum / norm;
}

/**
 * Smooth 2D value noise in -1..1. Same lattice hash as `noise3` (with z = 0) but about four times
 * cheaper, for generators that sample millions of points (terrain).
 */
export function noise2(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const u = fade(x - xi);
  const v = fade(y - yi);
  const a = hash(xi, yi, 0);
  const b = hash(xi + 1, yi, 0);
  const c = hash(xi, yi + 1, 0);
  const d = hash(xi + 1, yi + 1, 0);
  return (a + (b - a) * u + (c - a + (a - b + d - c) * u) * v) * 2 - 1;
}

/** Fractal sum of `noise2`, in about -1..1. */
export function fbm2(x: number, y: number, octaves = 4, gain = 0.5): number {
  let sum = 0;
  let amplitude = 1;
  let norm = 0;
  let frequency = 1;
  for (let i = 0; i < octaves; i++) {
    sum += amplitude * noise2(x * frequency + i * 17.31, y * frequency + i * 5.77);
    norm += amplitude;
    amplitude *= gain;
    frequency *= 2.03;
  }
  return sum / norm;
}
