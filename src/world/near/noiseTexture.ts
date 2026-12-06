/**
 * A tileable noise texture made in code at load (no files): four independent fractal value-noise
 * channels. Sampling it with mipmaps costs a fraction of per-pixel procedural noise and never
 * aliases; materials sample it at several unrelated scales so its repeat never lines up.
 */
import * as THREE from 'three/webgpu';
import { createRandom } from '../../core/random';

/** Fractal value noise, periodic with `period` cells, at (x, y) in cells. Output 0..1. */
export function periodicFbm(table: Float32Array, size: number, x: number, y: number, period: number, octaves: number, salt = 0): number {
  let sum = 0;
  let amplitude = 0.5;
  let norm = 0;
  let p = period;
  let fx = x;
  let fy = y;
  for (let o = 0; o < octaves; o++) {
    const xi = Math.floor(fx);
    const yi = Math.floor(fy);
    const u = fx - xi;
    const v = fy - yi;
    const su = u * u * (3 - 2 * u);
    const sv = v * v * (3 - 2 * v);
    const at = (i: number, j: number): number => {
      let h = Math.imul(((i % p) + p) % p, 73856093) ^ Math.imul(((j % p) + p) % p, 19349663) ^ Math.imul(o + salt * 8 + 1, 83492791);
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      return table[((h ^ (h >>> 16)) >>> 0) % size]!;
    };
    const a = at(xi, yi);
    const b = at(xi + 1, yi);
    const c = at(xi, yi + 1);
    const d = at(xi + 1, yi + 1);
    sum += amplitude * (a + (b - a) * su + (c - a + (a - b + d - c) * su) * sv);
    norm += amplitude;
    amplitude *= 0.5;
    p *= 2;
    fx *= 2;
    fy *= 2;
  }
  return sum / norm;
}

export function buildNoiseData(size = 512, seed = 19): Uint8Array {
  const random = createRandom(seed);
  const tableSize = 1 << 16;
  const table = new Float32Array(tableSize);
  for (let i = 0; i < tableSize; i++) table[i] = random();
  const data = new Uint8Array(size * size * 4);
  // Cells across the tile per channel: coarse to fine, different octave counts.
  const channels: [number, number][] = [
    [4, 5],
    [8, 5],
    [16, 4],
    [48, 3],
  ];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      for (let c = 0; c < 4; c++) {
        const [period, octaves] = channels[c]!;
        const f = period / size;
        // A different salt per channel, so channels are unrelated.
        const n = periodicFbm(table, tableSize, x * f, y * f, period, octaves, c);
        // Stretch contrast: fBm bunches round 0.5.
        data[(y * size + x) * 4 + c] = Math.round(Math.min(Math.max((n - 0.5) * 1.9 + 0.5, 0), 1) * 255);
      }
    }
  }
  return data;
}

export function createNoiseTexture(size = 512): THREE.DataTexture {
  return tileableTexture(buildNoiseData(size), size);
}

/** A square RGBA8 data texture that tiles, mipmapped and filtered, holding data (not colour). */
export function tileableTexture(data: Uint8Array, size: number): THREE.DataTexture {
  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = 4;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;
  return texture;
}
