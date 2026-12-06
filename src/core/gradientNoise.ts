/**
 * MaterialX's gradient (Perlin) noise, which three computes per pixel as mx_noise_float, on the
 * CPU and wrapped to tile, so that it can be baked once into a volume and read with one fetch
 * (render/noiseVolume.ts). Same hash, gradients, fade and scale; only the lattice repeats. Pure.
 */

/** Lattice cells in one tile of the baked volume, and its texels a side (8 a cell). */
export const NOISE_PERIOD = 16;
export const NOISE_SIZE = 128;

const rot = (x: number, k: number): number => (x << k) | (x >>> (32 - k));

/** Bob Jenkins' final mix of three lattice coordinates (mx_hash_int). */
function hash(x: number, y: number, z: number): number {
  const start = (0xdeadbeef + (3 << 2) + 13) | 0;
  let a = (start + x) | 0, b = (start + y) | 0, c = (start + z) | 0;
  c = ((c ^ b) - rot(b, 14)) | 0;
  a = ((a ^ c) - rot(c, 11)) | 0;
  b = ((b ^ a) - rot(a, 25)) | 0;
  c = ((c ^ b) - rot(b, 16)) | 0;
  a = ((a ^ c) - rot(c, 4)) | 0;
  b = ((b ^ a) - rot(a, 14)) | 0;
  c = ((c ^ b) - rot(b, 24)) | 0;
  return c >>> 0;
}

/** One of the twelve edge directions (mx_gradient_float), dotted with (x, y, z). */
function gradient(code: number, x: number, y: number, z: number): number {
  const u = code < 8 ? x : y;
  const v = code < 4 ? y : code === 12 || code === 14 ? x : z;
  return (code & 1 ? -u : u) + (code & 2 ? -v : v);
}

const fade = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);

const lattices = new Map<number, Uint8Array>();
/** The gradient of every lattice point of one tile (kept: the point lookup asks over and over). */
function lattice(period: number): Uint8Array {
  const kept = lattices.get(period);
  if (kept) return kept;
  const codes = new Uint8Array(period ** 3);
  lattices.set(period, codes);
  for (let z = 0; z < period; z++) for (let y = 0; y < period; y++) for (let x = 0; x < period; x++) codes[(z * period + y) * period + x] = hash(x, y, z) & 15;
  return codes;
}

function sample(codes: Uint8Array, period: number, px: number, py: number, pz: number): number {
  const X = Math.floor(px), Y = Math.floor(py), Z = Math.floor(pz);
  const x = px - X, y = py - Y, z = pz - Z;
  const wrap = (i: number): number => ((i % period) + period) % period;
  const x0 = wrap(X), x1 = wrap(X + 1), y0 = wrap(Y) * period, y1 = wrap(Y + 1) * period;
  const z0 = wrap(Z) * period * period, z1 = wrap(Z + 1) * period * period;
  const u = fade(x), v = fade(y), w = fade(z);
  const a = gradient(codes[z0 + y0 + x0]!, x, y, z), b = gradient(codes[z0 + y0 + x1]!, x - 1, y, z);
  const c = gradient(codes[z0 + y1 + x0]!, x, y - 1, z), d = gradient(codes[z0 + y1 + x1]!, x - 1, y - 1, z);
  const e = gradient(codes[z1 + y0 + x0]!, x, y, z - 1), f = gradient(codes[z1 + y0 + x1]!, x - 1, y, z - 1);
  const g = gradient(codes[z1 + y1 + x0]!, x, y - 1, z - 1), h = gradient(codes[z1 + y1 + x1]!, x - 1, y - 1, z - 1);
  const near = (1 - v) * (a * (1 - u) + b * u) + v * (c * (1 - u) + d * u);
  const far = (1 - v) * (e * (1 - u) + f * u) + v * (g * (1 - u) + h * u);
  return 0.982 * ((1 - w) * near + w * far);
}

/** The noise at a point, tiling every `period` units. */
export function gradientNoise(x: number, y: number, z: number, period: number = NOISE_PERIOD): number {
  return sample(lattice(period), period, x, y, z);
}

const float = new Float32Array(1);
const bits = new Uint32Array(float.buffer);
/** A number below 65504 in size as a 16-bit float's bits (what is too small for one becomes zero). */
function halfBits(value: number): number {
  float[0] = value;
  const x = bits[0]!;
  const exponent = ((x >>> 23) & 0xff) - 112;
  const sign = (x >>> 16) & 0x8000;
  return exponent <= 0 ? sign : sign | (exponent << 10) | ((x & 0x7fffff) >>> 13);
}

/**
 * One tile of the noise as 16-bit floats, x fastest then y then z: texel i holds the value at
 * (i + 0.5) tile texels, where a texture lookup at that point reads it exactly.
 */
export function bakeNoise(size: number = NOISE_SIZE, period: number = NOISE_PERIOD): Uint16Array {
  const codes = lattice(period);
  const data = new Uint16Array(size ** 3);
  const step = period / size;
  let i = 0;
  for (let z = 0; z < size; z++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) data[i++] = halfBits(sample(codes, period, (x + 0.5) * step, (y + 0.5) * step, (z + 0.5) * step));
    }
  }
  return data;
}
