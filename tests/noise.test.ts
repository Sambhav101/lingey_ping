import { DataUtils } from 'three';
import { describe, expect, it } from 'vitest';
import { bakeNoise, gradientNoise, NOISE_PERIOD, NOISE_SIZE } from '../src/core/gradientNoise';

describe('the noise baked for the skin (in place of mx_noise_float)', () => {
  it('is gradient noise: nothing at lattice points, centred, as spread as MaterialX Perlin', () => {
    for (const [x, y, z] of [[0, 0, 0], [3, 5, 7], [15, 1, 9]] as const) expect(gradientNoise(x, y, z)).toBe(0);
    let sum = 0, squares = 0, count = 0;
    for (let x = 0.13; x < 16; x += 0.71) for (let y = 0.29; y < 16; y += 0.83) for (let z = 0.47; z < 16; z += 0.67) {
      const v = gradientNoise(x, y, z);
      expect(Math.abs(v)).toBeLessThanOrEqual(1);
      sum += v;
      squares += v * v;
      count++;
    }
    expect(Math.abs(sum / count)).toBeLessThan(0.02);
    expect(Math.sqrt(squares / count)).toBeGreaterThan(0.22);
    expect(Math.sqrt(squares / count)).toBeLessThan(0.32);
  });

  it('tiles: a period on, and a texel off the end, meet the start', () => {
    expect(gradientNoise(1.3 + NOISE_PERIOD, 2.7 - NOISE_PERIOD, 3.1 + 2 * NOISE_PERIOD)).toBeCloseTo(gradientNoise(1.3, 2.7, 3.1), 12);
  });

  it('puts in each texel the noise at its centre, where the lookup reads it', () => {
    const data = bakeNoise();
    expect(data.length).toBe(NOISE_SIZE ** 3);
    const step = NOISE_PERIOD / NOISE_SIZE;
    for (const [i, j, k] of [[0, 0, 0], [5, 60, 90], [127, 127, 127], [64, 3, 11]] as const) {
      const stored = DataUtils.fromHalfFloat(data[(k * NOISE_SIZE + j) * NOISE_SIZE + i]!);
      expect(stored).toBeCloseTo(gradientNoise((i + 0.5) * step, (j + 0.5) * step, (k + 0.5) * step), 3);
    }
  });
});
