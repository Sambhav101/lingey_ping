import { describe, expect, it } from 'vitest';
import { SKYLINE_STEPS, SNOW_GONE, SNOW_WHOLE, nearSkyline, rawSkyline, snowShare } from '../src/world/horizon';

describe('where the far snow range shows (no snow that close)', () => {
  it('draws none behind the rider, all of it ahead, easing out in between, the same on both sides', () => {
    const share = snowShare();
    expect(share.length).toBe(SKYLINE_STEPS);
    for (let i = 0; i < SKYLINE_STEPS; i++) {
      // How far this bearing is turned from straight ahead (index 0 is straight behind).
      const turned = Math.abs((i / SKYLINE_STEPS) * 2 * Math.PI - Math.PI);
      if (turned >= SNOW_GONE - 1e-6) expect(share[i]!).toBe(0);
      else if (turned <= SNOW_WHOLE + 1e-6) expect(share[i]!).toBeCloseTo(1, 6);
      else expect(share[i]!).toBeGreaterThan(0);
      expect(share[i]!).toBeCloseTo(share[(SKYLINE_STEPS - i) % SKYLINE_STEPS]!, 6);
    }
  });
});

describe('the near skyline (the line the far country in the sky rides on)', () => {
  it('is the skyline smoothed: a level line stays level, one high hill is spread over its neighbours, and it closes on itself', () => {
    const level = nearSkyline(new Float32Array(SKYLINE_STEPS).fill(0.1));
    for (const v of level) expect(v).toBeCloseTo(0.1, 6);
    const raw = new Float32Array(SKYLINE_STEPS).fill(0.05);
    raw[0] = 0.25;
    const line = nearSkyline(raw);
    // Lower than the hill itself (its top stands over the line), higher than the ground round it.
    expect(line[0]!).toBeLessThan(0.25);
    expect(line[0]!).toBeGreaterThan(0.1);
    // Spread both ways, across the join at straight behind too.
    expect(line[1]!).toBeGreaterThan(0.05);
    expect(line[SKYLINE_STEPS - 1]!).toBeCloseTo(line[1]!, 6);
    expect(line[6]!).toBeCloseTo(0.05, 6);
  });

  it('follows the land: our own hill closes the view behind, and no bearing is without hills', () => {
    const raw = rawSkyline();
    const line = nearSkyline(raw);
    expect(line.length).toBe(SKYLINE_STEPS);
    // Index 0 is straight behind, a quarter of the way round is the left, three quarters the right.
    const behind = line[0]!;
    const right = line[(SKYLINE_STEPS * 3) / 4]!;
    expect(behind).toBeGreaterThan(right);
    for (let i = 0; i < SKYLINE_STEPS; i++) {
      // Tangents of elevation: above the level, under 27 degrees.
      expect(raw[i]!).toBeGreaterThan(0);
      expect(raw[i]!).toBeLessThan(0.5);
      // A long easy curve: under 3.5 degrees from one bearing (5 degrees on) to the next.
      expect(Math.abs(line[i]! - line[(i + 1) % SKYLINE_STEPS]!)).toBeLessThan(0.06);
    }
  });
});
