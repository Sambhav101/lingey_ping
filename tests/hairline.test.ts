import { describe, expect, it } from 'vitest';
import { CAP_SET_BACK, hairCapShape, headShape } from '../src/rider/body';
import { PARTING } from '../src/rider/hairRoots';
import { HAIRLINE, HAIRLINE_BAND, hairlineAt, layoutHairline } from '../src/rider/hairlineRoots';
import { createEvaluator } from '../src/rider/sdf';
import { BONE, bindFrames, toSeat } from '../src/rider/skeleton';

describe('hairline', () => {
  const layout = layoutHairline();
  const { frames } = bindFrames();
  const H = frames[BONE.head]!;
  const skin = createEvaluator(headShape(frames));
  const cap = createEvaluator(hairCapShape(frames, CAP_SET_BACK));
  const P = layout.points;
  const point = (s: number, i: number): [number, number, number] => {
    const o = (s * P + i) * 3;
    return [layout.position[o]!, layout.position[o + 1]!, layout.position[o + 2]!];
  };
  const distance = (e: { evaluate(x: number, y: number, z: number): number }, [x, y, z]: [number, number, number]): number => {
    const p = toSeat(H, x, y, z, { x: 0, y: 0, z: 0 });
    return e.evaluate(p.x, p.y, p.z);
  };

  it('roots every hair on the skin of the forehead and temples, clear of the parting', () => {
    expect(layout.count).toBe(HAIRLINE.count);
    let covered = 0;
    for (let s = 0; s < layout.count; s++) {
      const root = point(s, 0);
      expect(Math.abs(distance(skin, root))).toBeLessThan(0.0002);
      expect(root[1]).toBeGreaterThan(0.189);
      expect(root[2]).toBeLessThanOrEqual(0);
      if (root[1] > 0.25) expect(Math.abs(root[0])).toBeGreaterThan(PARTING);
      // (The roots' band, give or take the edge's wander.)
      expect(hairlineAt(...root)).toBeGreaterThan(HAIRLINE_BAND.first - 0.07);
      expect(hairlineAt(...root)).toBeLessThan(HAIRLINE_BAND.last + 0.07);
      if (distance(cap, root) < -0.0005) covered++;
    }
    // The drawn cap stands behind them: it covers hardly any root.
    expect(covered / layout.count).toBeLessThan(0.05);
  });

  it('sweeps every hair back into the hair, over the skin and never through it', () => {
    let sunk = 0;
    for (let s = 0; s < layout.count; s++) {
      expect(hairlineAt(...point(s, P - 1))).toBeGreaterThan(hairlineAt(...point(s, 0)));
      let length = 0;
      for (let i = 1; i < P; i++) {
        const a = point(s, i - 1), b = point(s, i);
        length += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        sunk = Math.max(sunk, -distance(skin, b));
        // Fine hairs lie close: none stands more than 6 mm off the head.
        expect(Math.min(distance(skin, b), distance(cap, b))).toBeLessThan(0.006);
      }
      expect(length).toBeGreaterThan(0.0035);
      expect(length).toBeLessThan(0.075);
    }
    expect(sunk).toBeLessThan(0.0004);
  });

  it('is the same every time', () => {
    expect(layoutHairline(200).position).toEqual(layoutHairline(200).position);
  });
});
