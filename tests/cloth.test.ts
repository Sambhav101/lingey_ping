import { describe, expect, it } from 'vitest';
import {
  createSway,
  driftSpeed,
  flutterHz,
  FLUTTER_RATES,
  FLUTTER_WRAP,
  lightness,
  PANEL_HINGE,
  PANEL_SWAY,
  SCARF_SWAY,
  stepSway,
  SWAY_LIMIT,
  swayOffset,
  thinBackPanel,
  type Sway,
  type SwayOptions,
} from '../src/rider/clothSim';
import type { Vec3 } from '../src/sim/pose';

const G = 9.81;
const STILL: Vec3 = { x: 0, y: -G, z: 0 };
const smooth = (o: SwayOptions): SwayOptions => ({ ...o, gusts: 0 });

function run(o: SwayOptions, wind: Vec3, gravity: Vec3 = STILL, seconds = 8, s: Sway = createSway(), dt = 1 / 60): Sway {
  for (let i = 0, t = 0; i < seconds / dt; i++, t += dt) stepSway(s, o, wind, gravity, t, dt);
  return s;
}

describe('cloth in the wind', () => {
  it('comes to rest hanging straight when let go in still air, losing height all the way', () => {
    const s: Sway = { x: 0.4, z: 0.6, vx: 0, vz: 0 };
    let highest = 0;
    for (let i = 0, t = 0; i < 8 * 60; i++, t += 1 / 60) {
      stepSway(s, smooth(PANEL_SWAY), { x: 0, y: 0, z: 0 }, STILL, t, 1 / 60);
      highest = Math.max(highest, Math.abs(s.z), Math.abs(s.x));
    }
    expect(highest).toBeLessThanOrEqual(0.6 + 1e-9);
    expect(Math.abs(s.x)).toBeLessThan(0.01);
    expect(Math.abs(s.z)).toBeLessThan(0.01);
  });

  it('swings back in a headwind: further in a stronger one, further where the swing makes it light, voile further than cotton', () => {
    const panel = smooth(PANEL_SWAY);
    const breeze = run(panel, { x: 0, y: 0, z: 3 }).z;
    const fast = run(panel, { x: 0, y: 0, z: 10 }).z;
    const light = run(panel, { x: 0, y: 0, z: 3 }, { x: 0, y: -0.3 * G, z: 0 }).z;
    const scarf = run(smooth(SCARF_SWAY[0]), { x: 0, y: 0, z: 3 }).z;
    // At rest it has settled where the wind on it balances its weight.
    expect(Math.abs(panel.drag * 9 * Math.cos(breeze) ** 2 - G * Math.sin(breeze))).toBeLessThan(1e-3);
    expect(breeze).toBeGreaterThan(0.1);
    expect(fast).toBeGreaterThan(breeze + 0.3);
    expect(light).toBeGreaterThan(breeze * 1.5);
    expect(scarf).toBeGreaterThan(breeze * 1.3);
    // A side wind carries it sideways, not back.
    const side = run(panel, { x: 3, y: 0, z: 0 });
    expect(side.x).toBeCloseTo(breeze, 6);
    expect(Math.abs(side.z)).toBeLessThan(1e-9);
  });

  it('is stopped by the plank in a tailwind and never wraps over the top, even in a gale at 10 frames a second', () => {
    for (const o of [PANEL_SWAY, ...SCARF_SWAY]) {
      expect(run(o, { x: 0, y: 0, z: -12 }).z).toBeGreaterThanOrEqual(-o.forward - 1e-12);
      const gale = run(o, { x: 35, y: 0, z: 40 }, { x: 0, y: -0.2 * G, z: 3 }, 6, createSway(), 0.1);
      for (const v of [gale.x, gale.z, gale.vx, gale.vz]) expect(Number.isFinite(v)).toBe(true);
      expect(Math.abs(gale.x)).toBeLessThanOrEqual(SWAY_LIMIT);
      expect(gale.z).toBeLessThanOrEqual(SWAY_LIMIT);
    }
  });

  it('does nothing when time stands still, and repeats exactly', () => {
    const make = (): Sway => run(SCARF_SWAY[1], { x: 1, y: 0.2, z: 6 }, { x: 0, y: -2 * G, z: 1 }, 2);
    const s = make();
    const before = { ...s };
    stepSway(s, SCARF_SWAY[1], { x: 1, y: 0.2, z: 6 }, STILL, 2, 0);
    expect(s).toEqual(before);
    expect(make()).toEqual(make());
  });

  it('carries a hem round its hinge without stretching the cloth', () => {
    const out = { x: 0, y: 0, z: 0 };
    for (const [x, z] of [[0, 0], [0.5, 0], [0, 0.5], [-0.4, 0.5], [0.5, 0.5]] as const) {
      swayOffset({ x, z, vx: 0, vz: 0 }, 0.3, out);
      // The hinge is 0.3 above where the hem hangs at rest.
      expect(Math.hypot(out.x, out.y - 0.3, out.z) / 0.3).toBeCloseTo(1, 1);
      expect(out.y).toBeGreaterThanOrEqual(0);
    }
  });

  it('wraps its ripple phases where every wave drawn from them is whole', async () => {
    for (const rate of Object.values(FLUTTER_RATES)) expect(Math.abs(Math.sin(rate * FLUTTER_WRAP))).toBeLessThan(1e-6);
    const { DRIFT_WAVES } = await import('../src/rider/materials');
    for (const k of DRIFT_WAVES.flat()) expect(Number.isInteger(k)).toBe(true);
  });

  it('flutters faster in faster air but never buzzes, and weighs between half and double', () => {
    expect(flutterHz(0)).toBeGreaterThan(1);
    expect(flutterHz(4)).toBeGreaterThan(flutterHz(1));
    expect(flutterHz(40)).toBeLessThan(6);
    expect(driftSpeed(0)).toBe(0);
    expect(driftSpeed(10)).toBeGreaterThan(driftSpeed(3));
    expect(driftSpeed(40)).toBeLessThan(0.6);
    expect(lightness(G, G)).toBeCloseTo(1, 9);
    expect(lightness(0.1 * G, G)).toBeLessThanOrEqual(2);
    expect(lightness(3 * G, G)).toBeGreaterThanOrEqual(0.55);
  });

  it('thins the back panel toward its back face below the seat and leaves the rest alone', () => {
    const points: number[] = [];
    for (let y = 0.1; y > -0.1401; y -= 0.01) for (const z of [0.18, 0.19, 0.2]) points.push(0.05, y, z);
    points.push(0, 0.0, 0.1, 0.1, -0.1, 0.02);
    const p = new Float32Array(points);
    const before = p.slice();
    const where = thinBackPanel(p);
    expect(where.back).toBeCloseTo(0.2, 6);
    expect(where.hem).toBeCloseTo(-0.14, 6);
    expect(where.front).toBeCloseTo(0.17, 6);
    for (let i = 0; i < p.length; i += 3) {
      const y = before[i + 1]!, z = before[i + 2]!;
      expect(p[i]).toBe(before[i]);
      expect(p[i + 1]).toBe(before[i + 1]);
      if (z < 0.17 || y >= PANEL_HINGE + 0.03) expect(p[i + 2]).toBe(z);
      else if (y <= PANEL_HINGE - 0.03) expect(0.2 - p[i + 2]!).toBeCloseTo((0.2 - z) * 0.35, 6);
      else expect(p[i + 2]!).toBeGreaterThanOrEqual(z);
    }
  });
});
