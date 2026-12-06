import { describe, expect, it } from 'vitest';
import { createAir, wrap } from '../src/world/air';

const value = (node: { value: { x: number; y: number } }): [number, number] => [node.value.x, node.value.y];

describe('moving air', () => {
  it('wraps into one period, below zero too', () => {
    expect(wrap(2.25, 1)).toBeCloseTo(0.25, 12);
    expect(wrap(-0.25, 1)).toBeCloseTo(0.75, 12);
    expect(wrap(7, 2 * Math.PI)).toBeCloseTo(7 - 2 * Math.PI, 12);
    for (const x of [-1e6, -3.2, 0, 0.999, 12345.678]) {
      expect(wrap(x, 1)).toBeGreaterThanOrEqual(0);
      expect(wrap(x, 1)).toBeLessThan(1);
    }
  });

  it('carries a layer by an offset into the noise that depends on the time alone', () => {
    const air = createAir();
    const layer = air.drift(0.001, -0.002);
    air.update(100);
    expect(value(layer)[0]).toBeCloseTo(0.1, 9);
    expect(value(layer)[1]).toBeCloseTo(0.8, 9);
    // The same instant gives the same offset however it was reached: stills are repeatable.
    air.update(98765.4);
    air.update(100);
    expect(value(layer)[0]).toBeCloseTo(0.1, 9);
    expect(value(layer)[1]).toBeCloseTo(0.8, 9);
    // Never more than one tile, however long the page stays open.
    for (const t of [0, 21.3, 3600, 86400 * 30]) {
      air.update(t);
      for (const c of value(layer)) {
        expect(c).toBeGreaterThanOrEqual(0);
        expect(c).toBeLessThan(1);
      }
    }
  });

  it('moves cloud with the valley breeze: up the hill behind and to the right', () => {
    const air = createAir();
    // A layer read at 0.1 tiles to the deck unit, carried at 0.01 deck units a second.
    const layer = air.carried([0.1, 0, 0, 0.1], 0.01);
    const faster = air.carried([0.1, 0, 0, 0.1], 0.015, 0.2);
    air.update(10);
    // The pattern goes downwind (+x and +z), so the place it is read from goes the other way
    // (wrapped up from below zero).
    const [u, v] = value(layer);
    expect(u).toBeCloseTo(1 - 0.01 * Math.sin(0.45), 9);
    expect(v).toBeCloseTo(1 - 0.01 * Math.cos(0.45), 9);
    // Layers carried at different speeds part company: that is what changes a cloud's shape.
    expect(Math.abs(value(faster)[0] - u)).toBeGreaterThan(1e-4);
    expect(Math.abs(value(faster)[1] - v)).toBeGreaterThan(1e-3);
  });

  it('turns a shell of mist round the swing at a steady rate', () => {
    const air = createAir();
    const turn = air.turn(0.002);
    air.update(0);
    expect(value(turn)).toEqual([1, 0]);
    air.update(100);
    expect(value(turn)[0]).toBeCloseTo(Math.cos(0.2), 12);
    expect(value(turn)[1]).toBeCloseTo(Math.sin(0.2), 12);
    // One whole turn later it is back where it was.
    air.update(100 + (2 * Math.PI) / 0.002);
    expect(value(turn)[0]).toBeCloseTo(Math.cos(0.2), 9);
    expect(value(turn)[1]).toBeCloseTo(Math.sin(0.2), 9);
  });
});
