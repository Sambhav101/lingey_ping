import { describe, expect, it } from 'vitest';
import { splitIntoCells } from '../src/core/cells';
import { runJob, transferables } from '../src/app/jobRunner';
import { job, toGeometry } from '../src/app/jobs';

/** A flat polar disc: `rings` x `columns` quads round the origin, like the ground mesh. */
function disc(rings: number, columns: number, outer: number): { positions: Float32Array; index: Uint32Array } {
  const positions = new Float32Array((rings + 1) * columns * 3);
  for (let j = 0; j <= rings; j++) {
    for (let i = 0; i < columns; i++) {
      const r = (outer * (j + 0.5)) / (rings + 0.5);
      const a = (i / columns) * Math.PI * 2;
      positions.set([r * Math.sin(a), 0.1 * j, -r * Math.cos(a)], (j * columns + i) * 3);
    }
  }
  const index: number[] = [];
  for (let j = 0; j < rings; j++) {
    for (let i = 0; i < columns; i++) {
      const a = j * columns + i;
      const b = j * columns + ((i + 1) % columns);
      index.push(a, b, a + columns, b, b + columns, a + columns);
    }
  }
  return { positions, index: Uint32Array.from(index) };
}

describe('polar cells for frustum culling', () => {
  const { positions, index } = disc(40, 96, 100);
  const cells = splitIntoCells(positions, index, { sectors: 12, rings: 3, innerRadius: 5, margin: 0.25 });

  it('keeps every triangle exactly once', () => {
    expect(cells.reduce((n, c) => n + c.index.length, 0)).toBe(index.length);
    const seen = new Set<string>();
    for (const c of cells) {
      for (let t = 0; t < c.index.length; t += 3) seen.add(`${c.index[t]},${c.index[t + 1]},${c.index[t + 2]}`);
    }
    expect(seen.size).toBe(index.length / 3);
  });

  it('makes sectors times rings cells when every cell has triangles', () => {
    expect(cells.length).toBe(36);
  });

  it('bounds every vertex of a cell, margin included, and no more than needed', () => {
    for (const c of cells) {
      let furthest = 0;
      for (const v of c.index) {
        const d = Math.hypot(positions[v * 3]! - c.center[0], positions[v * 3 + 1]! - c.center[1], positions[v * 3 + 2]! - c.center[2]);
        expect(d).toBeLessThanOrEqual(c.radius - 0.25 + 1e-4);
        furthest = Math.max(furthest, d);
      }
      expect(c.radius).toBeCloseTo(furthest + 0.25, 4);
    }
  });

  it('keeps the centre outside every cell beyond the first ring, so a camera there can cull them', () => {
    const outer = cells.filter((c) => Math.hypot(c.center[0], c.center[2]) > 20);
    expect(outer.length).toBe(24);
    for (const c of outer) expect(c.radius).toBeLessThan(Math.hypot(c.center[0], c.center[1], c.center[2]));
  });

  it('copes with an empty mesh and a single sector', () => {
    expect(splitIntoCells(new Float32Array(0), new Uint32Array(0), { sectors: 4, rings: 2 })).toEqual([]);
    expect(splitIntoCells(positions, index, { sectors: 1, rings: 1 })).toHaveLength(1);
  });
});

describe('build jobs', () => {
  it('lists every buffer of a nested result once, for transfer', () => {
    const a = new Float32Array(4);
    const b = new Uint32Array(2);
    const found = transferables({ x: a, list: [b, { again: a }], n: 3, s: 'text' });
    expect(found).toHaveLength(2);
    expect(found).toContain(a.buffer);
    expect(found).toContain(b.buffer);
  });

  it('runs inline without workers and memoises by name and argument', async () => {
    const first = job('ground', null);
    expect(job('ground', null)).toBe(first);
    const data = await first;
    const geometry = toGeometry(data);
    expect(geometry.getAttribute('position').count).toBeGreaterThan(1000);
    expect(geometry.getIndex()?.count).toBe(data.index?.length);
    expect(geometry.boundingSphere?.radius).toBeGreaterThan(0);
  });

  it('builds the same rider surface in a job as before (deterministic)', () => {
    const a = runJob('part', { name: 'cap', h: 0.009, mirror: false, smoothing: 3 });
    const b = runJob('part', { name: 'cap', h: 0.009, mirror: false, smoothing: 3 });
    expect(a.positions.length).toBeGreaterThan(300);
    expect(Array.from(a.positions)).toEqual(Array.from(b.positions));
  });
});
