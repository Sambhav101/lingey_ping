import { describe, expect, it } from 'vitest';
import { topShape } from '../src/rider/body';
import { DUPATTA_COLS as COLS, dupattaHalves, type DupattaHalf } from '../src/rider/dupatta';
import { createEvaluator } from '../src/rider/sdf';
import { BONE, bindFrames } from '../src/rider/skeleton';

const { frames } = bindFrames();
const halves = dupattaHalves(frames);
/** Rows along a half. */
const ROWS = halves[0].positions.length / 3 / COLS;
const point = (h: DupattaHalf, v: number): [number, number, number] => [h.positions[v * 3]!, h.positions[v * 3 + 1]!, h.positions[v * 3 + 2]!];
/** How wide the cloth of row `r` lies, edge to edge along itself, m. */
const width = (h: DupattaHalf, r: number): number => h.metric[(r * COLS + COLS - 1) * 3]! - h.metric[r * COLS * 3]!;
/** The row nearest `along` metres from the middle of the chest. */
function rowAt(h: DupattaHalf, along: number): number {
  let best = 0;
  for (let r = 1; r < ROWS; r++) if (Math.abs(h.metric[r * COLS * 3 + 1]! - along) < Math.abs(h.metric[best * COLS * 3 + 1]! - along)) best = r;
  return best;
}

describe('the dupatta', () => {
  // (Mirrored creases and waves folded the swag into a seam down the middle of the chest.)
  it('is one surface across the middle of the chest: its halves share their points and normals there', () => {
    const [right, left] = halves;
    for (let k = 0; k < COLS; k++) {
      for (let j = 0; j < 3; j++) {
        expect(left.positions[k * 3 + j]!).toBeCloseTo(right.positions[k * 3 + j]!, 5);
        expect(left.normals[k * 3 + j]!).toBeCloseTo(right.normals[k * 3 + j]!, 5);
      }
      expect(Math.abs(right.positions[k * 3]!)).toBeLessThan(1e-6);
    }
    // (The shared row is their mean, so the above holds however far apart they were laid out: the
    // step off it must be no bigger than the steps that follow, either side.)
    const step = (h: DupattaHalf, a: number, k: number): number => Math.hypot(...point(h, a * COLS + k).map((q, j) => q - point(h, (a + 1) * COLS + k)[j]!));
    for (const h of halves) {
      for (let k = 0; k < COLS; k += 2) expect(step(h, 0, k), `column ${k}`).toBeLessThan(Math.max(step(h, 1, k), step(h, 2, k)) * 1.3 + 0.001);
    }
  });

  // (A strip of one width read as a collar of tubes and two ribbons.)
  it('is spread across the chest and gathered over the shoulder', () => {
    for (const h of halves) {
      const chest = width(h, 0), shoulder = width(h, rowAt(h, 0.24));
      expect(chest).toBeGreaterThan(0.1);
      expect(shoulder).toBeLessThan(chest * 0.75);
    }
  });

  // (Standing off the shoulder it read as a backpack's strap.)
  it('lies down on the shoulder', () => {
    const kurta = createEvaluator(topShape(frames));
    for (const h of halves) {
      const r = rowAt(h, 0.26);
      for (let k = 4; k < COLS - 4; k += 4) expect(kurta.evaluate(...point(h, r * COLS + k))).toBeLessThan(0.025);
    }
  });

  // (Following each bust down into the hollow it read as a moulded bib.)
  it('bridges the hollow between the busts', () => {
    const S = frames[BONE.spine]!;
    /** How far forward of the spine a point lies, m. */
    const forward = ([x, y, z]: [number, number, number]): number => -((x - S.o.x) * S.z.x + (y - S.o.y) * S.z.y + (z - S.o.z) * S.z.z);
    for (let k = 10; k <= 22; k += 4) {
      const middle = forward(point(halves[0], k));
      // (Out to about the busts' crowns, less the creases' own depth.)
      for (const h of halves) expect(middle, `column ${k}`).toBeGreaterThan(forward(point(h, rowAt(h, 0.045) * COLS + k)) - 0.008);
    }
  });

  it('rests outside the kurta everywhere it lies on the body', () => {
    const kurta = createEvaluator(topShape(frames));
    let nearest = Infinity;
    for (const h of halves) {
      for (let v = 0; v < h.positions.length / 3; v++) if (h.ribbon[v * 3 + 2]! === 0) nearest = Math.min(nearest, kurta.evaluate(...point(h, v)));
    }
    expect(nearest).toBeGreaterThan(0.003);
  });
});
