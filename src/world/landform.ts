/**
 * The lie of the land round a point: how far it stands above (a rib, a spur, a crest) or below (a
 * gully, a hollow) the mean of the ground about it, at two sizes. The land's surface reads it
 * (woods in the hollows, fields and grass on the spurs, less sky in the gullies), `settled` farms
 * by it, and the hamlets are sited by it. Worked out on the land's polar meshes and on a square
 * survey grid alike. Pure: no three.js.
 */
import { clamp } from '../core/math';

/** The two sizes: radius of the ground averaged (m), and the height (m) above or below its mean that counts as fully proud or fully hollow. */
export const FORM = [
  { radius: 90, full: 16 },
  { radius: 300, full: 55 },
] as const;

/** -1 (hollow) .. 1 (proud), from the height above the mean at each of the two sizes (m). */
export const formOf = (fine: number, coarse: number): number => 0.5 * (clamp(fine / FORM[0].full, -1, 1) + clamp(coarse / FORM[1].full, -1, 1));

/**
 * Height above the mean of the ground within about `radius` m, for every vertex of a polar grid:
 * `heights` holds rings (inner to outer, at `radii`) of `columns` vertices each, `arc` radians
 * apart (`wrap`: the rings close on themselves). The mean is taken along each ring, then across
 * the rings, weighted by their spacing and reaching equally far in and out (at the grid's edge it
 * shrinks to the ring alone: a lop-sided window would read every slope as a hollow or a crest).
 */
export function polarRelief(heights: Float32Array, radii: ArrayLike<number>, columns: number, wrap: boolean, arc: number, radius: number): Float32Array {
  const rings = radii.length;
  const along = new Float32Array(heights.length);
  for (let j = 0; j < rings; j++) {
    const k = Math.min(Math.max(Math.round(radius / (radii[j]! * arc)), 1), 60, (columns - 1) >> 1);
    const row = j * columns;
    const at = (i: number): number => heights[row + (wrap ? ((i % columns) + columns) % columns : Math.min(Math.max(i, 0), columns - 1))]!;
    let sum = 0;
    for (let i = -k; i <= k; i++) sum += at(i);
    for (let i = 0; i < columns; i++) {
      along[row + i] = sum / (2 * k + 1);
      sum += at(i + k + 1) - at(i - k);
    }
  }
  const out = new Float32Array(heights.length);
  // Across the rings: pairs of places the same distance in and out (read between the rings), as
  // far as the grid goes both ways.
  const PAIRS = 6;
  const ring = new Int32Array(2 * PAIRS);
  const share = new Float32Array(2 * PAIRS);
  for (let j = 0; j < rings; j++) {
    const r = radii[j]!;
    let pairs = 0;
    let lo = j;
    let hi = j;
    for (let m = 1; m <= PAIRS; m++) {
      const d = (radius * m) / PAIRS;
      if (r - d < radii[0]! || r + d > radii[rings - 1]!) break;
      while (radii[lo]! > r - d) lo--;
      while (radii[hi + 1]! < r + d) hi++;
      ring[2 * pairs] = lo;
      share[2 * pairs] = (r - d - radii[lo]!) / (radii[lo + 1]! - radii[lo]!);
      ring[2 * pairs + 1] = hi;
      share[2 * pairs + 1] = (r + d - radii[hi]!) / (radii[hi + 1]! - radii[hi]!);
      pairs++;
    }
    for (let i = 0; i < columns; i++) {
      let sum = along[j * columns + i]!;
      for (let n = 0; n < 2 * pairs; n++) {
        const a = ring[n]! * columns + i;
        sum += along[a]! + (along[a + columns]! - along[a]!) * share[n]!;
      }
      out[j * columns + i] = heights[j * columns + i]! - sum / (2 * pairs + 1);
    }
  }
  return out;
}

/** The same on a square grid of `nx` by `nz` heights: above the mean of the square of 2 * `cells` + 1 nodes round each (cut off at the grid's edge). */
export function squareRelief(heights: Float32Array, nx: number, nz: number, cells: number): Float32Array {
  // A summed-area table: any square's sum from four corners.
  const w = nx + 1;
  const sums = new Float64Array(w * (nz + 1));
  for (let j = 0; j < nz; j++) {
    let row = 0;
    for (let i = 0; i < nx; i++) {
      row += heights[j * nx + i]!;
      sums[(j + 1) * w + i + 1] = sums[j * w + i + 1]! + row;
    }
  }
  const out = new Float32Array(heights.length);
  for (let j = 0; j < nz; j++) {
    const j0 = Math.max(j - cells, 0);
    const j1 = Math.min(j + cells, nz - 1) + 1;
    for (let i = 0; i < nx; i++) {
      const i0 = Math.max(i - cells, 0);
      const i1 = Math.min(i + cells, nx - 1) + 1;
      const sum = sums[j1 * w + i1]! - sums[j0 * w + i1]! - sums[j1 * w + i0]! + sums[j0 * w + i0]!;
      out[j * nx + i] = heights[j * nx + i]! - sum / ((j1 - j0) * (i1 - i0));
    }
  }
  return out;
}
