/**
 * Long shadows of the hills themselves. The sun never moves, so which ground it reaches is worked
 * out once: heights are sampled on a grid turned to face the sun (finer near the swing), and each
 * row is swept away from the sun keeping the height below which everything is in shadow. Pure.
 */
import { SUN_DIRECTION } from '../core/sun';
import { groundHeight } from './terrain';
import { smoothstep } from '../core/math';

const N = 640;
/** Half-width of the grid, m: reaches past the snow massif's main faces (14-21 km). */
const REACH = 21000;
/** Share of the grid's spacing that is uniform; the rest grows with the cube of the distance. */
const LINEAR = 0.12;

const flat = Math.hypot(SUN_DIRECTION.x, SUN_DIRECTION.z);
/** Horizontal unit vector toward the sun, and how fast a shadow's ceiling falls along it. */
const UX = SUN_DIRECTION.x / flat;
const UZ = SUN_DIRECTION.z / flat;
const FALL = SUN_DIRECTION.y / flat;

const coordinate = (i: number): number => {
  const c = (i / (N - 1)) * 2 - 1;
  return REACH * c * (LINEAR + (1 - LINEAR) * c * c);
};

/** Inverse of `coordinate`: the (fractional) grid index of a distance along an axis. */
function gridIndex(u: number): number {
  const y = Math.min(Math.max(u / REACH, -1), 1);
  let c = Math.cbrt(y);
  for (let k = 0; k < 5; k++) c -= ((1 - LINEAR) * c * c * c + LINEAR * c - y) / (3 * (1 - LINEAR) * c * c + LINEAR);
  return ((c + 1) / 2) * (N - 1);
}

let ceiling: Float32Array | undefined;

/** Height (m) under which the ground is in the shadow of a hill, on the sun-facing grid. */
function shadowCeiling(): Float32Array {
  if (ceiling) return ceiling;
  const axis = new Float64Array(N);
  for (let i = 0; i < N; i++) axis[i] = coordinate(i);
  ceiling = new Float32Array(N * N);
  for (let j = 0; j < N; j++) {
    const v = axis[j]!;
    let horizon = -1e5;
    // From the sun's side (large u) away from it.
    for (let i = N - 1; i >= 0; i--) {
      const u = axis[i]!;
      const under = i === N - 1 ? -1e5 : horizon - (axis[i + 1]! - u) * FALL;
      ceiling[j * N + i] = under;
      horizon = Math.max(groundHeight(u * UX - v * UZ, u * UZ + v * UX), under);
    }
  }
  return ceiling;
}

/** Fraction of direct sunlight (0..1) reaching the point (x, y, z) past the hills. */
export function terrainLight(x: number, y: number, z: number): number {
  const grid = shadowCeiling();
  const fi = Math.min(Math.max(gridIndex(x * UX + z * UZ), 0), N - 1.001);
  const fj = Math.min(Math.max(gridIndex(-x * UZ + z * UX), 0), N - 1.001);
  const i = Math.floor(fi);
  const j = Math.floor(fj);
  const a = fi - i;
  const b = fj - j;
  const at = (ii: number, jj: number): number => grid[jj * N + ii]!;
  const under = (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b;
  // A soft edge, wider far from the swing where the grid and the land's mesh are coarse: at least
  // two mesh cells, or the per-vertex light saws its edge into teeth.
  const soft = 12 + 0.03 * Math.hypot(x, z);
  // Level ground clears its own ceiling by the grid's step times the sun's slope (2 m at least):
  // full light there, fading to none `soft` metres deeper into the shadow.
  return smoothstep(0, 1, (y - under + soft - 1.5) / soft);
}
