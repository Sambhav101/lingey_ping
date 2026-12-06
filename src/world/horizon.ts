/**
 * How high the near land stands against the sky, by bearing, seen from the seat. The far country
 * drawn in the sky (`farCountry` in sky.ts) rides just over this line, so that right round the
 * horizon its ridges and snow tops clear the hills in front of them by a little, whatever shape
 * those hills are given. Pure: no three.js.
 */
import { DEG, smoothstep } from '../core/math';
import { curvatureDrop, groundHeight } from './terrain';

/** Bearings tabulated: every 5 degrees, from straight behind (index 0) round by the left to ahead (the middle) and on. */
export const SKYLINE_STEPS = 72;
/** Only land this near counts, m: beyond it stand the far ridges and the snow range themselves. */
const REACH = 12600;
/** The first ground that can make a skyline, m (nearer, the meadow lies under the line of sight). */
const START = 200;
/** Each step out is this much longer than the one before. */
const GROWTH = 1.045;
/** The resting eye, m above the swing ground. */
const EYE = 1.45;

/** Tangent of the elevation of the ground at distance r on a bearing (sine and cosine, from straight ahead to the right). */
function rise(sin: number, cos: number, r: number): number {
  return (groundHeight(r * sin, -r * cos) - curvatureDrop(r) - EYE) / r;
}

/** Tangent of the elevation of the near land's skyline at SKYLINE_STEPS bearings, as it stands (not smoothed). */
export function rawSkyline(): Float32Array {
  const line = new Float32Array(SKYLINE_STEPS);
  for (let i = 0; i < SKYLINE_STEPS; i++) {
    const bearing = (i / SKYLINE_STEPS - 0.5) * 2 * Math.PI;
    const sin = Math.sin(bearing);
    const cos = Math.cos(bearing);
    let best = -1;
    let at = START;
    for (let r = START; r <= REACH; r *= GROWTH) {
      const t = rise(sin, cos, r);
      if (t > best) {
        best = t;
        at = r;
      }
    }
    // Between the steps either side of the highest one, a little finer: a crest is narrow.
    for (let k = -3; k <= 3; k++) best = Math.max(best, rise(sin, cos, Math.min(at * GROWTH ** (k / 4), REACH)));
    line[i] = best;
  }
  return line;
}

/**
 * The line the far country rides on: the skyline smoothed over about 10 degrees either side, a long
 * easy curve through the hills in front (their tops stand a little over it, their saddles under).
 */
export function nearSkyline(raw: Float32Array = rawSkyline()): Float32Array {
  const n = raw.length;
  const at = (line: Float32Array, i: number): number => line[((i % n) + n) % n]!;
  let line = raw;
  for (let pass = 0; pass < 2; pass++) {
    const previous = line;
    line = Float32Array.from(previous, (_, i) => (at(previous, i - 1) + 2 * at(previous, i) + at(previous, i + 1)) / 4);
  }
  return line;
}

/** The far snow range shows whole up to SNOW_WHOLE from straight ahead and not at all from SNOW_GONE. */
export const SNOW_WHOLE = 80 * DEG;
export const SNOW_GONE = 100 * DEG;

/**
 * How much of the far snow range shows at each bearing, 0..1, tabulated as the skyline is: none
 * behind the rider, where our own hill stands a kilometre or two off and snow resting on its crest
 * read as snow lying on it (there should be no snow that close at all).
 */
export function snowShare(): Float32Array {
  return Float32Array.from({ length: SKYLINE_STEPS }, (_, i) => smoothstep(SNOW_GONE, SNOW_WHOLE, Math.abs((i / SKYLINE_STEPS - 0.5) * 2 * Math.PI)));
}
