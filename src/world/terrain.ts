/**
 * The land, as one pure height function. The swing stands out on the nose of a spur: the flat
 * hilltop behind it rolls over a soft brow about under the hanging seat (`browAhead`), so the ground
 * falls away under the forward half of the swing, into one long reclining slope, grassy,
 * then scrubby, wooded and terraced, down to a river confluence about 770 m below. Three
 * deep valleys meet there (`valleyAt`): the main one runs away ahead between steep forested walls
 * with interlocking spurs, toward far ridges and the snow massif 14-21 km out. Behind, the spur
 * rises into the hill. No three.js, so it is unit
 * tested and any part can stand things on the ground with `groundHeight`.
 *
 * Heights are metres relative to the swing ground (y = 0, about 1,800 m above sea level), before
 * earth curvature (see `curvatureDrop`, applied only by the distant meshes).
 */
import { BROW_AHEAD, FLAT_FRONT, FLAT_HALF_X, FLAT_HALF_Z } from '../core/layout';
import { fbm2, noise2 } from '../core/random';
import { smoothstep } from '../core/math';

/** The valley floor in front, about 770 m below the swing ground. */
export const VALLEY_FLOOR = -770;
/** Width of the band over which the flat swing ground blends into the hilltop meadow, m. */
export const FLAT_BLEND = 30;
/** The band of the slope below cut into terraces: distance beyond the brow, m. */
export const BENCH_START = 100;
export const BENCH_END = 300;

interface Ridge {
  /** Mean distance ahead (-z) of the crest, m. */
  d: number;
  /** Mean crest height, m. */
  h: number;
  /** Flank slope (rise over run). */
  slope: number;
  /** How far the crest line wanders in z, m. */
  wobble: number;
  /** How much the crest height varies along x, m. */
  vary: number;
  /** Spur and gully relief on the flanks, m. */
  relief: number;
}

/** Overlapping ridge lines beyond the head of the valley, near to far, each fading bluer. */
export const RIDGES: readonly Ridge[] = [
  { d: 9800, h: 520, slope: 0.4, wobble: 1100, vary: 240, relief: 120 },
  { d: 13200, h: 1500, slope: 0.38, wobble: 1300, vary: 280, relief: 140 },
  { d: 17000, h: 2300, slope: 0.36, wobble: 1600, vary: 320, relief: 160 },
  { d: 21500, h: 2400, slope: 0.34, wobble: 1900, vary: 340, relief: 180 },
];

interface Peak {
  x: number;
  /** Distance ahead (-z), m. */
  d: number;
  /** Summit height above the swing ground, m. */
  h: number;
  /** Mean face steepness (rise over run). */
  steep: number;
  /** Elongation along x (the range's crest direction). */
  stretch: number;
}

/**
 * The snow massif, about 14-21 km out at the head of the valley (close and big). One dominant sharp summit a little left of centre (about
 * 6,100 m a.s.l.) with a lower twin top beside it, shoulders and subsidiary peaks either side,
 * and a long wall west and east so it reads as one range. Irregular spacing, distance and shape.
 */
export const PEAKS: readonly Peak[] = [
  { x: -1200, d: 14500, h: 4330, steep: 1.15, stretch: 1.0 },
  { x: -2700, d: 15200, h: 3880, steep: 1.1, stretch: 0.85 },
  { x: -5800, d: 15900, h: 3520, steep: 0.85, stretch: 1.6 },
  { x: -10800, d: 18600, h: 3780, steep: 0.8, stretch: 2.2 },
  { x: 2500, d: 15700, h: 3420, steep: 0.95, stretch: 1.3 },
  { x: 6900, d: 17600, h: 3980, steep: 0.95, stretch: 1.4 },
  { x: 13200, d: 20600, h: 3480, steep: 0.75, stretch: 2.0 },
];
/** The massif only reaches this close; nearer, no part of it is evaluated. */
export const MASSIF_NEAR = 9000;

const EARTH_RADIUS = 6_371_000;
/** Standard terrestrial refraction coefficient: light bends round the earth a little. */
const REFRACTION = 0.13;

/** How far a point at horizontal distance `r` sinks below the swing's horizon plane, m. */
export function curvatureDrop(r: number): number {
  return ((1 - REFRACTION) * r * r) / (2 * EARTH_RADIUS);
}

/** Smooth maximum (polynomial), blends over `k` metres. */
export function smax(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + (h * h * k) / 4;
}


/** 1 - |noise|: sharp crests, the shape of spurs and rock ribs. */
const ridged = (x: number, y: number): number => 1 - Math.abs(noise2(x, y));

/** Smoothed max(a - a0, 0): a straight slope that starts at a0 with a corner rounded over k. */
const soft = (a: number, a0: number, k: number): number => 0.5 * (a - a0 + Math.sqrt((a - a0) * (a - a0) + k * k));

/** How far the brow curls back (toward +z) at |x| = ax: the spur's nose is about 90 m wide. */
function curl(ax: number): number {
  const u = Math.max(ax - 7, 0);
  return u < 45 ? (u * u) / 90 : 22.5 + (u - 45);
}

/**
 * Where the brow runs either side of the swing's own ground, m ahead of the seat's line (before
 * the curl): its line everywhere until the hilltop was levelled out to the front poles.
 */
const BROW_SIDES = 0.15;

/**
 * Distance ahead of the seat (-z) at which the level ground starts to roll over, at x. Nearly
 * straight across the swing (a soft brow, no notch), wandering a little further out, then curling
 * back round the nose of the spur.
 */
export function browAhead(x: number): number {
  const ax = Math.abs(x);
  const ripple = 0.1 * fbm2(x / 3.1 + 3.7, 1.3, 2);
  const wander = 2.6 * fbm2(x / 23 + 8.1, 4.4, 3) * smoothstep(6, 18, ax);
  // The swing's ground runs out past the front poles as a broad low nose of the hilltop; either
  // side of it the brow comes back to its old line, so the rest of the hill stands where it did.
  const nose = (BROW_AHEAD - BROW_SIDES) * smoothstep(34, 8, ax);
  return BROW_SIDES + nose + ripple + wander - curl(ax);
}

/** Distance (m, approximate) beyond the brow: > 0 down the slope, < 0 on the hilltop. */
export function beyondBrow(x: number, z: number): number {
  // The brow runs across the view ahead and diagonally (slope 1) round the sides: scale the
  // along-z distance by how far round the side the point is.
  const ahead = Math.max(-z, 0);
  const w = (x * x) / (x * x + ahead * ahead + 900);
  return (-z - browAhead(x)) / Math.sqrt(1 + w * w);
}

/** Integral of smoothstep((a - a0) / w): 0 before a0, then easing into a straight unit slope. */
function ramp(a: number, a0: number, w: number): number {
  const u = (a - a0) / w;
  if (u <= 0) return 0;
  if (u >= 1) return w * (u - 0.5);
  return w * u * u * u * (1 - 0.5 * u);
}

/** Width over which the level ground rolls over to the slope's first grade, m. */
export const BROW_WIDTH = 5;
/**
 * Grade (rise over run) just below the brow, on the benched slope under it, and the steepest the
 * slope reaches further down. The cliff is kept from looking sloppy:
 * the slope eases from 32 degrees to about 30 for its first 130 m (the seated eye looks down it at
 * about 30 degrees, so anything gentler would stand in front of the river), and makes the height up
 * lower down, out of sight of the seat. Its benches are cut by the near ground (near/layout.ts).
 */
export const SLOPE_FIRST = 0.62;
const SLOPE_BENCHED = 0.575;
export const SLOPE_STEEPEST = 0.675;

/**
 * Metres fallen at distance a (> 0) beyond the brow: the level ground rolls over a soft rounded
 * brow (about 5 m) into a grade of about 32 degrees, which steepens gently to about 34 degrees over
 * the next hundred metres and runs on down to the valley floor. Hummocks, bedded rock, spurs and
 * gullies on it, all smooth: no face, no ledge, no seam.
 */
function drop(x: number, z: number, a: number): number {
  let h = SLOPE_FIRST * ramp(a, 0, BROW_WIDTH) - (SLOPE_FIRST - SLOPE_BENCHED) * ramp(a, 8, 26) + (SLOPE_STEEPEST - SLOPE_BENCHED) * ramp(a, 130, 170);
  // Hummocks and soil creep under the turf, then spurs and gullies running down the fall line.
  h -= 0.14 * fbm2(x / 4.3 + 1.1, z / 4.3, 3) * smoothstep(1, 8, a) * smoothstep(500, 200, a);
  const warp = 9 * fbm2(x / 60 + 4.2, a / 90, 2);
  h -= 5 * (ridged((x + warp) / 42 + 6.6, a / 260) - 0.6) * smoothstep(10, 70, a) * smoothstep(900, 500, a);
  const creekWarp = 70 * fbm2(a / 320 + 2.2, x / 900, 2);
  const creek = ridged((x + creekWarp) / 270 + 9.4, a / 1500);
  h += 30 * creek * creek * smoothstep(60, 420, a) * smoothstep(1500, 950, a);
  h -= 42 * fbm2(x / 380, z / 380, 3) * smoothstep(80, 500, a);
  h = shoulder(x, z, a, h);
  for (const s of SPURS) h = spur(x, z, a, h, s);
  return h;
}

/**
 * The shoulder and the lower knoll stand east of the fall line under the swing, and nothing of them
 * may stand in it (the river is seen down it). Their west flanks used to be cut off between x = 13
 * and 17: far down the slope, where the lower knoll stands 25-35 m over the fall line there, that
 * cut was a cliff four metres wide, drawn by the mesh as a stepped wall with the terraces' pattern
 * smeared down it (and a house stood on its lip). Now a flank may stand no higher over the slope
 * than a bluff rising from x = FLANK_FOOT at FLANK_GRADE over the slope's own surface (which falls
 * away eastward itself at 0.3-0.6 there, so the bluff stands at about 56-60 degrees): steep, but ground.
 */
const FLANK_FOOT = 13;
const FLANK_GRADE = 2.1;
/** The fall of a spur's surface `top` at x, held down to the bluff's line over the slope's own fall `h`. */
const bluff = (top: number, h: number, x: number): number => smax(top, h - FLANK_GRADE * (x - FLANK_FOOT), 4);

/**
 * Extra fall of a spur's flank `out` m beyond its rounded top: steepening at first, then a straight
 * slope (the square alone made the foot of a long flank steeper than 60 degrees).
 */
function flankFall(out: number): number {
  return out < 55 ? 0.005 * out * out : 0.005 * 55 * 55 + 0.55 * (out - 55);
}

/** The shoulder's crest line: starts at SHOULDER_O just below the brow and runs along SHOULDER_U. */
export const SHOULDER_O = { x: 27, z: -5 } as const;
export const SHOULDER_U = { x: 0.5, z: -0.866 } as const;
/** Grade of the shoulder's crest, and how far along it the level knoll begins and ends, m. */
export const SHOULDER_GRADE = 0.22;
export const SHOULDER_KNOLL = [88, 128] as const;

/** Metres fallen along the shoulder's crest at distance s along it. */
export function shoulderCrest(s: number): number {
  return 0.35 + SHOULDER_GRADE * ramp(s, 0, 14) - (SHOULDER_GRADE - 0.035) * ramp(s, SHOULDER_KNOLL[0], 30) + (0.75 - 0.035) * ramp(s, SHOULDER_KNOLL[1], 40);
}

/**
 * A shoulder of the spur, ahead and to the right of the swing (about 30 degrees right): its rounded
 * crest goes down at about 12 degrees for 90 m to a level knoll, while the slope either side falls
 * at 32-40. The long slope itself lies below the line of sight over the brow, so this is where the
 * hillside is seen going down, looking right or from behind: grass, stones, fields, a house.
 */
function shoulder(x: number, z: number, a: number, h: number): number {
  if (x < FLANK_FOOT - 6 || x > 220) return h;
  const sx = x - SHOULDER_O.x;
  const sz = z - SHOULDER_O.z;
  const s = sx * SHOULDER_U.x + sz * SHOULDER_U.z;
  if (s < -40 || s > 420) return h;
  const t = Math.abs(sx * SHOULDER_U.z - sz * SHOULDER_U.x + 5 * fbm2(s / 70 + 3.3, 8.8, 2));
  const half = 4 + 0.035 * Math.min(Math.max(s, 0), 200) + 5 * smoothstep(SHOULDER_KNOLL[0] - 30, SHOULDER_KNOLL[0] + 20, s);
  const out = Math.max(t - half - 12, 0);
  const top = shoulderCrest(s) + 0.85 * ramp(t, half, 12) + flankFall(out) - 0.5 * fbm2(x / 13 + 5.1, z / 13, 3) * smoothstep(0, 30, s);
  // (It dies out toward its far edges too: it used to stop dead at x = 220 and at s = 420, a wall where it still stood over the slope.)
  const mask = smoothstep(0, 7, a) * smoothstep(220, 130, x) * smoothstep(420, 320, s);
  return h + (smin(h, bluff(top, h, x), 7) - h) * mask;
}

/** A lesser spur of our hill: a rounded crest running out from `o` along `u`, the slope falling away either side of it. */
interface Spur {
  o: { readonly x: number; readonly z: number };
  u: { readonly x: number; readonly z: number };
  /** Metres fallen along the crest at distance s along it. */
  crest: (s: number) => number;
  /** Half-width of the rounded top at s, m. */
  half: (s: number) => number;
  /** 0..1, where it stands: by distance along it, and by x. */
  stands: (s: number, x: number) => number;
  /** Whether its flank is held east of the fall line under the swing (`bluff`). */
  east?: boolean;
  seed: number;
}

/**
 * So that the hill extends further and holds more houses, two more spurs carry the
 * village out from the hilltop. The shoulder's crest runs on past its knoll, bending toward the
 * valley, down to a lower knoll about 55 m below the swing and 250-300 m out: from the seat it
 * shows left of the first knoll, between it and the river. And a spur runs out to the west (the
 * rider's left, 70 degrees off the view ahead, clear of the side stream's valley) to a broad knoll
 * 15 m below the swing.
 */
export const LOWER_O = { x: SHOULDER_O.x + SHOULDER_U.x * SHOULDER_KNOLL[1], z: SHOULDER_O.z + SHOULDER_U.z * SHOULDER_KNOLL[1] } as const;
export const LOWER_U = { x: 0.105, z: -0.9945 } as const;
export const LOWER_KNOLL = [115, 168] as const;
export const WEST_O = { x: -40, z: 14 } as const;
export const WEST_U = { x: -0.94, z: -0.3412 } as const;
export const WEST_KNOLL = [107, 172] as const;

/** Metres fallen along the lower knoll's crest, which leaves the end of the shoulder's knoll. */
function lowerCrest(s: number): number {
  return shoulderCrest(SHOULDER_KNOLL[1]) - 0.15 + 0.36 * ramp(s, 6, 20) - 0.33 * ramp(s, LOWER_KNOLL[0] - 27, 30) + 0.67 * ramp(s, LOWER_KNOLL[1], 40);
}

function westCrest(s: number): number {
  return 0.4 + 0.14 * ramp(s, 0, 14) - 0.11 * ramp(s, WEST_KNOLL[0] - 15, 30) + 0.7 * ramp(s, WEST_KNOLL[1], 40);
}

const SPURS: readonly Spur[] = [
  { o: LOWER_O, u: LOWER_U, crest: lowerCrest, half: (s) => 6 + 9 * smoothstep(70, 115, s), stands: (s) => smoothstep(-14, 12, s), east: true, seed: 5.9 },
  {
    o: WEST_O,
    u: WEST_U,
    crest: westCrest,
    half: (s) => 5 + 0.03 * Math.min(Math.max(s, 0), 120) + 8 * smoothstep(70, 112, s),
    stands: (s, x) => smoothstep(-6, 10, s) * smoothstep(-22, -30, x),
    seed: 1.4,
  },
];

/** The slope's fall `h` at (x, z) with the spur standing on it (the same rounded section as the shoulder's). */
function spur(x: number, z: number, a: number, h: number, sp: Spur): number {
  const sx = x - sp.o.x;
  const sz = z - sp.o.z;
  const s = sx * sp.u.x + sz * sp.u.z;
  if (s < -20 || s > 420) return h;
  // (Its nose dies out beyond its knoll: it used to stop dead at s = 330, a wall across its end, 100 m high on the lower knoll.)
  const stands = sp.stands(s, x) * smoothstep(0, 7, a) * smoothstep(420, 200, s);
  if (stands <= 0) return h;
  const t = Math.abs(sx * sp.u.z - sz * sp.u.x + 5 * fbm2(s / 70 + sp.seed, 8.8, 2));
  if (t > 520) return h;
  const half = sp.half(s);
  const out = Math.max(t - half - 12, 0);
  const top = sp.crest(s) + 0.85 * ramp(t, half, 12) + flankFall(out) - 0.5 * fbm2(x / 13 + sp.seed, z / 13, 3) * smoothstep(0, 30, s);
  return h + (smin(h, sp.east ? bluff(top, h, x) : top, 7) - h) * stands;
}

/** Distance outside the flat swing rectangle (0 inside it). */
function outside(x: number, z: number): number {
  const ex = Math.max(Math.abs(x) - FLAT_HALF_X, 0);
  const ez = Math.max(z - FLAT_HALF_Z, -z - FLAT_FRONT, 0);
  return Math.hypot(ex, ez);
}

/** Ridged fractal noise, 0..1: sharp crests with rounded hollows, the shape water leaves. */
function ridgedFbm(x: number, y: number, octaves: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let f = 1;
  for (let o = 0; o < octaves; o++) {
    // Rounded at the very crest: hills worn by rain, not knife edges.
    const n = noise2(x * f + o * 17.3, y * f - o * 9.1);
    const r = 1.1 - Math.sqrt(n * n + 0.01);
    sum += amp * r * r;
    norm += amp;
    amp *= 0.42;
    f *= 2.1;
  }
  return sum / norm;
}

/** Smooth minimum (polynomial), blends over `k` metres. */
function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
}

/**
 * The rivers. The main river comes down a long valley from the snow range (the north reach, running
 * toward the eye), meets a side stream from the west at the foot of our spur, and turns east along
 * the foot of our hill (the cross reach). So there is a deep valley ahead, one to the left and one
 * to the right, with our spur standing over the confluence.
 *
 * The rivers should not end like a waterfall but disappear between hills, and some parts of the
 * river should be larger. So each reach is a
 * drawn course (a centre line and two widths along it, tabulated once in a `Course`):
 * - The north reach spreads over a broad braided plain (1.4-2.7 km ahead), is gathered into one
 *   thread where spurs come down to it from both banks (3.0-3.3 km), opens again round a wide bend
 *   to the right (3.5-4.2 km) and turns hard left into a gorge (from 4.4 km). Seen from the seat
 *   the spur inside that turn stands across the line of sight, so the river is lost between the
 *   hills at about 4.7 km, running sideways, and never climbs the picture as a pale streak. It
 *   winds on unseen, behind the hills on the left, to the head of the valley.
 * - The cross reach keeps its line along the foot of our hill; from about 2.4 km west and 3 km east
 *   it swings away south round the shoulders of our own hill, so both ends pass out of sight
 *   behind them. The side stream's bed thins to nothing in its wooded gorge.
 */
type Knots = readonly (readonly [number, number])[];

/** A smooth curve through knots (t, value): cubic Hermite, Catmull-Rom tangents, straight on beyond the ends. */
function spline(knots: Knots, t: number): number {
  let i = 0;
  while (i < knots.length - 2 && t > knots[i + 1]![0]) i++;
  const [t0, v0] = knots[i]!;
  const [t1, v1] = knots[i + 1]!;
  const tangent = (j: number): number => {
    const a = knots[Math.max(j - 1, 0)]!;
    const b = knots[Math.min(j + 1, knots.length - 1)]!;
    return (b[1] - a[1]) / (b[0] - a[0]);
  };
  const h = t1 - t0;
  const u = Math.min(Math.max((t - t0) / h, 0), 1);
  const m0 = tangent(i) * h;
  const m1 = tangent(i + 1) * h;
  const u2 = u * u;
  const u3 = u2 * u;
  const value = (2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * m1;
  return t < t0 ? value + tangent(i) * (t - t0) : t > t1 ? value + tangent(i + 1) * (t - t1) : value;
}

/** A width along a river: eases from knot to knot (level at each), held beyond the ends. */
function profile(knots: Knots, t: number): number {
  for (let i = 1; i < knots.length; i++) {
    const [t1, v1] = knots[i]!;
    if (t <= t1) {
      const [t0, v0] = knots[i - 1]!;
      return v0 + (v1 - v0) * smoothstep(t0, t1, t);
    }
  }
  return knots[knots.length - 1]![1];
}

/** Where the north reach meets the cross reach, m ahead. */
export const CONFLUENCE_AHEAD = 1165;
/** The north reach is followed this far up; beyond, the valley closes behind the far ridges. */
const NORTH_END = 9000;

/** The north reach: (distance ahead, x) of its centre line; half-widths of the level floor and of the gravel bed. */
const NORTH_LINE: Knots = [
  [-400, 60],
  [1165, 0],
  [1600, -80],
  [2100, -200],
  [2600, -210],
  [3000, -60],
  [3400, 200],
  [3800, 430],
  [4150, 470],
  [4450, 260],
  [4800, -160],
  [5300, -640],
  [6000, -1150],
  [6800, -1500],
  [7700, -1450],
  [8600, -1000],
  [9600, -700],
  [11500, -760],
];
const NORTH_FLOOR: Knots = [
  [1165, 215],
  [1500, 300],
  [2100, 345],
  [2600, 320],
  [2950, 170],
  [3150, 115],
  [3400, 220],
  [3700, 300],
  [4050, 290],
  [4250, 170],
  [4450, 70],
  [5300, 58],
  [6800, 54],
  [7700, 120],
  [8600, 70],
  [9200, 45],
];
const NORTH_BED: Knots = [
  [1165, 125],
  [1500, 150],
  [2050, 215],
  [2500, 190],
  [2850, 70],
  [3000, 38],
  [3250, 38],
  [3500, 110],
  [3800, 155],
  [4050, 140],
  [4300, 60],
  [4450, 38],
  [6600, 38],
  // The reach ends in the trees before the valley's head climbs the first far ridge: a bed drawn
  // on up that slope was the pale streak that read as a waterfall.
  [7300, 0],
];
/** The cross reach, by x: the side stream west of the confluence (small), the main river east of it. */
const CROSS_FLOOR: Knots = [
  [-4500, 30],
  [-3000, 36],
  [-1900, 46],
  [-1100, 70],
  [-500, 150],
  [0, 215],
  [700, 190],
  [1300, 150],
  [1900, 95],
  [2700, 260],
  [3600, 220],
  [4700, 120],
  [6000, 100],
];
const CROSS_BED: Knots = [
  [-3800, 0],
  [-3000, 6],
  [-2200, 13],
  [-1500, 17],
  [-900, 24],
  [-400, 50],
  [0, 125],
  [500, 105],
  [1200, 75],
  [1900, 44],
  [2700, 150],
  [3500, 110],
  [4700, 60],
  [6000, 45],
];

/** The north reach's centre line: x at distance ahead d (a small wander on top, so no bend is a clean arc). */
const northLine = (d: number): number => spline(NORTH_LINE, d) + 30 * Math.sin(d / 260 + 1.7);
/**
 * The cross reach's centre line: distance ahead (-z) at x. The side stream winds in its narrow
 * valley (bends 800 m apart, swinging 80 m): seen from the swing its 2 km in sight ran dead
 * straight up the picture otherwise.
 */
const crossLine = (x: number): number =>
  1150 +
  230 * Math.sin(x / 1500 + 2.9) +
  90 * Math.sin(x / 610 + 3.6) +
  80 * smoothstep(-350, -800, x) * Math.sin(x / 130 + 0.6) -
  1.1 * ramp(-x, 2400, 1200) -
  0.8 * ramp(x, 3000, 1400);

/**
 * A river tabulated along its axis (x for the cross reach, distance ahead for the north reach).
 * Per sample: centre line, its slope, length run so far, half-width of the level floor, half-width
 * of the gravel bed. The height function reads these a few million times at load.
 */
interface Course {
  from: number;
  count: number;
  data: Float64Array;
  /** The river runs between these two places on the axis. */
  lo: number;
  hi: number;
  /** sqrt(1 + s * s) for the steepest slope s of the centre line. */
  steep: number;
}
const COURSE_STEP = 8;
const FIELDS = 5;
/** Every COARSE-th sample is a corner of the polyline used for distances far from the line (160 m). */
const COARSE = 20;
/** Beyond this far from a river the land no longer depends on it, m. */
const REACH = 2400;

function tabulate(from: number, to: number, lo: number, hi: number, line: (t: number) => number, floor: Knots, bed: Knots): Course {
  const count = Math.round((to - from) / COURSE_STEP) + 1;
  const data = new Float64Array(count * FIELDS);
  let length = 0;
  let previous = line(from);
  let steepest = 0;
  for (let i = 0; i < count; i++) {
    const t = from + i * COURSE_STEP;
    const centre = line(t);
    length += Math.hypot(i > 0 ? COURSE_STEP : 0, centre - previous);
    previous = centre;
    data[i * FIELDS] = centre;
    data[i * FIELDS + 1] = (line(t + 1) - line(t - 1)) / 2;
    data[i * FIELDS + 2] = length;
    data[i * FIELDS + 3] = profile(floor, t);
    data[i * FIELDS + 4] = profile(bed, t);
    steepest = Math.max(steepest, Math.abs(data[i * FIELDS + 1]!));
  }
  return { from, count, data, lo, hi, steep: Math.sqrt(1 + steepest * steepest) };
}

/** Reads a course at t into `out`: centre, slope, length, floor half-width, bed half-width. */
function read(course: Course, t: number, out: Float64Array): Float64Array {
  const f = Math.min(Math.max((t - course.from) / COURSE_STEP, 0), course.count - 1.001);
  const i = Math.floor(f);
  const a = f - i;
  const k = i * FIELDS;
  for (let j = 0; j < FIELDS; j++) out[j] = course.data[k + j]! * (1 - a) + course.data[k + FIELDS + j]! * a;
  return out;
}

/**
 * Distance from the point (t along the course's axis, v across it) to the centre line, capped at
 * REACH; `at` receives the course's values at the nearest place on the axis.
 * Close to the line this is the offset square to it at the same t: exact on the line, and what the
 * bed's patterns are laid out in. Far from the line that estimate is worthless wherever the line
 * bends (it is the distance to a tangent, which swings round as the line turns: the hills behind a
 * bend were cut by walls), so there the true distance to the line, as a coarse polyline, takes over.
 */
function distanceTo(course: Course, t: number, v: number, at: Float64Array): number {
  const tc = Math.min(Math.max(t, course.lo), course.hi);
  read(course, tc, at);
  const dv = v - at[0]!;
  const dt = t - tc;
  const estimate = Math.hypot(dv / Math.sqrt(1 + at[1]! * at[1]!), dt);
  if (estimate < 300) return estimate;
  let far = REACH;
  // (No point of the line is nearer than this: it cannot close in faster than its steepest slope.)
  if (Math.max(Math.abs(dv) / course.steep, Math.abs(dt)) < REACH) {
    // The nearest point lies no further along the axis than the point straight across is away.
    const span = COURSE_STEP * COARSE;
    const reach = Math.hypot(dv, dt) + Math.abs(dt);
    const first = Math.max(Math.floor((tc - reach - course.from) / span), Math.ceil((course.lo - course.from) / span));
    const last = Math.min(Math.ceil((tc + reach - course.from) / span), Math.floor((course.hi - course.from) / span));
    let best = REACH * REACH;
    for (let i = first; i < last; i++) {
      const t0 = course.from + i * span;
      const v0 = course.data[i * COARSE * FIELDS]!;
      const ev = course.data[(i + 1) * COARSE * FIELDS]! - v0;
      const u = Math.min(Math.max(((t - t0) * span + (v - v0) * ev) / (span * span + ev * ev), 0), 1);
      const a = t - t0 - u * span;
      const b = v - v0 - u * ev;
      best = Math.min(best, a * a + b * b);
    }
    far = Math.sqrt(best);
  }
  return estimate + (far - estimate) * smoothstep(300, 800, estimate);
}

const NORTH = tabulate(0, 12000, CONFLUENCE_AHEAD, NORTH_END, northLine, NORTH_FLOOR, NORTH_BED);
const CROSS = tabulate(-12600, 12600, -12600, 12600, crossLine, CROSS_FLOOR, CROSS_BED);
const crossAt = new Float64Array(FIELDS);
const northAt = new Float64Array(FIELDS);
const lookup = new Float64Array(FIELDS);

/** The cross reach: distance ahead (-z) of its centre line at x. */
export function riverAhead(x: number): number {
  return read(CROSS, x, lookup)[0]!;
}

/** The north reach: x of its centre line at distance ahead d. */
export function riverNorthX(d: number): number {
  return read(NORTH, d, lookup)[0]!;
}

export interface Valley {
  /** Distance to the nearest river centre line, m. */
  river: number;
  /** Half-width of the pale gravel bed here, m. */
  gravel: number;
  /** Half-width of the level valley floor here (gravel and fields), m. */
  flat: number;
  /** Height of the river bed here, m. */
  floor: number;
  /**
   * Signed distance across the nearest reach (m; its sign tells the banks apart). Where the reaches
   * meet the sign means nothing and may flip: see `sure`.
   */
  cross: number;
  /** Distance along the stream, increasing downstream (m), continuous through the confluence. */
  along: number;
  /** 0..1: how far the sign of `cross` can be trusted (0 at the confluence). */
  sure: number;
  /** How big the river is here: 1 the main river, 0.4 the side stream west of the confluence. */
  size: number;
  /**
   * 0..1: how far the north reach is the nearer of the two, and the distance along each reach on
   * its own (`along` blends them). The side valleys of the hills are laid out along each.
   */
  north: number;
  alongCross: number;
  alongNorth: number;
}

/** x of the confluence, where `along` of the two reaches is made to agree, and each course's length there. */
const CONFLUENCE_X = riverNorthX(CONFLUENCE_AHEAD);
const NORTH_LENGTH = read(NORTH, CONFLUENCE_AHEAD, lookup)[2]!;
const CROSS_LENGTH = read(CROSS, CONFLUENCE_X, lookup)[2]!;

/**
 * A footbridge over the side stream just above the confluence, in view from the swing: it crosses
 * at x = BRIDGE_X, from bank to bank (BRIDGE_HALF either side of the stream's line at BRIDGE_AHEAD).
 */
export const BRIDGE_X = -470;
export const BRIDGE_AHEAD = riverAhead(BRIDGE_X);
export const BRIDGE_HALF = read(CROSS, BRIDGE_X, lookup)[4]! * 1.15 + 16;

export function valleyAt(x: number, z: number): Valley {
  const d = -z;
  // Offsets are measured square to each centre line (the reaches swing at up to ~50 degrees to
  // their axis; measured straight along it, the floor would pinch and the walls close in at every
  // bend), and distance along the stream is the length run, so the bed's patterns are not squeezed.
  const dCross = distanceTo(CROSS, x, d, crossAt);
  const signedCross = d - crossAt[0]!;
  const dd = Math.min(Math.max(d, CONFLUENCE_AHEAD), NORTH_END);
  const dNorth = distanceTo(NORTH, d, x, northAt) + Math.max(d - NORTH_END, 0) * 0.4;
  const signedNorth = x - northAt[0]!;
  const north = smoothstep(-250, 250, dCross - dNorth);
  // The side stream (west of the confluence) climbs fast; the main river falls east.
  const floorCross = VALLEY_FLOOR + 0.05 * soft(-x, 250, 200) - 0.004 * soft(x, 300, 200);
  const floorNorth = VALLEY_FLOOR + 0.012 * Math.max(d - CONFLUENCE_AHEAD, 0);
  // Each course's own widths (plain, narrows, bend, gorge), a little uneven from place to place.
  const wide = 0.5 + 0.5 * noise2(x / 830 + 3.1, z / 830 - 7.7);
  const flat = (crossAt[3]! + (northAt[3]! - crossAt[3]!) * north) * (0.9 + 0.2 * wide);
  const swell = 0.86 + 0.28 * (0.5 + 0.5 * noise2(x / 410 - 1.3, z / 410 + 5.9));
  const river = smin(dCross, dNorth, 160);
  // Sides: positive east of the north reach and north of the main river. The side stream's sides
  // are the other way round (positive on our bank), so that the ground between it and the north
  // reach has one sign whichever of the two is nearer.
  const side = north > 0.5 ? Math.sign(signedNorth) : x > CONFLUENCE_X ? Math.sign(signedCross) : -Math.sign(signedCross);
  // Where the reaches meet, and where the cross reach's sides swap at the confluence, the side
  // means nothing: `sure` falls to 0 there and the surface reads the plain distance instead.
  // (The distance used to be eased toward the signed one, through zero: a false centre line,
  // which the bed drew as a ruler-straight channel beside the confluence.)
  const meet = smoothstep(0.3, 0.9, 4 * north * (1 - north)) * smoothstep(1500, 600, Math.hypot(x - CONFLUENCE_X, d - CONFLUENCE_AHEAD));
  const sure = (1 - meet) * (north + (1 - north) * smoothstep(60, 220, Math.abs(x - CONFLUENCE_X)));
  // The north reach flows toward the eye, the cross reach east (+x); both lengths are counted from
  // the confluence.
  const alongCross = CONFLUENCE_X + crossAt[2]! - CROSS_LENGTH;
  const alongNorth = CONFLUENCE_X - (northAt[2]! - NORTH_LENGTH) - (d - dd);
  return {
    river,
    // In a gorge the river fills the floor from wall to wall; nowhere is the bed wider than that.
    gravel: Math.min((crossAt[4]! + (northAt[4]! - crossAt[4]!) * north) * swell, flat * 0.82),
    flat,
    floor: floorCross + (floorNorth - floorCross) * north,
    cross: side * river,
    along: alongCross + (alongNorth - alongCross) * north,
    sure,
    size: 1 - 0.6 * smoothstep(-120, -520, x) * (1 - north),
    north,
    alongCross,
    alongNorth,
  };
}

/**
 * 0..1: how much the ground at a point is farmed. The level valley floor beside the gravel, and
 * patches of the gentler slopes and spur shoulders, which are cut into terraces; the rest is forest.
 * `up` is the y of the ground's unit normal there; `form` (-1..1, see landform.ts) says whether it
 * stands proud (a spur, a shoulder: + ) or lies in a hollow (a gully: - ).
 *
 * So that the hills do not look empty, they are farmed over large areas, as the
 * mid-hills are: about half of all ground gentler than 40 degrees, in big irregular tracts, more
 * of it on the spurs and shoulders than in the gullies (which keep their woods).
 */
export function settled(x: number, z: number, h: number, up: number, v: Valley = valleyAt(x, z), form = 0): number {
  // (Where the side stream has no bed left, its gorge is still too narrow and wet to plough to the water.)
  const bed = Math.max(v.gravel, 6);
  const onFloor = smoothstep(v.flat * 1.2, v.flat * 0.95, v.river) * smoothstep(bed * 1.05, bed * 1.3, v.river);
  // More of it near our own hill, whose slopes carry the hamlet's fields.
  const patch = 0.5 + 0.5 * fbm2(x / 520 + 11.1, z / 520 - 6.3, 3) + 0.14 * smoothstep(4500, 1200, Math.hypot(x, z)) + 0.2 * ownGround(x, z) + 0.22 * form;
  const above = h - v.floor;
  const slopes = smoothstep(0.66, 0.76, up) * smoothstep(0.48, 0.58, patch) * smoothstep(25, 70, above) * smoothstep(1250, 950, above);
  return Math.max(onFloor, slopes);
}

/** Two summits that stand above eye level, either side of the valley ahead: [x, ahead, extra height, radius]. */
const SUMMITS: readonly (readonly [number, number, number, number])[] = [
  [2050, 3150, 560, 1050],
  [-2700, 3900, 420, 1500],
  [3900, 6400, 380, 1700],
  [-4600, 7300, 460, 1900],
];

/** How far the hills stand back from our own spur: the land round the swing belongs to `hillside`. */
export function ownGround(x: number, z: number): number {
  return smoothstep(1900, 900, Math.hypot(x, z - 300));
}

/**
 * The hills the rivers have cut into: steep walls rising from the valley floor to rounded crests,
 * spurs coming down to the water between side gullies. Because the walls follow the winding
 * rivers, the spurs of the two banks interlock.
 */
function valleyHills(x: number, z: number): number {
  const v = valleyAt(x, z);
  const r = Math.hypot(x, z);
  // Small relief on the floor itself, and the river's bed cut a few metres into it.
  let h = v.floor + 5 * fbm2(x / 300 + 31.7, z / 300, 3);
  // (No bed, no cut: with a zero width the step below would be 1 everywhere.)
  if (v.gravel > 0.5) h -= 3 * Math.min(v.gravel / 8, 1) * smoothstep(v.gravel * 1.3, v.gravel * 0.4, v.river);
  // The floor eases into the walls over about 70 m: a hard kink there is sampled by the mesh into
  // a saw-toothed foot line.
  const raw = (v.river - v.flat) / 1700;
  const EASE = 0.04;
  const t = Math.min(raw <= 0 ? 0 : raw < EASE ? (raw * raw) / (2 * EASE) : raw - EASE / 2, 1);
  if (t <= 0) return h;
  const own = ownGround(x, z);
  if (own >= 1) return h;
  let amp = (960 + 0.06 * Math.min(Math.max(r - 2500, 0), 7000)) * (0.5 + 0.78 * ridgedFbm(x / 3600 + 1.7, z / 3600 + 4.2, 3));
  for (const [sx, sd, sh, sr] of SUMMITS) {
    const q = ((x - sx) * (x - sx) + (-z - sd) * (-z - sd)) / (sr * sr);
    if (q < 6) amp += sh * Math.exp(-q);
  }
  // Spurs and the gullies between them, finer ribs on each spur.
  const warp = 260 * fbm2(x / 1900 + 8.8, z / 1900 - 3.3, 2);
  const spur = ridgedFbm((x + warp) / 1250 + 5.3, (z - warp) / 1250 + 2.9, 2);
  const shape = t * (1.6 - 0.6 * t);
  // Spurs stand out on the flanks and die into the rounded crest.
  const flank = 0.08 + 1.3 * t * (1 - t);
  h += amp * shape * (1 - flank + flank * spur) * (1 - own);
  // Side valleys running down the walls to the river, with the spurs between them: V-cut gullies
  // 300-500 m apart (sharp where the noise crosses zero) between rounded spurs, and a finer set
  // of ribs on each spur nearer the swing (further out the mesh is too coarse to carry them).
  // They die out toward the foot and notch the crest, so the skyline is not one smooth curve.
  // Each reach lays out its own bank: blending the distance along the two instead, where their
  // walls meet on a crest, squeezed hundreds of gullies into the seam (the streaked noses of the
  // hills either side of the confluence).
  const flanks = Math.min(t * 5, 1) * Math.sqrt(1 - t) * (1 - own);
  const ribbed = smoothstep(8000, 4500, r);
  const cut = (along: number): number => {
    const a = along + warp * 0.6;
    const side = Math.abs(noise2(a / 390 + 3.3, v.river / 2300 + 1.1));
    const rib = Math.abs(noise2(a / 170 + 9.1, v.river / 1100 + 4.7));
    // (Rounded over a few metres at the very bottom: the mesh cannot hold a knife cut.)
    return 96 * (Math.sqrt(side * side + 0.0016) - 0.37) + 24 * ribbed * (rib - 0.33);
  };
  h += flanks * (v.north <= 0 ? cut(v.alongCross) : v.north >= 1 ? cut(v.alongNorth) : cut(v.alongCross) * (1 - v.north) + cut(v.alongNorth) * v.north);
  // (The isotropic lumps were 50 m: hills modelled in lumps, with blobs of shadow. Relief is the water's now.)
  h += (24 * fbm2(x / 260 + 7.1, z / 260 - 4.4, 3) + 9 * fbm2(x / 60, z / 60, 2)) * Math.min(t * 5, 1) * (1 - own);
  return h;
}

/** Our spur: the hilltop meadow, the long slope below its brow, the hill rising behind. */
function hillside(x: number, z: number, q: number): number {
  // Hilltop: flat at the swing, then hummocky meadow rising into the hill behind.
  let h = 0;
  if (q > 0) {
    const behind = Math.max(z - FLAT_HALF_Z, 0);
    h += 0.06 * behind + 380 * (1 - Math.exp(-Math.pow(behind / 1400, 1.6)));
    h += 0.4 * fbm2(x / 9 + 3.3, z / 9 - 1.2, 3) * smoothstep(0, 14, q);
    h += Math.min(q / 60, 1) ** 2 * Math.min(0.5 + 0.05 * q, 90) * fbm2(x / 380, z / 380, 4);
    h *= smoothstep(0, FLAT_BLEND, q);
  }
  const a = beyondBrow(x, z);
  // Far behind, the spur joins the main hill: no drop there, so the hill closes the view back.
  if (a > 0) h -= drop(x, z, a) * smoothstep(1500, 500, z);
  return h;
}

function ridge(index: number, r: Ridge, x: number, d: number): number {
  const crest = r.d + r.wobble * fbm2(x / 5200, index * 3.3 + 77.1, 3);
  const dz = d - crest;
  const run = Math.hypot(dz, 300) - 300;
  // Rounded crest (radius 300 m), straight flanks.
  let h = r.h + r.vary * fbm2(x / 3100, index * 7.1 + 19.3, 3) - r.slope * run;
  // Spurs run down the flanks with gullies cut between them, deeper the further down: the shape
  // water leaves, not dunes. A second, finer set divides each spur.
  const warp = 500 * fbm2(x / 2600 + index * 11.3, dz / 2600, 2);
  const spur = ridged((x + warp) / 1250 + index * 53.1, dz / 5200);
  const rib = ridged((x - warp * 0.6) / 430 + index * 17.9, dz / 2100);
  h -= r.slope * run * (0.42 * (1 - spur * spur) + 0.13 * (1 - rib));
  h += r.relief * 0.8 * fbm2(x / 1800 + index * 37.7, dz / 1400 + 3.7, 3);
  return h;
}

/** Rock ribs and couloirs radiating from a summit: ridged noise in (angle, radius). */
function ribs(theta: number, rho: number, seed: number): number {
  // The fine ribs are packed tight in angle near the summit: fade them in with distance from it, so
  // that close to the top they are not walls.
  const fine = Math.min(rho / 2500, 1);
  // The couloirs bend and join as they fall (not straight spokes): the finer octaves' angle wanders
  // with distance from the summit.
  const bend = 0.09 * noise2(rho / 900 + seed, seed * 0.37) + 0.05 * noise2(rho / 420 + seed * 1.3, 4.1);
  return (
    ridged(theta * 9 + seed, rho / 1500) * 0.46 +
    ridged((theta + bend) * 23 + seed * 1.7, rho / 800) * 0.32 +
    // No finer octave: below ~300 m the mesh cannot carry it (see `massif`).
    (ridged((theta + 1.6 * bend) * 51 + seed * 2.3, rho / 500) * 0.22 - 0.11) * fine +
    0.11
  );
}

/**
 * How far ahead the range's main crest runs at x: a smooth line through the summits (pulled a
 * little behind each, so the summits stand forward on their own faces), wandering between them.
 */
function crestLine(x: number): number {
  let sum = 17000 * 0.02;
  let weight = 0.02;
  for (const p of PEAKS) {
    const w = Math.exp(-(((x - p.x) / 3200) ** 2));
    sum += w * (p.d + 500);
    weight += w;
  }
  return sum / weight + 600 * fbm2(x / 5200 + 41.3, 2.2, 2);
}

/** A fixed pseudo-random number in [0, 1) for small integer keys (shape parameters, not noise). */
const hash01 = (a: number, b: number): number => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};

/** The main summit's crest bearing (in the peak's (dx, dd) frame), about 24 degrees off east-west. */
const SUMMIT_CA = Math.cos(0.42);
const SUMMIT_SA = Math.sin(0.42);

/**
 * How far the main summit's crest lies below the top, m, at `u` m along it (0 = the top, negative
 * westward): a steep short end east, a notch, a false top about 33 m lower, then down to a shoulder.
 */
function summitCrest(u: number): number {
  if (u > 0) return 1.3 * u;
  return 0.16 * -u + 65 * Math.exp(-(((u + 250) / 110) ** 2)) - 40 * Math.exp(-(((u + 430) / 90) ** 2));
}

/**
 * A hanging glacier on the main summit's face, left of the line toward the eye: the face eases to a
 * snow shelf 0.6-1.0 km from the crest and breaks off in an ice cliff at its outer edge.
 */
function hangingGlacier(theta: number, rho: number): number {
  let a = theta + Math.PI / 2 + 0.38;
  a -= 2 * Math.PI * Math.round(a / (2 * Math.PI));
  const lateral = rho * a + 160 * Math.sin(rho / 260);
  const r0 = 620;
  const r1 = 960 + 70 * Math.sin(lateral / 300);
  // The cliff (~150 m) is spread over 260 m so the face stays under the steepest grade.
  return 0.45 * Math.min(Math.max(rho - r0, 0), r1 - r0) * (1 - smoothstep(r1, r1 + 260, rho)) * Math.exp(-((lateral / 520) ** 2));
}

function massif(x: number, d: number): number {
  // One continuous crest linking the summits: saddles stay high (about three quarters of the main
  // summit), serrated by ridged noise along the crest (no detail finer than ~300 m: the mesh rows
  // are 20-30 m apart there, and finer relief stair-steps between them; the shader adds the rest).
  const crestDz = d - crestLine(x);
  const along = Math.abs(x + 1200) / 17000;
  const jag = ridged(x / 1500 + 7.7, 3.1) * 0.55 + ridged(x / 640 + 1.3, 8.2) * 0.3 + ridged(x / 310 + 5.1, 2.6) * 0.15;
  let h = 3250 + 330 * fbm2(x / 4200 + 12.9, 6.1, 3) + 560 * (jag - 0.58) - 1500 * along * along;
  // Buttresses fall from the wall toward the eye with couloirs between them; the faces are steep
  // under the crest and ease toward the foot.
  const run = Math.abs(crestDz);
  const cut = Math.min(run, 3000);
  const warp = 520 * fbm2(x / 2400 + 5.5, crestDz / 3000, 2);
  const buttress = ridged((x + warp) / 1150 + 23.1, crestDz / 7000);
  const flute = ridged((x - warp) / 420 + 3.9, crestDz / 2600);
  h -= 0.66 * run * (1.3 - 0.5 * Math.min(run / 5000, 1)) + cut * (0.24 * (1 - buttress * buttress) + 0.08 * (1 - flute));
  for (const [i, p] of PEAKS.entries()) {
    let dx = (x - p.x) / p.stretch;
    let dd = d - p.d;
    // The main summit is no point: a short crest (oblique to the eye) runs west from the top, through
    // a notch to a false top, and on down to a shoulder; the cone is built round that segment.
    let crestDrop = 0;
    if (i === 0) {
      const u = dx * SUMMIT_CA + dd * SUMMIT_SA;
      const v = dd * SUMMIT_CA - dx * SUMMIT_SA;
      const uc = Math.min(Math.max(u, -560), 90);
      crestDrop = summitCrest(uc);
      dx = (u - uc) * SUMMIT_CA - v * SUMMIT_SA;
      dd = (u - uc) * SUMMIT_SA + v * SUMMIT_CA;
    }
    const rho = Math.hypot(dx, dd);
    if (p.h + 700 - p.steep * rho * 0.33 < h - 300) continue;
    // Three or four aretes (knife ridges) run down from each summit between steep faces; the angle
    // is warped by noise so no two faces are alike.
    const theta = Math.atan2(dd, dx) + 0.4 * fbm2(rho / 2000 + i * 9.1, i * 3.7, 3);
    // Unequal aretes: each its own sharpness, strength and a shoulder (a step) at its own distance.
    let arete = 0;
    let bench = 0;
    for (let k = 0; k < 4; k++) {
      const dir = i * 2.39 + k * (Math.PI / 2) + 0.5 * Math.sin(i * 7.3 + k * 2.1);
      const f1 = hash01(i * 4 + k, 1);
      const f2 = hash01(i * 4 + k, 2);
      const a = Math.max(Math.cos(theta - dir), 0) ** (9 + 10 * f1) * (0.45 + 0.55 * f2);
      arete = Math.max(arete, a);
      bench += a * (120 + 280 * hash01(i * 4 + k, 3)) * Math.exp(-(((rho - (1100 + 2600 * f2)) / (560 + 400 * f1)) ** 2));
    }
    // Concave faces: steep near the summit, easing toward the foot. Aretes carry shoulders and
    // steps; the summit itself is a sharp, slightly lopsided point.
    // The aretes die out into the foot of the mountain, 4-6 km from the summit.
    // Lopsided: each summit falls faster on some sides than others, so no two are the same pyramid.
    const lop = 1 + 0.28 * Math.sin(theta + i * 1.7) + 0.12 * Math.sin(2 * theta + i * 4.3);
    const fall = p.steep * lop * rho * (1 - 0.3 * arete * smoothstep(5000, 2000, rho)) * (1.45 - 0.6 * Math.min(rho / 5500, 1));
    const ribAmp = 470 * Math.min(rho / 1500, 1) * Math.max(1 - rho / 8000, 0.2) * (1 - 0.6 * arete);
    // The aretes climb in steps and towers (gendarmes), so their skylines are ragged, not ruled.
    const towers = 150 * ridged(rho / 640 + i * 2.7, i * 5.3) ** 3 + 70 * ridged(rho / 300 + i * 6.1, i * 0.7) ** 2;
    const shoulder = arete * (230 * ridged(rho / 1300 + i * 4.1, i * 1.9) + towers) * Math.min(rho / 1100, 1) + bench;
    let peak = p.h - crestDrop - fall + shoulder + ribAmp * (ribs(theta, rho, i * 13.7) - 0.55);
    if (i === 0) peak += hangingGlacier(theta, rho);
    h = smax(h, peak, 260);
  }
  // Fade the range out sideways so its foot hides behind the far ridges.
  const az = Math.abs(Math.atan2(x, d));
  // ...and in front, so it is gone well before MASSIF_NEAR.
  return h - 6000 * smoothstep(0.62, 0.85, az) - 2400 * smoothstep(13600, 10900, d) - 1200 * smoothstep(13000, 12200, d) - 2000 * smoothstep(11200, 9500, d) + 70 * fbm2(x / 900 + 92.3, d / 900, 2);
}

/**
 * Height of the ground at (x, z), metres. Exactly 0 on the swing ground: |x| <= FLAT_HALF_X,
 * z <= FLAT_HALF_Z, on the hilltop side of the brow (`beyondBrow` <= 0).
 */
export function groundHeight(x: number, z: number): number {
  const q = outside(x, z);
  const d = -z;
  const r = Math.hypot(x, z);
  let h = r < 26000 ? valleyHills(x, z) : VALLEY_FLOOR;
  // Our own spur stands on the valley's south bank, over the confluence.
  if (r < 6000) h = smax(hillside(x, z, q) - 2500 * smoothstep(3500, 6000, r), h, 80);
  if (d > 6500) {
    for (const [i, r] of RIDGES.entries()) {
      // Skip ridges that cannot reach the current height (a smooth max of k adds nothing then).
      const reach = r.h + r.vary + r.relief * 1.3 - r.slope * Math.max(Math.abs(d - r.d) - r.wobble - 300, 0);
      if (reach > h - 160) h = smax(h, ridge(i, r, x, d), 160);
    }
  }
  if (d > MASSIF_NEAR) h = smax(h, massif(x, d), 400);
  return h;
}
