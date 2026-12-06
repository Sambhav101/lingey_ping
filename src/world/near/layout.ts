/**
 * Where the near things are (the hamlet, its footpaths, walls and trees), and the shape of the
 * ground within NEAR_RADIUS of the swing: the far `groundHeight`, cut into terraced fields below the
 * edge and up the hill behind, flattened into pads under the houses, with a shallow rut along the
 * worn track. Pure (no three.js), so it is unit tested and
 * every near part stands on the same ground.
 */
import { BROW_AHEAD, POLE_FOOT_X, POLE_FOOT_Z } from '../../core/layout';
import { createRandom, fbm2 } from '../../core/random';
import { SUN_DIRECTION } from '../../core/sun';
import { BENCH_END, BENCH_START, beyondBrow, groundHeight } from '../terrain';
import { clamp, smoothstep } from '../../core/math';
import { type Line, type Village, groundUnder, lineDistance, PAD, PAD_REACH, planVillage } from './hamlet';

/** The near ground mesh covers r < NEAR_RADIUS; the far land's near band starts 5 m inside it (land.ts). */
export const NEAR_RADIUS = 330;

/** The worn bare track under the swing, along the swing's travel (z). */
export const TRACK_HALF_WIDTH = 0.75;
export const TRACK_HALF_LENGTH = 7;
/**
 * The worn track reaches only TRACK_HALF_LENGTH / TRACK_FRONT ahead of the seat: it gives out in
 * tongues of turf half a metre short of the brow, where the level ground ends (the brow lies just
 * beyond the front poles).
 */
const TRACK_FRONT = TRACK_HALF_LENGTH / (BROW_AHEAD - 0.5);



export interface House {
  x: number;
  z: number;
  /** Footprint along the house's own x and z, m. */
  width: number;
  depth: number;
  /** Rotation about y, radians (the door and veranda face the house's own +z). */
  yaw: number;
  /** 0 red-ochre below and whitewash above, 1 bare stone, 2 whitewashed with blue trim, 3 red-ochre mud all over, 4 pale yellow lime wash over stone. */
  style: 0 | 1 | 2 | 3 | 4;
  /** 0 slate, 1 corrugated metal, 2 thatch, 3 blue-painted corrugated metal, 4 red-oxide painted metal. */
  roof: 0 | 1 | 2 | 3 | 4;
  /**
   * Read only by planVillage (hamlet.ts): 1 marks the houses the village dealt, and a hand-placed house
   * with 1 is given a path of its own. How finely a house is built goes by its distance from the
   * swing (houseBuild.ts FINE_RANGE), not by this.
   */
  detail?: 0 | 1;
  /** 0 (or absent) long and two-storeyed with a veranda, 1 small (one storey and a loft), 2 round-ended and thatched. */
  form?: 0 | 1 | 2;
  /** Radius of its level pad, m (PAD if absent). */
  pad?: number;
}

/** Height of a house of its form, as a share of the long two-storey house's. */
export const houseScale = (house: House): number => (house.form === 1 ? 0.74 : house.form === 2 ? 0.66 : 1);

/**
 * The houses placed by hand: four on the hilltop 40-90 m behind and beside the swing, one on the
 * shoulder's knoll. The rest of the village is laid out by rule round them (`village`).
 */
export const HOUSES: readonly House[] = [
  { x: 31, z: 25, width: 9.8, depth: 5.2, yaw: -2.2, style: 2, roof: 1 },
  { x: -34, z: 20, width: 9.5, depth: 5.2, yaw: 2.0, style: 0, roof: 0 },
  { x: -68, z: 60, width: 8.4, depth: 4.8, yaw: 0.7, style: 1, roof: 2 },
  { x: -23, z: 76, width: 9.0, depth: 5.0, yaw: 0.3, style: 0, roof: 3 },
  // On the knoll of the shoulder ahead-right (terrain.ts `shoulder`): never seen from nearer than about 120 m.
  { x: 80, z: -97, width: 8.4, depth: 4.8, yaw: -0.55, style: 2, roof: 3, detail: 1 },
];
/**
 * Where three more hand-placed houses stood on the open slope below the swing. The ground there
 * falls at 30 to 55 degrees, and each one's level pad was dragged out of it as a tower of bare
 * earth (visible when the swing goes high and looks down). Nothing
 * is built there now; the layout by rule still treats the three spots as taken, so that the rest of
 * the village stands where it did.
 */
const FORMER_HOUSES = [
  [-46, -172],
  [-112, -236],
  [18, -262],
] as const;
export { PAD, PAD_REACH };
/** Height of a house's walls and of its ridge above its pad, m. */
export const HOUSE_EAVE = 4.7;
export const HOUSE_RIDGE = 6.6;

/** The chautara: a two-tier dry-stone resting platform round the big pipal tree. */
export const CHAUTARA = { x: -13, z: 27, half: 2.7, height: 0.95 } as const;

/** Stone-laid footpaths (centre lines): from the swing to the chautara and on to each house. */
export const PATHS: readonly Line[] = [
  [[0.2, 7.2], [-1.6, 11.5], [-5.5, 17], [-9.2, 22.6], [-10, 23.6]],
  [[-15.8, 28.6], [-22, 29], [-29, 28], [-36, 29.5], [-47, 41], [-59, 55], [-63, 64], [-74, 84], [-92, 118], [-120, 150]],
  [[-1.6, 11.5], [6, 16.5], [14, 21], [22, 26], [25, 31.5], [31, 38.5], [44, 48], [58, 58], [80, 82]],
  [[-12.6, 30], [-14, 44], [-17.5, 60], [-20, 69], [-30, 84], [-26, 112], [-8, 160], [10, 230]],
];
export const PATH_HALF_WIDTH = 0.62;

/** Dry-stone walls (centre lines), about 0.9 m high. */
export const WALLS: readonly Line[] = [
  [[-18, 31.6], [-25, 31.8], [-32, 31.2], [-38, 33]],
  [[21.5, 17], [30, 15.6], [38, 17.4], [42, 22.5]],
  [[-40, 43.5], [-47, 49], [-52, 55.5]],
];

/** Conical straw stacks on a pole (winter fodder), beside the houses. */
export const STACKS: readonly (readonly [number, number])[] = [
  [38.5, 33],
  [-42, 27.5],
  [-30.5, 71],
];

let plan: Village | undefined;
/**
 * The whole village (so the hill extends further with more houses): the eight
 * hand-placed houses above and the rest laid out by rule (hamlet.ts), with their paths, yard walls,
 * stacks and bamboo. Worked out once, on first use.
 */
export function village(): Village {
  plan ??= planVillage({
    houses: HOUSES,
    gone: FORMER_HOUSES,
    ground: unbuiltHeight,
    reach: PAD_REACH,
    paths: PATHS,
    clear: [...TREES.map((t) => [t.x, t.z, 3] as const), ...FORMER_CLUMPS.map(([x, z]) => [x, z, 3] as const), [CHAUTARA.x, CHAUTARA.z, 6], [0, 0, 46]],
    radius: NEAR_RADIUS,
  });
  return plan;
}

/** The footpaths' meander: a point (x, z) is moved this far in x, and in z, before it is measured against the straight path lines, m. */
export const meanderX = (x: number, z: number): number => 0.5 * fbm2(z / 6 + 2.1, x / 6, 2);
export const meanderZ = (x: number, z: number): number => 0.5 * fbm2(x / 6 - 4.7, z / 6 + 9.3, 2);

/** Distance to the nearest footpath's centre line, m (meandering a little, as trodden paths do). */
export function pathDistance(x: number, z: number): number {
  if (z < 5 || x < -125 || x > 85) return Infinity;
  const mx = x + meanderX(x, z);
  const mz = z + meanderZ(x, z);
  let best = Infinity;
  for (const line of PATHS) best = Math.min(best, lineDistance(mx, mz, line));
  return best;
}

export interface TreeSite {
  x: number;
  z: number;
  /** Overall height, m. */
  height: number;
  seed: number;
}

/**
 * Broadleaf trees on the hilltop: two near the brow framing the view down, the big pipal on the
 * chautara, others among the houses. The sun is on the left, so their shadows run to the right.
 */
export const TREES: readonly TreeSite[] = [
  { x: -19, z: -1.5, height: 8, seed: 11 },
  { x: 10.5, z: -2.6, height: 9.5, seed: 23 },
  { x: CHAUTARA.x, z: CHAUTARA.z, height: 14, seed: 37 },
  { x: 24, z: 6, height: 10.5, seed: 41 },
  { x: -31, z: 49, height: 11, seed: 53 },
  { x: 46, z: 31, height: 12, seed: 59 },
];

/**
 * Where two bamboo clumps stood beside the swing until they were taken away. Nothing grows there now; the village's layout by
 * rule still leaves both spots clear, so that no house or path moved when they went.
 */
const FORMER_CLUMPS = [
  [15.5, 4],
  [-45, 14],
] as const;

const baseHeights = new Map<number, number>();
/** Ground height under a tree or house (cached: `sunShade` asks for it per vertex). */
function baseHeight(x: number, z: number): number {
  const key = x * 4099 + z;
  let h = baseHeights.get(key);
  if (h === undefined) {
    h = groundHeight(x, z);
    baseHeights.set(key, h);
  }
  return h;
}

/**
 * Fraction of sunlight (0..1) reaching a point past the crowns of the hand-built trees by the
 * swing. The sun never moves, so this is baked into the ground and the grass: the long shadows of
 * a low sun, far beyond the reach of the shadow map round the swing. (The village's crowns and its
 * houses cast theirs into the village's map instead: villageBuild.ts castShadows.)
 */
export function sunShade(x: number, y: number, z: number): number {
  let light = 1;
  for (const t of TREES) {
    const dx = t.x - x;
    if (dx > 6 || dx < -t.height * 3.6 || Math.abs(t.z - z) > t.height) continue;
    const rx = t.height * 0.36;
    const ry = t.height * 0.33;
    // Closest approach of the sun ray to the crown centre, in crown radii.
    const cx = dx / rx;
    const cy = (baseHeight(t.x, t.z) + t.height * 0.64 - y) / ry;
    const cz = (t.z - z) / rx;
    const sx = SUN_DIRECTION.x / rx;
    const sy = SUN_DIRECTION.y / ry;
    const sz = SUN_DIRECTION.z / rx;
    const along = (cx * sx + cy * sy + cz * sz) / (sx * sx + sy * sy + sz * sz);
    if (along < 0) continue;
    const miss = Math.hypot(cx - along * sx, cy - along * sy, cz - along * sz);
    // Ragged, dappled edge (in patches a few metres across: the ground's mesh, 0.3-0.6 m here,
    // cannot hold finer dapple and draws it as rows of dark dashes).
    const edge = miss + 0.3 * fbm2(x * 0.22 + t.seed, z * 0.22 + y * 0.15, 2);
    light *= 1 - 0.82 * smoothstep(1.05, 0.7, edge);
  }
  return light;
}

/** The sun's direction in a house's own frame (turned with its yaw). */
export function sunInHouse(house: House): [number, number, number] {
  const c = Math.cos(house.yaw);
  const s = Math.sin(house.yaw);
  return [c * SUN_DIRECTION.x - s * SUN_DIRECTION.z, SUN_DIRECTION.y, s * SUN_DIRECTION.x + c * SUN_DIRECTION.z];
}

/** 0..1 how worn bare the ground is at (x, z): the track, and patches at the pole feet. */
export function wear(x: number, z: number): number {
  // Widest where the feet drag at the bottom of the arc, narrowing toward the ends, ragged edges.
  // Ahead it gives out a little before the brow (feet leave the ground sooner on the way out).
  const zl = z < 0 ? -z * TRACK_FRONT : z;
  const u = zl / TRACK_HALF_LENGTH;
  const edge = TRACK_HALF_WIDTH * (1.15 - 0.6 * u * u) + 0.22 * fbm2(z * 1.7 + 3.1, x * 0.5 + 1.7, 4) + 0.12 * fbm2(z * 0.45 + 7.7, 2.2, 2);
  const centre = 0.08 * fbm2(z * 0.4 + 9.2, 4.4, 2);
  const across = smoothstep(edge + 0.3, edge - 0.25, Math.abs(x - centre));
  const along = smoothstep(TRACK_HALF_LENGTH + 0.8, TRACK_HALF_LENGTH - 2.5, zl + 0.9 * fbm2(x * 2.1, 5.5, 2));
  // Grass reclaims the outer ends in tongues.
  const tongues = 1 - smoothstep(0.45, 0.95, u) * smoothstep(0.45, 0.05, fbm2(x * 3.3 + 2.2, z * 1.4 - 6.1, 3) + 0.25);
  let w = across * along * tongues;
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const dx = x - sx * POLE_FOOT_X;
      const dz = z - sz * POLE_FOOT_Z;
      const d = Math.hypot(dx, dz) * (1 + 0.45 * fbm2(Math.atan2(dz, dx) * 1.3 + sx * 7 + sz * 3, 0.5, 3));
      w = Math.max(w, 0.85 * smoothstep(0.6, 0.15, d));
    }
  }
  return w;
}

/** Depth of the worn rut, m (deepest under the seat's lowest point, z = 0). */
export function rutDepth(x: number, z: number): number {
  const across = smoothstep(0.55, 0.05, Math.abs(x + 0.04 * Math.sin(z * 1.3)));
  const along = smoothstep(TRACK_HALF_LENGTH - 0.5, 0.5, Math.abs(z));
  return 0.045 * across * along;
}

export interface TerraceSample {
  height: number;
  /** 0..1, how much of the rice-terrace pattern applies here. */
  mask: number;
  /** Which step (integer part) and where across it (fraction: 0 at the foot of the wall above, the riser from 1 - RISER to 1). */
  step: number;
  /** 0..1 on the grass bank between two treads of the benched slope under the brow, 0 on a tread. */
  bank: number;
}

/** Fraction of each step taken by the riser (the steep earth wall). */
export const RISER = 0.28;
/** Where the riser begins, in steps. */
export const LIP = 1 - RISER;

/**
 * How far the fields' step lines stray from the level, in steps: some paddies come out half as wide
 * again, their neighbours narrower. (Each tread stays dead level: only where one gives way to the next
 * moves.) None above the brow.
 */
function stray(x: number, z: number, a: number): number {
  return a <= 40 ? 0 : 0.8 * fbm2(x / 29 + 2.6, z / 29 - 5.3, 2) * smoothstep(40, 100, a);
}

/** The pasture benches of the slope between the brow and the paddies begin this far beyond the brow, m. */
export const BENCH_FROM = 9;
/** Height of one bench (tread and bank), m; the share of its run that is tread; the tread's grade as a share of the slope's own. */
export const BENCH_STEP = 3.4;
export const BENCH_TREAD = 0.46;
export const BENCH_EASE = 0.34;
/** Mean of what a bench adds to the slope: taken off, so the cut at the back of a tread fills its lip. */
const BENCH_MEAN = (1 - BENCH_EASE) * (0.5 - (1 - BENCH_TREAD) / 2);

const grades = new Map<number, number>();
/** Grade (rise over run) of the smooth land at a point of a 4 m lattice (cached). */
function latticeGrade(i: number, j: number): number {
  const key = i * 8191 + j;
  let grade = grades.get(key);
  if (grade === undefined) {
    const h = groundHeight(i * 4, j * 4);
    grade = Math.hypot(groundHeight(i * 4 + 2, j * 4) - h, groundHeight(i * 4, j * 4 + 2) - h) / 2;
    grades.set(key, grade);
  }
  return grade;
}

/** Grade of the smooth land round (x, z), read off the lattice (continuous). */
function gradeAt(x: number, z: number): number {
  const i = Math.floor(x / 4);
  const j = Math.floor(z / 4);
  const u = x / 4 - i;
  const v = z / 4 - j;
  return (latticeGrade(i, j) * (1 - u) + latticeGrade(i + 1, j) * u) * (1 - v) + (latticeGrade(i, j + 1) * (1 - u) + latticeGrade(i + 1, j + 1) * u) * v;
}

/** Step height (m) at ground height h: 0.6 m near the meadow, 3.4 m from 22 m down. */
const STEP_TOP = 0.6;
/** Step height of the fields climbing the hill behind the swing: their stone risers face the rider. */
const STEP_UP = 1.15;
const STEP_LOW = 3.4;
const RAMP_TOP = -2;
const RAMP_LOW = -22;
const RAMP = (STEP_LOW - STEP_TOP) / (RAMP_TOP - RAMP_LOW);
const U_TOP = -RAMP_TOP / STEP_TOP;
const U_LOW = U_TOP + Math.log(STEP_LOW / STEP_TOP) / RAMP;

/** Steps counted down from the swing ground to height h (continuous): integral of dh / step. */
export function stepIndex(h: number): number {
  if (h >= 0) return -h / STEP_UP;
  if (h >= RAMP_TOP) return -h / STEP_TOP;
  if (h >= RAMP_LOW) return U_TOP + Math.log((STEP_TOP + (RAMP_TOP - h) * RAMP) / STEP_TOP) / RAMP;
  return U_LOW + (RAMP_LOW - h) / STEP_LOW;
}

/** Inverse of `stepIndex`. */
export function stepHeight(u: number): number {
  if (u <= 0) return -u * STEP_UP;
  if (u <= U_TOP) return -u * STEP_TOP;
  if (u <= U_LOW) return RAMP_TOP - (STEP_TOP * Math.exp((u - U_TOP) * RAMP) - STEP_TOP) / RAMP;
  return RAMP_LOW - (u - U_LOW) * STEP_LOW;
}

/** Height of the stairs themselves at step count t: level treads, each wall a plane from lip to foot. */
export function stairHeight(t: number): number {
  const k = Math.floor(t);
  return stepHeight(k + clamp((t - k - LIP) / RISER, 0, 1));
}

/** The same stairs as stood on close up: the wall rounded, and a low bund (earth lip) at each outer edge. */
export function shapedStair(t: number): number {
  const k = Math.floor(t);
  const f = t - k;
  // Going down the slope (t grows): flat paddy over (0, LIP), then the riser drops.
  const cut = stepHeight(k + smoothstep(LIP, 1, f));
  const bund = 0.18 * smoothstep(LIP - 0.12, LIP - 0.03, f) * smoothstep(LIP + 0.02, LIP - 0.03, f);
  return cut + bund;
}

/** The box round the left spur's wooded face, m: x west of `east`, z between `ahead` and `back`. */
export const WOODED = { east: -66, ahead: -110, back: -36 } as const;

/**
 * 0..1: the steep face of the left spur that falls away ahead, which the swing sees nearly edge-on
 * from above. No paddies there: every terrace drawn on it read as jagged fins or a checker. It is left to scrub and trees (villageBuild.ts `placeCrowns`).
 */
export function woodedFlank(x: number, z: number): number {
  if (x > WOODED.east || z < WOODED.ahead || z > WOODED.back) return 0;
  // How fast the land falls going ahead (toward -z).
  const falls = (groundHeight(x, z + 4) - groundHeight(x, z - 4)) / 8;
  const ragged = 7 * fbm2(x / 31 - 3.7, z / 31 + 8.9, 2);
  return smoothstep(WOODED.east, WOODED.east - 18, x + ragged) * smoothstep(WOODED.ahead + 8, WOODED.ahead + 22, z + ragged) * smoothstep(0.35, 0.55, falls);
}

/**
 * Terraced fields, the dominant land form: on the bench below the edge and stepping up the hill
 * behind the swing's meadow. Flat paddies following the contours, earth and stone risers between.
 */
export function terrace(x: number, z: number, base: number): TerraceSample {
  const r = Math.hypot(x, z);
  const a = beyondBrow(x, z);
  if (r < 36 && a < BENCH_FROM) return { height: base, mask: 0, step: 0, bank: 0 };
  const rim = smoothstep(NEAR_RADIUS - 8, NEAR_RADIUS - 40, r);
  const below = smoothstep(BENCH_START + 5, BENCH_START + 25, a) * smoothstep(BENCH_END, BENCH_END - 25, a);
  // The hilltop fields leave the swing's meadow, the footpaths and the brow alone.
  const above = a < -8 ? smoothstep(-8, -20, a) * smoothstep(38, 54, r) * smoothstep(1.2, 3.2, pathDistance(x, z)) : 0;
  let mask = Math.max(below, above) * rim;
  // (No paddies on ground steeper than about 55 degrees, the bluffs of the spurs: their risers
  // would stand one on top of the other. Below that the flanks are terraced like the rest: left
  // bare at 50, they cut a smooth wedge through the middle of the fields.)
  if (mask > 0) mask *= smoothstep(1.55, 1.35, gradeAt(x, z));
  if (mask > 0) mask *= 1 - woodedFlank(x, z);
  let height = base;
  // Counted past the return above whether there are fields here or not: the ground mesh
  // interpolates it, and a 0 beside a field swept a hundred steps across one triangle (hatched
  // streaks down every flank beside the fields).
  const step = stepIndex(base) + stray(x, z, a);
  // Low wide benches on the meadow, tall walls down the fall.
  if (mask > 0) height = base + (shapedStair(step) - base) * mask;
  // So the cliff is neither sloppy nor bare. Between the
  // brow and the paddies the slope is benched like old grazing terraces: gentle treads (about 11
  // degrees) and grass banks between them, following the contours, stronger in some places and
  // dying out into the plain slope in others. Cut and fill balance, so the slope's line stays.
  let bank = 0;
  if (a > BENCH_FROM && below < 1 && rim > 0) {
    // (None on the flanks of the spurs, 40 degrees and more: a bank there would stand like a wall.)
    const strength = smoothstep(BENCH_FROM, BENCH_FROM + 9, a) * (1 - below) * rim * (0.35 + 0.65 * smoothstep(-0.3, 0.25, fbm2(x / 57 + 4.4, z / 57 + 1.9, 2))) * smoothstep(0.95, 0.72, gradeAt(x, z));
    const t = (1.2 * fbm2(x / 31 + 7.7, z / 31 - 2.1, 2) - base) / BENCH_STEP;
    const f = t - Math.floor(t);
    // (The bank is mostly an even grade of about 43 degrees, its foot and lip rounded.)
    const up = Math.min(Math.max((f - BENCH_TREAD) / (1 - BENCH_TREAD), 0), 1);
    height += (f * (1 - BENCH_EASE) - (1 - BENCH_EASE) * (0.6 * up + 0.4 * up * up * (3 - 2 * up)) - BENCH_MEAN) * BENCH_STEP * strength;
    bank = strength * smoothstep(BENCH_TREAD, BENCH_TREAD + 0.12, f) * smoothstep(1, 0.9, f);
  }
  return { height, mask, step, bank };
}

/** The ground the near parts stand on, m. Equals `groundHeight` at and beyond NEAR_RADIUS. */
export function nearHeight(x: number, z: number): number {
  return nearSample(x, z).height;
}

export interface NearSample extends TerraceSample {
  /** The height here with the terraces and benches, before yards and the rut, m. */
  unbuilt: number;
}

export function nearSample(x: number, z: number): NearSample {
  const base = groundHeight(x, z);
  const t = terrace(x, z, base);
  let h = t.height;
  for (const house of village().houses) {
    const pad = house.pad ?? PAD;
    const dx = x - house.x;
    if (dx > pad + 2.5 || dx < -pad - 2.5) continue;
    const d = Math.hypot(dx, z - house.z);
    // (Never more than PAD_REACH above or below the unbuilt ground: where the land falls away from
    // a yard faster than that, the yard's edge goes down with it instead of standing as a wall.)
    if (d < pad + 2.5) h += (Math.min(Math.max(padHeight(house), t.height - PAD_REACH), t.height + PAD_REACH) - h) * smoothstep(pad + 2.5, pad, d);
  }
  const dc = Math.hypot(x - CHAUTARA.x, z - CHAUTARA.z);
  if (dc < 7) h += (chautaraBase() - h) * smoothstep(7, 4.2, dc);
  if (Math.abs(x) < 1 && Math.abs(z) < TRACK_HALF_LENGTH && beyondBrow(x, z) < -0.25) h -= rutDepth(x, z) * smoothstep(-0.25, -1, beyondBrow(x, z));
  return { height: h, mask: t.mask, step: t.step, bank: t.bank, unbuilt: t.height };
}

/** The ground before anything is built on it: the land with its terraces and benches, m. */
export function unbuiltHeight(x: number, z: number): number {
  return terrace(x, z, groundHeight(x, z)).height;
}

const pads = new Map<House, number>();
/**
 * A house's pad is cut and filled in balance: it lies midway between the lowest and the highest
 * unbuilt ground under the house (its walls, veranda and shed), so neither is more than half their
 * difference.
 */
export function padHeight(house: House): number {
  let pad = pads.get(house);
  if (pad === undefined) {
    const [low, high] = groundUnder(house, unbuiltHeight);
    pad = (low + high) / 2;
    pads.set(house, pad);
  }
  return pad;
}

let chautaraGround: number | undefined;
export function chautaraBase(): number {
  chautaraGround ??= groundHeight(CHAUTARA.x, CHAUTARA.z);
  return chautaraGround;
}

export interface Pebble {
  x: number;
  z: number;
  /** Size, m. */
  size: number;
  yaw: number;
  /** 0..1 colour pick. */
  tone: number;
}

/** Pebbles kicked to the sides of the track and gathered round the pole feet. */
export function placePebbles(seed = 5, count = 520): Pebble[] {
  const random = createRandom(seed);
  const pebbles: Pebble[] = [];
  while (pebbles.length < count) {
    const nearPole = random() < 0.25;
    let x: number;
    let z: number;
    if (nearPole) {
      const a = random() * Math.PI * 2;
      const d = 0.15 + random() ** 0.7 * 1.1;
      x = (random() < 0.5 ? -1 : 1) * POLE_FOOT_X + Math.cos(a) * d;
      z = (random() < 0.5 ? -1 : 1) * POLE_FOOT_Z + Math.sin(a) * d;
    } else {
      x = (random() - 0.5) * 2.6;
      z = (random() - 0.5) * 2 * (TRACK_HALF_LENGTH + 1);
    }
    const w = wear(x, z);
    if (random() > w * 1.2 || beyondBrow(x, z) > -0.12) continue;
    const big = random() < (nearPole ? 0.12 : 0.03);
    pebbles.push({ x, z, size: big ? 0.05 + random() * 0.07 : 0.008 + random() ** 2 * 0.035, yaw: random() * 6.283, tone: random() });
  }
  return pebbles;
}
