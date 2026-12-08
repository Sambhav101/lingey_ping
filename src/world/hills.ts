/**
 * The people on the hills across the valley, so they do not look empty: where
 * their hamlets and farmsteads stand, the earth tracks that zigzag up to them and the footpaths
 * between, and the trees that stand on every crest and edge of hill seen against what is behind
 * it. Worked out once at load in a build worker, from the same height function as the land, and
 * only for ground the swing can see (the eye never moves more than a few metres, so what is hidden
 * stays hidden). Pure: no three.js.
 *
 * - A survey (a 32 m grid) of height, slope, the lie of the land and the farmed ground; and, by
 *   bearing from the highest the eye rides, how high the ground in front stands: so, what is in
 *   sight, and where the edges are that the hills make against the ground or the sky behind them.
 * - Hamlets on the spurs, shoulders and crests and on the valley floor, their houses strung along
 *   the contour; single farmsteads over the terraced ground.
 * - Earth tracks from the larger hamlets down to the valley floor at a steady grade, turning back
 *   on themselves in hairpins inside a strip a few hundred metres wide (stacked zigzags), ending
 *   on any track already made; a few roads contouring the hillside; steep footpaths from the rest.
 * - Trees along the seen edges of the hills, in ragged runs, and by the houses.
 * - A map of what was made, for the land's surface to read (land.ts): tracks, yards, paths.
 */
import { clamp, smoothstep } from '../core/math';
import { createRandom, fbm2 } from '../core/random';
import { SUN_DIRECTION } from '../core/sun';
import { FORM, formOf, squareRelief } from './landform';
import { curvatureDrop, groundHeight, ownGround, settled, valleyAt } from './terrain';

/** The survey grid: NX by NZ nodes CELL m apart, from (X0, Z0). Our own hill and the land behind it lie inside but are left alone. */
const CELL = 32;
const NX = 512;
const NZ = 384;
const X0 = -8192;
const Z0 = -9728;
const X1 = X0 + (NX - 1) * CELL;
const Z1 = Z0 + (NZ - 1) * CELL;

/** The map the land's surface reads: `width` by `height` texels of `texel` m, from (x0, z0). */
export const MAP = { x0: -6400, z0: -8704, width: 2400, height: 1920, texel: 16 / 3 } as const;
/** Floats per house: x, y, z, yaw, length, width, height, roof (0..1), wall (0..1), sunlight (0..1). */
export const HOUSE_STRIDE = 10;
/** Floats per tree: x, y, z, crown radius, height, tone (0..1), kind (0 broadleaf, 1 pine), sunlight (0..1). */
export const TREE_STRIDE = 8;
/** Metres of seen hill edge to a tree, where a stand grows (it was 6: a picket line on every crest). */
const EDGE_TREE_SPACING = 14;

export interface Hills {
  /** RGBA, MAP.width by MAP.height: R earth tracks, G yards round the houses, B footpaths (A unused). */
  map: Uint8Array;
  houses: Float32Array;
  trees: Float32Array;
}

/** A track, road or path: its points (x, z, x, z, ...) from where it starts. */
export interface Line {
  points: number[];
  kind: 'track' | 'road' | 'path';
}

export interface HillPlan {
  houses: number[];
  trees: number[];
  lines: Line[];
}

interface Survey {
  h: Float32Array;
  /** y of the ground's unit normal. */
  up: Float32Array;
  /** Ribs and gullies (-1..1), and the lie of the land at both sizes together (-1..1). */
  rib: Float32Array;
  form: Float32Array;
  farmed: Float32Array;
  /** Height above the valley floor, m; -1 in a river's bed. */
  above: Float32Array;
  own: Float32Array;
}

function survey(): Survey {
  const n = NX * NZ;
  const h = new Float32Array(n);
  for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) h[j * NX + i] = groundHeight(X0 + i * CELL, Z0 + j * CELL);
  const fine = squareRelief(h, NX, NZ, Math.round(FORM[0].radius / CELL));
  const coarse = squareRelief(h, NX, NZ, Math.round(FORM[1].radius / CELL));
  const s: Survey = { h, up: new Float32Array(n), rib: new Float32Array(n), form: new Float32Array(n), farmed: new Float32Array(n), above: new Float32Array(n), own: new Float32Array(n) };
  for (let j = 0; j < NZ; j++) {
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i;
      const x = X0 + i * CELL;
      const z = Z0 + j * CELL;
      const dx = (h[j * NX + Math.min(i + 1, NX - 1)]! - h[j * NX + Math.max(i - 1, 0)]!) / (2 * CELL);
      const dz = (h[Math.min(j + 1, NZ - 1) * NX + i]! - h[Math.max(j - 1, 0) * NX + i]!) / (2 * CELL);
      s.up[k] = 1 / Math.sqrt(1 + dx * dx + dz * dz);
      s.rib[k] = clamp(fine[k]! / FORM[0].full, -1, 1);
      s.form[k] = formOf(fine[k]!, coarse[k]!);
      s.own[k] = ownGround(x, z);
      if (s.own[k]! >= 1) continue;
      const v = valleyAt(x, z);
      s.farmed[k] = settled(x, z, h[k]!, s.up[k]!, v, s.form[k]!);
      s.above[k] = v.river < Math.max(v.gravel, 6) * 1.35 ? -1 : h[k]! - v.floor;
    }
  }
  return s;
}

/** The survey node nearest (x, z), or -1 at or beyond the grid's edge. */
function cellOf(x: number, z: number): number {
  const i = Math.round((x - X0) / CELL);
  const j = Math.round((z - Z0) / CELL);
  return i < 1 || j < 1 || i >= NX - 1 || j >= NZ - 1 ? -1 : j * NX + i;
}

/** The surveyed height at (x, z), between the nodes (held at the grid's edge). */
function heightAt(h: Float32Array, x: number, z: number): number {
  const fx = clamp((x - X0) / CELL, 0, NX - 1.001);
  const fz = clamp((z - Z0) / CELL, 0, NZ - 1.001);
  const i = Math.floor(fx);
  const j = Math.floor(fz);
  const a = fx - i;
  const b = fz - j;
  const k = j * NX + i;
  return (h[k]! * (1 - a) + h[k + 1]! * a) * (1 - b) + (h[k + NX]! * (1 - a) + h[k + NX + 1]! * a) * b;
}

/** The highest and furthest forward the eye rides (the top of the forward swing): what cannot be seen from there is not seen. */
const EYE = { y: 7.2, z: -6.2 } as const;
const BEARINGS = 3600;
/** Nearer than this the ground is read straight from the height function (the brow, at a metre's grain), at fewer bearings. */
const NEAR_FIELD = 384;
const NEAR_BEARINGS = 360;
const STEP = 24;
const STEPS = 384;

interface Sight {
  /** By bearing and step out: tangent of the elevation of the highest ground nearer than that. */
  horizon: Float32Array;
  /** (bearing, step) pairs where ground in sight is followed by ground out of sight: an edge of hill. */
  edges: number[];
}

function sight(h: Float32Array): Sight {
  const near = new Float32Array(NEAR_BEARINGS);
  for (let b = 0; b < NEAR_BEARINGS; b++) {
    const a = (b / NEAR_BEARINGS) * 2 * Math.PI;
    const sin = Math.sin(a);
    const cos = Math.cos(a);
    let best = -Infinity;
    for (let r = 1.5; r < NEAR_FIELD; r *= 1.07) best = Math.max(best, (groundHeight(r * sin, EYE.z - r * cos) - EYE.y) / r);
    near[b] = best;
  }
  const horizon = new Float32Array(BEARINGS * STEPS);
  const edges: number[] = [];
  const over = new Float32Array(STEPS);
  for (let b = 0; b < BEARINGS; b++) {
    const a = (b / BEARINGS) * 2 * Math.PI;
    const sin = Math.sin(a);
    const cos = Math.cos(a);
    // (The lower of the near-field bearings either side: nothing is called hidden that might not be.)
    const n0 = Math.floor((b / BEARINGS) * NEAR_BEARINGS) % NEAR_BEARINGS;
    let run = Math.min(near[n0]!, near[(n0 + 1) % NEAR_BEARINGS]!);
    let last = STEPS;
    for (let k = 0; k < STEPS; k++) {
      const r = NEAR_FIELD + k * STEP;
      const x = r * sin;
      const z = EYE.z - r * cos;
      horizon[b * STEPS + k] = run;
      if (x < X0 || x > X1 || z < Z0 || z > Z1) {
        last = k;
        break;
      }
      const t = (heightAt(h, x, z) - curvatureDrop(r) - EYE.y) / r;
      over[k] = t - run;
      if (t > run) run = t;
    }
    for (let k = last; k < STEPS; k++) horizon[b * STEPS + k] = run;
    // An edge: ground in sight, then at least three steps (72 m) of ground out of sight.
    for (let k = 1; k + 3 < last; k++) if (over[k]! > 0 && over[k + 1]! <= 0 && over[k + 2]! <= 0 && over[k + 3]! <= 0) edges.push(b, k);
  }
  return { horizon, edges };
}

/** Whether the point (y a true height, before earth curvature) can be seen from where the eye rides. */
function inSight(s: Sight, x: number, y: number, z: number): boolean {
  const dz = z - EYE.z;
  const r = Math.hypot(x, dz);
  if (r < NEAR_FIELD + STEP) return true;
  const b = Math.round(((Math.atan2(x, -dz) / (2 * Math.PI) + 1) % 1) * BEARINGS) % BEARINGS;
  const k = Math.min(Math.floor((r - NEAR_FIELD) / STEP), STEPS - 1);
  const t = (y - curvatureDrop(r) - EYE.y) / r;
  const at = (bearing: number): number => s.horizon[((bearing + BEARINGS) % BEARINGS) * STEPS + k]!;
  return t > Math.min(at(b - 1), at(b), at(b + 1));
}

const SUN_FLAT = Math.hypot(SUN_DIRECTION.x, SUN_DIRECTION.z);

/** 0..1: how much of the low sun reaches (x, y, z) past the hills, marched over the survey toward the sun. */
function sunlight(h: Float32Array, x: number, y: number, z: number): number {
  let clear = 60;
  for (let s = 48; s < 7000 && clear > -12; s += 32 + s * 0.03) {
    const px = x + (SUN_DIRECTION.x / SUN_FLAT) * s;
    const pz = z + (SUN_DIRECTION.z / SUN_FLAT) * s;
    if (px < X0 || px > X1 || pz < Z0 || pz > Z1) break;
    clear = Math.min(clear, y + (SUN_DIRECTION.y / SUN_FLAT) * s - heightAt(h, px, pz));
  }
  return smoothstep(-10, 16, clear);
}

const inMap = (x: number, z: number): boolean =>
  x > MAP.x0 + 60 && x < MAP.x0 + MAP.width * MAP.texel - 60 && z > MAP.z0 + 60 && z < MAP.z0 + MAP.height * MAP.texel - 60;

interface Walk {
  /** Fall along the line (rise over run; negative climbs). */
  grade: number;
  /** Shortest and longest leg between hairpins, m; null: no hairpins (a road along the hillside). */
  legs: readonly [number, number] | null;
  /** How far either side of where it starts the line may swing before it turns back, m. */
  strip: number;
  length: number;
  step: number;
  /** Which way along the contour it sets off: 1 or -1. */
  side: number;
  /** Lines of the same owner (a hamlet's own track and roads) do not end on one another. */
  owner: number;
}

/** Where everything stands: houses, trees, and the lines of the tracks, roads and paths. */
export function planHills(seed = 4127): HillPlan {
  const random = createRandom(seed);
  const g = survey();
  const s = sight(g.h);
  const houses: number[] = [];
  const trees: number[] = [];
  const lines: Line[] = [];
  const grad = new Float64Array(2);
  /** The gradient of the surveyed ground at (x, z) into `grad`; returns its steepness (rise over run). */
  const slopeAt = (x: number, z: number): number => {
    const gx = (heightAt(g.h, x + CELL, z) - heightAt(g.h, x - CELL, z)) / (2 * CELL);
    const gz = (heightAt(g.h, x, z + CELL) - heightAt(g.h, x, z - CELL)) / (2 * CELL);
    grad[0] = gx;
    grad[1] = gz;
    return Math.hypot(gx, gz);
  };

  // Houses keep their distance: a 16 m grid of where one already stands.
  const PITCH = 16;
  const across = NX * (CELL / PITCH);
  const stands = new Uint8Array(across * NZ * (CELL / PITCH));
  const crowded = (x: number, z: number, reach: number): boolean => {
    const ci = Math.floor((x - X0) / PITCH);
    const cj = Math.floor((z - Z0) / PITCH);
    for (let j = cj - reach; j <= cj + reach; j++) for (let i = ci - reach; i <= ci + reach; i++) if (stands[j * across + i]) return true;
    return false;
  };

  const addTree = (x: number, z: number, pine: boolean, scale = 1): void => {
    const y = groundHeight(x, z);
    const r = Math.hypot(x, z);
    // Never thinner than about two and a half pixels of a 3840-wide frame (0.6 m a pixel per km):
    // far off, fewer and broader crowns stand for the many.
    const least = r * 0.00075;
    const radius = Math.max((pine ? 3.4 + random() * 1.6 : 3 + random() * 2.5) * scale, least);
    const height = Math.max((pine ? 12 + random() * 7 : 8 + random() * 5) * scale, radius * (pine ? 2.8 : 1.7));
    trees.push(x, y - curvatureDrop(r) - 1.5, z, radius, height, random(), pine ? 1 : 0, sunlight(g.h, x, y + height * 0.7, z));
  };

  const addHouse = (x: number, z: number, gap: number): boolean => {
    const k = cellOf(x, z);
    if (k < 0 || g.own[k]! > 0.02 || g.above[k]! < 6) return false;
    const steep = slopeAt(x, z);
    if (steep > 0.75 || crowded(x, z, gap)) return false;
    const y = groundHeight(x, z);
    if (!inSight(s, x, y + 5, z)) return false;
    stands[Math.floor((z - Z0) / PITCH) * across + Math.floor((x - X0) / PITCH)] = 1;
    // The long side lies along the contour, give or take; on level ground, any way.
    const yaw = steep > 0.03 ? Math.atan2(-grad[0]!, -grad[1]!) : random() * Math.PI;
    const r = Math.hypot(x, z);
    // A little larger far off, where a house is two or three pixels: it has to stay a house.
    const big = 1.12 + 0.28 * smoothstep(2500, 6000, r);
    houses.push(x, y - curvatureDrop(r), z, yaw + (random() - 0.5) * 0.5, (8 + random() * 4.5) * big, (5 + random() * 1.5) * big, (6.2 + random() * 2) * big, random(), random(), sunlight(g.h, x, y + 4, z));
    return true;
  };

  // Hamlets: likelier where the ground stands proud (a spur, a shoulder, a crest) or lies level
  // (the valley floor), fewer far off, never closer together than a few hundred metres.
  interface Hamlet {
    x: number;
    z: number;
    y: number;
    size: number;
  }
  const hamlets: Hamlet[] = [];
  for (let tries = 0; tries < 80000 && hamlets.length < 130; tries++) {
    const i = 2 + Math.floor(random() * (NX - 4));
    const j = 2 + Math.floor(random() * (NZ - 4));
    const k = j * NX + i;
    const x = X0 + i * CELL;
    const z = Z0 + j * CELL;
    const r = Math.hypot(x, z);
    if (r < 1000 || r > 7600 || g.own[k]! > 0.02 || g.above[k]! < 6 || g.up[k]! < 0.86) continue;
    if (!(g.farmed[k]! > 0.45 || (g.form[k]! > 0.3 && g.up[k]! > 0.9))) continue;
    if (!inSight(s, x, g.h[k]! + 5, z)) continue;
    const want = (0.2 + 0.8 * clamp(g.form[k]! * 1.6 + 0.25 + 3 * (g.up[k]! - 0.95), 0, 1)) * (0.35 + 0.65 * smoothstep(7600, 4200, r));
    if (random() > want) continue;
    const gap = 230 + 260 * random();
    if (hamlets.some((o) => Math.hypot(o.x - x, o.z - z) < gap)) continue;
    const size = 4 + Math.floor(random() ** 2 * 15);
    const steep = slopeAt(x, z);
    const turn = random() * Math.PI;
    const cx = steep > 0.03 ? -grad[1]! / steep : Math.cos(turn);
    const cz = steep > 0.03 ? grad[0]! / steep : Math.sin(turn);
    let placed = 0;
    for (let n = 0; n < size * 8 && placed < size; n++) {
      const u = (random() * 2 - 1) * (24 + 7 * size);
      const w = (random() * 2 - 1) * (14 + 2.5 * size);
      const hx = x + cx * u - cz * w;
      const hz = z + cz * u + cx * w;
      if (!addHouse(hx, hz, 1)) continue;
      placed++;
      // Fodder and fruit trees by the houses: dark crowns beside pale walls are how a village reads from far off.
      if (random() < 0.5) {
        const a = random() * 2 * Math.PI;
        const d = 9 + random() * 8;
        addTree(hx + Math.cos(a) * d, hz + Math.sin(a) * d, false, 0.85);
      }
    }
    if (placed > 0) hamlets.push({ x, z, y: g.h[k]!, size: placed });
  }
  const inHamlets = houses.length / HOUSE_STRIDE;

  // Single farmsteads over the farmed ground, thinning with distance.
  let singles = 0;
  for (let tries = 0; tries < 60000 && singles < 900; tries++) {
    const x = X0 + (2 + random() * (NX - 4)) * CELL;
    const z = Z0 + (2 + random() * (NZ - 4)) * CELL;
    const k = cellOf(x, z);
    const r = Math.hypot(x, z);
    if (k < 0 || r < 900 || r > 7400 || g.farmed[k]! < 0.55) continue;
    if (random() > 0.12 + 0.5 * smoothstep(7400, 2500, r)) continue;
    if (addHouse(x, z, 3)) singles++;
  }

  // Tracks, roads and paths. A line is walked from its top: each step goes along the contour to
  // the side it is heading, dipping below it by its grade (so it winds in and out of every fold of
  // the ground, as hill roads do), and turns back on itself at the end of a leg, at the edge of
  // its strip, or where it would run into a gully.
  /** For each survey node a track, road or path runs by: one of its points (an index into `joints`), and whose it is. */
  const through = new Int32Array(NX * NZ).fill(-1);
  const whose = new Int32Array(NX * NZ).fill(-1);
  const joints: number[] = [];
  const walk = (x0: number, z0: number, o: Walk): number[] => {
    const points = [x0, z0];
    let x = x0;
    let z = z0;
    let steep = slopeAt(x, z);
    if (steep < 0.02) return points;
    const c0x = grad[1]! / steep;
    const c0z = -grad[0]! / steep;
    let side = o.side;
    const nextLeg = (): number => (o.legs ? o.legs[0] + random() * (o.legs[1] - o.legs[0]) : Infinity);
    let leg = nextLeg();
    let run = 0;
    let dx = 0;
    let dz = 0;
    for (let length = 0; length < o.length; length += o.step) {
      steep = slopeAt(x, z);
      // Level ground (the floor, a crest) or a cliff: the line ends.
      if (steep < 0.02 || steep > 1.25) break;
      const downX = -grad[0]! / steep;
      const downZ = -grad[1]! / steep;
      const sin = clamp(o.grade / steep, -1, 1);
      const cos = Math.sqrt(1 - sin * sin);
      let nx = -downZ * side * cos + downX * sin;
      let nz = downX * side * cos + downZ * sin;
      // (Eased, except straight out of a hairpin: the survey's small bumps would wag the line.)
      if (run > 0) {
        nx = nx * 0.6 + dx * 0.4;
        nz = nz * 0.6 + dz * 0.4;
        const l = Math.hypot(nx, nz) || 1;
        nx /= l;
        nz /= l;
      }
      dx = nx;
      dz = nz;
      x += nx * o.step;
      z += nz * o.step;
      run += o.step;
      const k = cellOf(x, z);
      if (k < 0 || !inMap(x, z) || g.own[k]! > 0.3) break;
      points.push(x, z);
      if (through[k]! >= 0 && whose[k] !== o.owner && length > 60) {
        points.push(joints[through[k]!]!, joints[through[k]! + 1]!);
        break;
      }
      if (g.above[k]! < 8) break;
      if (o.legs) {
        const off = ((x - x0) * c0x + (z - z0) * c0z) * side;
        if (run >= leg || off > o.strip || (run > 90 && g.rib[k]! < -0.6)) {
          side = -side;
          run = 0;
          leg = nextLeg();
        }
      }
    }
    return points;
  };
  const lay = (points: number[], kind: Line['kind'], owner: number): void => {
    if (points.length < 12) return;
    lines.push({ points, kind });
    for (let n = 0; n < points.length; n += 2) {
      const k = cellOf(points[n]!, points[n + 1]!);
      if (k < 0 || through[k]! >= 0) continue;
      through[k] = joints.length;
      whose[k] = owner;
      joints.push(points[n]!, points[n + 1]!);
    }
  };

  // The larger hamlets within about 7 km have a track, the lowest first (the higher ones' tracks end on theirs).
  const withTrack = hamlets
    .map((o, index) => ({ ...o, index }))
    .filter((o) => o.size >= 7 && Math.hypot(o.x, o.z) < 6800 && inMap(o.x, o.z))
    .sort((a, b) => b.size - a.size)
    .slice(0, 22)
    .sort((a, b) => a.y - b.y);
  for (const o of withTrack) {
    const side = random() < 0.5 ? 1 : -1;
    lay(walk(o.x, o.z, { grade: 0.11 + random() * 0.04, legs: [240, 560], strip: 150 + random() * 170, length: 6500, step: 10, side, owner: o.index }), 'track', o.index);
    // From some, a road along the hillside too, climbing or falling a little.
    if (random() < 0.55) lay(walk(o.x, o.z, { grade: (random() - 0.5) * 0.07, legs: null, strip: 0, length: 900 + random() * 1500, step: 10, side: -side, owner: o.index }), 'road', o.index);
  }
  // From the other hamlets and one farmstead in four, a footpath: steep, in short zigzags, down to a track, an
  // older path or the floor (each its own owner, so paths run together instead of braiding).
  let walker = -2;
  for (const o of hamlets) {
    const k = cellOf(o.x, o.z);
    if (k < 0 || through[k]! >= 0 || !inMap(o.x, o.z)) continue;
    lay(walk(o.x, o.z, { grade: 0.4, legs: [45, 120], strip: 25 + random() * 40, length: 900, step: 8, side: random() < 0.5 ? 1 : -1, owner: --walker }), 'path', walker);
  }
  for (let n = inHamlets; n < houses.length / HOUSE_STRIDE; n += 4) {
    const x = houses[n * HOUSE_STRIDE]!;
    const z = houses[n * HOUSE_STRIDE + 2]!;
    if (inMap(x, z)) lay(walk(x, z, { grade: 0.45, legs: [35, 90], strip: 20 + random() * 30, length: 500, step: 8, side: random() < 0.5 ? 1 : -1, owner: --walker }), 'path', walker);
  }

  // Trees on the seen edges of the hills: one in EDGE_TREE_SPACING m along an edge whatever its
  // distance, where a stand grows, with long bare stretches between; few over the fields; pines
  // likelier where the ground stands proud. Some stand a little behind the edge, so they are not
  // all in one row on the skyline.
  const bearing = (2 * Math.PI) / BEARINGS;
  for (let n = 0; n < s.edges.length; n += 2) {
    const r = NEAR_FIELD + s.edges[n + 1]! * STEP;
    if (r < 1100 || r > 7600) continue;
    const a = (s.edges[n]! + random() - 0.5) * bearing;
    const out = r + random() * 36 - 6;
    const x = out * Math.sin(a);
    const z = EYE.z - out * Math.cos(a);
    const k = cellOf(x, z);
    if (k < 0 || g.own[k]! > 0.2 || g.above[k]! < 12 || g.up[k]! < 0.55) continue;
    const stand = clamp(0.35 + 1.1 * fbm2(x / 330 + 7.7, z / 330 - 2.1, 2), 0, 1) * (g.farmed[k]! > 0.5 ? 0.25 : 1);
    if (random() > Math.min((r * bearing) / EDGE_TREE_SPACING, 1) * stand) continue;
    const pine = (g.form[k]! > 0.15 && random() < 0.35) || random() < 0.08;
    addTree(x, z, pine);
    // Now and then two or three stand together.
    for (let more = 0; more < 2 && random() < 0.3; more++) addTree(x + (random() - 0.5) * 30, z + (random() - 0.5) * 30, pine);
  }
  return { houses, trees, lines };
}

/** Raises one channel of the map to a ridge along the segment a-b: `peak` on it, falling away as a bell `sigma` m wide. */
function splat(map: Uint8Array, channel: number, ax: number, az: number, bx: number, bz: number, sigma: number, peak: number): void {
  const reach = sigma * 2.4;
  const i0 = Math.max(Math.floor((Math.min(ax, bx) - reach - MAP.x0) / MAP.texel), 1);
  const i1 = Math.min(Math.ceil((Math.max(ax, bx) + reach - MAP.x0) / MAP.texel), MAP.width - 2);
  const j0 = Math.max(Math.floor((Math.min(az, bz) - reach - MAP.z0) / MAP.texel), 1);
  const j1 = Math.min(Math.ceil((Math.max(az, bz) + reach - MAP.z0) / MAP.texel), MAP.height - 2);
  const ex = bx - ax;
  const ez = bz - az;
  const l2 = ex * ex + ez * ez;
  for (let j = j0; j <= j1; j++) {
    const z = MAP.z0 + (j + 0.5) * MAP.texel;
    for (let i = i0; i <= i1; i++) {
      const x = MAP.x0 + (i + 0.5) * MAP.texel;
      const t = l2 > 0 ? clamp(((x - ax) * ex + (z - az) * ez) / l2, 0, 1) : 0;
      const dx = x - ax - t * ex;
      const dz = z - az - t * ez;
      const value = Math.round(255 * peak * Math.exp(-(dx * dx + dz * dz) / (sigma * sigma)));
      const at = (j * MAP.width + i) * 4 + channel;
      if (value > map[at]!) map[at] = value;
    }
  }
}

/** Bell widths (m) and peaks in the map: a track's is two texels wide, so the surface can cut it at a level and get a clean line. */
const TRACK_BELL = { sigma: 10.7, peak: 1 } as const;
const PATH_BELL = { sigma: 6.4, peak: 1 } as const;
const YARD_BELL = { sigma: 18, peak: 1 } as const;

export function buildHills(plan: HillPlan = planHills()): Hills {
  const map = new Uint8Array(MAP.width * MAP.height * 4);
  for (const line of plan.lines) {
    const bell = line.kind === 'path' ? PATH_BELL : TRACK_BELL;
    const channel = line.kind === 'path' ? 2 : 0;
    for (let n = 0; n + 3 < line.points.length; n += 2) splat(map, channel, line.points[n]!, line.points[n + 1]!, line.points[n + 2]!, line.points[n + 3]!, bell.sigma, bell.peak);
  }
  for (let n = 0; n < plan.houses.length; n += HOUSE_STRIDE) {
    const x = plan.houses[n]!;
    const z = plan.houses[n + 2]!;
    splat(map, 1, x, z, x, z, YARD_BELL.sigma, YARD_BELL.peak);
  }
  return { map, houses: Float32Array.from(plan.houses), trees: Float32Array.from(plan.trees) };
}
