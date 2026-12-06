/**
 * The village on our own hill, laid out by rule (so the hill extends further
 * with more houses): houses in loose clusters on the hilltop behind the swing and up the hill, in
 * rows along the crests of the three spurs (the shoulder's knoll, the lower knoll beyond it, the
 * west spur) and a few on the terraces below; each joined to the hand-laid paths by a path of its
 * own; yard walls, straw stacks, maize racks and bamboo beside them; and the narrow earth footpaths
 * that wind down the slope under the swing. Pure and quick (every build worker that asks where a
 * house stands works it out again), from one fixed seed.
 */
import { createRandom, fbm2 } from '../../core/random';
import { LOWER_KNOLL, LOWER_O, LOWER_U, SHOULDER_KNOLL, SHOULDER_O, SHOULDER_U, WEST_KNOLL, WEST_O, WEST_U, beyondBrow, browAhead, groundHeight } from '../terrain';
import type { House, TreeSite } from './layout';

export type Line = readonly (readonly [number, number])[];
/** Radius of a house's level pad, m, where a house has no `pad` of its own (layout.ts re-exports it). */
export const PAD = 8.6;
/**
 * The most a house's pad may raise the ground or cut into it, m. A pad is a level yard, not an
 * earthwork: beyond this the ground keeps its own shape, and no house is built where the ground
 * under its walls varies by more than twice this (planVillage).
 */
export const PAD_REACH = 2;
type Point = [number, number];

/** What is already there, placed by hand (near/layout.ts). */
export interface Given {
  houses: readonly House[];
  /** Where houses stood that have been taken away (x, z): still treated as taken, so the rest of the village stays as it was dealt. */
  gone: readonly (readonly [number, number])[];
  /** Height of the ground a house would be built on, before any pad: the land with its terraces, m. */
  ground: (x: number, z: number) => number;
  /** The most a pad may raise or cut that ground, m: no house is built where the ground under it varies by more than twice this. */
  reach: number;
  /** The hand-laid stone paths. */
  paths: readonly Line[];
  /** What no house may stand on or against: x, z, radius (m). */
  clear: readonly (readonly [number, number, number])[];
  /** Radius of the near ground, m: the village's detailed houses all stand inside it. */
  radius: number;
}

export interface Village {
  /** Every house on the near ground: the hand-placed ones first, in their order. */
  houses: readonly House[];
  /** Stone-paved paths added to the hand-laid ones (centre lines). */
  paved: readonly Line[];
  /** Narrow earth footpaths: zigzags down the slope, along the spurs, from door to path. */
  footpaths: readonly Line[];
  /** Dry-stone yard walls (centre lines). */
  walls: readonly Line[];
  stacks: readonly (readonly [number, number])[];
  /** Maize racks: cobs stacked on a platform on four poles, under a little thatch. */
  racks: readonly (readonly [number, number])[];
  bamboo: readonly TreeSite[];
}

/** Distance from (x, z) to a polyline, m. */
export function lineDistance(x: number, z: number, line: Line): number {
  let best = Infinity;
  for (let i = 0; i < line.length - 1; i++) {
    const [ax, az] = line[i]!;
    const [bx, bz] = line[i + 1]!;
    const dx = bx - ax;
    const dz = bz - az;
    const t = Math.min(Math.max(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz || 1), 0), 1);
    best = Math.min(best, Math.hypot(x - ax - dx * t, z - az - dz * t));
  }
  return best;
}

/**
 * Lowest and highest of `ground` under a house: its walls, the veranda before them, a shed at
 * either end of a long house, and a stride of yard all round.
 */
export function groundUnder(house: House, ground: (x: number, z: number) => number): [number, number] {
  const c = Math.cos(house.yaw);
  const s = Math.sin(house.yaw);
  const long = (house.form ?? 0) === 0;
  const hx = house.width / 2 + (long ? 3.3 : 0.9);
  const z0 = -house.depth / 2 - 0.9;
  const z1 = house.depth / 2 + (long ? 1.9 : 1.4) + 1.3;
  const nx = Math.ceil((2 * hx) / 1.6);
  const nz = Math.ceil((z1 - z0) / 1.6);
  let low = Infinity;
  let high = -Infinity;
  for (let i = 0; i <= nx; i++) {
    for (let j = 0; j <= nz; j++) {
      const lx = -hx + (2 * hx * i) / nx;
      const lz = z0 + ((z1 - z0) * j) / nz;
      const y = ground(house.x + c * lx + s * lz, house.z - s * lx + c * lz);
      low = Math.min(low, y);
      high = Math.max(high, y);
    }
  }
  return [low, high];
}

/** Unit direction of the fall line at (x, z) and its grade, from the smooth land (not its terraces). */
function fall(x: number, z: number, e = 4): [number, number, number] {
  const gx = (groundHeight(x + e, z) - groundHeight(x - e, z)) / (2 * e);
  const gz = (groundHeight(x, z + e) - groundHeight(x, z - e)) / (2 * e);
  const g = Math.hypot(gx, gz);
  return g < 1e-4 ? [0, -1, 0] : [-gx / g, -gz / g, g];
}

/** A point `s` along a spur's crest and `c` across it (see terrain.ts `spur`). */
const along = (o: { x: number; z: number }, u: { x: number; z: number }, s: number, c = 0): Point => [o.x + u.x * s + u.z * c, o.z + u.z * s - u.x * c];

interface Cluster {
  x: number;
  z: number;
  r: number;
  count: number;
  /** Stone-paved paths to its doors (the heart of the village), or trodden earth. */
  paved: boolean;
  /** Steepest ground a house is cut into, rise over run. */
  steep: number;
  /** Whether it stands on the hilltop (back from the brow) or on the slope below it. */
  top: boolean;
}

/** Loose clusters: the hilltop behind the swing either side of the paths, up the hill, and on the terraces below. */
const CLUSTERS: readonly Cluster[] = [
  // (Close behind and beside the swing, so that looking back or to either side there are houses near enough to read.)
  { x: 56, z: 60, r: 26, count: 3, paved: true, steep: 0.3, top: true },
  { x: 6, z: 96, r: 30, count: 3, paved: true, steep: 0.3, top: true },
  { x: -58, z: 90, r: 24, count: 2, paved: true, steep: 0.3, top: true },
  { x: -74, z: 102, r: 52, count: 7, paved: true, steep: 0.3, top: true },
  { x: 68, z: 80, r: 50, count: 7, paved: true, steep: 0.3, top: true },
  { x: -4, z: 152, r: 46, count: 5, paved: true, steep: 0.3, top: true },
  { x: -132, z: 212, r: 60, count: 5, paved: false, steep: 0.34, top: true },
  { x: 96, z: 222, r: 62, count: 6, paved: false, steep: 0.34, top: true },
  { x: -18, z: 262, r: 44, count: 4, paved: false, steep: 0.34, top: true },
  // (On the open slope below the swing, 30 degrees and more: every site dealt here is given up now, see `settled`.)
  { x: -84, z: -196, r: 58, count: 3, paved: false, steep: 0.85, top: false },
  { x: 44, z: -226, r: 46, count: 2, paved: false, steep: 0.85, top: false },
];

/** Clusters added in place of the houses given up on the slope: up the hill behind, in sight when the rider looks back. Dealt from their own dice. */
const MORE_CLUSTERS: readonly Cluster[] = [
  { x: -30, z: 212, r: 46, count: 3, paved: false, steep: 0.3, top: true },
  { x: 62, z: 148, r: 44, count: 3, paved: false, steep: 0.3, top: true },
  { x: -128, z: 150, r: 44, count: 2, paved: false, steep: 0.3, top: true },
];

/** Houses stand at least this far apart, centre to centre, m. */
const SPACING = 18;

export function planVillage(given: Given): Village {
  const random = createRandom(2083);
  const houses: House[] = [...given.houses];
  /** Every spot dealt a house, built on or given up: none is dealt another. */
  const taken: Point[] = [...given.houses.map((h): Point => [h.x, h.z]), ...given.gone.map(([x, z]): Point => [x, z])];
  /** Every house dealt by rule, in order, and those of them not built (the ground too steep under them): their dice are still thrown below, so nothing else moves. */
  const dealt: House[] = [];
  const givenUp = new Set<House>();
  const paved: Point[][] = [];
  const footpaths: Point[][] = [];
  const walls: Point[][] = [];
  const stacks: Point[] = [];
  const racks: Point[] = [];
  const bamboo: TreeSite[] = [];

  /** Points of the paths that a new house's own path may join. */
  const nodes: Point[] = [];
  const addNodes = (line: Line, step = 6): void => {
    for (let i = 0; i < line.length - 1; i++) {
      const [ax, az] = line[i]!;
      const [bx, bz] = line[i + 1]!;
      const n = Math.max(1, Math.round(Math.hypot(bx - ax, bz - az) / step));
      for (let k = 0; k <= n; k++) nodes.push([ax + ((bx - ax) * k) / n, az + ((bz - az) * k) / n]);
    }
  };
  for (const line of given.paths) addNodes(line);

  /** A house at (x, z) whose door looks along `facing`: long two-storey, small one-and-a-half storey, or round and thatched. */
  const build = (x: number, z: number, facing: readonly [number, number], small: boolean, dice: () => number = random): House => {
    const pick = <T>(list: readonly T[]): T => list[Math.floor(dice() * list.length)]!;
    const form = small ? (dice() < 0.3 ? 2 : 1) : 0;
    return {
      x,
      z,
      width: form === 0 ? 8 + dice() * 2 : form === 1 ? 6 + dice() * 1.3 : 6.3 + dice() * 0.9,
      depth: form === 0 ? 4.8 + dice() * 0.5 : form === 1 ? 4.2 + dice() * 0.5 : 4.9 + dice() * 0.5,
      yaw: Math.atan2(facing[0], facing[1]) + (dice() - 0.5) * 0.5,
      style: pick([0, 0, 0, 1, 2, 3, 3, 4] as const),
      roof: form === 2 ? 2 : pick([0, 0, 1, 1, 1, 2, 3, 4] as const),
      detail: 1,
      form,
      pad: form === 0 ? 8.2 : 6.8,
    };
  };
  /**
   * Takes the house's spot and builds it there if the ground lets it stand on a pad within reach:
   * as dealt, or turned to lie along the contour with its door down the hill (as hill houses are
   * built). Where even that needs more earthwork than `reach`, the spot is left empty (otherwise
   * a house stood on a tower of bare earth far down the slope).
   */
  const settle = (h: House, nearer: readonly Point[] = []): void => {
    taken.push([h.x, h.z]);
    const sits = (house: House): boolean => {
      const [low, high] = groundUnder(house, given.ground);
      return high - low <= 2 * given.reach - 0.1;
    };
    const [dx, dz] = fall(h.x, h.z, 5);
    const turned = { ...h, yaw: Math.atan2(dx, dz) };
    // (A house of a row may also be moved in toward its spur's crest, where the ground is broader.)
    const built = [h, turned, ...nearer.map(([x, z]) => ({ ...h, x, z }))].find(sits) ?? null;
    dealt.push(built ?? h);
    if (built) houses.push(built);
    else givenUp.add(h);
  };

  // The spurs' crest paths. The shoulder's leaves the hand-laid path beside the swing, passes
  // between the bamboo and the tree at the meadow's edge and goes down the crest in stone steps,
  // keeping to the valley side of the houses on its knoll; an earth path carries on to the lower
  // knoll. The west spur's leaves the path by the first house on the left.
  const wander = (s: number, seed: number): number => 1.1 * fbm2(s / 17 + seed, 3.3, 2);
  const shoulderPath: Point[] = [[6, 16.5], [13, 12.5], [19.5, 8], [22.5, 1.5]];
  for (let s = 0; s <= SHOULDER_KNOLL[1]; s += 8) {
    const beside = Math.min(Math.max((s - 66) / 16, 0), 1);
    shoulderPath.push(along(SHOULDER_O, SHOULDER_U, s, (s < 16 ? 0 : wander(s, 1.7)) * (1 - beside) + 7.5 * beside));
  }
  paved.push(shoulderPath);
  const lowerPath: Point[] = [shoulderPath[shoulderPath.length - 1]!];
  for (let s = 12; s <= LOWER_KNOLL[1] + 8; s += 8) lowerPath.push(along(LOWER_O, LOWER_U, s, wander(s, 5.2)));
  footpaths.push(lowerPath);
  const westPath: Point[] = [[-36, 29.5], [-38.5, 21], [-40, 13], along(WEST_O, WEST_U, 8, -4), along(WEST_O, WEST_U, 25, -1)];
  for (let s = 34; s <= WEST_KNOLL[1] + 8; s += 8) westPath.push(along(WEST_O, WEST_U, s, wander(s, 8.4)));
  paved.push(westPath);
  for (const line of [shoulderPath, lowerPath, westPath]) addNodes(line);

  // Rows along the spurs: on the shoulder's knoll either side of the hand-placed house, facing
  // back up the crest toward the swing; on the two other knolls either side of the path, facing it.
  const up: readonly [number, number] = [-SHOULDER_U.x, -SHOULDER_U.z];
  for (const s of [SHOULDER_KNOLL[0] - 1, SHOULDER_KNOLL[1] - 2.5]) settle(build(...along(SHOULDER_O, SHOULDER_U, s, -2), up, true));
  const row = (o: { x: number; z: number }, u: { x: number; z: number }, places: readonly (readonly [number, number, boolean])[]): void => {
    for (const [s, c, small] of places) settle(build(...along(o, u, s, c), c > 0 ? [-u.z, u.x] : [u.z, -u.x], small), [along(o, u, s, c * 0.8), along(o, u, s, c * 0.6)]);
  };
  row(LOWER_O, LOWER_U, [[104, 7, false], [121, -8.5, true], [138, 8.5, false], [155, -8.5, false], [170, 6, true]]);
  // (The first two stand where the west spur leaves the meadow, in plain sight on the rider's left.)
  row(WEST_O, WEST_U, [[14, -9, false], [42, 8, false], [64, -8, true], [100, -7, true], [116, 9, false], [132, -9, false], [148, 9, true], [164, -9, false], [178, 5, true]]);

  // The clusters: anywhere gentle enough, clear of each other, the paths, the trees and the swing.
  const blocked = (x: number, z: number): boolean =>
    taken.some(([hx, hz]) => Math.hypot(hx - x, hz - z) < SPACING) ||
    given.clear.some(([cx, cz, r]) => Math.hypot(cx - x, cz - z) < r + SPACING / 2) ||
    [...given.paths, ...paved].some((line) => lineDistance(x, z, line) < 7.5);
  const more = createRandom(4177);
  for (const cluster of [...CLUSTERS, ...MORE_CLUSTERS]) {
    const dice = MORE_CLUSTERS.includes(cluster) ? more : random;
    let placed = 0;
    for (let tries = 0; placed < cluster.count && tries < cluster.count * 40; tries++) {
      const a = dice() * Math.PI * 2;
      const d = Math.sqrt(dice()) * cluster.r;
      const x = cluster.x + Math.cos(a) * d;
      const z = cluster.z + Math.sin(a) * d;
      const r = Math.hypot(x, z);
      if (r < 52 || r > given.radius - 24 || blocked(x, z)) continue;
      if (cluster.top && beyondBrow(x, z) > -10) continue;
      const [dx, dz, grade] = fall(x, z, 5);
      if (grade > cluster.steep) continue;
      // Doors look down the hill and toward the swing and the valley, as the photographs' houses do.
      const toSwing = cluster.top ? [-x / r, -z / r] : [dx, dz];
      const facing: [number, number] = [dx * Math.min(grade * 4, 1) + toSwing[0]!, dz * Math.min(grade * 4, 1) + toSwing[1]!];
      settle(build(x, z, facing, dice() < 0.35, dice));
      placed++;
    }
  }

  // The footpaths of the slope under the swing: two zigzags down it, and a traverse between them
  // that crosses the fall line 25 m ahead of the seat (looked straight down on from the top of the
  // forward swing). Each walks the smooth land at a set grade, turning back at the edge of its strip.
  const walk = (start: Point, toRight: boolean, x0: number, x1: number, until: number, grade: number, turns: boolean): Point[] => {
    const line: Point[] = [start];
    let [x, z] = start;
    let dir = toRight ? 1 : -1;
    let leg = 0;
    let legMax = 20 + random() * 24;
    for (let n = 0; n < 700; n++) {
      const [dx, dz, g] = fall(x, z, 2.5);
      const sin = Math.min(grade / Math.max(g, 0.05), 0.9);
      const cos = Math.sqrt(1 - sin * sin);
      // (Along the contour: the fall line turned a quarter, to the right when dir is 1.)
      x += (dx * sin - dz * cos * dir) * 1.6;
      z += (dz * sin + dx * cos * dir) * 1.6;
      leg += 1.6;
      line.push([x, z]);
      const h = groundHeight(x, z);
      if (h < -until || Math.hypot(x, z) > given.radius - 14) break;
      const rightward = -dz * dir > 0;
      if (x < x0 || x > x1) {
        if (!turns) break;
        if ((x < x0 && !rightward) || (x > x1 && rightward)) {
          dir = -dir;
          leg = 0;
          legMax = 20 + random() * 24;
        }
      } else if (turns && leg > legMax) {
        dir = -dir;
        leg = 0;
        legMax = 20 + random() * 24;
      }
    }
    return line;
  };
  // (The first leaves the hilltop beside the swing's ground, from a stride back of the brow.)
  const upper = walk([-8.5, 1.3 - browAhead(-8.5)], false, -58, -8, 62, 0.3, true);
  const lower = walk(upper[upper.length - 1]!, false, -118, -30, 150, 0.32, true);
  footpaths.push([...upper, ...lower.slice(1)]);
  const from = upper.find(([x, z]) => groundHeight(x, z) < -14) ?? upper[upper.length - 1]!;
  footpaths.push(walk(from, true, -999, 26, 999, 0.045, false));
  footpaths.push(walk(along(SHOULDER_O, SHOULDER_U, 64, 5), false, 6, 60, 150, 0.3, true));
  for (const line of footpaths) addNodes(line);

  // Every house's own path to the nearest path there is (nearest doors first, so the paths branch).
  const door = (h: House, out: number): Point => [h.x + Math.sin(h.yaw) * (h.depth / 2 + out), h.z + Math.cos(h.yaw) * (h.depth / 2 + out)];
  const reach = (p: Point): number => nodes.reduce((best, [nx, nz]) => Math.min(best, Math.hypot(nx - p[0], nz - p[1])), Infinity);
  const unjoined = [...dealt].sort((a, b) => reach(door(a, 4)) - reach(door(b, 4)));
  const join = (h: House, dice: () => number): void => {
    const d = door(h, 4);
    let best: Point | null = null;
    let near = 90;
    for (const node of nodes) {
      const l = Math.hypot(node[0] - d[0], node[1] - d[1]);
      if (l < near) {
        near = l;
        best = node;
      }
    }
    if (!best || near < 1.5) return;
    const bend = (dice() - 0.5) * 0.3 * near;
    const mid: Point = [(d[0] + best[0]) / 2 - ((best[1] - d[1]) / near) * bend, (d[1] + best[1]) / 2 + ((best[0] - d[0]) / near) * bend];
    if (givenUp.has(h)) return;
    const line: Point[] = [door(h, 1.5), d, mid, best];
    const heart = Math.hypot(h.x, h.z) < 175 && beyondBrow(h.x, h.z) < 0;
    (heart ? paved : footpaths).push(line);
    addNodes(line);
  };
  for (const h of unjoined) join(h, random);
  // (The hand-placed houses that stand off the hand-laid paths get theirs last, from their own dice.)
  const late = createRandom(733);
  for (const h of given.houses) if (h.detail === 1) join(h, late);

  // Beside each new house: a low wall round the outer edge of its yard (open at the path), a straw
  // stack or a maize rack to one side, bamboo behind some.
  for (const h of dealt) {
    const pad = h.pad ?? PAD;
    const built = !givenUp.has(h);
    const at = (angle: number, d: number): Point => [h.x + Math.sin(h.yaw + angle) * d, h.z + Math.cos(h.yaw + angle) * d];
    if (random() < 0.62) {
      for (const side of [-1, 1]) {
        if (random() < 0.25) continue;
        const arc: Point[] = [];
        for (let k = 0; k <= 4; k++) arc.push(at(side * (0.4 + (k / 4) * (0.9 + random() * 0.5)), pad + 0.6 + 0.5 * fbm2(h.x + k * 0.7, h.z, 2)));
        if (built) walls.push(arc);
      }
    }
    const beside = (random() < 0.5 ? 1 : -1) * (2.1 + random() * 0.6);
    if (random() < 0.55) {
      const stack = at(beside, pad + 0.5 + random() * 2);
      if (built) stacks.push(stack);
    }
    if (random() < 0.3) {
      const rack = at(-beside * 0.75, pad - 1.2 + random());
      if (built) racks.push(rack);
    }
    if (random() < 0.34) {
      const [x, z] = at(Math.PI + (random() - 0.5) * 1.6, pad + 6 + random() * 6);
      if (built && houses.every((o) => Math.hypot(o.x - x, o.z - z) > (o.pad ?? PAD) + 4) && given.clear.every(([cx, cz, r]) => Math.hypot(cx - x, cz - z) > r + 6)) {
        bamboo.push({ x, z, height: 8.5 + random() * 4.5, seed: 100 + bamboo.length });
      }
    }
  }
  return { houses, paved, footpaths, walls, stacks, racks, bamboo };
}
