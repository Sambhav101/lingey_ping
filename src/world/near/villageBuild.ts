/**
 * The village's build job (run in a worker): the houses and the walls, stacks and path stones as
 * two merged meshes; where every shrub, tree crown and bamboo clump of the near hill stands; the
 * ground's map with their long shadows cast into it; and the houses of the same village beyond the
 * near ground, up the hill behind and on the slopes below, as the hills' far houses are drawn.
 *
 * The slope under the swing is filled with small trees and shrubs, with the earlier clearing in
 * mind: nothing may stand between the seat and the river. So every
 * plant ahead is kept under the seated eye's line over the near ground (`plantCeiling`): shrubs lie
 * in the hollows of the benches, trees stand where the slope has fallen away below that line or off
 * to the sides.
 */
import * as THREE from 'three/webgpu';
import { DEG, smoothstep } from '../../core/math';
import { createRandom, fbm2 } from '../../core/random';
import { SUN_DIRECTION } from '../../core/sun';
import { HOUSE_STRIDE } from '../hills';
import { BROW_AHEAD, POLE_FOOT_X, POLE_FOOT_Z } from '../../core/layout';
import { BENCH_END, BENCH_START, beyondBrow, browAhead, curvatureDrop, groundHeight } from '../terrain';
import { coverMap, forTexels, trodden } from './cover';
import { NEAR_LEAVES, growTree } from './branching';
import { buildHouses } from './houseBuild';
import { HOUSE_EAVE, HOUSE_RIDGE, type House, NEAR_RADIUS, PAD, TREES, WOODED, houseScale, nearHeight, nearSample, sunInHouse, village, woodedFlank } from './layout';
import { buildMasonry } from './village';

/** Floats per rock in the job's result: x, y, z, size. */
export const ROCK_STRIDE = 4;

export interface Rock {
  x: number;
  y: number;
  z: number;
  size: number;
}

/**
 * A few rocks bedded in the turf of the brow and the upper slope (never under the swing's path or
 * at the pole feet), then boulders half sunk in the slope below. All sit deep in the ground.
 */
export function placeRocks(seed = 31): Rock[] {
  const random = createRandom(seed);
  const rocks: Rock[] = [];
  for (let n = 0; n < 90; n++) {
    const x = (random() - 0.5) * 80;
    const z = -browAhead(x) + 1 - random() ** 1.5 * 22;
    // Clear of the swing's own ground out to the brow, where the feet drag, and of the front poles' footings.
    if ((Math.abs(x) < 3.4 && z > -BROW_AHEAD - 0.6) || Math.hypot(Math.abs(x) - POLE_FOOT_X, z + POLE_FOOT_Z) < 2) continue;
    const size = 0.12 + random() ** 2.2 * 0.7;
    rocks.push({ x, y: nearHeight(x, z) - size * 0.42, z, size });
  }
  // A few boulders standing out of the brow itself, clear of the swing's path.
  for (const [x, z, size] of [[-5.4, -7.8, 1.15], [4.6, -9.0, 0.85], [-11.5, -7.4, 1.5], [7.8, -6.4, 0.55], [13.5, -9.2, 1.3], [-2.7, -10.8, 0.65], [-7.2, -6.3, 0.4], [3.1, -7.1, 0.3]] as const) {
    rocks.push({ x, y: nearHeight(x, z) - size * 0.3, z, size });
  }
  for (let n = 0; n < 200; n++) {
    const x = (random() - 0.5) * 150;
    const z = -browAhead(x) - 12 - random() ** 1.3 * 90;
    const size = 0.3 + random() ** 2.6 * 2.0;
    rocks.push({ x, y: nearHeight(x, z) - size * 0.38, z, size });
  }
  return rocks;
}

export interface Crown {
  x: number;
  y: number;
  z: number;
  /** Crown radius and height, m. */
  radius: number;
  height: number;
  tone: number;
  /** 0 shrub, 1 tree, 2 the mass of leaves inside a hand-built tree (no trunk of its own), 3 bamboo clump. */
  kind: 0 | 1 | 2 | 3;
}
/** Floats per crown in the job's result: x, y, z, radius, height, tone, kind. */
export const CROWN_STRIDE = 7;

/** Height of the seated eye at rest, m. */
const EYE = 1.5;
/** The sight table covers this many degrees either side of straight ahead, in steps of `step`. */
const SIGHT = { half: 100, step: 0.5 } as const;

/**
 * How steeply down the seated eye looks over the near ground, by direction: the tangent of the dip
 * of the highest thing in the way (the brow, a bench's lip, a spur). Whatever stays under that line
 * hides none of the valley.
 */
export function sightTable(): Float32Array {
  const table = new Float32Array(Math.round((2 * SIGHT.half) / SIGHT.step) + 1);
  for (let i = 0; i < table.length; i++) {
    const az = (i * SIGHT.step - SIGHT.half) * DEG;
    const sx = Math.sin(az);
    const cz = -Math.cos(az);
    let tan = Infinity;
    for (let d = 2.5; d < NEAR_RADIUS; d += d < 30 ? 0.5 : d < 80 ? 1.5 : 3) tan = Math.min(tan, (EYE - nearHeight(sx * d, cz * d)) / d);
    table[i] = tan;
  }
  return table;
}

/**
 * The highest a plant's top may reach at (x, z), m: the eye's line over the near ground, plus
 * nothing where the rivers and the valley floor lie beyond (from the side stream on the left round
 * to the right bank of the river ahead), a few degrees of view further right (toward the shoulder),
 * anything off to the sides and behind.
 */
export function plantCeiling(table: Float32Array, x: number, z: number): number {
  const az = Math.atan2(x, -z) / DEG;
  if (az < -67 || az > 55) return Infinity;
  const r = Math.hypot(x, z);
  const fi = (az + SIGHT.half) / SIGHT.step;
  const i = Math.min(Math.floor(fi), table.length - 2);
  const line = EYE - (table[i]! + (table[i + 1]! - table[i]!) * (fi - i)) * r;
  const over = az < -62 ? 0.3 + ((-62 - az) / 5) * 6 : az <= 13 ? 0.3 : 0.3 + smoothstep(13, 18, az) * Math.min(7, 0.045 * r);
  return line + over;
}

/** Shrubs, tree crowns and bamboo from the brow down to the paddies, round the houses, and on the hill behind. */
export function placeCrowns(seed = 43, table: Float32Array = sightTable()): Crown[] {
  const random = createRandom(seed);
  const plan = village();
  const crowns: Crown[] = [];
  const ground = (x: number, z: number): number => (Math.hypot(x, z) < NEAR_RADIUS ? nearHeight(x, z) : groundHeight(x, z));
  /** Clear of the hand-built trees and of every house's pad, off the paths and out of the yards. */
  const clear = (x: number, z: number, gap: number): boolean =>
    TREES.every((t) => Math.hypot(t.x - x, t.z - z) > gap) && plan.houses.every((h) => Math.hypot(h.x - x, h.z - z) > (h.pad ?? PAD) - 1.6 + gap * 0.5) && trodden(x, z) < 0.3;
  /** Adds a plant cut down to its ceiling; none if it would be left under `least` m. */
  const fit = (x: number, y: number, z: number, radius: number, height: number, tone: number, kind: Crown['kind'], least: number): boolean => {
    const most = plantCeiling(table, x, z) - y;
    if (most < least) return false;
    const k = Math.min(1, most / height);
    crowns.push({ x, y, z, radius: radius * Math.max(k, 0.55), height: height * k, tone, kind });
    return true;
  };

  // The hand-built trees get a mass of leaf sprays inside their crowns, held within the real leaves'
  // extent (the crown leans and ends lower than the tree's nominal height; a mass cut to the nominal
  // crown rises past the leaves and floats in the air).
  for (const tree of TREES) {
    const leaves = growTree(tree.seed, tree.height, NEAR_LEAVES.density, NEAR_LEAVES.size).leaves;
    const ys = leaves.map((l) => l.p[1]).sort((a, b) => a - b);
    const low = ys[Math.floor(ys.length * 0.05)]!;
    const high = ys[Math.floor(ys.length * 0.95)]!;
    const mx = leaves.reduce((n, l) => n + l.p[0], 0) / leaves.length;
    const mz = leaves.reduce((n, l) => n + l.p[2], 0) / leaves.length;
    const reach = leaves.map((l) => Math.hypot(l.p[0] - mx, l.p[2] - mz)).sort((a, b) => a - b)[Math.floor(leaves.length * 0.8)]!;
    // The sprays fill the instance from 0.1 to 0.92 of its height (props.ts).
    const bottom = low + (high - low) * 0.12;
    const top = high - (high - low) * 0.08;
    const height = (top - bottom) / 0.82;
    crowns.push({ x: tree.x + mx, y: nearHeight(tree.x, tree.z) - 0.05 + bottom - 0.1 * height, z: tree.z + mz, radius: reach * 0.9, height, tone: 0.3 + 0.5 * random(), kind: 2 });
  }
  // Trees down the slope and among the terraces of the bench, in groves.
  for (let n = 0, count = 0; n < 5200 && count < 520; n++) {
    const x = (random() - 0.5) * 520;
    const z = 60 - random() * 400;
    const a = beyondBrow(x, z);
    if (a < 22 || a > BENCH_END + 40 || !clear(x, z, 7)) continue;
    const grove = fbm2(x / 38 + 9.1, z / 38 - 2.7, 3);
    if (grove < (a > BENCH_START ? 0.22 : -0.05) || (a < 30 && random() < 0.6)) continue;
    const radius = (1.8 + random() * 2.2) * (a < 40 ? 0.7 : 1);
    if (fit(x, ground(x, z), z, radius, radius * (1.5 + random() * 0.9), random(), 1, 2.4)) count++;
  }
  // Shrubs (barberry, rhododendron scrub, sal seedlings) all over the benched slope: loose hedges
  // along the banks between the treads (which is what shows the benches from above, where a bank
  // itself faces away), clumps here and there on the treads.
  for (let n = 0, count = 0; n < 90000 && count < 3400; n++) {
    const x = (random() - 0.5) * 240;
    const z = 70 - random() * 235;
    const a = beyondBrow(x, z);
    if (a < 6 || a > BENCH_START + 28) continue;
    // (Thin along the brow itself, in separate clumps: a hedge there would hide the slope it stands on.)
    if (a < 16 && fbm2(x / 5.5 + 8.3, 2.9, 2) < 0.18) continue;
    const s = nearSample(x, z);
    if (fbm2(x / 9 + 1.7, z / 9 - 5.3, 3) + 0.9 * s.bank < 0.24 + (s.mask > 0.5 ? 0.1 : 0) || !clear(x, z, 2)) continue;
    const radius = 0.38 + random() ** 1.6 * 0.8;
    if (fit(x, s.height - 0.12, z, radius, radius * (1.1 + random() * 0.6), random(), 0, 0.42)) count++;
  }
  // On the hilltop beside the swing (not close), and up the hill behind: groves and single trees.
  for (let n = 0, count = 0; n < 9000 && count < 730; n++) {
    const r = 45 + random() ** 1.5 * 800;
    const az = random() * Math.PI * 2;
    const x = r * Math.sin(az);
    const z = -r * Math.cos(az);
    if (beyondBrow(x, z) > -6 || !clear(x, z, 12)) continue;
    const grove = fbm2(x / 70 + 3.3, z / 70 + 8.8, 3);
    if (grove < 0.12 && random() > 0.035) continue;
    const radius = (1.8 + random() * 2.2) * 1.1;
    if (fit(x, ground(x, z), z, radius, radius * (1.5 + random() * 0.9), random(), 1, 2.4)) count++;
  }
  // Fruit and fodder trees behind and beside each house, bamboo behind some.
  for (const h of plan.houses) {
    const pad = h.pad ?? PAD;
    for (let k = 0, wanted = 2 + Math.floor(random() * 2); k < wanted; k++) {
      const angle = h.yaw + Math.PI + (random() - 0.5) * 3.4;
      const d = pad + 2.5 + random() * 8;
      const x = h.x + Math.sin(angle) * d;
      const z = h.z + Math.cos(angle) * d;
      if (Math.hypot(x, z) < 30 || !clear(x, z, 5)) continue;
      const radius = 1.5 + random() * 1.4;
      fit(x, ground(x, z), z, radius, radius * (1.6 + random() * 0.7), random(), 1, 2.2);
    }
  }
  for (const b of plan.bamboo) fit(b.x, ground(b.x, b.z) - 0.1, b.z, b.height * 0.34, b.height, random(), 3, 4);
  // The left spur's wooded face (layout.ts `woodedFlank`): close-set scrub and small trees, standing
  // well off the yards. Last, so that it takes no dice from the passes above. (Its near 150 m: what
  // lies further west is hidden behind the hill from everywhere the swing goes.)
  for (let n = 0, count = 0; n < 12000 && count < 700; n++) {
    const x = WOODED.east - random() * 150;
    const z = WOODED.ahead + random() * (WOODED.back - WOODED.ahead);
    if (random() >= woodedFlank(x, z) || trodden(x, z) >= 0.3) continue;
    const tree = random() < 0.45;
    const radius = tree ? 1.6 + random() * 1.8 : 0.7 + random() * 0.9;
    if (plan.houses.some((h) => Math.hypot(h.x - x, h.z - z) < (h.pad ?? PAD) + radius + 3)) continue;
    if (fit(x, ground(x, z) - 0.2, z, radius, radius * (tree ? 1.4 + random() * 0.8 : 1.1 + random() * 0.6), random(), tree ? 1 : 0, 0.6)) count++;
  }
  return crowns;
}

const SUN_FLAT = Math.hypot(SUN_DIRECTION.x, SUN_DIRECTION.z);
/** Tangent of the sun's height, and the horizontal direction shadows fall in. */
const SUN_TAN = SUN_DIRECTION.y / SUN_FLAT;
const AWAY = { x: -SUN_DIRECTION.x / SUN_FLAT, z: -SUN_DIRECTION.z / SUN_FLAT } as const;

/** Multiplies the map's sunlight by `light` over the box from (x0, z0) to (x1, z1). */
function darken(map: Uint8Array, x0: number, x1: number, z0: number, z1: number, light: (x: number, z: number) => number): void {
  forTexels(x0, x1, z0, z1, (texel, x, z) => {
    const l = light(x, z);
    if (l < 1) map[texel * 4 + 3] = Math.round(map[texel * 4 + 3]! * l);
  });
}

/**
 * The long shadows of a low sun, cast into the map's fourth channel: every crown's (an ellipsoid of
 * leaves, dappled at its edge, on the ground's own slope there) and every house's (its box). The
 * hand-built trees by the swing shade the ground and the grass per vertex instead (layout.ts `sunShade`).
 */
function castShadows(map: Uint8Array, crowns: readonly Crown[], houses: readonly House[]): void {
  for (const c of crowns) {
    if (c.kind === 2 || Math.hypot(c.x, c.z) > NEAR_RADIUS - 2) continue;
    const gy = nearHeight(c.x, c.z);
    const gx = (nearHeight(c.x + 1.5, c.z) - gy) / 1.5;
    const gz = (nearHeight(c.x, c.z + 1.5) - gy) / 1.5;
    const cy = gy + c.height * (c.kind === 0 ? 0.5 : 0.6);
    const rx = c.radius * (c.kind === 3 ? 0.8 : 1);
    const ry = c.height * (c.kind === 0 ? 0.5 : 0.4);
    // Shorter where the ground rises away from the sun, longer where it falls.
    const reach = Math.min((cy + ry - gy) / Math.max(SUN_TAN + gx * AWAY.x + gz * AWAY.z, 0.12), c.height * 4) + rx;
    const sx = SUN_DIRECTION.x / rx;
    const sy = SUN_DIRECTION.y / ry;
    const sz = SUN_DIRECTION.z / rx;
    const s2 = sx * sx + sy * sy + sz * sz;
    darken(map, c.x - rx - 1, c.x + AWAY.x * reach + Math.sign(AWAY.x) * (rx + 1), c.z - rx - 1 + Math.min(AWAY.z * reach, 0), c.z + rx + 1 + Math.max(AWAY.z * reach, 0), (px, pz) => {
      const vx = (c.x - px) / rx;
      const vy = (cy - (gy + gx * (px - c.x) + gz * (pz - c.z))) / ry;
      const vz = (c.z - pz) / rx;
      const along = (vx * sx + vy * sy + vz * sz) / s2;
      if (along < 0) return 1;
      const miss = Math.hypot(vx - along * sx, vy - along * sy, vz - along * sz) + 0.22 * fbm2(px * 0.5 + c.tone * 50, pz * 0.5, 2);
      return 1 - 0.78 * smoothstep(1.05, 0.6, miss);
    });
  }
  for (const h of houses) {
    const top = ((HOUSE_EAVE + HOUSE_RIDGE) / 2) * houseScale(h);
    const pad = h.pad ?? PAD;
    const gx = (groundHeight(h.x + 10, h.z) - groundHeight(h.x - 10, h.z)) / 20;
    const gz = (groundHeight(h.x, h.z + 10) - groundHeight(h.x, h.z - 10)) / 20;
    const reach = top / Math.max(SUN_TAN + gx * AWAY.x + gz * AWAY.z, 0.14) + 2;
    const c = Math.cos(h.yaw);
    const s = Math.sin(h.yaw);
    const half = [h.width / 2 + 0.5, 0, h.depth / 2 + 0.5];
    const d = sunInHouse(h);
    darken(map, h.x - 8, h.x + AWAY.x * reach + Math.sign(AWAY.x) * 8, h.z - 8 + Math.min(AWAY.z * reach, 0), h.z + 8 + Math.max(AWAY.z * reach, 0), (px, pz) => {
      const dx = px - h.x;
      const dz = pz - h.z;
      const out = Math.hypot(dx, dz);
      // The pad is level; beyond it the ground goes on at the hill's own slope.
      const py = out < pad ? 0.05 : 0.05 + (gx * dx + gz * dz) * (1 - pad / out);
      const o = [c * dx - s * dz, py, s * dx + c * dz];
      let t0 = 0.05;
      let t1 = Infinity;
      for (let k = 0; k < 3; k++) {
        const lo = k === 1 ? -1 : -half[k]!;
        const hi = k === 1 ? top : half[k]!;
        const ta = (lo - o[k]!) / d[k]!;
        const tb = (hi - o[k]!) / d[k]!;
        t0 = Math.max(t0, Math.min(ta, tb));
        t1 = Math.min(t1, Math.max(ta, tb));
      }
      return t0 < t1 ? 0.22 : 1;
    });
  }
}

/** Hamlets of the village beyond the near ground: x, z, houses. Up the hill behind, then on the slopes below toward the river. */
const FAR_HAMLETS: readonly (readonly [number, number, number])[] = [
  [-210, 430, 7], [160, 500, 8], [-40, 640, 6], [330, 380, 5], [-380, 560, 7], [90, 860, 6], [-260, 930, 5], [420, 760, 6], [-520, 300, 5], [540, 250, 5],
  [-300, -480, 6], [210, -560, 7], [-520, -330, 5], [430, -380, 5], [-60, -700, 6], [-640, -620, 4], [600, -640, 4],
];

/** The far houses of our own hill, in the layout hillProps.ts draws (HOUSE_STRIDE floats each). */
function placeFarHouses(seed = 977): Float32Array {
  const random = createRandom(seed);
  const out: number[] = [];
  for (const [hx, hz, count] of FAR_HAMLETS) {
    const placed: [number, number][] = [];
    for (let tries = 0; placed.length < count && tries < count * 30; tries++) {
      const a = random() * Math.PI * 2;
      const d = Math.sqrt(random()) * 62;
      const x = hx + Math.cos(a) * d;
      const z = hz + Math.sin(a) * d;
      const r = Math.hypot(x, z);
      if (r < NEAR_RADIUS + 14 || placed.some(([px, pz]) => Math.hypot(px - x, pz - z) < 17)) continue;
      const y = groundHeight(x, z);
      const gx = (groundHeight(x + 6, z) - groundHeight(x - 6, z)) / 12;
      const gz = (groundHeight(x, z + 6) - groundHeight(x, z - 6)) / 12;
      if (Math.hypot(gx, gz) > 0.8) continue;
      placed.push([x, z]);
      // Lit unless our own hill stands between it and the sun within 700 m (the far hills' shadows are not asked).
      let light = 1;
      for (let t = 30; t < 700 && light > 0; t += 45) if (groundHeight(x + SUN_DIRECTION.x * t, z + SUN_DIRECTION.z * t) > y + 4 + SUN_DIRECTION.y * t) light = 0.12;
      // (The ridge lies along the contour: the door looks down the hill.)
      out.push(x, y - curvatureDrop(r), z, Math.atan2(-gx, -gz) + (random() - 0.5) * 0.6, 8 + random() * 4, 5 + random() * 1.4, 6 + random() * 1.6, random(), random(), light);
    }
  }
  if (out.length % HOUSE_STRIDE !== 0) throw new Error('far house layout');
  return new Float32Array(out);
}

export interface VillageBuild {
  houses: THREE.BufferGeometry;
  masonry: THREE.BufferGeometry;
  /** The ground's map (cover.ts), shadows cast. */
  map: Uint8Array;
  /** CROWN_STRIDE floats per crown. */
  crowns: Float32Array;
  /** ROCK_STRIDE floats per rock. */
  rocks: Float32Array;
  far: Float32Array;
}

/** A plain index, so the cell splitter (core/cells.ts) can take a mesh built of loose triangles. */
function indexed(geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  const index = new Uint32Array(geometry.getAttribute('position').count);
  for (let i = 0; i < index.length; i++) index[i] = i;
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return geometry;
}

export function buildVillage(): VillageBuild {
  const plan = village();
  const crowns = placeCrowns();
  const map = coverMap().slice();
  castShadows(map, crowns, plan.houses);
  const packed = new Float32Array(crowns.length * CROWN_STRIDE);
  crowns.forEach((c, i) => packed.set([c.x, c.y, c.z, c.radius, c.height, c.tone, c.kind], i * CROWN_STRIDE));
  const rocks = new Float32Array(placeRocks().flatMap((r) => [r.x, r.y, r.z, r.size]));
  return { houses: indexed(buildHouses(plan.houses)), masonry: indexed(buildMasonry(plan)), map, crowns: packed, rocks, far: placeFarHouses() };
}
