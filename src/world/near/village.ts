/**
 * What makes the hilltop a Nepali village and not just a meadow: the chautara (a two-tier dry-stone
 * resting platform round the big pipal), dry-stone walls beside the footpaths and fields, and
 * conical straw stacks on poles and maize racks beside the houses. Built from many separate stones,
 * so walls have courses and ragged tops: finely within about 40 m of the swing, of fewer and plainer
 * stones beyond. One merged mesh with vertex colours, built in a worker (villageBuild.ts).
 */
import * as THREE from 'three/webgpu';
import { createRandom, type Random } from '../../core/random';
import { mergeGeometries } from '../../core/geometry';
import type { Line, Village } from './hamlet';
import { KIND, box, painted, tint } from './houses';
import { CHAUTARA, PATHS, PATH_HALF_WIDTH, STACKS, WALLS, chautaraBase, meanderX, meanderZ, nearHeight } from './layout';
import { stoneGeometry } from './pebbles';

/** A few lumpy stone shapes, copied and stretched for every stone of a wall or slab of a path. */
const LUMPS = [0, 1, 2, 3, 4].map((k) => stoneGeometry(8100 + k * 7, 1));
/** The same in twenty faces each, for stones seen from 40 m and more. */
const FAR_LUMPS = [0, 1, 2, 3, 4].map((k) => stoneGeometry(8100 + k * 7, 0));
/** Stones are built finely this near the swing, m; no path slabs are laid beyond SLAB_REACH (the ground draws them). */
const FINE_REACH = 38;
const SLAB_REACH = 75;

const STONES = [0x6f695f, 0x5a554c, 0x837b6e, 0x4b4640, 0x6d6a4a, 0x645d53];

/** Courses of rough stones from (ax, az) to (bx, bz), standing on `base(x, z)`. */
function stoneWall(
  out: THREE.BufferGeometry[],
  random: Random,
  [ax, az]: readonly [number, number],
  [bx, bz]: readonly [number, number],
  base: (x: number, z: number) => number,
  height: number,
  thick: number,
  coarse = false,
): void {
  const length = Math.hypot(bx - ax, bz - az);
  const yaw = Math.atan2(-(bz - az), bx - ax);
  const lumps = coarse ? FAR_LUMPS : LUMPS;
  const courses = Math.max(2, Math.round(height / (coarse ? 0.29 : 0.21)));
  for (let c = 0; c < courses; c++) {
    let at = -random() * 0.3;
    while (at < length) {
      const l = coarse ? 0.45 + random() * 0.5 : 0.28 + random() * 0.42;
      const h = (height / courses) * (c === courses - 1 ? 0.7 + random() * 0.7 : 1.04);
      const t = Math.min(Math.max((at + l / 2) / length, 0), 1);
      const x = ax + (bx - ax) * t;
      const z = az + (bz - az) * t;
      // Each stone its own lump, stretched to its place in the course, a little askew.
      const stone = lumps[Math.floor(random() * lumps.length)]!.clone();
      stone.rotateY(random() * 6.283);
      stone.scale(l * 1.12, (h * 1.3) / 0.62, thick * (0.95 + random() * 0.35));
      stone.rotateZ((random() - 0.5) * 0.14);
      stone.rotateY(yaw + (random() - 0.5) * 0.22);
      const off = (random() - 0.5) * 0.07;
      stone.translate(x + Math.sin(yaw) * off, base(x, z) - 0.06 + (c * height) / courses + h / 2, z + Math.cos(yaw) * off);
      const shade = 0.75 + random() * 0.45;
      out.push(painted(stone, tint(STONES[Math.floor(random() * STONES.length)]!).multiplyScalar(shade), KIND.rock));
      at += l;
    }
  }
}

function chautara(out: THREE.BufferGeometry[], random: Random): void {
  const { x, z, half, height } = CHAUTARA;
  const y = chautaraBase();
  const tiers = [
    { half, y0: y, h: height * 0.58 },
    { half: half * 0.78, y0: y + height * 0.58, h: height * 0.42 },
  ];
  for (const tier of tiers) {
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const;
    for (let i = 0; i < 4; i++) {
      const p = corners[i]!;
      const q = corners[(i + 1) % 4]!;
      stoneWall(out, random, [x + p[0] * tier.half, z + p[1] * tier.half], [x + q[0] * tier.half, z + q[1] * tier.half], () => tier.y0, tier.h, 0.5);
    }
    // Flat paving slabs on top of each tier.
    out.push(box(tier.half * 2 - 0.3, 0.1, tier.half * 2 - 0.3, x, tier.y0 + tier.h - 0.14, z, tint(0x8f887c)));
  }
}

/**
 * The footpaths' stones: flat irregular slabs laid two or three across, proud of the earth. The
 * hand-laid paths meander on the ground (layout.ts `pathDistance`) and their slabs follow.
 */
function pathSlabs(out: THREE.BufferGeometry[], random: Random, lines: readonly Line[], meander: boolean): void {
  for (const line of lines) {
    for (let i = 0; i < line.length - 1; i++) {
      const [ax, az] = line[i]!;
      const [bx, bz] = line[i + 1]!;
      const length = Math.hypot(bx - ax, bz - az);
      const yaw = Math.atan2(-(bz - az), bx - ax);
      for (let at = 0; at < length; at += 0.36 + random() * 0.2) {
        const qx = ax + ((bx - ax) * at) / length;
        const qz = az + ((bz - az) * at) / length;
        const range = Math.hypot(qx, qz);
        if (range > SLAB_REACH) continue;
        const lumps = range > FINE_REACH ? FAR_LUMPS : LUMPS;
        let across = -PATH_HALF_WIDTH * 0.95 + random() * 0.15;
        while (across < PATH_HALF_WIDTH * 0.9) {
          const w = 0.3 + random() * 0.34;
          const lx = qx + Math.sin(yaw) * (across + w / 2);
          const lz = qz + Math.cos(yaw) * (across + w / 2);
          const x = meander ? lx - meanderX(lx, lz) : lx;
          const z = meander ? lz - meanderZ(lx, lz) : lz;
          across += w + 0.03 + random() * 0.05;
          if (random() < 0.07) continue;
          const slab = lumps[Math.floor(random() * lumps.length)]!.clone();
          slab.rotateY(random() * 6.283);
          slab.scale((0.36 + random() * 0.26) * 1.1, (0.07 + random() * 0.05) / 0.62, w * 1.12);
          slab.rotateX((random() - 0.5) * 0.08);
          slab.rotateY(yaw + (random() - 0.5) * 0.5);
          slab.translate(x, nearHeight(x, z) + 0.012 + random() * 0.02, z);
          out.push(painted(slab, tint(STONES[Math.floor(random() * STONES.length)]!).multiplyScalar(1.0 + random() * 0.5), KIND.slab));
        }
      }
    }
  }
}

function strawStack(out: THREE.BufferGeometry[], random: Random, x: number, z: number, sides = 11): void {
  const y = nearHeight(x, z);
  const straw = tint(0xb89f5a);
  out.push(painted(new THREE.CylinderGeometry(0.045, 0.06, 4.4, 6).translate(x, y + 2.2, z), tint(0x5a4a36)));
  // Sheaves piled round the pole above head height: a fat cone with a ragged skirt.
  const r = 1.15 + random() * 0.3;
  out.push(painted(new THREE.ConeGeometry(r, 2.5, sides, sides > 8 ? 3 : 1).translate(x, y + 2.75, z), straw, KIND.thatch));
  out.push(painted(new THREE.ConeGeometry(r * 1.12, 0.9, sides, 1).translate(x, y + 1.75, z), straw.clone().multiplyScalar(0.8), KIND.thatch));
  out.push(painted(new THREE.CylinderGeometry(r * 0.9, r * 0.45, 0.5, sides, 1).translate(x, y + 1.15, z), straw.clone().multiplyScalar(0.55), KIND.thatch));
}

/** A maize rack: the cobs stacked on a platform on four poles, out of reach of the rats, under a little thatch. */
function maizeRack(out: THREE.BufferGeometry[], random: Random, x: number, z: number): void {
  const y = nearHeight(x, z);
  const pole = tint(0x5a4a36);
  const yaw = random() * Math.PI;
  const pieces: THREE.BufferGeometry[] = [];
  for (const [sx, sz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
    pieces.push(painted(new THREE.CylinderGeometry(0.05, 0.065, 3.1, 5).translate(sx * 0.75, 1.5, sz * 0.75), pole, KIND.wood));
  }
  pieces.push(box(1.75, 0.08, 1.75, 0, 1.45, 0, pole, KIND.wood));
  pieces.push(box(1.45, 1.15, 1.45, 0, 1.53, 0, tint(0xc98a2a).multiplyScalar(0.85 + random() * 0.3), KIND.thatch));
  pieces.push(painted(new THREE.ConeGeometry(1.5, 0.85, 4, 1).rotateY(Math.PI / 4).translate(0, 3.1, 0), tint(0x9c8450), KIND.thatch));
  for (const piece of pieces) out.push(piece.rotateY(yaw).translate(x, y, z));
}

/** Everything of the village that is not a house, as one mesh of loose triangles. */
export function buildMasonry(plan: Village): THREE.BufferGeometry {
  const random = createRandom(613);
  const parts: THREE.BufferGeometry[] = [];
  chautara(parts, random);
  for (const line of WALLS) {
    for (let i = 0; i < line.length - 1; i++) stoneWall(parts, random, line[i]!, line[i + 1]!, nearHeight, 0.85, 0.5);
  }
  for (const [x, z] of STACKS) strawStack(parts, random, x, z);
  pathSlabs(parts, random, PATHS, true);
  // The rest of the village (hamlet.ts), none of it nearer than about 50 m.
  for (const line of plan.walls) {
    for (let i = 0; i < line.length - 1; i++) stoneWall(parts, random, line[i]!, line[i + 1]!, nearHeight, 0.8, 0.5, true);
  }
  for (const [x, z] of plan.stacks) strawStack(parts, random, x, z, 8);
  for (const [x, z] of plan.racks) maizeRack(parts, random, x, z);
  pathSlabs(parts, random, plan.paved, false);
  const merged = mergeGeometries(parts);
  for (const p of parts) p.dispose();
  return merged;
}
