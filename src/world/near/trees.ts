/**
 * Broadleaf trees as one swaying plant mesh: bark tubes from the skeleton
 * (src/core/tube.ts) and leaf-shaped cut-outs on small quads, shaded darker deep in the crown.
 */
import * as THREE from 'three/webgpu';
import { noise3 } from '../../core/random';
import { createTube } from '../../core/tube';
import { NEAR_LEAVES, along, cross, growTree, norm, type Skeleton, type V3 } from './branching';
import { TREES, nearHeight, type TreeSite } from './layout';
import { PlantBuilder, lerp3, rgb } from './plantArrays';
import { createPlantMesh, type PlantArrays } from './plants';
import type { WindState } from './wind';

interface Palette {
  bark: number[];
  barkDark: number[];
  leaf: number[];
  leafDark: number[];
  leafTurned: number[];
}

const LICHEN = rgb(0x8a9078);
const TREE: Palette = {
  bark: rgb(0x564c42),
  barkDark: rgb(0x221c17),
  leaf: rgb(0x58702e),
  leafDark: rgb(0x2a3f1e),
  leafTurned: rgb(0x93802f),
};

const point = new THREE.Vector3();

/**
 * Bark relief at `angle` round a branch and `along` metres up it: 0 in a furrow, 1 on a plate.
 * Ridges run up the branch, wander as they climb, split and rejoin; the trunk's are wide and deep,
 * a twig's fine.
 */
function barkPlate(angle: number, along: number, seed: number, trunk: boolean): number {
  const ridges = trunk ? 18 : 8;
  const wander = 1.6 * noise3(Math.cos(angle) * 1.3 + seed, Math.sin(angle) * 1.3, along * 0.55);
  const split = 0.5 * noise3(Math.cos(angle) * 3.1 + seed * 2, Math.sin(angle) * 3.1, along * 1.4);
  const ridge = Math.abs(Math.sin(angle * ridges * 0.5 + wander + split));
  // Short cross-cracks break the long plates, as on an old trunk.
  const crack = noise3(Math.cos(angle) * 2 + seed, along * 4.5, Math.sin(angle) * 2);
  return Math.min(1, Math.max(0, ridge * 1.25 - 0.15 + 0.22 * crack));
}

function addPlant(builder: PlantBuilder, skeleton: Skeleton, site: TreeSite, palette: Palette, phase: number): void {
  const ground = nearHeight(site.x, site.z) - 0.05;
  const offset = [site.x, ground, site.z];

  for (const branch of skeleton.branches) {
    // (Twigs to the last order: thin, but they show through a crown that no longer hides them.)
    if (branch.depth > 4) continue;
    const length = Math.hypot(branch.c[0] - branch.a[0], branch.c[1] - branch.a[1], branch.c[2] - branch.a[2]);
    const segments = branch.depth === 0 ? 120 : branch.depth === 1 ? 32 : branch.depth > 2 ? 4 : 12;
    const sides = branch.depth === 0 ? 96 : branch.depth === 1 ? 32 : branch.depth > 2 ? 5 : 14;
    const lobes = 3 + (site.seed % 3);
    const tube = createTube(
      {
        segments,
        sides,
        radius: (t, angle) => {
          // Twigs keep a floor, so they stay a visible line from across the hill instead of vanishing.
          const r = Math.max(branch.r0 + (branch.r1 - branch.r0) * t, branch.depth >= 3 ? 0.006 : 0);
          // Bark: ridged and furrowed, never a turned cylinder; the trunk spreads into buttress roots at its foot.
          const depth = branch.depth <= 1 ? 0.085 : 0.04;
          const bark = 1 - depth * (1 - barkPlate(angle, t * length, site.seed, branch.depth === 0)) + 0.03 * noise3(Math.cos(angle) * 2.2 + site.seed, Math.sin(angle) * 2.2, t * length * 1.6);
          return r * bark * (branch.depth === 0 ? 1 + (1 - t) ** 9 * (0.55 + 0.55 * Math.cos(angle * lobes + site.seed)) : 1);
        },
      },
      (t, out) => {
        const p = along(branch, t);
        out.set(p[0] + offset[0]!, p[1] + offset[1]!, p[2] + offset[2]!);
      },
    );
    const g = tube.geometry;
    const pos = g.getAttribute('position');
    // The tube's own normals are radial; the furrows need the carved surface's, to catch the light.
    g.computeVertexNormals();
    const nor = g.getAttribute('normal');
    for (let i = 0; i <= segments; i++) {
      const first = i * (sides + 1);
      const last = first + sides;
      // The seam vertex is duplicated: one normal for both.
      nor.setXYZ(first, nor.getX(first) + nor.getX(last), nor.getY(first) + nor.getY(last), nor.getZ(first) + nor.getZ(last));
      const [nx, ny, nz] = norm([nor.getX(first), nor.getY(first), nor.getZ(first)]);
      nor.setXYZ(first, nx, ny, nz);
      nor.setXYZ(last, nx, ny, nz);
    }
    const tex = g.getAttribute('uv');
    const base = builder.P.length / 3;
    for (let i = 0; i < pos.count; i++) {
      point.fromBufferAttribute(pos, i);
      // Furrowed bark: dark in the furrows, paler plates between, grey-green lichen in patches.
      const plate = barkPlate(tex.getX(i) * Math.PI * 2, tex.getY(i), site.seed, branch.depth === 0);
      const streak = 1 - plate ** 0.8 + 0.1 * noise3(tex.getX(i) * 17 + site.seed, tex.getY(i) * 3.1, 1.7);
      const lichen = Math.max(0, noise3(point.x * 2.1, point.y * 1.3, point.z * 2.1 + site.seed) - 0.15) * 1.6 * plate;
      const c = lerp3(lerp3(palette.bark, palette.barkDark, Math.min(1, Math.max(0, streak) * 0.95 + Math.max(0, 0.5 - point.y + ground) * 0.6)), LICHEN, Math.min(lichen, 0.6));
      builder.vertex(point.x, point.y, point.z, [nor.getX(i), nor.getY(i), nor.getZ(i)], c, site.x, site.z, Math.max(point.y - ground, 0), phase, [0, 0]);
    }
    const index = g.getIndex()!;
    for (let i = 0; i < index.count; i++) builder.I.push(base + index.getX(i));
    g.dispose();
  }

  const [cx, cy, cz] = skeleton.crown;
  for (const leaf of skeleton.leaves) {
    const p = [leaf.p[0] + offset[0]!, leaf.p[1] + offset[1]!, leaf.p[2] + offset[2]!];
    const out = [leaf.p[0] - cx, (leaf.p[1] - cy) * 0.8 + skeleton.crownRadius * 0.25, leaf.p[2] - cz];
    const ol = Math.hypot(out[0]!, out[1]!, out[2]!) || 1;
    // Volume shading: the crown's outward direction and the leaf's own bough (its face leans out of it).
    const nn = norm([0, 1, 2].map((k) => (out[k]! / ol) * 0.45 + leaf.face[k]! * 0.55) as V3);
    const side = cross(leaf.face, leaf.along);
    // (A few leaves turned yellow-brown, as in any crown: about one in ten, not one in five.)
    const turn = leaf.tone > 0.975 ? 1 : leaf.tone > 0.88 ? (leaf.tone - 0.88) * 0.8 : 0;
    const tint = lerp3(lerp3(palette.leafDark, palette.leaf, 0.4 + ((leaf.tone * 7.3) % 1) * 0.6), palette.leafTurned, turn);
    const c = lerp3(palette.leafDark, tint, 0.3 + 0.7 * leaf.exposure).map((v) => v * (0.62 + 0.38 * leaf.exposure));
    const lift = p[1]! - ground;
    // The bough's phase varies smoothly through the crown (leaves beside each other swing together);
    // each leaf also has its own, for its flap.
    const ph = (phase + 0.6 * (0.5 + 0.5 * noise3(p[0]! * 0.35, p[1]! * 0.35, p[2]! * 0.35))) % 1;
    const own = (leaf.tone * 13.7) % 1;
    const hl = leaf.length / 2;
    const hw = leaf.width / 2;
    // Folded a little along the midrib (each half catches the light its own way), cupped down
    // at the tip; darker at the stalk, paler toward the tip.
    const corner = (u: number, v: number): number => {
      const half = (u - 0.5) * 2;
      const fold = Math.abs(half) * hw * 0.5 - v * v * hl * 0.25;
      const nv = norm([0, 1, 2].map((k) => nn[k]! + side[k]! * half * 0.55) as V3);
      const shade = 0.78 + 0.34 * v + 0.08 * half;
      const [x, y, z] = [0, 1, 2].map((k) => p[k]! + leaf.along[k]! * (v - 0.5) * 2 * hl + side[k]! * half * hw + leaf.face[k]! * fold);
      return builder.vertex(x!, y!, z!, nv, c.map((x) => x * shade), site.x, site.z, Math.max(lift, 0), ph, [0.12 + 0.88 * v, own]);
    };
    // A leaf-shaped hexagon (no cut-out, so no discard): base, right, tip, left.
    const base = corner(0.5, 0);
    const r1 = corner(0.86, 0.3);
    const r2 = corner(0.8, 0.66);
    const tip = corner(0.5, 1);
    const l2 = corner(0.2, 0.66);
    const l1 = corner(0.14, 0.3);
    builder.I.push(base, r1, l1, l1, r1, r2, l1, r2, l2, l2, r2, tip);
  }
}

/** Geometry of the near trees (pure; runs in a build worker). A `scale` under 1 grows fewer, larger leaves to cover as much. */
export function buildTreeArrays(scale = 1): PlantArrays {
  const trees = new PlantBuilder();
  TREES.forEach((site, i) => addPlant(trees, growTree(site.seed, site.height, NEAR_LEAVES.density * scale, NEAR_LEAVES.size / Math.sqrt(scale)), site, TREE, i * 0.21));
  return trees.arrays();
}

export function createTrees(wind: WindState, arrays: PlantArrays): THREE.Mesh {
  const mesh = createPlantMesh(arrays, wind, { stiffness: 1400 });
  mesh.name = 'trees';
  return mesh;
}
