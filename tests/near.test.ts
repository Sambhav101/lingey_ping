import { describe, expect, it } from 'vitest';
import { FLAT_HALF_X, FLAT_HALF_Z, POLE_FOOT_LEVEL, POLE_FOOT_X, POLE_FOOT_Y, POLE_FOOT_Z } from '../src/core/layout';
import { along, growBamboo, growTree } from '../src/world/near/branching';
import { buildGrassField, grassDensity, onBareTrack } from '../src/world/near/grassField';
import {
  HOUSES,
  NEAR_RADIUS,
  PAD,
  PAD_REACH,
  TRACK_HALF_LENGTH,
  TREES,
  nearHeight,
  nearSample,
  padHeight,
  placePebbles,
  rutDepth,
  stepHeight,
  stepIndex,
  unbuiltHeight,
  village,
  wear,
  woodedFlank,
} from '../src/world/near/layout';
import { groundUnder } from '../src/world/near/hamlet';
import { buildGroundGeometry } from '../src/world/near/ground';
import { cutAlongSteps } from '../src/world/near/stepMesh';
import { COVER, coverMap, trodden } from '../src/world/near/cover';
import { periodicFbm } from '../src/world/near/noiseTexture';
import { CROWN_STRIDE, buildVillage, placeCrowns, plantCeiling, sightTable } from '../src/world/near/villageBuild';
import { HOUSE_STRIDE } from '../src/world/hills';
import { beyondBrow, groundHeight } from '../src/world/terrain';

describe('near ground', () => {
  it('stays flat on the swing ground apart from a shallow rut along the track', () => {
    for (let x = -FLAT_HALF_X + 0.1; x < FLAT_HALF_X; x += 0.37) {
      for (let z = -FLAT_HALF_Z + 0.1; z < FLAT_HALF_Z; z += 0.41) {
        // The swing stands on the edge of the hill: the ground ends at the lip, and the rut fades
        // out over the last metre before it.
        if (beyondBrow(x, z) > -1) continue;
        const h = nearHeight(x, z);
        expect(h).toBeLessThanOrEqual(0);
        expect(h).toBeGreaterThan(-0.05);
        expect(h).toBeCloseTo(-rutDepth(x, z), 9);
      }
    }
    // Pole feet stand on level ground.
    expect(nearHeight(POLE_FOOT_X, POLE_FOOT_Z)).toBe(0);
    expect(rutDepth(0, 0)).toBeGreaterThan(0.03);
  });

  it('stands all four pole feet on the one level hilltop: no pad, no cut, no fill', () => {
    // The front legs stand on the same ground as the back two, not in the slope (the front pair
    // had stood on pads cut 0.55 m down into the slope).
    for (const sx of [-1, 1]) {
      const fx = sx * POLE_FOOT_X;
      for (const sz of [-1, 1]) {
        // Dead level round each foot, at the one level all four poles are planned to stand on.
        for (let a = 0; a < 6.3; a += 0.3) {
          for (const r of [0, 0.3, POLE_FOOT_LEVEL]) expect(nearHeight(fx + r * Math.cos(a), sz * POLE_FOOT_Z + r * Math.sin(a))).toBe(POLE_FOOT_Y);
        }
      }
      // The level ground runs on past each front foot and rolls over with no step.
      for (let z = -POLE_FOOT_Z + 2.2; z > -POLE_FOOT_Z - 2.2; z -= 0.02) expect(Math.abs(nearHeight(fx, z - 0.02) - nearHeight(fx, z))).toBeLessThan(0.02);
      expect(groundHeight(fx, -POLE_FOOT_Z - 2.2)).toBeLessThan(POLE_FOOT_Y);
    }
  });

  it('meets the far land at its rim', () => {
    for (let a = 0; a < Math.PI * 2; a += 0.3) {
      const x = NEAR_RADIUS * Math.sin(a);
      const z = -NEAR_RADIUS * Math.cos(a);
      expect(nearHeight(x, z)).toBeCloseTo(groundHeight(x, z), 6);
    }
  });

  it('cuts flat paddies with risers into the slope in front', () => {
    // Walk down the terraced bench ahead-left (below the cliff and the craggy slope under it);
    // heights only ever step down, and most steps are flat.
    let flat = 0;
    let previous = Infinity;
    let terraced = 0;
    for (let r = 130; r < 280; r += 0.25) {
      const s = nearSample(-r * 0.5, -r * 0.866);
      if (s.mask > 0.99) terraced++;
      expect(s.height).toBeLessThanOrEqual(previous + 0.25);
      if (Math.abs(s.height - previous) < 0.02) flat++;
      previous = s.height;
    }
    expect(terraced).toBeGreaterThan(400);
    expect(flat).toBeGreaterThan(200);
    // None on the swing's own meadow (fields begin about 40 m out, also up the hill behind).
    expect(nearSample(-10, 20).mask).toBe(0);
    expect(nearSample(-40, 60).mask).toBeGreaterThan(0);
  });

  it('leaves the left spur\'s face, seen edge-on from the swing, to scrub and trees instead of paddies', () => {
    // Where the top-of-swing view showed terraces as jagged fins.
    for (const [x, z] of [[-140, -72], [-158, -69], [-116, -68]] as const) {
      expect(woodedFlank(x, z)).toBeGreaterThan(0.99);
      expect(nearSample(x, z).mask).toBeLessThan(0.01);
    }
    // Not on the meadow, the slope ahead or the right-hand spur.
    for (const [x, z] of [[0, 0], [-65, -113], [-90, -156], [60, -170]] as const) expect(woodedFlank(x, z)).toBe(0);
    const planted = placeCrowns().filter((c) => c.kind < 2 && woodedFlank(c.x, c.z) > 0.5);
    expect(planted.length).toBeGreaterThan(300);
    for (const house of village().houses) for (const c of planted) expect(Math.hypot(c.x - house.x, c.z - house.z)).toBeGreaterThan((house.pad ?? PAD) + 1);
  });

  it('wears a bare track along the swing and patches at the pole feet', () => {
    expect(wear(0, 0)).toBeGreaterThan(0.95);
    expect(wear(0, TRACK_HALF_LENGTH * 0.5)).toBeGreaterThan(0.8);
    expect(wear(3.5, 0)).toBe(0);
    expect(wear(0, TRACK_HALF_LENGTH + 2)).toBe(0);
    expect(wear(-POLE_FOOT_X, POLE_FOOT_Z)).toBeGreaterThan(0.6);
  });
});

describe('near placements', () => {
  it('has a village: the houses placed by hand and dozens more round them, each on a level pad, none crowding the swing', () => {
    // The hill extends further with many more houses (it was a hamlet of 6-10).
    const { houses } = village();
    expect(houses.slice(0, HOUSES.length)).toEqual(HOUSES);
    expect(houses.length).toBeGreaterThanOrEqual(50);
    // (A village, not a town.)
    expect(houses.length).toBeLessThanOrEqual(90);
    // Some are near enough to see well when the rider looks left, right or back.
    expect(houses.filter((h) => Math.hypot(h.x, h.z) < 100).length).toBeGreaterThanOrEqual(8);
    expect(new Set(houses.map((h) => h.form ?? 0)).size).toBe(3);
    for (const h of houses) {
      const r = Math.hypot(h.x, h.z);
      expect(r).toBeGreaterThan(30);
      expect(r).toBeLessThan(NEAR_RADIUS - 10);
      const pad = padHeight(h);
      for (const [dx, dz] of [[2, 1], [-2, -1.5], [1, -2]] as const) {
        expect(Math.abs(nearHeight(h.x + dx, h.z + dz) - pad)).toBeLessThan(0.01);
      }
      for (const o of houses) if (o !== h) expect(Math.hypot(o.x - h.x, o.z - h.z)).toBeGreaterThan(15);
    }
  });

  it('never drags the ground into a column or a wall under a house: every pad cuts and fills within PAD_REACH and its house stands level on it', () => {
    // Seen from high in the swing, looking down in third-person mode, one house stood on a tower
    // of bare earth. Its pad had been levelled out of a cliff's lip
    // (34 m of fill); others on the 40 degree slope stood on 10 m of it.
    const { houses } = village();
    expect(PAD_REACH).toBeLessThanOrEqual(2);
    for (const h of houses) {
      const pad = h.pad ?? PAD;
      const level = padHeight(h);
      // Over the pad and its skirt the ground is never further than PAD_REACH from what it was.
      for (let k = 0; k < 24; k++) {
        for (const share of [0.3, 0.6, 0.85, 1, 1.12, 1.25]) {
          const a = (k / 24) * Math.PI * 2;
          const x = h.x + Math.cos(a) * pad * share;
          const z = h.z + Math.sin(a) * pad * share;
          expect(Math.abs(nearHeight(x, z) - unbuiltHeight(x, z))).toBeLessThanOrEqual(PAD_REACH + 1e-6);
        }
      }
      // Under the house itself (its walls and veranda) the pad is level: it neither floats nor is buried.
      const c = Math.cos(h.yaw);
      const s = Math.sin(h.yaw);
      const porch = (h.form ?? 0) === 0 ? 1.9 : 1.4;
      for (let lx = -h.width / 2 - 0.3; lx <= h.width / 2 + 0.3; lx += 0.6) {
        for (let lz = -h.depth / 2 - 0.3; lz <= h.depth / 2 + 0.3 + porch; lz += 0.6) {
          expect(Math.abs(nearHeight(h.x + c * lx + s * lz, h.z - s * lx + c * lz) - level)).toBeLessThan(0.08);
        }
      }
      // It is built only where a house can stand: the ground under it varied by less than twice the
      // reach, and the land there is no steeper than about 27 degrees.
      const [low, high] = groundUnder(h, unbuiltHeight);
      expect(high - low).toBeLessThanOrEqual(2 * PAD_REACH);
      const grade = Math.hypot(groundHeight(h.x + 5, h.z) - groundHeight(h.x - 5, h.z), groundHeight(h.x, h.z + 5) - groundHeight(h.x, h.z - 5)) / 10;
      expect(grade).toBeLessThan(0.5);
    }
    // Nothing stands where the tower stood, nor on the open slope under the swing.
    expect(houses.some((h) => Math.hypot(h.x - 18, h.z + 262) < 25)).toBe(false);
    expect(houses.some((h) => Math.abs(h.x) < 60 && beyondBrow(h.x, h.z) > 20)).toBe(false);
  });

  it('has 3-6 trees (no bamboo clump beside the swing)', () => {
    expect(TREES.length).toBeGreaterThanOrEqual(3);
    expect(TREES.length).toBeLessThanOrEqual(6);
    // Nothing grows on the swing ground.
    for (const t of TREES) expect(Math.abs(t.x) > FLAT_HALF_X + 2 || Math.abs(t.z) > FLAT_HALF_Z + 2).toBe(true);
  });

  it('puts pebbles only on worn ground, 1-12 cm', () => {
    const pebbles = placePebbles();
    expect(pebbles.length).toBe(520);
    for (const p of pebbles) {
      expect(wear(p.x, p.z)).toBeGreaterThan(0);
      expect(p.size).toBeGreaterThanOrEqual(0.008);
      expect(p.size).toBeLessThanOrEqual(0.12);
    }
  });
});

/** Hue (degrees) and saturation of a linear RGB colour after sRGB encoding. */
function hueSat(r: number, g: number, b: number): [number, number] {
  const enc = (c: number): number => (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055);
  const [R, G, B] = [enc(r), enc(g), enc(b)];
  const max = Math.max(R, G, B);
  const min = Math.min(R, G, B);
  const d = max - min;
  if (d === 0) return [0, 0];
  let h = max === R ? ((G - B) / d) % 6 : max === G ? (B - R) / d + 2 : (R - G) / d + 4;
  h *= 60;
  if (h < 0) h += 360;
  return [h, d / max];
}

describe('the slope under the swing and the village round it', () => {
  // The cliff is cut into neat benches and filled with small trees and shrubs or narrow paths.
  it('is cut into benches: gentle treads between grass banks, never a face', () => {
    let treads = 0;
    let all = 0;
    for (let x = -40; x <= 40; x += 4) {
      for (let z = -22; z > -100; z -= 0.75) {
        if (beyondBrow(x, z) < 14 || nearSample(x, z).mask > 0) continue;
        const grade = Math.hypot(nearHeight(x + 0.6, z) - nearHeight(x - 0.6, z), nearHeight(x, z + 0.6) - nearHeight(x, z - 0.6)) / 1.2;
        all++;
        if (grade < 0.33) treads++;
        // Under the swing a bank's steepest metre is about 45 degrees; the flanks of the shoulder
        // (themselves 40 to 50 degrees) are left unbenched.
        expect(grade).toBeLessThan(Math.abs(x) <= 12 ? 1.3 : 1.7);
      }
    }
    expect(treads / all).toBeGreaterThan(0.08);
    expect(treads / all).toBeLessThan(0.6);
  });

  it('is filled with shrubs and small trees, every one ahead kept under the seated eye\'s line to the valley', () => {
    const table = sightTable();
    const crowns = placeCrowns(43, table);
    const onSlope = crowns.filter((c) => c.kind < 2 && beyondBrow(c.x, c.z) > 6 && Math.abs(c.x) < 70 && c.z > -150);
    expect(onSlope.filter((c) => c.kind === 0).length).toBeGreaterThan(250);
    expect(onSlope.filter((c) => c.kind === 1).length).toBeGreaterThan(15);
    for (const c of crowns) {
      if (c.kind === 2) continue;
      expect(c.y + c.height).toBeLessThanOrEqual(plantCeiling(table, c.x, c.z) + 0.01);
      // Straight ahead the ceiling is the line over the brow itself: nothing there stands in the view of the river.
      if (Math.abs(c.x) < 0.5 * -c.z && c.z < -8 && Math.hypot(c.x, c.z) < NEAR_RADIUS - 5) expect(c.y + c.height).toBeLessThan(1.5 - 0.1 * Math.hypot(c.x, c.z));
    }
  });

  it('has narrow footpaths winding down it at a walkable grade', () => {
    const long = village().footpaths.filter((line) => line.length > 20);
    expect(long.length).toBeGreaterThanOrEqual(3);
    let fallen = 0;
    for (const line of long) {
      fallen = Math.max(fallen, groundHeight(...line[0]!) - groundHeight(...line[line.length - 1]!));
      for (let i = 0; i + 5 < line.length; i += 5) {
        const run = Math.hypot(line[i + 5]![0] - line[i]![0], line[i + 5]![1] - line[i]![1]);
        if (run > 4) expect(Math.abs(groundHeight(...line[i + 5]!) - groundHeight(...line[i]!)) / run).toBeLessThan(0.75);
      }
    }
    expect(fallen).toBeGreaterThan(60);
    // One of them leaves the meadow beside the swing.
    expect(long.some((line) => Math.hypot(...line[0]!) < 12)).toBe(true);
  });

  it('draws paths and yards into the ground\'s map, and keeps the swing ground clear of them', () => {
    const map = coverMap();
    expect(map.length).toBe(COVER.size * COVER.size * 4);
    const [fx, fz] = village().footpaths[0]![3]!;
    expect(trodden(fx, fz)).toBeGreaterThan(0.8);
    const h = village().houses[9]!;
    expect(trodden(h.x + Math.sin(h.yaw) * (h.depth / 2 + 2), h.z + Math.cos(h.yaw) * (h.depth / 2 + 2))).toBeGreaterThan(0.9);
    for (const [x, z] of [[0, 0], [0, -3], [2, 3], [-2, -1]] as const) expect(trodden(x, z)).toBe(0);
  });

  it('builds the village in one job: meshes, shadows cast into the map, crowns, far houses', () => {
    const built = buildVillage();
    expect(built.houses.getAttribute('position').count).toBeGreaterThan(30000);
    expect(built.houses.getIndex()!.count).toBe(built.houses.getAttribute('position').count);
    expect(built.masonry.getAttribute('position').count).toBeGreaterThan(100000);
    expect(built.crowns.length % CROWN_STRIDE).toBe(0);
    expect(built.crowns.length / CROWN_STRIDE).toBeGreaterThan(2000);
    expect(built.far.length % HOUSE_STRIDE).toBe(0);
    expect(built.far.length / HOUSE_STRIDE).toBeGreaterThan(50);
    // Far houses stand outside the near ground.
    for (let i = 0; i < built.far.length; i += HOUSE_STRIDE) expect(Math.hypot(built.far[i]!, built.far[i + 2]!)).toBeGreaterThan(NEAR_RADIUS);
    let shaded = 0;
    for (let i = 3; i < built.map.length; i += 4) if (built.map[i]! < 200) shaded++;
    expect(shaded / (built.map.length / 4)).toBeGreaterThan(0.03);
    expect(shaded / (built.map.length / 4)).toBeLessThan(0.3);
    // The shared map itself is left unshaded (the job works on a copy).
    expect(coverMap()[3]).toBe(255);
  });
});

describe('grass field', () => {
  const field = buildGrassField({ radius: 12 });

  it('is deterministic and dense by the swing, thinning outward', () => {
    expect(buildGrassField({ radius: 12 }).position).toEqual(field.position);
    expect(field.blades).toBeGreaterThan(20000);
    expect(field.flowers).toBeGreaterThan(20);
    expect(grassDensity(3)).toBeGreaterThan(grassDensity(10));
    expect(grassDensity(10)).toBeGreaterThan(grassDensity(30));
    expect(grassDensity(60)).toBe(0);
  });

  it('never grows on the middle of the track', () => {
    const sway = field.sway;
    for (let i = 0; i < sway.length; i += 4) {
      const x = sway[i]!;
      const z = sway[i + 1]!;
      expect(onBareTrack(x, z)).toBe(false);
    }
  });

  it('has no lime green (ART.md rubric 4)', () => {
    const c = field.color;
    let lime = 0;
    for (let i = 0; i < c.length; i += 3) {
      const [h, s] = hueSat(c[i]!, c[i + 1]!, c[i + 2]!);
      if (h > 85 && h < 160 && s > 0.45) lime++;
    }
    expect(lime).toBe(0);
  });
});

describe('plant skeletons', () => {
  it('grows connected trees, different per seed', () => {
    const tree = growTree(11, 11.5);
    expect(growTree(11, 11.5).leaves.length).toBe(tree.leaves.length);
    expect(growTree(23, 11.5).branches[1]!.c).not.toEqual(tree.branches[1]!.c);
    expect(tree.leaves.length).toBeGreaterThan(15000);
    // Every limb starts on its parent (one depth up), not floating in the crown.
    for (const b of tree.branches) {
      if (b.depth === 0) continue;
      let best = Infinity;
      for (const parent of tree.branches) {
        if (parent.depth !== b.depth - 1) continue;
        for (let t = 0; t <= 1; t += 0.005) {
          const p = along(parent, t);
          best = Math.min(best, Math.hypot(p[0] - b.a[0], p[1] - b.a[1], p[2] - b.a[2]));
        }
      }
      expect(best).toBeLessThan(0.05);
    }
  });

  it('grows a bamboo clump of 22-35 culms with leaves', () => {
    const clump = growBamboo(61, 12);
    expect(clump.branches.length).toBeGreaterThanOrEqual(22);
    expect(clump.branches.length).toBeLessThanOrEqual(35);
    expect(clump.leaves.length).toBeGreaterThan(5000);
  });
});

describe('noise texture', () => {
  it('tiles: the same value one period over', () => {
    const table = new Float32Array(4096).map((_, i) => ((i * 2654435761) % 1000) / 1000);
    for (const [x, y] of [[0.3, 1.7], [5.1, 2.2], [7.9, 0.01]] as const) {
      const a = periodicFbm(table, 4096, x, y, 8, 4, 1);
      expect(periodicFbm(table, 4096, x + 8, y, 8, 4, 1)).toBeCloseTo(a, 9);
      expect(periodicFbm(table, 4096, x, y + 8, 8, 4, 1)).toBeCloseTo(a, 9);
      expect(a).toBeGreaterThanOrEqual(0);
      expect(a).toBeLessThanOrEqual(1);
    }
  });
});

describe('terrace steps', () => {
  it('are counted beside the fields as well as in them', () => {
    // The ground mesh interpolates the count: a 0 beside a field swept a hundred steps across one
    // triangle. (It strays off the level by less than a step.)
    let beside = 0;
    for (let x = -150; x <= 150; x += 6) {
      for (let z = -300; z <= -60; z += 6) {
        const s = nearSample(x, z);
        if (s.mask > 0) continue;
        beside++;
        expect(Math.abs(s.step - stepIndex(groundHeight(x, z)))).toBeLessThan(1);
      }
    }
    expect(beside).toBeGreaterThan(100);
  });

  it('maps height to step count and back', () => {
    for (const h of [0, -0.5, -2, -7.3, -22, -60, -300]) expect(stepHeight(stepIndex(h))).toBeCloseTo(h, 6);
    expect(stepIndex(-1.2) - stepIndex(-0.6)).toBeCloseTo(1, 6);
  });
});

describe('cutting a mesh along its steps', () => {
  it('splits triangles on the step lines, sets the new vertices there and opens no crack', () => {
    // A tilted square of two triangles over x 0..2, and a third beside it that stays whole.
    const position = new Float32Array([0, 0, 0, 2, 0, 0, 0, 0, 2, 2, 0, 2, 4, 0, 0]);
    const level = [0, 2.4, 0.6, 3, 4.8];
    for (let v = 0; v < 5; v++) position[v * 3 + 1] = -level[v]!;
    const index = new Uint32Array([0, 2, 1, 1, 2, 3, 1, 3, 4]);
    const { attributes, index: out } = cutAlongSteps({
      attributes: { position: { array: position, size: 3 } },
      index,
      level,
      at: [0, 0.72],
      cuts: (a, b, c) => a !== 4 && b !== 4 && c !== 4,
      height: (_a, _b, _s, at) => -Math.floor(at + 1e-6),
    });
    const placed = attributes.position!;
    let area = 0;
    for (let k = 0; k < out.length; k += 3) {
      const x = (i: number): number => placed[out[k + i]! * 3]!;
      const z = (i: number): number => placed[out[k + i]! * 3 + 2]!;
      area += ((x(1) - x(0)) * (z(2) - z(0)) - (x(2) - x(0)) * (z(1) - z(0))) / 2;
    }
    // The same ground in plan, wound the same way: nothing lost, folded over or doubled.
    expect(Math.abs(area)).toBeCloseTo(4 + 2, 5);
    expect(out.length).toBeGreaterThan(index.length * 3);
    // The edge shared with the whole triangle (x = 2) stays straight: heights there are linear.
    for (let v = 5; v < placed.length / 3; v++) {
      const [x, y, z] = [placed[v * 3]!, placed[v * 3 + 1]!, placed[v * 3 + 2]!];
      if (Math.abs(x - 2) < 1e-5) expect(y).toBeCloseTo(-(2.4 + 0.3 * z), 4);
      // Elsewhere a new vertex stands at its line's own height.
      else expect(Math.abs(y - Math.round(y))).toBeLessThan(1e-5);
    }
  });

  it('leaves the far terraces as level treads and walls, with little in between', () => {
    const { houses } = village();
    const geometry = buildGroundGeometry();
    const position = geometry.getAttribute('position').array;
    const near = geometry.getAttribute('aNear').array;
    const index = geometry.index!.array;
    let tread = 0;
    let wall = 0;
    let all = 0;
    for (let k = 0; k < index.length; k += 3) {
      const [a, b, c] = [index[k]!, index[k + 1]!, index[k + 2]!];
      const r = Math.hypot(position[a * 3]!, position[a * 3 + 2]!);
      if (r < 100 || r > 270 || Math.min(near[a * 3]!, near[b * 3]!, near[c * 3]!) < 0.999) continue;
      // (A house's yard is levelled over the steps and left uncut.)
      if (houses.some((h) => Math.hypot(position[a * 3]! - h.x, position[a * 3 + 2]! - h.z) < 14)) continue;
      const u = [0, 1, 2].map((i) => position[b * 3 + i]! - position[a * 3 + i]!);
      const v = [0, 1, 2].map((i) => position[c * 3 + i]! - position[a * 3 + i]!);
      const n = [u[1]! * v[2]! - u[2]! * v[1]!, u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!];
      const size = Math.hypot(n[0]!, n[1]!, n[2]!);
      all += size;
      if (n[1]! / size > 0.99) tread += size;
      else if (n[1]! / size < 0.7) wall += size;
    }
    expect(all).toBeGreaterThan(0);
    expect(tread / all).toBeGreaterThan(0.2);
    expect((tread + wall) / all).toBeGreaterThan(0.9);
    geometry.dispose();
  });
});
