/**
 * The ground within NEAR_RADIUS: a fine polar mesh of `nearSample` (the rut, the brow and the long
 * slope below it, its terraces, house pads) and one material: meadow soil under the grass, the worn
 * dusty track, rough grass and scrub over the brow and down its benches, rock showing where the
 * slope steepens, and below that the same land surface as the far bands, with rice terraces cut
 * into the slope. The village's footpaths, paved paths, yards and long shadows come from one map
 * (cover.ts).
 */
import * as THREE from 'three/webgpu';
import { Fn, If, attribute, cameraPosition, color, dot, float, floor, fract, fwidth, hash, mix, normalWorldGeometry, positionView, positionWorld, smoothstep, texture, vec2, vec3 } from 'three/tsl';
import type { N } from '../../render/tsl';
import { SHADOW_TINT, bumpSlopes, landSurface, slopesOf } from '../land';
import { gridIndex } from '../../core/grid';
import { terrainLight } from '../shade';
import { beyondBrow, settled, valleyAt } from '../terrain';
import { COVER } from './cover';
import { paddyColor } from './paddies';
import { LIP, NEAR_RADIUS, nearSample, shapedStair, stairHeight, sunShade, wear } from './layout';
import { type StepMesh, cutAlongSteps } from './stepMesh';

/** Ring radii: 2.5 cm steps at the swing, 6 cm across the brow, 0.6 m growing to 1.5 m beyond. */
export function groundRings(): number[] {
  const radii = [0];
  let r = 0;
  while (r < NEAR_RADIUS) {
    r += Math.min(Math.max(0.025, r * 0.02), r < 12 ? 0.06 : r < 40 ? 0.3 : 0.6 + (r - 40) * 0.003);
    radii.push(Math.min(r, NEAR_RADIUS));
  }
  // Skirt: dips under the far land where the two overlap.
  radii.push(NEAR_RADIUS + 3);
  return radii;
}

/** Columns round the meadow at full detail. */
const GROUND_COLUMNS = 576;

/** The meadow's columns for a `scale` of full detail, in whole multiples of 24 (so the ground's cells still divide it). */
export function groundColumns(scale = 1): number {
  return Math.round((GROUND_COLUMNS * scale) / 24) * 24;
}

export function buildGroundGeometry(columns = GROUND_COLUMNS): THREE.BufferGeometry {
  const radii = groundRings();
  const rows = radii.length;
  const position = new Float32Array(rows * columns * 3);
  const near = new Float32Array(rows * columns * 3);
  const surface = new Float32Array(rows * columns * 3);
  const land = new Float32Array(rows * columns * 4);
  /** Each vertex's height before anything is built there (NearSample.unbuilt). */
  const unbuilt = new Float64Array(rows * columns);
  let k = 0;
  for (let j = 0; j < rows; j++) {
    const r = radii[j]!;
    for (let i = 0; i < columns; i++) {
      const a = (i / columns) * Math.PI * 2;
      const x = r * Math.sin(a);
      const z = -r * Math.cos(a);
      const s = nearSample(x, z);
      unbuilt[k / 3] = s.unbuilt;
      position[k] = x;
      position[k + 1] = s.height - (j === rows - 1 ? 2.5 : 0);
      position[k + 2] = z;
      near[k] = s.mask;
      near[k + 1] = s.step;
      near[k + 2] = r < 12 ? wear(x, z) : 0;
      // (The shadows of the houses and of the village's trees are in the map: cover.ts.)
      surface[k] = sunShade(x, s.height + 0.05, z) * terrainLight(x, s.height + 0.5, z);
      land[(k / 3) * 4] = r > NEAR_RADIUS - 60 ? Math.min(valleyAt(x, z).river, 4000) : 4000;
      land[(k / 3) * 4 + 3] = 1;
      surface[k + 1] = s.bank;
      surface[k + 2] = Math.min(Math.max(beyondBrow(x, z), -8), 400);
      k += 3;
    }
  }
  const index = gridIndex(columns, rows, true);
  splitAlongContours(index, position, radii, columns);
  const stepped = cutTerraces({ position, near, surface, land, unbuilt }, index);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(stepped.attributes.position!, 3));
  geometry.setAttribute('aNear', new THREE.BufferAttribute(stepped.attributes.near!, 3));
  geometry.setAttribute('aSurface', new THREE.BufferAttribute(stepped.attributes.surface!, 3));
  geometry.setIndex(new THREE.BufferAttribute(stepped.index, 1));
  geometry.computeVertexNormals();
  const normal = geometry.getAttribute('normal');
  // The rim wears the far land's surface, so it needs what that surface reads.
  const { position: placed, land: read } = stepped.attributes as Record<'position' | 'land', Float32Array>;
  for (let i = 0; i < placed.length / 3; i++) {
    const x = placed[i * 3]!;
    const z = placed[i * 3 + 2]!;
    if (Math.hypot(x, z) > NEAR_RADIUS - 60) read[i * 4 + 2] = settled(x, z, placed[i * 3 + 1]!, normal.getY(i));
  }
  geometry.setAttribute('aLand', new THREE.BufferAttribute(read, 4));
  geometry.computeBoundingSphere();
  return geometry;
}

/** Beyond this the mesh's cells are too coarse to carry a terrace's steps, and are cut along them, m. */
const CUT_FROM = 65;

/**
 * Cuts the terraced cells further than CUT_FROM along their step lines (stepMesh.ts): level treads
 * and plane walls, so the light falls on each as on a real one.
 */
function cutTerraces(grid: { position: Float32Array; near: Float32Array; surface: Float32Array; land: Float32Array; unbuilt: Float64Array }, index: Uint32Array): StepMesh {
  const { position, near } = grid;
  const count = position.length / 3;
  const level = new Float64Array(count);
  const share = (v: number): number => near[v * 3]!;
  /** Vertices a house's yard or the chautara has levelled: their triangles are left as they are. */
  const levelled = new Uint8Array(count);
  for (let v = 0; v < count; v++) {
    level[v] = near[v * 3 + 1]!;
    const x = position[v * 3]!;
    const z = position[v * 3 + 2]!;
    // (No cut triangle reaches further in than a cell from CUT_FROM.)
    if (share(v) <= 0 || Math.hypot(x, z) < CUT_FROM - 3) continue;
    if (Math.abs(position[v * 3 + 1]! - grid.unbuilt[v]!) > 1e-3) levelled[v] = 1;
    // The wall as one plane and the bund left to the paint: out here neither shows, and a vertex
    // that happened to fall on one stood out of its flat tread.
    else position[v * 3 + 1] = position[v * 3 + 1]! + share(v) * (stairHeight(level[v]!) - shapedStair(level[v]!));
  }
  /** A vertex's height less its share of the stairs: benches and the smooth land. */
  const under = (v: number): number => position[v * 3 + 1]! - share(v) * stairHeight(level[v]!);
  return cutAlongSteps({
    attributes: {
      position: { array: position, size: 3 },
      near: { array: near, size: 3 },
      surface: { array: grid.surface, size: 3 },
      land: { array: grid.land, size: 4 },
    },
    index,
    level,
    at: [0, LIP],
    cuts: (a, b, c) =>
      Math.max(share(a), share(b), share(c)) > 0.02 &&
      !(levelled[a] || levelled[b] || levelled[c]) &&
      Math.hypot(position[a * 3]! + position[b * 3]! + position[c * 3]!, position[a * 3 + 2]! + position[b * 3 + 2]! + position[c * 3 + 2]!) > 3 * CUT_FROM,
    height: (a, b, s, at) => under(a) + (under(b) - under(a)) * s + (share(a) + (share(b) - share(a)) * s) * stairHeight(at),
  });
}

/**
 * Splits each cell beyond 40 m along whichever diagonal is nearer level, so a terrace's or a bench's
 * edge runs along triangle edges instead of being cut into teeth by them. (`gridIndex` writes
 * a cell's two triangles as a b c, b d c.)
 */
function splitAlongContours(index: Uint32Array, position: Float32Array, radii: number[], columns: number): void {
  for (let j = 0, k = 0; j < radii.length - 1; j++) {
    for (let i = 0; i < columns; i++, k += 6) {
      if (radii[j]! < 40) continue;
      const a = index[k]!;
      const b = index[k + 1]!;
      const c = index[k + 2]!;
      const d = index[k + 4]!;
      const y = (v: number): number => position[v * 3 + 1]!;
      if (Math.abs(y(a) - y(d)) >= Math.abs(y(b) - y(c))) continue;
      index.set([a, b, d, a, d, c], k);
    }
  }
}

/** The village's ground plan (cover.ts) as a texture: filtered and mip-mapped, so a far path fades instead of breaking into dots. */
export function createCoverTexture(map: Uint8Array): THREE.DataTexture {
  const texture = new THREE.DataTexture(map, COVER.size, COVER.size, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = 4;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * The noise sampled at `map` of two world axes, (x, z) from above. Laid flat alone, every noise is
 * drawn out down the fall line on steep ground: the smeared streaks seen down the spurs and banks
 * from the high swing. Where the ground steepens it is laid from the side as well, on the upright
 * plane the slope faces ((y, z) facing x, (x, y) facing z), blended by the mesh's own normal.
 */
export function laid(noise: THREE.Texture, map: (a: N, b: N) => N): N {
  const p = positionWorld;
  const n = normalWorldGeometry;
  return Fn(() => {
    // From above alone up to about 37 degrees (drawn out by under a quarter); from the side alone past 57.
    const top = smoothstep(0.55, 0.8, n.y);
    const sx = n.x.mul(n.x).mul(n.x).mul(n.x);
    const sz = n.z.mul(n.z).mul(n.z).mul(n.z);
    const side = top.oneMinus().div(sx.add(sz).max(1e-6));
    const out = texture(noise, map(p.x, p.z)).mul(top).toVar();
    If(top.lessThan(0.999), () => {
      out.addAssign(texture(noise, map(p.y, p.z)).mul(sx.mul(side)));
      out.addAssign(texture(noise, map(p.x, p.y)).mul(sz.mul(side)));
    });
    return out;
  })();
}

export function createGroundMaterial(noise: THREE.Texture, cover: THREE.Texture): THREE.MeshPhysicalNodeMaterial {
  const material = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.96, metalness: 0, specularIntensity: 0.2 });
  // The far land's own colour, so the rim of the near ground matches it exactly.
  const p = positionWorld;
  const range = vec2(p.x, p.z).length();
  const near = attribute('aNear', 'vec3');
  const mask = near.x;
  const step = near.y;
  const worn = near.z;
  const surface = attribute('aSurface', 'vec3');
  const bank = surface.y;
  const beyond = surface.z;
  // The village's map: R footpaths, G paved paths, B yards, A sunlight left by houses and trees.
  const at = p.xz.add(COVER.half).div(COVER.half * 2);
  const made = texture(cover, at);
  // Texels of the map to a pixel: under about one a path is cut at its own width; smaller, it is
  // drawn wider and fainter (about the same light in all), so it thins out instead of breaking up.
  const far = smoothstep(0.6, 1.8, fwidth(at.x).add(fwidth(at.y)).mul(COVER.size * 0.5));

  // Samples of one baked noise texture at unrelated scales and angles (see noiseTexture.ts), laid
  // on the ground by `laid`: from above, and where it steepens from the side as well.
  const A = laid(noise, (a, b) => vec2(a, b).mul(0.041));
  const B = laid(noise, (a, b) => vec2(a.mul(0.25).add(b.mul(0.145)), b.mul(0.25).sub(a.mul(0.145))));
  const C = laid(noise, (a, b) => vec2(a.mul(2.3).sub(b.mul(0.6)), b.mul(2.3).add(a.mul(0.6))));
  const S = texture(noise, vec2(p.x.mul(1.9), p.z.mul(0.17)));
  // Rock: strata lying nearly level, tilted a little, and blocky joints.
  // (Not stretched far along the face: beds a hundred times longer than thick read as a smear.)
  const strata = texture(noise, vec2(p.x.mul(0.19).add(p.z.mul(0.14)), p.y.mul(0.5).add(p.x.mul(0.06))));
  // Tussocks and clumps a stride across: the ground between the blades is lumpy turf, not felt.
  const T = laid(noise, (a, b) => vec2(a.mul(0.73).add(b.mul(0.21)), b.mul(0.73).sub(a.mul(0.21))));
  // (Mixed with a sample four times its size: alone it repeats every 1.4 m, and a slope seen at a
  // low angle shows the repeats as ruled rows.)
  const clump = smoothstep(0.3, 0.7, T.g.mul(0.62).add(B.b.mul(0.38)));
  const joints = texture(noise, vec2(p.x.mul(0.6).add(p.z.mul(0.47)), p.y.mul(0.21)));
  const big = A.r.mul(0.6).add(A.g.mul(0.4));
  const mid = B.g;
  // (The scuffs along the swing are laid flat only: on steep ground they give way to their mean.)
  const level = smoothstep(0.42, 0.78, normalWorldGeometry.y);
  const small = B.a;
  const fine = C.b;
  // Where the fields are, as drawn: their edge crisp and ragged. (By the mask's own fade a flank too
  // steep to terrace all through wore half-painted paddies, smeared diagonal bands.)
  const field = smoothstep(0.2, 0.42, mask.add(A.g.sub(0.5).mul(0.38)));
  const streak = mix(float(0.5), S.a, level);

  // Geometric steepness, before any bump: 1 on level ground, 0 on a wall.
  const up = normalWorldGeometry.y;
  const overEdge = smoothstep(-1.1, 0.2, beyond.add(mid.sub(0.5).mul(0.9)));
  // (Broad patches: with fine ones the beds show as rows of dark dashes along every contour.)
  // (Not on the banks of the benches: those are turf, however steep.)
  const rock = overEdge.mul(smoothstep(0.66, 0.46, up.add(big.sub(0.5).mul(0.3)))).mul(bank.mul(0.9).oneMinus());

  // Close up, crumbs and clods of soil; on rock, beds, cracks and blocks.
  const soilBump = C.a.mul(0.004).add(fine.mul(0.005)).mul(smoothstep(25, 8, range)).add(clump.mul(0.035).mul(smoothstep(-2, 5, beyond)).mul(smoothstep(110, 40, range)).mul(float(1).sub(field)));
  const rockBump = strata.g.mul(0.22).add(joints.b.mul(0.1)).add(C.a.mul(0.02)).mul(rock).mul(field.oneMinus()).mul(smoothstep(170, 60, positionView.z.negate()));
  // Further down the slope wears the far land's forest, crowns and all.
  // (Its edge wanders with the broad noise: the 4 m one drew it as rows of dark dashes.)
  // (It begins below the benched pasture, whose shrubs, trees and paths are real: villageBuild.ts.)
  const wooded = smoothstep(52, 105, beyond.add(big.sub(0.5).mul(36))).mul(field.oneMinus()).mul(smoothstep(0.5, 0.2, made.r.max(made.b)));
  // The far land's surface (many texture reads) is evaluated only where it shows: down the wooded
  // slope and at the rim. Each slot gets its own instance, so no node is shared across branches.
  const farHeight = Fn(() => {
    const h = float(0).toVar();
    If(wooded.greaterThan(0.0005), () => {
      h.assign(landSurface(noise, true).height);
    });
    return h;
  })();
  // (The forest's slopes are weighted, not its height: it stands some 10 m proud, and where `wooded`
  // gave out along a field's edge or a path, the slope of the product was a cliff drawn there as a
  // black, toothed streak. And they come in with distance: this near, a crown texel is several
  // pixels wide, and slopes taken from pixel to pixel ruled the steep flanks with rows of teeth.)
  const forestRelief = wooded.mul(smoothstep(150, NEAR_RADIUS - 20, range).mul(0.85).add(0.15));
  material.normalNode = bumpSlopes(slopesOf(soilBump.add(rockBump)).add(slopesOf(farHeight).mul(forestRelief)));

  // Steps of terrace, and metres, to a pixel (taken here, outside the branches that use them).
  const stepsAcross = fwidth(step);
  const pixel = fwidth(p.x).add(fwidth(p.z)).mul(0.7);
  material.colorNode = Fn(() => {
    const farColor = vec3(0).toVar();
    If(wooded.greaterThan(0.0005).or(range.greaterThan(NEAR_RADIUS - 40)), () => {
      farColor.assign(landSurface(noise, true).color);
    });
    // Meadow floor under the blades: matted dead grass and olive leaves, soil only in gaps.
    const soil = color(0x3a3220);
    const thatch = color(0x77703c);
    const leafy = color(0x55632b);
    const meadow = mix(leafy, thatch, smoothstep(0.35, 0.75, big).mul(0.7).add(mid.sub(0.5).mul(0.5)).clamp(0, 1)).toVar();
    meadow.assign(mix(meadow, soil, smoothstep(0.6, 0.85, small).mul(0.5)));
    meadow.assign(meadow.mul(fine.mul(0.4).add(0.66)));
    const out = meadow.toVar();

    If(worn.greaterThan(0.005), () => {
      // Worn track: compacted earth, paler loose dust in the rut, scuffs along the swing.
      const earth = mix(color(0x6b5940), color(0x857054), mid);
      const dust = color(0x9a8464);
      const track = mix(earth, dust, smoothstep(0.6, 1.0, worn).mul(streak.mul(0.7).add(0.3))).toVar();
      track.assign(track.mul(fine.mul(0.3).add(0.85)).mul(streak.mul(0.16).add(0.92)).mul(C.a.mul(0.16).add(0.92)));
      // Bits of trampled grass and leaf litter left on the earth; grass creeping in from the sides.
      track.assign(mix(track, color(0x4f4c2c), smoothstep(0.72, 0.88, small.mul(0.6).add(fine.mul(0.4))).mul(0.5)));
      // Packed darker earth where the feet drag, down the middle; loose paler grit beside it.
      const packed = smoothstep(0.9, 1.0, worn).mul(smoothstep(0.3, 0.6, B.r.mul(0.6).add(streak.mul(0.4))));
      track.assign(mix(track, color(0x5b4a37).mul(C.a.mul(0.25).add(0.85)), packed.mul(0.55)));
      // The edge is ragged: tongues and islands of turf, the grass giving out a blade at a time.
      const bare = smoothstep(0.3, 0.75, worn.add(fine.sub(0.5).mul(0.35)).add(mid.sub(0.5).mul(0.75)).add(small.sub(0.5).mul(0.45)));
      out.assign(mix(out, track, bare));
    });

    // The hilltop meadow seen from further off (beyond the blades): sunlit grass, drier patches.
    const pasture = mix(color(0x4f6628), color(0x7d7d3c), big.mul(0.7).add(mid.mul(0.3))).mul(fine.mul(0.3).add(0.8)).mul(clump.mul(0.3).add(0.84));
    out.assign(mix(out, pasture, smoothstep(26, 44, range)));

    If(field.greaterThan(0.001), () => {
      out.assign(mix(out, paddyColor({ step, stepsAcross, pixel, broad: A, mid: B, close: C }), field));
    });

    If(beyond.greaterThan(-1.5), () => {
      // Over the brow: rank grass, then tussock, scrub and dark shrubs seen from above.
      const scrub = mix(color(0x4a5a28), color(0x7a7440), big).toVar();
      // (Two samples at unrelated sizes and angles: one alone repeats every few metres as rows.)
      const D = laid(noise, (a, b) => vec2(a.mul(0.113).add(b.mul(0.047)), b.mul(0.113).sub(a.mul(0.047))));
      scrub.assign(mix(scrub, color(0x2c3a1c), smoothstep(0.5, 0.66, A.a.mul(0.5).add(D.g.mul(0.5))).mul(smoothstep(6, 30, beyond)).mul(0.7)));
      scrub.assign(scrub.mul(fine.mul(0.35).add(0.78)));
      // Each tussock: a dark shaded foot, a pale dry head.
      scrub.assign(scrub.mul(clump.mul(0.5).add(0.72)));
      scrub.assign(mix(scrub, color(0x9a8c54), smoothstep(0.6, 0.8, T.a).mul(clump).mul(0.45)));
      // The benches: cropped paler turf on the treads, rank darker grass and bracken on the banks
      // between them, raw earth where a bank has slipped.
      scrub.assign(scrub.mul(mix(vec3(1.16, 1.13, 1.0), vec3(0.62, 0.7, 0.6), smoothstep(0.2, 0.8, bank.add(mid.sub(0.5).mul(0.5))))));
      scrub.assign(mix(scrub, mix(color(0x6a5238), color(0x86694a), small), smoothstep(0.7, 0.8, bank.mul(A.b.mul(0.5).add(D.r.mul(0.5)))).mul(0.7)));
      // (Near enough to see them, bushes and gaps mottle the forest's colour: smooth, the shaded
      // flank beside the fields looked wet.)
      const bushes = mix(float(1), smoothstep(0.3, 0.7, mid.mul(0.45).add(clump.mul(0.55))).mul(0.8).add(0.6), smoothstep(280, 170, range));
      const slope = mix(mix(out, scrub, smoothstep(1.5, 9, beyond).mul(float(1).sub(field))), farColor.mul(fine.mul(0.5).add(0.74)).mul(C.g.mul(0.3).add(0.85)).mul(bushes), wooded);
      // Rock: grey-brown bedded gneiss, paler weathered beds, dark seeps and cracks, ochre lichen.
      const stone = mix(color(0x5f574c), color(0x847a6c), strata.g).toVar();
      stone.assign(mix(stone, color(0x4a443e), smoothstep(0.55, 0.8, strata.a).mul(0.6)));
      stone.assign(mix(stone, color(0x8f7a4c), smoothstep(0.66, 0.85, small).mul(0.35)));
      stone.assign(stone.mul(joints.b.mul(0.45).add(0.72)).mul(C.a.mul(0.25).add(0.86)));
      stone.assign(mix(stone, color(0x2a2622), smoothstep(0.22, 0.1, joints.a).mul(0.7)));
      stone.assign(mix(stone, color(0x4a5628), smoothstep(0.5, 0.72, up.add(mid.sub(0.5).mul(0.5))).mul(0.75)));
      // (Not through the fields: on a steep flank the walls are theirs.)
      const crag = rock.mul(field.mul(0.85).oneMinus());
      out.assign(mix(slope, stone, crag));
      // A flank seen nearly edge-on draws every patch out into a streak: there, mostly the broad
      // tones of the slope. (Not the fields: their treads and walls are real, and face the eye.)
      const facing = dot(normalWorldGeometry, cameraPosition.sub(p).normalize()).abs();
      const edgeOn = smoothstep(0.45, 0.15, facing).mul(wooded.max(crag)).mul(field.oneMinus());
      out.assign(mix(out, mix(color(0x35421f), color(0x5c5a30), smoothstep(0.3, 0.7, big)).mul(clump.mul(0.5).add(0.72)), edgeOn.mul(0.75)));
    });

    // Trodden earth: the narrow footpaths (ragged, grass creeping in), the swept yards round the houses.
    const foot = made.r.add(fine.sub(0.5).mul(0.16)).add(mid.sub(0.5).mul(0.1));
    const yard = made.b.add(fine.sub(0.5).mul(0.2)).add(mid.sub(0.5).mul(0.25));
    If(foot.max(yard).greaterThan(0.3), () => {
      const earth = mix(color(0x7d6446), color(0xa3875e), B.r).mul(C.a.mul(0.25).add(0.86)).mul(fine.mul(0.2).add(0.9));
      // (Cut high on its bell: a line about 0.6 m wide, pinching and widening; grass and stones left in it.)
      const level = mix(float(0.86), float(0.5), far);
      const line = smoothstep(level.sub(0.06), level.add(0.04), foot).mul(mix(float(1), float(0.6), far)).mul(smoothstep(0.86, 0.6, small).mul(0.55).add(0.45));
      const swept = mix(color(0x8a6a4a), color(0xa98660), small).mul(C.a.mul(0.2).add(0.88));
      out.assign(mix(mix(out, swept, smoothstep(0.4, 0.62, yard).mul(0.92)), earth, line));
    });

    const path = made.g.add(fine.sub(0.5).mul(0.14)).add(mid.sub(0.5).mul(0.12));
    If(path.greaterThan(0.35), () => {
      // Stone-laid footpath: flat slabs of irregular size, earth and grass in the joints.
      const q = vec2(p.x.mul(0.86).add(p.z.mul(0.5)), p.z.mul(0.86).sub(p.x.mul(0.5))).div(0.36).add(vec2(B.g, B.a).mul(0.5));
      const row = floor(q.y);
      const cell = vec2(q.x.mul(hash(row.add(11.3)).mul(0.6).add(0.45)).add(hash(row).mul(7)), q.y);
      const f = fract(cell);
      const edge = f.x.min(f.x.oneMinus()).min(f.y.min(f.y.oneMinus()));
      const id = hash(floor(cell.x).add(row.mul(57.3)));
      const slab = mix(color(0x625e56), color(0x8b857a), id).mul(C.a.mul(0.3).add(0.82)).mul(fine.mul(0.2).add(0.9));
      const laid = mix(color(0x5a4f3a), slab, smoothstep(0.03, 0.1, edge.add(C.g.sub(0.5).mul(0.06))));
      const level = mix(float(0.7), float(0.48), far);
      out.assign(mix(out, laid, smoothstep(level.sub(0.08), level.add(0.06), path).mul(mix(float(1), float(0.7), far))));
    });

    If(range.greaterThan(NEAR_RADIUS - 40), () => {
      // At the rim, the far land's colour exactly.
      out.assign(mix(out, farColor, smoothstep(NEAR_RADIUS - 40, NEAR_RADIUS - 4, range)));
    });
    // Long shadows of the trees, the houses and the hills: sunlight gone, blue sky light left.
    out.assign(out.mul(mix(SHADOW_TINT, vec3(1), surface.x.mul(made.a))));
    return out;
  })();
  return material;
}
