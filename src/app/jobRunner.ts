/**
 * The slow, pure geometry builds, by name: run in Web Workers (build.worker.ts) so they run in
 * parallel and the page stays responsive, or inline where there are no workers (tests).
 * Results are plain objects of typed arrays, so they cross to the main thread without copying.
 */
import type * as THREE from 'three/webgpu';
import { type Cell, type CellOptions, splitIntoCells } from '../core/cells';
import { bakeNoise } from '../core/gradientNoise';
import { buildPart, type PartMesh } from '../rider/build';
import { CAP_SET_BACK, hairCapShape, headShape, topShape, trouserShape } from '../rider/body';
import { type DupattaHalf, dupattaHalves } from '../rider/dupatta';
import { buildFoot } from '../rider/foot';
import { type HairlineLayout, layoutHairline } from '../rider/hairlineRoots';
import { buildHand } from '../rider/hand';
import { BONE, bindFrames } from '../rider/skeleton';
import { type Hills, buildHills } from '../world/hills';
import { BANDS, buildBandGeometry } from '../world/land';
import { areaScale } from './quality';
import { buildGroundGeometry, groundColumns } from '../world/near/ground';
import { type BladeField, GRASS_DEFAULTS, buildGrassField } from '../world/near/grassField';
import type { PlantArrays } from '../world/near/plants';
import { buildTreeArrays } from '../world/near/trees';
import { buildVillage } from '../world/near/villageBuild';

export interface GeometryData {
  attributes: Record<string, { array: Float32Array; itemSize: number }>;
  index: Uint32Array | Uint16Array | null;
}

/** A large mesh's data with its frustum-culling cells, split in the worker (see core/cells.ts). */
export type Celled<T> = T & { cells: Cell[] };

/** How each large mesh is split into cells. */
export const CELLS = {
  band: (i: number): CellOptions => ({ sectors: 16, rings: 2, innerRadius: BANDS[i]!.inner }),
  ground: { sectors: 12, rings: 4, innerRadius: 3 },
  grass: { sectors: 12, rings: 3, innerRadius: 2, margin: 0.5 },
  trees: { sectors: 8, rings: 2, innerRadius: 8, margin: 1.5 },
  village: { sectors: 8, rings: 2, innerRadius: 40 },
} satisfies Record<string, CellOptions | ((i: number) => CellOptions)>;

export type RiderPartName = 'hands' | 'head' | 'top' | 'trousers' | 'feet' | 'cap';

export interface Jobs {
  /** `scale` thins the mesh's rows and columns (see `geometryScale`). */
  band: { arg: { index: number; scale: number }; result: Celled<GeometryData> };
  hills: { arg: null; result: Hills };
  ground: { arg: { scale: number }; result: Celled<GeometryData> };
  grass: { arg: { scale: number }; result: Celled<BladeField> };
  trees: { arg: { scale: number }; result: Celled<PlantArrays> };
  /** The near village: houses and masonry as meshes, the ground's map (near/cover.ts), every crown and rock (CROWN_STRIDE, ROCK_STRIDE floats each), the village's houses beyond the near ground (HOUSE_STRIDE each). */
  village: { arg: null; result: { houses: Celled<GeometryData>; masonry: Celled<GeometryData>; map: Uint8Array; crowns: Float32Array; rocks: Float32Array; far: Float32Array } };
  part: { arg: { name: RiderPartName; h: number; mirror: boolean; smoothing: number }; result: PartMesh };
  hairline: { arg: null; result: HairlineLayout };
  dupatta: { arg: null; result: readonly [DupattaHalf, DupattaHalf] };
  noise: { arg: null; result: Uint16Array };
}
export type JobName = keyof Jobs;

function geometryData(geometry: THREE.BufferGeometry): GeometryData {
  const attributes: GeometryData['attributes'] = {};
  for (const [name, attribute] of Object.entries(geometry.attributes)) {
    attributes[name] = { array: attribute.array as Float32Array, itemSize: attribute.itemSize };
  }
  return { attributes, index: (geometry.index?.array as Uint32Array | undefined) ?? null };
}

function celledGeometry(geometry: THREE.BufferGeometry, options: CellOptions): Celled<GeometryData> {
  const data = geometryData(geometry);
  return { ...data, cells: splitIntoCells(data.attributes.position!.array, data.index!, options) };
}

function celledPlant<T extends PlantArrays>(arrays: T, options: CellOptions): Celled<T> {
  return { ...arrays, cells: splitIntoCells(arrays.position, arrays.index, options) };
}

function riderShape(name: RiderPartName) {
  const { frames: bind } = bindFrames();
  switch (name) {
    case 'hands':
      return buildHand(bind[BONE.hand]!, bind[BONE.forearm]!.o).shape;
    case 'head':
      return headShape(bind);
    case 'top':
      return topShape(bind);
    case 'trousers':
      return trouserShape(bind);
    case 'feet':
      return buildFoot(bind).shape;
    case 'cap':
      return hairCapShape(bind, CAP_SET_BACK);
  }
}

export function runJob<K extends JobName>(name: K, arg: Jobs[K]['arg']): Jobs[K]['result'] {
  const run = {
    band: (a: Jobs['band']['arg']) => celledGeometry(buildBandGeometry(BANDS[a.index]!, a.scale), CELLS.band(a.index)),
    hills: () => buildHills(),
    ground: (a: Jobs['ground']['arg']) => celledGeometry(buildGroundGeometry(groundColumns(a.scale)), CELLS.ground),
    grass: (a: Jobs['grass']['arg']) => celledPlant(buildGrassField({ density: GRASS_DEFAULTS.density * areaScale(a.scale) }), CELLS.grass),
    trees: (a: Jobs['trees']['arg']) => celledPlant(buildTreeArrays(a.scale), CELLS.trees),
    village: () => {
      const built = buildVillage();
      return { houses: celledGeometry(built.houses, CELLS.village), masonry: celledGeometry(built.masonry, CELLS.village), map: built.map, crowns: built.crowns, rocks: built.rocks, far: built.far };
    },
    part: (a: Jobs['part']['arg']) => buildPart(riderShape(a.name), a.h, a.mirror, a.smoothing),
    hairline: () => layoutHairline(),
    dupatta: () => dupattaHalves(bindFrames().frames),
    noise: () => bakeNoise(),
  } as Record<JobName, (a: unknown) => unknown>;
  return run[name](arg) as Jobs[K]['result'];
}

/** Every ArrayBuffer inside a result, to hand over instead of copying. */
export function transferables(value: unknown, out: ArrayBuffer[] = []): ArrayBuffer[] {
  if (ArrayBuffer.isView(value)) {
    if (value.buffer instanceof ArrayBuffer && !out.includes(value.buffer)) out.push(value.buffer);
  } else if (Array.isArray(value)) {
    for (const v of value) transferables(v, out);
  } else if (value && typeof value === 'object') {
    for (const v of Object.values(value)) transferables(v, out);
  }
  return out;
}
