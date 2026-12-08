/**
 * What stands on the hills across the valley, drawn (hills.ts says where): the houses of the
 * hamlets and farmsteads, the trees along the hills' seen edges and by the houses, and the map of
 * tracks, yards and paths that the land's surface reads. A house is a few pixels to a few tens
 * across, a tree less: each is a handful of triangles, instanced, matt, lit by the low sun where
 * the hills let it through (worked out per house and tree at load) and by the sky, and hazed by
 * the same air as the land it stands on.
 */
import * as THREE from 'three/webgpu';
import { attribute, color, mix, normalGeometry, normalWorld, positionGeometry, smoothstep, step } from 'three/tsl';
import { noise3 } from '../core/random';
import { HOUSE_STRIDE, MAP, TREE_STRIDE, type Hills } from './hills';
import { GROUND_LIGHT, SKY_LIGHT } from './land';
import type { N } from '../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

/** The map of tracks, yards and paths as a texture: filtered and mip-mapped, so far off it fades to its mean. */
export function createHillMap(data: Uint8Array): THREE.DataTexture {
  const texture = new THREE.DataTexture(data, MAP.width, MAP.height, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = 2;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/** Matt, like the land: the sun through a plain diffuse term (times `light`, the sun the hills let through), the sky's light added by hand. */
function matt(albedo: N, light: N): THREE.MeshLambertNodeMaterial {
  const material = new THREE.MeshLambertNodeMaterial();
  material.colorNode = albedo.mul(light);
  material.emissiveNode = albedo.mul(mix(GROUND_LIGHT, SKY_LIGHT, normalWorld.y.mul(0.5).add(0.5)));
  return material;
}

/**
 * The hills' houses are not one box (seen close, rows of the same white box would look too
 * geometric): 0 the two-storey house with a steep gable, 1 a long one of a storey and a loft
 * under a low wide roof with a veranda's lean-to along its front, 2 a flat-roofed house of cement
 * block with a parapet (as many new ones in the hills are).
 */
const HOUSE_FORMS = [
  { eave: 0.62, ridge: 1, out: 1.14, veranda: false, flat: false },
  { eave: 0.5, ridge: 0.78, out: 1.22, veranda: true, flat: false },
  { eave: 0.78, ridge: 0.78, out: 1, veranda: false, flat: true },
] as const;

/**
 * A hill house seen from far off, in one of the HOUSE_FORMS: walls and a roof, its eaves and ridge
 * at the form's heights over a unit footprint (x along the ridge); the walls run on down below the
 * ground, which a far mesh of 20-40 m triangles does not hold to the metre. Flat-shaded: the
 * material tells roof from wall by whether a face's normal leaves the horizontal.
 */
function houseGeometry(form: (typeof HOUSE_FORMS)[number]): THREE.BufferGeometry {
  const w = 0.5;
  const { eave, out } = form;
  const foot = -0.9;
  const triangles: number[][] = [];
  const quad = (a: number[], b: number[], c: number[], d: number[]): void => {
    triangles.push([...a, ...b, ...c], [...a, ...c, ...d]);
  };
  const low = [[-w, foot, -w], [w, foot, -w], [w, foot, w], [-w, foot, w]];
  const high = low.map(([x, , z]) => [x!, eave, z!]);
  for (let i = 0; i < 4; i++) quad(low[(i + 1) % 4]!, low[i]!, high[i]!, high[(i + 1) % 4]!);
  if (form.flat) {
    // A slab a little proud of the walls (its edge walled like them), a stair head on one corner.
    const top = eave + 0.05;
    const slab = [[-w * 1.03, top, -w * 1.03], [w * 1.03, top, -w * 1.03], [w * 1.03, top, w * 1.03], [-w * 1.03, top, w * 1.03]];
    const lip = slab.map(([x, , z]) => [x!, eave - 0.02, z!]);
    for (let i = 0; i < 4; i++) quad(lip[(i + 1) % 4]!, lip[i]!, slab[i]!, slab[(i + 1) % 4]!);
    quad(slab[3]!, slab[2]!, slab[1]!, slab[0]!);
    const s0 = [w * 0.2, top, -w * 0.05];
    const head = [[s0[0]!, top, s0[2]!], [w * 0.95, top, s0[2]!], [w * 0.95, top, w * 0.95], [s0[0]!, top, w * 0.95]];
    const roofOf = head.map(([x, , z]) => [x!, top + 0.26, z!]);
    for (let i = 0; i < 4; i++) quad(head[(i + 1) % 4]!, head[i]!, roofOf[i]!, roofOf[(i + 1) % 4]!);
    quad(roofOf[3]!, roofOf[2]!, roofOf[1]!, roofOf[0]!);
  } else {
    const peak = form.ridge - 0.07;
    // Gables.
    triangles.push([...high[2]!, ...high[1]!, w, peak, 0], [...high[0]!, ...high[3]!, -w, peak, 0]);
    const eaves = [[-w * out, eave - 0.06, -w * out], [w * out, eave - 0.06, -w * out], [w * out, eave - 0.06, w * out], [-w * out, eave - 0.06, w * out]];
    const ridge = [[-w * 1.1, form.ridge, 0], [w * 1.1, form.ridge, 0]];
    quad(eaves[3]!, eaves[2]!, ridge[1]!, ridge[0]!);
    quad(eaves[1]!, eaves[0]!, ridge[0]!, ridge[1]!);
    if (form.veranda) {
      // The lean-to over the veranda along the front, lower than the eaves, on a dark front of posts and shade.
      const y0 = eave * 0.62;
      const z1 = w * 1.75;
      quad([-w * 1.05, y0 - 0.12, z1], [w * 1.05, y0 - 0.12, z1], [w * 1.05, y0 + 0.02, w], [-w * 1.05, y0 + 0.02, w]);
      quad([-w, foot, z1 - 0.06], [w, foot, z1 - 0.06], [w, y0 - 0.14, z1 - 0.06], [-w, y0 - 0.14, z1 - 0.06]);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(triangles.flat()), 3));
  geometry.computeVertexNormals();
  return geometry;
}

/** Roofs as the hills wear them: corrugated metal (silver, a few blue or rusted), slate, thatch. */
const ROOF_TONES = [0xb9bcc0, 0xa9adb2, 0xc6c8ca, 0xb2b6ba, 0x4a6f9c, 0x8a5a44, 0x55535a, 0x4f4d52, 0x9a8556];
/** Walls: whitewash mostly (the first four, which may stand on a lower storey of red ochre mud), ochre, bare stone. */
const WALL_TONES = [0xd9d2c2, 0xcfc8b6, 0xd4cab4, 0xc8bea6, 0xa9683f, 0x8a7f70];
const WHITEWASHED = 4;
const OCHRE = 0x8e4f30;

const m = new THREE.Matrix4();
const q = new THREE.Quaternion();
const s = new THREE.Vector3();
const t = new THREE.Vector3();
const c = new THREE.Color();
const UP = new THREE.Vector3(0, 1, 0);

/** Flat roofs are bare cement, grey or stained; their walls cement too, or painted in the hills' pale colours. */
const SLAB_TONES = [0x8d8a84, 0x7a776f, 0x9b968c];
const BLOCK_TONES = [0xa29e95, 0xc9c2b0, 0xb9c4c8, 0xd2b8a4, 0xd8cf9e];

function createHouses(data: Float32Array): THREE.InstancedMesh[] {
  const count = data.length / HOUSE_STRIDE;
  const roof = attribute('aRoof', 'vec4');
  const wall = attribute('aWall', 'vec4');
  // The lower storey of many houses is red ochre mud under the whitewash.
  const walled = mix(wall.rgb, color(OCHRE), wall.a.mul(smoothstep(0.2, 0.16, positionGeometry.y)));
  // Each wall a little darker toward its foot and its corners in shade (grime, splash, the yard's shadow).
  const material = matt(mix(walled.mul(smoothstep(-0.2, 0.3, positionGeometry.y).mul(0.25).add(0.75)), roof.rgb, step(0.3, normalGeometry.y.abs())), roof.a);
  material.side = THREE.DoubleSide;
  // The form, from the finer digits of the roof's dice: about half steep-gabled, a third long and low, a sixth flat.
  const formOf = (i: number): number => {
    const f = (data[i * HOUSE_STRIDE + 7]! * 53) % 1;
    return f < 0.5 ? 0 : f < 0.83 ? 1 : 2;
  };
  const meshes: THREE.InstancedMesh[] = [];
  for (const [kind, form] of HOUSE_FORMS.entries()) {
    const mine: number[] = [];
    for (let i = 0; i < count; i++) if (formOf(i) === kind) mine.push(i);
    if (mine.length === 0) continue;
    const geometry = houseGeometry(form);
    const roofs = new Float32Array(mine.length * 4);
    const walls = new Float32Array(mine.length * 4);
    const mesh = new THREE.InstancedMesh(geometry, material, mine.length);
    mine.forEach((i, n) => {
      const at = i * HOUSE_STRIDE;
      t.set(data[at]!, data[at + 1]!, data[at + 2]!);
      // Long houses longer and lower; flat ones squarer.
      const long = form.veranda ? 1.25 : form.flat ? 0.85 : 1;
      s.set(data[at + 4]! * long, data[at + 6]! * (form.veranda ? 0.9 : 1), data[at + 5]! * (form.flat ? 1.15 : 1));
      mesh.setMatrixAt(n, m.compose(t, q.setFromAxisAngle(UP, data[at + 3]!), s));
      const roofDice = data[at + 7]!;
      c.setHex(form.flat ? SLAB_TONES[Math.floor(roofDice * 211) % SLAB_TONES.length]! : ROOF_TONES[Math.floor(roofDice * ROOF_TONES.length) % ROOF_TONES.length]!);
      roofs.set([c.r, c.g, c.b, data[at + 9]!], n * 4);
      const tone = Math.floor(data[at + 8]! * WALL_TONES.length) % WALL_TONES.length;
      c.setHex(form.flat ? BLOCK_TONES[Math.floor(data[at + 8]! * 131) % BLOCK_TONES.length]! : WALL_TONES[tone]!);
      // Each house its own shade of its colour (lime washes, old and new, dust).
      c.multiplyScalar(0.86 + 0.2 * ((data[at + 8]! * 389) % 1));
      // (A second dice from the same number: its finer digits.)
      walls.set([c.r, c.g, c.b, !form.flat && tone < WHITEWASHED && (data[at + 8]! * 97) % 1 < 0.6 ? 1 : 0], n * 4);
    });
    geometry.setAttribute('aRoof', new THREE.InstancedBufferAttribute(roofs, 4));
    geometry.setAttribute('aWall', new THREE.InstancedBufferAttribute(walls, 4));
    mesh.name = `hill-houses-${kind}`;
    mesh.matrixAutoUpdate = false;
    mesh.computeBoundingSphere();
    meshes.push(mesh);
  }
  return meshes;
}

/** The lump every crown is built from: an icosahedron's 12 corners (on the unit sphere) and 20 faces. */
const PHI = (1 + Math.sqrt(5)) / 2;
const LUMP_CORNERS = [-1, PHI, 0, 1, PHI, 0, -1, -PHI, 0, 1, -PHI, 0, 0, -1, PHI, 0, 1, PHI, 0, -1, -PHI, 0, 1, -PHI, PHI, 0, -1, PHI, 0, 1, -PHI, 0, -1, -PHI, 0, 1].map(
  (v) => v / Math.hypot(1, PHI),
);
const LUMP_FACES = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1];

/** A lump of a crown: centre x, y, z, then its half-width and half-height, all in the tree's unit (radius 1 across, height 1). */
type Lump = readonly [number, number, number, number, number];

/**
 * A crown of a few overlapping lumps, each an icosahedron pushed in and out by noise: a ragged,
 * uneven outline against the sky rather than a ball or a cone. A broad crown stands on nothing (its
 * trunk is under a pixel): its lowest lump comes down to the ground. Normals point out from each lump,
 * tipped upward, so a crown is lit as one mass that is brighter on top.
 */
function crownGeometry(lumps: readonly Lump[], seed: number): THREE.BufferGeometry {
  const positions = new Float32Array(lumps.length * LUMP_CORNERS.length);
  const normals = new Float32Array(positions.length);
  const index: number[] = [];
  lumps.forEach(([cx, cy, cz, w, h], n) => {
    const at = n * LUMP_CORNERS.length;
    for (let i = 0; i < LUMP_CORNERS.length; i += 3) {
      const x = LUMP_CORNERS[i]!;
      const y = LUMP_CORNERS[i + 1]!;
      const z = LUMP_CORNERS[i + 2]!;
      const r = 1 + 0.35 * noise3(x * 2.1 + seed + n * 3.7, y * 2.1, z * 2.1);
      positions.set([cx + x * w * r, cy + y * h * r, cz + z * w * r], at + i);
      const ny = y + 0.35;
      const nl = Math.hypot(x, ny, z);
      normals.set([x / nl, ny / nl, z / nl], at + i);
    }
    for (const f of LUMP_FACES) index.push(at / 3 + f);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setIndex(index);
  return geometry;
}

/** Broad crowns (chestnut, schima, fodder trees): a main mass and a few smaller ones off its sides and top, each its own way lopsided. */
const BROAD_CROWNS: readonly (readonly Lump[])[] = [
  [[0, 0.5, 0, 0.66, 0.4], [0.45, 0.62, 0.15, 0.45, 0.32], [-0.42, 0.7, -0.2, 0.42, 0.28], [0.05, 0.85, 0.1, 0.34, 0.15]],
  [[0.1, 0.45, 0, 0.6, 0.36], [-0.5, 0.55, 0.1, 0.42, 0.3], [0.35, 0.74, -0.12, 0.45, 0.26], [-0.12, 0.84, 0.2, 0.3, 0.16]],
  [[0, 0.42, 0, 0.55, 0.32], [0.22, 0.64, 0.1, 0.48, 0.27], [-0.25, 0.76, -0.1, 0.38, 0.22], [0.05, 0.9, 0, 0.24, 0.1]],
];
/**
 * Hill pines (chir pine): tall, the crown in broad overlapping clumps over a short stem, rounding
 * off at the top; not a cone. The stem is drawn (about 0.7 m across, so a pixel or so far off):
 * without it the crown floats over the crest.
 */
const PINE_CROWNS: readonly (readonly Lump[])[] = [
  [[0, 0.2, 0, 0.1, 0.22], [0, 0.4, 0, 0.5, 0.18], [0.15, 0.56, 0.08, 0.56, 0.2], [-0.12, 0.71, -0.05, 0.48, 0.18], [0.05, 0.86, 0.03, 0.32, 0.14]],
  [[0, 0.2, 0, 0.1, 0.22], [0.05, 0.42, 0, 0.52, 0.19], [-0.16, 0.58, 0.05, 0.54, 0.19], [0.12, 0.72, -0.08, 0.45, 0.17], [-0.04, 0.87, 0.04, 0.3, 0.13]],
];

/** Late-autumn crowns, dark to light; a few turned (muted: a bright one stood out on a crest like a ball); pines darker and bluer, never turned. */
const CROWN_TONES = [0x1d2d12, 0x2b4019, 0x384d1d, 0x475823];
const TURNED = 0x564d26;
const PINE_TONES = [0x16261a, 0x22361d];

/** Every crown drawn, with the tones it takes and whether it may be turned. */
const CROWNS = [
  ...BROAD_CROWNS.map((lumps) => ({ lumps, tones: CROWN_TONES, turns: true })),
  ...PINE_CROWNS.map((lumps) => ({ lumps, tones: PINE_TONES, turns: false })),
];

const next = new THREE.Color();

function createTrees(data: Float32Array): THREE.InstancedMesh[] {
  // Each tree one of the crowns of its kind, picked by its index.
  const trees = CROWNS.map((): number[] => []);
  for (let i = 0; i < data.length / TREE_STRIDE; i++) {
    const pine = data[i * TREE_STRIDE + 6]! > 0.5;
    trees[pine ? BROAD_CROWNS.length + (i % PINE_CROWNS.length) : i % BROAD_CROWNS.length]!.push(i);
  }
  const tree = attribute('aTree', 'vec4');
  // Darker low in the crown, where it shades itself.
  const material = matt(tree.rgb.mul(positionGeometry.y.mul(0.6).add(0.55)), tree.a);
  const meshes: THREE.InstancedMesh[] = [];
  CROWNS.forEach(({ lumps, tones, turns }, shape) => {
    const mine = trees[shape]!;
    if (mine.length === 0) return;
    const geometry = crownGeometry(lumps, 11 + shape * 7.3);
    const tints = new Float32Array(mine.length * 4);
    const mesh = new THREE.InstancedMesh(geometry, material, mine.length);
    mine.forEach((i, n) => {
      const at = i * TREE_STRIDE;
      const tone = data[at + 5]!;
      t.set(data[at]!, data[at + 1]!, data[at + 2]!);
      s.set(data[at + 3]!, data[at + 4]!, data[at + 3]!);
      mesh.setMatrixAt(n, m.compose(t, q.setFromAxisAngle(UP, tone * 40), s));
      const along = ((tone * 7.3) % 1) * (tones.length - 1);
      const low = Math.floor(along);
      c.setHex(tones[low]!).lerp(next.setHex(tones[Math.min(low + 1, tones.length - 1)]!), along - low);
      if (turns && tone > 0.98) c.setHex(TURNED);
      tints.set([c.r, c.g, c.b, data[at + 7]!], n * 4);
    });
    geometry.setAttribute('aTree', new THREE.InstancedBufferAttribute(tints, 4));
    mesh.name = `hill-trees-${shape}`;
    mesh.matrixAutoUpdate = false;
    mesh.computeBoundingSphere();
    meshes.push(mesh);
  });
  return meshes;
}

export function createHillProps(hills: Hills): THREE.Object3D[] {
  return [...createHouses(hills.houses), ...createTrees(hills.trees)];
}
