/**
 * Turns a distance-primitive shape into a skinned mesh: surface nets, then per-vertex bone
 * weights from which primitives the vertex lies on (blended across joints, then smoothed over the
 * surface), and per-vertex region masks from the primitive tags. Pure; no three.js.
 */
import { createEvaluator, neighbours, primDistance, surfaceNets, type MeshData, type Shape } from './sdf';
import { BONE_COUNT, mirrorBone } from './skeleton';

export const TAG_COUNT = 3;

/**
 * Pushes each vertex out along its normal by `height(index, x, y, z)` (static cloth drape baked
 * into the geometry, so it costs nothing per pixel and shows on silhouettes), then rebuilds
 * smooth normals from the faces.
 */
export function displaceAlongNormals(part: MeshData, height: (v: number, x: number, y: number, z: number) => number): void {
  const p = part.positions;
  const nrm = part.normals;
  for (let v = 0; v < p.length / 3; v++) {
    const h = height(v, p[v * 3]!, p[v * 3 + 1]!, p[v * 3 + 2]!);
    for (let k = 0; k < 3; k++) p[v * 3 + k] = p[v * 3 + k]! + nrm[v * 3 + k]! * h;
  }
  nrm.fill(0);
  const idx = part.indices;
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t]! * 3, b = idx[t + 1]! * 3, c = idx[t + 2]! * 3;
    const ux = p[b]! - p[a]!, uy = p[b + 1]! - p[a + 1]!, uz = p[b + 2]! - p[a + 2]!;
    const wx = p[c]! - p[a]!, wy = p[c + 1]! - p[a + 1]!, wz = p[c + 2]! - p[a + 2]!;
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    for (const i of [a, b, c]) {
      nrm[i] = nrm[i]! + nx;
      nrm[i + 1] = nrm[i + 1]! + ny;
      nrm[i + 2] = nrm[i + 2]! + nz;
    }
  }
  for (let i = 0; i < nrm.length; i += 3) {
    const l = Math.hypot(nrm[i]!, nrm[i + 1]!, nrm[i + 2]!) || 1;
    for (let k = 0; k < 3; k++) nrm[i + k] = nrm[i + k]! / l;
  }
}

export interface PartMesh extends MeshData {
  /** 4 bone indices per vertex. */
  skinIndex: Uint16Array;
  /** 4 weights per vertex, summing to 1. */
  skinWeight: Float32Array;
  /** TAG_COUNT masks (0..1) per vertex. */
  tags: Float32Array;
  /** Vertex count of the right-hand copy when the mesh was mirrored (else all). */
  rightCount: number;
  /**
   * For shapes that ask (Shape.bake), two values per vertex: openness (1 = nothing stands over the
   * surface, 0 = deep in a crease) and thinness (1 = a ray into the body comes straight out of the
   * far side, as through a finger; 0 = thick flesh). Else null.
   */
  bake: Float32Array | null;
}

/** How far off the surface openness looks (m) and how much each distance counts. */
const OPEN_REACH: readonly (readonly [number, number])[] = [[0.003, 0.55], [0.01, 0.45]];
/** How deep thinness looks into the body, m. */
const THIN_DEPTH = 0.012;

function bakeSkin(shape: Shape, mesh: MeshData): Float32Array {
  const ev = createEvaluator(shape);
  const n = mesh.positions.length / 3;
  const out = new Float32Array(n * 2);
  for (let v = 0; v < n; v++) {
    const x = mesh.positions[v * 3]!, y = mesh.positions[v * 3 + 1]!, z = mesh.positions[v * 3 + 2]!;
    const nx = mesh.normals[v * 3]!, ny = mesh.normals[v * 3 + 1]!, nz = mesh.normals[v * 3 + 2]!;
    let open = 0;
    for (const [d, w] of OPEN_REACH) open += w * Math.min(Math.max(ev.evaluate(x + nx * d, y + ny * d, z + nz * d) / d, 0), 1);
    const far = ev.evaluate(x - nx * THIN_DEPTH, y - ny * THIN_DEPTH, z - nz * THIN_DEPTH);
    out[v * 2] = open;
    out[v * 2 + 1] = Math.min(Math.max(1 + far / (THIN_DEPTH * 0.6), 0), 1);
  }
  return out;
}

/**
 * A mesh and its mirror image in x appended to it (winding flipped): positions, normals, indices.
 * The first half is the input.
 */
export function withMirror(mesh: MeshData): MeshData {
  const n = mesh.positions.length / 3;
  const positions = new Float32Array(n * 6);
  const normals = new Float32Array(n * 6);
  positions.set(mesh.positions);
  normals.set(mesh.normals);
  for (let v = 0; v < n; v++) {
    positions[(n + v) * 3] = -mesh.positions[v * 3]!;
    positions[(n + v) * 3 + 1] = mesh.positions[v * 3 + 1]!;
    positions[(n + v) * 3 + 2] = mesh.positions[v * 3 + 2]!;
    normals[(n + v) * 3] = -mesh.normals[v * 3]!;
    normals[(n + v) * 3 + 1] = mesh.normals[v * 3 + 1]!;
    normals[(n + v) * 3 + 2] = mesh.normals[v * 3 + 2]!;
  }
  const indices = new Uint32Array(mesh.indices.length * 2);
  indices.set(mesh.indices);
  for (let t = 0; t < mesh.indices.length; t += 3) {
    // Mirroring flips the winding: swap two corners.
    indices[mesh.indices.length + t] = mesh.indices[t]! + n;
    indices[mesh.indices.length + t + 1] = mesh.indices[t + 2]! + n;
    indices[mesh.indices.length + t + 2] = mesh.indices[t + 1]! + n;
  }
  return { positions, normals, indices };
}

export function shapeBounds(shape: Shape, margin = 0.012): { min: { x: number; y: number; z: number }; max: { x: number; y: number; z: number } } {
  const min = { x: Infinity, y: Infinity, z: Infinity };
  const max = { x: -Infinity, y: -Infinity, z: -Infinity };
  for (const p of shape.prims) {
    if (p.subtract) continue;
    min.x = Math.min(min.x, p.bcx - p.brad - margin);
    min.y = Math.min(min.y, p.bcy - p.brad - margin);
    min.z = Math.min(min.z, p.bcz - p.brad - margin);
    max.x = Math.max(max.x, p.bcx + p.brad + margin);
    max.y = Math.max(max.y, p.bcy + p.brad + margin);
    max.z = Math.max(max.z, p.bcz + p.brad + margin);
  }
  if (shape.mirror) {
    const m = Math.max(Math.abs(min.x), Math.abs(max.x));
    min.x = -m;
    max.x = m;
  }
  return { min, max };
}

/**
 * `h` = cell size. With `mirrorCopy`, a mirrored copy (x -> -x, left bones) is appended: used
 * for the hands and shoes, which are modelled on the right only.
 */
export function buildPart(shape: Shape, h: number, mirrorCopy = false, smoothing = 3): PartMesh {
  const { min, max } = shapeBounds(shape);
  const mesh = surfaceNets(shape, min, max, h);
  const n = mesh.positions.length / 3;
  const weights = new Float32Array(n * BONE_COUNT);
  const tags = new Float32Array(n * TAG_COUNT);
  const d = new Float64Array(shape.prims.length);
  for (let v = 0; v < n; v++) {
    const x0 = mesh.positions[v * 3]!;
    const x = shape.mirror ? Math.abs(x0) : x0;
    const y = mesh.positions[v * 3 + 1]!;
    const z = mesh.positions[v * 3 + 2]!;
    let dmin = Infinity;
    shape.prims.forEach((p, i) => {
      if (p.subtract) return;
      d[i] = primDistance(p, x, y, z);
      if (d[i]! < dmin) dmin = d[i]!;
    });
    let sum = 0;
    shape.prims.forEach((p, i) => {
      if (p.subtract) return;
      const t = 1 - (d[i]! - dmin) / p.blend;
      if (t > 0) {
        const bone = shape.mirror && x0 < 0 ? mirrorBone(p.bone) : p.bone;
        weights[v * BONE_COUNT + bone]! += t * t;
        sum += t * t;
      }
      if (p.tag) {
        const width = p.tag === 1 ? 0.0011 : 0.0018;
        const m = Math.min(Math.max(1 - (d[i]! - dmin) / width, 0), 1);
        const o = v * TAG_COUNT + p.tag;
        tags[o] = Math.max(tags[o]!, m);
      }
    });
    for (let b = 0; b < BONE_COUNT; b++) weights[v * BONE_COUNT + b]! /= sum || 1;
  }
  // Smooth the weights over the surface so joints bend without kinks.
  if (smoothing > 0) {
    const near = neighbours(mesh.indices, n);
    const next = new Float32Array(weights.length);
    for (let it = 0; it < smoothing; it++) {
      for (let v = 0; v < n; v++) {
        const nb = near[v]!;
        for (let b = 0; b < BONE_COUNT; b++) {
          let s = 0;
          for (let j = 0; j < nb.length; j++) s += weights[nb[j]! * BONE_COUNT + b]!;
          const own = weights[v * BONE_COUNT + b]!;
          next[v * BONE_COUNT + b] = nb.length ? own * 0.5 + (s / nb.length) * 0.5 : own;
        }
      }
      weights.set(next);
    }
  }
  const total = mirrorCopy ? n * 2 : n;
  const skinIndex = new Uint16Array(total * 4);
  const skinWeight = new Float32Array(total * 4);
  const order = new Int32Array(BONE_COUNT);
  for (let v = 0; v < n; v++) {
    for (let b = 0; b < BONE_COUNT; b++) order[b] = b;
    const w = weights.subarray(v * BONE_COUNT, v * BONE_COUNT + BONE_COUNT);
    order.sort((a, b) => w[b]! - w[a]!);
    let s = 0;
    for (let j = 0; j < 4; j++) s += w[order[j]!]!;
    for (let j = 0; j < 4; j++) {
      skinIndex[v * 4 + j] = order[j]!;
      skinWeight[v * 4 + j] = w[order[j]!]! / (s || 1);
    }
  }
  const baked = shape.bake ? bakeSkin(shape, mesh) : null;
  if (!mirrorCopy) return { ...mesh, skinIndex, skinWeight, tags, rightCount: n, bake: baked };

  const allTags = new Float32Array(total * TAG_COUNT);
  allTags.set(tags);
  allTags.set(tags, n * TAG_COUNT);
  for (let v = 0; v < n; v++) {
    for (let j = 0; j < 4; j++) {
      skinIndex[(n + v) * 4 + j] = mirrorBone(skinIndex[v * 4 + j]!);
      skinWeight[(n + v) * 4 + j] = skinWeight[v * 4 + j]!;
    }
  }
  let bake: Float32Array | null = null;
  if (baked) {
    bake = new Float32Array(total * 2);
    bake.set(baked);
    bake.set(baked, n * 2);
  }
  return { ...withMirror(mesh), skinIndex, skinWeight, tags: allTags, rightCount: n, bake };
}

/** CPU linear-blend skinning of one vertex, for tests and contact checks. */
export function skinVertex(
  mesh: PartMesh,
  v: number,
  matrices: Float32Array,
  out: { x: number; y: number; z: number },
): { x: number; y: number; z: number } {
  const x = mesh.positions[v * 3]!, y = mesh.positions[v * 3 + 1]!, z = mesh.positions[v * 3 + 2]!;
  out.x = 0; out.y = 0; out.z = 0;
  for (let j = 0; j < 4; j++) {
    const w = mesh.skinWeight[v * 4 + j]!;
    if (!w) continue;
    const m = mesh.skinIndex[v * 4 + j]! * 16;
    out.x += w * (matrices[m]! * x + matrices[m + 4]! * y + matrices[m + 8]! * z + matrices[m + 12]!);
    out.y += w * (matrices[m + 1]! * x + matrices[m + 5]! * y + matrices[m + 9]! * z + matrices[m + 13]!);
    out.z += w * (matrices[m + 2]! * x + matrices[m + 6]! * y + matrices[m + 10]! * z + matrices[m + 14]!);
  }
  return out;
}
