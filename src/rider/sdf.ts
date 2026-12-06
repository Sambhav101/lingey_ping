/**
 * Signed-distance modelling and a narrow-band surface-nets mesher, so the body is one seamless
 * organic surface instead of tubes meeting at joints. Pure; no three.js.
 *
 * A shape is a list of primitives. Union primitives are smooth-unioned inside their group (radius
 * `k`), groups are smooth-unioned with each other (radius `groupK[group]`, small, so fingers stay
 * separate fingers with a crease between them), then subtract primitives carve (radius `k`).
 * With `mirror`, x is replaced by |x|: model the right side and the centre only.
 */

export const enum Kind {
  RoundCone = 0,
  Ellipsoid = 1,
  Box = 2,
  /** Any distance function of the point in the primitive's own frame (headField.ts). */
  Field = 3,
}

export interface Prim {
  kind: Kind;
  subtract: boolean;
  /** Round cone: a, b, r1, r2. */
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  r1: number;
  r2: number;
  /** Ellipsoid / box: centre, world->local rotation rows, radii (or half extents), box rounding. */
  cx: number;
  cy: number;
  cz: number;
  m: Float64Array;
  sx: number;
  sy: number;
  sz: number;
  round: number;
  k: number;
  group: number;
  /** Skinning bone (right-side index when mirrored). */
  bone: number;
  /** Surface region tag, read by materials (see TAG in hand.ts). */
  tag: number;
  /** Skin-weight blend width at joints, metres. */
  blend: number;
  /** Kind.Field: the distance at a point in the primitive's frame. */
  fn: ((x: number, y: number, z: number) => number) | null;
  /** Bounding sphere. */
  bcx: number;
  bcy: number;
  bcz: number;
  brad: number;
}

export interface PrimOptions {
  k?: number;
  group?: number;
  bone: number;
  tag?: number;
  blend?: number;
  subtract?: boolean;
}

export interface P3 {
  x: number;
  y: number;
  z: number;
}

function base(kind: Kind, o: PrimOptions): Prim {
  return {
    kind,
    subtract: o.subtract ?? false,
    ax: 0, ay: 0, az: 0, bx: 0, by: 0, bz: 0, r1: 0, r2: 0,
    cx: 0, cy: 0, cz: 0, m: new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
    sx: 0, sy: 0, sz: 0, round: 0,
    k: o.k ?? 0.01,
    group: o.group ?? 0,
    bone: o.bone,
    tag: o.tag ?? 0,
    blend: o.blend ?? 0.04,
    fn: null,
    bcx: 0, bcy: 0, bcz: 0, brad: 0,
  };
}

export function roundCone(a: P3, b: P3, r1: number, r2: number, o: PrimOptions): Prim {
  const p = base(Kind.RoundCone, o);
  p.ax = a.x; p.ay = a.y; p.az = a.z;
  p.bx = b.x; p.by = b.y; p.bz = b.z;
  p.r1 = r1; p.r2 = r2;
  p.bcx = (a.x + b.x) / 2; p.bcy = (a.y + b.y) / 2; p.bcz = (a.z + b.z) / 2;
  p.brad = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) / 2 + Math.max(r1, r2);
  return p;
}

/** `axes` are the local x, y, z directions in the world (orthonormal). */
export function ellipsoid(c: P3, axes: [P3, P3, P3], radii: P3, o: PrimOptions): Prim {
  const p = base(Kind.Ellipsoid, o);
  setFrame(p, c, axes);
  p.sx = radii.x; p.sy = radii.y; p.sz = radii.z;
  p.brad = Math.max(radii.x, radii.y, radii.z);
  return p;
}

export function box(c: P3, axes: [P3, P3, P3], half: P3, round: number, o: PrimOptions): Prim {
  const p = base(Kind.Box, o);
  setFrame(p, c, axes);
  p.sx = half.x; p.sy = half.y; p.sz = half.z; p.round = round;
  p.brad = Math.hypot(half.x, half.y, half.z);
  return p;
}

/**
 * A distance function given in its own frame (origin c, axes), bounded by the sphere `bound`
 * (centre in the world, radius): it must be a distance (or under one) near its surface.
 */
export function fieldPrim(c: P3, axes: [P3, P3, P3], fn: (x: number, y: number, z: number) => number, bound: { c: P3; r: number }, o: PrimOptions): Prim {
  const p = base(Kind.Field, o);
  setFrame(p, c, axes);
  p.fn = fn;
  p.bcx = bound.c.x; p.bcy = bound.c.y; p.bcz = bound.c.z;
  p.brad = bound.r;
  return p;
}

function setFrame(p: Prim, c: P3, axes: [P3, P3, P3]): void {
  p.cx = c.x; p.cy = c.y; p.cz = c.z;
  p.bcx = c.x; p.bcy = c.y; p.bcz = c.z;
  for (let r = 0; r < 3; r++) {
    p.m[r * 3] = axes[r]!.x;
    p.m[r * 3 + 1] = axes[r]!.y;
    p.m[r * 3 + 2] = axes[r]!.z;
  }
}

export function primDistance(p: Prim, x: number, y: number, z: number): number {
  if (p.kind === Kind.RoundCone) {
    // Exact round cone (Inigo Quilez).
    const bax = p.bx - p.ax, bay = p.by - p.ay, baz = p.bz - p.az;
    const l2 = bax * bax + bay * bay + baz * baz;
    if (l2 < 1e-12) return Math.hypot(x - p.ax, y - p.ay, z - p.az) - Math.max(p.r1, p.r2);
    const rr = p.r1 - p.r2;
    const a2 = l2 - rr * rr;
    const il2 = 1 / l2;
    const pax = x - p.ax, pay = y - p.ay, paz = z - p.az;
    const yy = pax * bax + pay * bay + paz * baz;
    const zz = yy - l2;
    const qx = pax * l2 - bax * yy, qy = pay * l2 - bay * yy, qz = paz * l2 - baz * yy;
    const x2 = qx * qx + qy * qy + qz * qz;
    const y2 = yy * yy * l2;
    const z2 = zz * zz * l2;
    const k = Math.sign(rr) * rr * rr * x2;
    if (Math.sign(zz) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - p.r2;
    if (Math.sign(yy) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - p.r1;
    return (Math.sqrt(x2 * a2 * il2) + yy * rr) * il2 - p.r1;
  }
  const dx = x - p.cx, dy = y - p.cy, dz = z - p.cz;
  const m = p.m;
  const lx = m[0]! * dx + m[1]! * dy + m[2]! * dz;
  const ly = m[3]! * dx + m[4]! * dy + m[5]! * dz;
  const lz = m[6]! * dx + m[7]! * dy + m[8]! * dz;
  if (p.kind === Kind.Field) return p.fn!(lx, ly, lz);
  if (p.kind === Kind.Ellipsoid) {
    const k0 = Math.hypot(lx / p.sx, ly / p.sy, lz / p.sz);
    const k1 = Math.hypot(lx / (p.sx * p.sx), ly / (p.sy * p.sy), lz / (p.sz * p.sz));
    if (k1 < 1e-12) return -Math.min(p.sx, p.sy, p.sz);
    return (k0 * (k0 - 1)) / k1;
  }
  const qx = Math.abs(lx) - p.sx + p.round;
  const qy = Math.abs(ly) - p.sy + p.round;
  const qz = Math.abs(lz) - p.sz + p.round;
  const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  return outside + Math.min(Math.max(qx, qy, qz), 0) - p.round;
}

export function smin(a: number, b: number, k: number): number {
  if (k <= 0) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

export function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

export interface Shape {
  prims: Prim[];
  /** Smooth-union radius between groups, by group id (missing = 0.002). */
  groupK: number[];
  mirror: boolean;
  /** Bake openness and thinness per vertex from the distance field (build.ts, PartMesh.bake). */
  bake?: boolean;
}

const BIG = 1e9;

/**
 * The way out of a distance field at a point (into `n`, unit), from four samples `e` m off it at a
 * tetrahedron's corners; returns their mean, the distance there.
 */
export function probeField(distance: (x: number, y: number, z: number) => number, x: number, y: number, z: number, e: number, n: { x: number; y: number; z: number }): number {
  const a = distance(x + e, y - e, z - e), b = distance(x - e, y - e, z + e);
  const c = distance(x - e, y + e, z - e), d = distance(x + e, y + e, z + e);
  n.x = a - b - c + d;
  n.y = -a - b + c + d;
  n.z = -a + b - c + d;
  const l = Math.hypot(n.x, n.y, n.z) || 1;
  n.x /= l;
  n.y /= l;
  n.z /= l;
  return (a + b + c + d) / 4;
}

/** Evaluates the shape using only the primitives listed in `active` (all when null). */
export function createEvaluator(shape: Shape): {
  evaluate(x: number, y: number, z: number, active?: Int32Array | null, count?: number): number;
} {
  const groups = Math.max(...shape.prims.map((p) => p.group)) + 1;
  const value = new Float64Array(groups);
  const stamp = new Int32Array(groups);
  const touched = new Int32Array(groups);
  let tick = 0;
  const prims = shape.prims;
  const all = Int32Array.from(prims.keys());
  return {
    evaluate(x0, y, z, active = null, count = -1) {
      const x = shape.mirror ? Math.abs(x0) : x0;
      const list = active ?? all;
      const n = count < 0 ? list.length : count;
      tick++;
      let nt = 0;
      for (let j = 0; j < n; j++) {
        const p = prims[list[j]!]!;
        if (p.subtract) continue;
        const d = primDistance(p, x, y, z);
        const g = p.group;
        if (stamp[g] !== tick) {
          stamp[g] = tick;
          value[g] = d;
          touched[nt++] = g;
        } else value[g] = smin(value[g]!, d, p.k);
      }
      let d = BIG;
      for (let j = 0; j < nt; j++) {
        const g = touched[j]!;
        d = d === BIG ? value[g]! : smin(d, value[g]!, shape.groupK[g] ?? 0.002);
      }
      for (let j = 0; j < n; j++) {
        const p = prims[list[j]!]!;
        if (!p.subtract) continue;
        d = smax(d, -primDistance(p, x, y, z), p.k);
      }
      return d;
    },
  };
}

export interface MeshData {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
}

/**
 * Narrow-band surface nets over the box [min, max] with cell size h. Blocks of 8³ cells whose
 * centre lies far from the surface are skipped, and inside a block only primitives that can
 * matter there are evaluated, so a fine grid stays affordable. Vertices are then projected onto
 * the exact surface and given gradient normals. Faces wind counter-clockwise seen from outside.
 */
export function surfaceNets(shape: Shape, min: P3, max: P3, h: number): MeshData {
  const ev = createEvaluator(shape);
  const prims = shape.prims;
  const nx = Math.ceil((max.x - min.x) / h) + 1;
  const ny = Math.ceil((max.y - min.y) / h) + 1;
  const nz = Math.ceil((max.z - min.z) / h) + 1;
  const B = 8;
  const bx = Math.ceil((nx - 1) / B);
  const by = Math.ceil((ny - 1) / B);
  const bz = Math.ceil((nz - 1) / B);
  const samples = new Float32Array(nx * ny * nz).fill(Number.NaN);
  const sIndex = (i: number, j: number, k: number): number => (k * ny + j) * nx + i;
  const R = (B * h * Math.sqrt(3)) / 2;
  const centreD = new Float64Array(prims.length);
  const active = new Int32Array(prims.length);
  const blockValue = new Float64Array(bx * by * bz);
  const blockActive = new Uint8Array(bx * by * bz);

  const activeAt = (cx: number, cy: number, cz: number): number => {
    const qx = shape.mirror ? Math.abs(cx) : cx;
    let dminU = BIG;
    for (let p = 0; p < prims.length; p++) {
      const d = primDistance(prims[p]!, qx, cy, cz);
      centreD[p] = d;
      if (!prims[p]!.subtract && d < dminU) dminU = d;
    }
    let n = 0;
    for (let p = 0; p < prims.length; p++) {
      const pr = prims[p]!;
      const reach = pr.subtract ? pr.k + 0.03 : dminU + 2.5 * R + pr.k + (shape.groupK[pr.group] ?? 0.002) + 1e-4;
      if (centreD[p]! - R <= reach) active[n++] = p;
    }
    return n;
  };
  const sampleBlock = (ib: number, jb: number, kb: number): void => {
    blockActive[(kb * by + jb) * bx + ib] = 1;
    const n = activeAt(min.x + (ib * B + B / 2) * h, min.y + (jb * B + B / 2) * h, min.z + (kb * B + B / 2) * h);
    for (let k = kb * B; k <= Math.min(kb * B + B, nz - 1); k++) {
      for (let j = jb * B; j <= Math.min(jb * B + B, ny - 1); j++) {
        for (let i = ib * B; i <= Math.min(ib * B + B, nx - 1); i++) {
          const s = sIndex(i, j, k);
          if (Number.isNaN(samples[s]!)) samples[s] = ev.evaluate(min.x + i * h, min.y + j * h, min.z + k * h, active, n);
        }
      }
    }
  };
  /** Whether a block's samples taken so far (on faces it shares with sampled blocks) disagree with its assumed side. */
  const crossed = (ib: number, jb: number, kb: number, inside: boolean): boolean => {
    for (let k = kb * B; k <= Math.min(kb * B + B, nz - 1); k++) {
      for (let j = jb * B; j <= Math.min(jb * B + B, ny - 1); j++) {
        for (let i = ib * B; i <= Math.min(ib * B + B, nx - 1); i++) {
          const v = samples[sIndex(i, j, k)]!;
          if (!Number.isNaN(v) && v < 0 !== inside) return true;
        }
      }
    }
    return false;
  };

  for (let kb = 0; kb < bz; kb++) {
    for (let jb = 0; jb < by; jb++) {
      for (let ib = 0; ib < bx; ib++) {
        const cx = min.x + (ib * B + B / 2) * h;
        const cy = min.y + (jb * B + B / 2) * h;
        const cz = min.z + (kb * B + B / 2) * h;
        const b = (kb * by + jb) * bx + ib;
        const full = ev.evaluate(cx, cy, cz);
        blockValue[b] = full;
        if (Math.abs(full) > R * 1.5 + 1e-4) continue;
        sampleBlock(ib, jb, kb);
      }
    }
  }
  // The field is not a true distance (ellipsoids, smooth blends overestimate it), so a block
  // judged clear of the surface by its centre can still hold some of it. Where a sampled neighbour
  // shows the surface entering a skipped block, sample that block too (and so on): a skipped block
  // makes no vertices, and the quads that need them were dropped, leaving slits in the mesh.
  for (let grown = true; grown; ) {
    grown = false;
    for (let kb = 0; kb < bz; kb++) {
      for (let jb = 0; jb < by; jb++) {
        for (let ib = 0; ib < bx; ib++) {
          const b = (kb * by + jb) * bx + ib;
          if (blockActive[b] || !crossed(ib, jb, kb, blockValue[b]! <= 0)) continue;
          sampleBlock(ib, jb, kb);
          grown = true;
        }
      }
    }
  }
  // Skipped blocks have no surface inside, so their centre's sign holds everywhere in them.
  for (let kb = 0; kb < bz; kb++) {
    for (let jb = 0; jb < by; jb++) {
      for (let ib = 0; ib < bx; ib++) {
        const b = (kb * by + jb) * bx + ib;
        if (blockActive[b]) continue;
        const v = blockValue[b]! > 0 ? R : -R;
        for (let k = kb * B; k <= Math.min(kb * B + B, nz - 1); k++) {
          for (let j = jb * B; j <= Math.min(jb * B + B, ny - 1); j++) {
            for (let i = ib * B; i <= Math.min(ib * B + B, nx - 1); i++) {
              const s = sIndex(i, j, k);
              if (Number.isNaN(samples[s]!)) samples[s] = v;
            }
          }
        }
      }
    }
  }

  const cx = nx - 1, cy = ny - 1, cz = nz - 1;
  const cellVertex = new Int32Array(cx * cy * cz).fill(-1);
  const cIndex = (i: number, j: number, k: number): number => (k * cy + j) * cx + i;
  const verts: number[] = [];
  const corner = new Float64Array(8);
  const EDGES = [
    [0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7],
  ] as const;
  const cellList: number[] = [];
  const norms: number[] = [];
  const e = h * 0.25;
  for (let kb = 0; kb < bz; kb++) {
    for (let jb = 0; jb < by; jb++) {
      for (let ib = 0; ib < bx; ib++) {
        if (!blockActive[(kb * by + jb) * bx + ib]) continue;
        const na = activeAt(min.x + (ib * B + B / 2) * h, min.y + (jb * B + B / 2) * h, min.z + (kb * B + B / 2) * h);
        for (let k = kb * B; k < Math.min(kb * B + B, cz); k++) {
          for (let j = jb * B; j < Math.min(jb * B + B, cy); j++) {
            for (let i = ib * B; i < Math.min(ib * B + B, cx); i++) {
              let inside = 0;
              for (let c = 0; c < 8; c++) {
                const v = samples[sIndex(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))]!;
                corner[c] = v;
                if (v < 0) inside++;
              }
              if (inside === 0 || inside === 8) continue;
              let sx = 0, sy = 0, sz = 0, count = 0;
              for (const [a, b] of EDGES) {
                const va = corner[a]!, vb = corner[b]!;
                if (va < 0 === vb < 0) continue;
                const t = va / (va - vb);
                sx += (a & 1) + (((b & 1) - (a & 1)) * t);
                sy += ((a >> 1) & 1) + ((((b >> 1) & 1) - ((a >> 1) & 1)) * t);
                sz += ((a >> 2) & 1) + ((((b >> 2) & 1) - ((a >> 2) & 1)) * t);
                count++;
              }
              cellVertex[cIndex(i, j, k)] = verts.length / 3;
              // Project onto the surface (two Newton steps) and take the gradient normal.
              let x = min.x + (i + sx / count) * h, y = min.y + (j + sy / count) * h, z = min.z + (k + sz / count) * h;
              let gx = 0, gy = 0, gz = 0;
              for (let it = 0; it < 3; it++) {
                const d = ev.evaluate(x, y, z, active, na);
                gx = ev.evaluate(x + e, y, z, active, na) - d;
                gy = ev.evaluate(x, y + e, z, active, na) - d;
                gz = ev.evaluate(x, y, z + e, active, na) - d;
                const gl = Math.hypot(gx, gy, gz) || 1;
                gx /= gl; gy /= gl; gz /= gl;
                if (it === 2) break;
                const step = Math.max(Math.min(d, h * 0.5), -h * 0.5);
                x -= gx * step; y -= gy * step; z -= gz * step;
              }
              verts.push(x, y, z);
              norms.push(gx, gy, gz);
              cellList.push(i, j, k);
            }
          }
        }
      }
    }
  }

  const tris: number[] = [];
  const quad = (a: number, b: number, c: number, d: number, flip: boolean): void => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) [b, d] = [d, b];
    const dist = (u: number, v: number): number =>
      Math.hypot(verts[u * 3]! - verts[v * 3]!, verts[u * 3 + 1]! - verts[v * 3 + 1]!, verts[u * 3 + 2]! - verts[v * 3 + 2]!);
    if (dist(a, c) <= dist(b, d)) tris.push(a, b, c, a, c, d);
    else tris.push(a, b, d, b, c, d);
  };
  for (let n = 0; n < cellList.length; n += 3) {
    const i = cellList[n]!, j = cellList[n + 1]!, k = cellList[n + 2]!;
    const s0 = samples[sIndex(i, j, k)]! < 0;
    if (j > 0 && k > 0 && s0 !== samples[sIndex(i + 1, j, k)]! < 0) {
      quad(cellVertex[cIndex(i, j - 1, k - 1)]!, cellVertex[cIndex(i, j, k - 1)]!, cellVertex[cIndex(i, j, k)]!, cellVertex[cIndex(i, j - 1, k)]!, !s0);
    }
    if (i > 0 && k > 0 && s0 !== samples[sIndex(i, j + 1, k)]! < 0) {
      quad(cellVertex[cIndex(i - 1, j, k - 1)]!, cellVertex[cIndex(i - 1, j, k)]!, cellVertex[cIndex(i, j, k)]!, cellVertex[cIndex(i, j, k - 1)]!, !s0);
    }
    if (i > 0 && j > 0 && s0 !== samples[sIndex(i, j, k + 1)]! < 0) {
      quad(cellVertex[cIndex(i - 1, j - 1, k)]!, cellVertex[cIndex(i, j - 1, k)]!, cellVertex[cIndex(i, j, k)]!, cellVertex[cIndex(i - 1, j, k)]!, !s0);
    }
  }

  const positions = new Float32Array(verts);
  const normals = new Float32Array(norms);
  return { positions, normals, indices: new Uint32Array(tris) };
}

/** Per-vertex neighbours (from the triangles), for smoothing weights. */
export function neighbours(indices: Uint32Array, vertexCount: number): Int32Array[] {
  const sets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]!, b = indices[t + 1]!, c = indices[t + 2]!;
    sets[a]!.add(b).add(c);
    sets[b]!.add(a).add(c);
    sets[c]!.add(a).add(b);
  }
  return sets.map((s) => Int32Array.from(s));
}
