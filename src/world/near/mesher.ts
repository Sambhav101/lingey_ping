/**
 * Builds a mesh of loose triangles piece by piece: flat quads, boxes, beams (a box along any line),
 * tubes, lathed pots and tessellated patches, each vertex carrying a colour with its material kind
 * (`color`: r, g, b, kind) and a surface coordinate (`aSurf`: u and v in metres, a seed, sunlight).
 * Every point goes through `warp` before it is placed, so a whole building can lean, bulge and sag
 * as one thing (no wall of it stays a perfect plane), and normals are taken from the warped shape.
 * No materials here: houseMaterial.ts reads what this writes.
 */
import * as THREE from 'three/webgpu';

export type V3 = readonly [number, number, number];
export type RGB = readonly [number, number, number];

const minus = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const plus = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: V3, fallback: V3 = [0, 1, 0]): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l < 1e-9 ? fallback : [a[0] / l, a[1] / l, a[2] / l];
};
export const lerp3 = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

interface Corner {
  /** Warped position, before placing. */
  p: V3;
  n: V3;
  u: number;
  v: number;
  lit: number;
  rgb: RGB;
}

export interface PieceOptions {
  /** Sunlight the piece stands in (aSurf.w): above 0 lit, below 0 in a cast shadow. */
  lit?: number;
  /** Where the piece's u starts, m (otherwise each piece gets its own, so no two grains match). */
  u0?: number;
}

export class Mesher {
  private position: Float32Array = new Float32Array(3 * 8192);
  private normal: Float32Array = new Float32Array(3 * 8192);
  private color: Float32Array = new Float32Array(4 * 8192);
  private surf: Float32Array = new Float32Array(4 * 8192);
  private count = 0;
  private pieces = 0;
  private cos = 1;
  private sin = 0;
  private origin: V3 = [0, 0, 0];
  /** Carried by every vertex made from now on (aSurf.z). */
  seed = 0;
  /** Bends a point of the piece being built (a building's lean, bulge and sag). */
  warp: (x: number, y: number, z: number) => V3 = (x, y, z) => [x, y, z];

  /** Everything built from now on is turned by `yaw` about the vertical and moved to (x, y, z). */
  place(yaw: number, x: number, y: number, z: number): void {
    this.cos = Math.cos(yaw);
    this.sin = Math.sin(yaw);
    this.origin = [x, y, z];
  }

  private grow(): void {
    const bigger = (a: Float32Array): Float32Array => {
      const b = new Float32Array(a.length * 2);
      b.set(a);
      return b;
    };
    this.position = bigger(this.position);
    this.normal = bigger(this.normal);
    this.color = bigger(this.color);
    this.surf = bigger(this.surf);
  }

  private corner(local: V3, n: V3, u: number, v: number, lit: number, rgb: RGB): Corner {
    return { p: this.warp(local[0], local[1], local[2]), n, u, v, lit, rgb };
  }

  /** One triangle, wound so that its front is the side its normals point to. */
  private emit(a: Corner, b: Corner, c: Corner, kind: number): void {
    const face = cross(minus(b.p, a.p), minus(c.p, a.p));
    const order = dot(face, [a.n[0] + b.n[0] + c.n[0], a.n[1] + b.n[1] + c.n[1], a.n[2] + b.n[2] + c.n[2]]) < 0 ? [a, c, b] : [a, b, c];
    if (this.count + 3 > this.position.length / 3) this.grow();
    for (const k of order) {
      const i = this.count++;
      this.position[i * 3] = this.origin[0] + this.cos * k.p[0] + this.sin * k.p[2];
      this.position[i * 3 + 1] = this.origin[1] + k.p[1];
      this.position[i * 3 + 2] = this.origin[2] - this.sin * k.p[0] + this.cos * k.p[2];
      this.normal[i * 3] = this.cos * k.n[0] + this.sin * k.n[2];
      this.normal[i * 3 + 1] = k.n[1];
      this.normal[i * 3 + 2] = -this.sin * k.n[0] + this.cos * k.n[2];
      this.color[i * 4] = k.rgb[0];
      this.color[i * 4 + 1] = k.rgb[1];
      this.color[i * 4 + 2] = k.rgb[2];
      this.color[i * 4 + 3] = kind;
      this.surf[i * 4] = k.u;
      this.surf[i * 4 + 1] = k.v;
      this.surf[i * 4 + 2] = this.seed;
      this.surf[i * 4 + 3] = k.lit;
    }
  }

  /**
   * A flat four-cornered face a, b, c, d (in order round it), facing `out` if given. `uv` is
   * [u at a and d, v at a and b, u at b and c, v at c and d].
   */
  quad(a: V3, b: V3, c: V3, d: V3, rgb: RGB, kind: number, uv: readonly [number, number, number, number], lit = 1, out?: V3): void {
    const A = this.corner(a, [0, 1, 0], uv[0], uv[1], lit, rgb);
    const B = this.corner(b, [0, 1, 0], uv[2], uv[1], lit, rgb);
    const C = this.corner(c, [0, 1, 0], uv[2], uv[3], lit, rgb);
    const D = this.corner(d, [0, 1, 0], uv[0], uv[3], lit, rgb);
    let n = unit(cross(minus(B.p, A.p), minus(D.p, A.p)), out ?? [0, 1, 0]);
    if (out && dot(n, out) < 0) n = [-n[0], -n[1], -n[2]];
    A.n = B.n = C.n = D.n = n;
    this.emit(A, B, C, kind);
    this.emit(A, C, D, kind);
  }

  /**
   * A curved or bending surface: `at(s, t)` over the unit square, cut into nu by nv cells, with
   * smooth normals taken from the warped shape and pointing the way `out` does (one direction, or
   * one for each point of a surface that goes round). `lit` and `tone` (a multiplier on the
   * colour, for shade worked out per vertex) may vary over it.
   */
  patch(
    nu: number,
    nv: number,
    at: (s: number, t: number) => V3,
    uv: (s: number, t: number) => readonly [number, number],
    rgb: RGB,
    kind: number,
    out: V3 | ((s: number, t: number) => V3),
    lit: number | ((s: number, t: number) => number) = 1,
    tone?: (s: number, t: number) => number,
  ): void {
    const cols = nu + 1;
    const grid: Corner[] = [];
    for (let j = 0; j <= nv; j++) {
      for (let i = 0; i <= nu; i++) {
        const s = i / nu;
        const t = j / nv;
        const [u, v] = uv(s, t);
        const k = tone ? tone(s, t) : 1;
        const hint = typeof out === 'function' ? out(s, t) : out;
        grid.push(this.corner(at(s, t), hint, u, v, typeof lit === 'number' ? lit : lit(s, t), k === 1 ? rgb : [rgb[0] * k, rgb[1] * k, rgb[2] * k]));
      }
    }
    const normals: V3[] = [];
    for (let j = 0; j <= nv; j++) {
      for (let i = 0; i <= nu; i++) {
        const du = minus(grid[j * cols + Math.min(i + 1, nu)]!.p, grid[j * cols + Math.max(i - 1, 0)]!.p);
        const dv = minus(grid[Math.min(j + 1, nv) * cols + i]!.p, grid[Math.max(j - 1, 0) * cols + i]!.p);
        const hint = grid[j * cols + i]!.n;
        let n = unit(cross(du, dv), hint);
        if (dot(n, hint) < 0) n = [-n[0], -n[1], -n[2]];
        normals.push(n);
      }
    }
    grid.forEach((corner, i) => (corner.n = normals[i]!));
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = grid[j * cols + i]!;
        const b = grid[j * cols + i + 1]!;
        const c = grid[(j + 1) * cols + i + 1]!;
        const d = grid[(j + 1) * cols + i]!;
        this.emit(a, b, c, kind);
        this.emit(a, c, d, kind);
      }
    }
  }

  /** Six faces from eight corners: p[0..3] round one end, p[4..7] round the other; u runs from one end to the other. */
  private hull(p: readonly V3[], length: number, w: number, h: number, rgb: RGB, kind: number, options: PieceOptions, endKind = kind, endRgb = rgb): void {
    const lit = options.lit ?? 1;
    const u0 = options.u0 ?? (this.pieces++ * 0.7319) % 5.3;
    const centre = lerp3(lerp3(p[0]!, p[2]!, 0.5), lerp3(p[4]!, p[6]!, 0.5), 0.5);
    let v0 = u0 * 0.37;
    for (let k = 0; k < 4; k++) {
      const a = p[k]!;
      const b = p[(k + 1) % 4]!;
      const c = p[4 + ((k + 1) % 4)]!;
      const d = p[4 + k]!;
      const across = k % 2 === 0 ? w : h;
      const mid = lerp3(lerp3(a, b, 0.5), lerp3(c, d, 0.5), 0.5);
      this.quad(a, d, c, b, rgb, kind, [u0, v0, u0 + length, v0 + across], lit, unit(minus(mid, centre)));
      v0 += across;
    }
    this.quad(p[0]!, p[1]!, p[2]!, p[3]!, endRgb, endKind, [-w / 2, -h / 2, w / 2, h / 2], lit, unit(minus(lerp3(p[0]!, p[2]!, 0.5), centre)));
    this.quad(p[4]!, p[5]!, p[6]!, p[7]!, endRgb, endKind, [-w / 2, -h / 2, w / 2, h / 2], lit, unit(minus(lerp3(p[4]!, p[6]!, 0.5), centre)));
  }

  /**
   * A squared timber (or any stick) from a to b, `w` wide and `h` deep: w lies across `up` and the
   * stick, h along `up` as nearly as the stick allows. u runs along it, so grain follows it.
   */
  beam(a: V3, b: V3, w: number, h: number, rgb: RGB, kind: number, options: PieceOptions & { up?: V3 } = {}): void {
    const axis = unit(minus(b, a));
    let up = options.up ?? [0, 1, 0];
    if (Math.abs(dot(axis, up)) > 0.95) up = Math.abs(axis[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
    const side = unit(cross(up, axis));
    const top = cross(axis, side);
    const ring = (o: V3): V3[] => [
      plus(plus(o, side, -w / 2), top, -h / 2),
      plus(plus(o, side, w / 2), top, -h / 2),
      plus(plus(o, side, w / 2), top, h / 2),
      plus(plus(o, side, -w / 2), top, h / 2),
    ];
    this.hull([...ring(a), ...ring(b)], Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), w, h, rgb, kind, options);
  }

  /** A block standing on y0, centred on (cx, cz), turned by `yaw`: masonry (u runs round it, v is height). */
  box(cx: number, y0: number, cz: number, w: number, h: number, d: number, rgb: RGB, kind: number, options: PieceOptions & { yaw?: number } = {}): void {
    const c = Math.cos(options.yaw ?? 0);
    const s = Math.sin(options.yaw ?? 0);
    const lit = options.lit ?? 1;
    const u0 = options.u0 ?? (this.pieces++ * 0.7319) % 5.3;
    const at = (x: number, y: number, z: number): V3 => [cx + c * x + s * z, y0 + y, cz - s * x + c * z];
    const x = w / 2;
    const z = d / 2;
    const foot = [at(-x, 0, z), at(x, 0, z), at(x, 0, -z), at(-x, 0, -z)];
    const head = [at(-x, h, z), at(x, h, z), at(x, h, -z), at(-x, h, -z)];
    const centre = at(0, h / 2, 0);
    let u = u0;
    for (let k = 0; k < 4; k++) {
      const run = k % 2 === 0 ? w : d;
      const a = foot[k]!;
      const b = foot[(k + 1) % 4]!;
      this.quad(a, b, head[(k + 1) % 4]!, head[k]!, rgb, kind, [u, y0, u + run, y0 + h], lit, unit(minus(lerp3(a, b, 0.5), [centre[0], a[1], centre[2]])));
      u += run;
    }
    this.quad(head[0]!, head[1]!, head[2]!, head[3]!, rgb, kind, [u0, u0, u0 + w, u0 + d], lit, [0, 1, 0]);
    this.quad(foot[0]!, foot[1]!, foot[2]!, foot[3]!, rgb, kind, [u0, u0, u0 + w, u0 + d], lit, [0, -1, 0]);
  }

  /**
   * A round stick from a to b, r0 thick at a and r1 at b, with `sides` faces and smooth normals; u
   * runs along it and v round it. `caps` closes the end at a (1), at b (2) or both (3), in
   * `capKind` and `capRgb` if given (a sawn log's pale end).
   */
  tube(a: V3, b: V3, r0: number, r1: number, sides: number, rgb: RGB, kind: number, options: PieceOptions & { caps?: number; capKind?: number; capRgb?: RGB } = {}): void {
    const axis = unit(minus(b, a));
    const ref: V3 = Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const side = unit(cross(ref, axis));
    const top = cross(axis, side);
    const lit = options.lit ?? 1;
    const u0 = options.u0 ?? (this.pieces++ * 0.7319) % 5.3;
    const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const round = (Math.PI * 2 * Math.max(r0, r1)) / sides;
    const rim = (o: V3, r: number, u: number): Corner[] => {
      const out: Corner[] = [];
      for (let i = 0; i <= sides; i++) {
        const angle = (i / sides) * Math.PI * 2;
        const n = plus([side[0] * Math.cos(angle), side[1] * Math.cos(angle), side[2] * Math.cos(angle)], top, Math.sin(angle));
        const corner = this.corner(plus(o, n, r), n, u, i * round, lit, rgb);
        out.push(corner);
      }
      return out;
    };
    const ra = rim(a, r0, u0);
    const rb = rim(b, r1, u0 + length);
    for (let i = 0; i < sides; i++) {
      this.emit(ra[i]!, ra[i + 1]!, rb[i + 1]!, kind);
      this.emit(ra[i]!, rb[i + 1]!, rb[i]!, kind);
    }
    const caps = options.caps ?? 0;
    for (const [bit, o, r, n] of [[1, a, r0, [-axis[0], -axis[1], -axis[2]]], [2, b, r1, axis]] as const) {
      if (!(caps & bit)) continue;
      const capRgb = options.capRgb ?? rgb;
      const centre = this.corner(o, n, 0, 0, lit, capRgb);
      const ring: Corner[] = [];
      for (let i = 0; i <= sides; i++) {
        const angle = (i / sides) * Math.PI * 2;
        const dir = plus([side[0] * Math.cos(angle), side[1] * Math.cos(angle), side[2] * Math.cos(angle)], top, Math.sin(angle));
        ring.push(this.corner(plus(o, dir, r), n, r * Math.cos(angle), r * Math.sin(angle), lit, capRgb));
      }
      for (let i = 0; i < sides; i++) this.emit(centre, ring[i]!, ring[i + 1]!, options.capKind ?? kind);
    }
  }

  /**
   * A thing turned on a wheel or grown round: `profile` is [radius, height] from the foot up, about
   * the vertical through (cx, cz), standing on y0; `squash` flattens it in x and z (a lumpy stone).
   */
  lathe(cx: number, y0: number, cz: number, profile: readonly (readonly [number, number])[], sides: number, rgb: RGB, kind: number, options: PieceOptions & { squash?: readonly [number, number]; turn?: number } = {}): void {
    const lit = options.lit ?? 1;
    const [qx, qz] = options.squash ?? [1, 1];
    const turn = options.turn ?? 0;
    const widest = profile.reduce((most, [r]) => Math.max(most, r), 0);
    const rings: Corner[][] = [];
    let run = 0;
    for (let k = 0; k < profile.length; k++) {
      const [r, y] = profile[k]!;
      const before = profile[Math.max(k - 1, 0)]!;
      const after = profile[Math.min(k + 1, profile.length - 1)]!;
      if (k > 0) run += Math.hypot(r - before[0], y - before[1]);
      const slope = unit([after[1] - before[1], before[0] - after[0], 0], [1, 0, 0]);
      const ring: Corner[] = [];
      for (let i = 0; i <= sides; i++) {
        const angle = turn + (i / sides) * Math.PI * 2;
        const n = unit([Math.cos(angle) * slope[0] * qz, slope[1], Math.sin(angle) * slope[0] * qx]);
        ring.push(this.corner([cx + Math.cos(angle) * r * qx, y0 + y, cz + Math.sin(angle) * r * qz], n, (i / sides) * Math.PI * 2 * widest, run, lit, rgb));
      }
      rings.push(ring);
    }
    for (let k = 0; k < rings.length - 1; k++) {
      for (let i = 0; i < sides; i++) {
        this.emit(rings[k]![i]!, rings[k]![i + 1]!, rings[k + 1]![i + 1]!, kind);
        this.emit(rings[k]![i]!, rings[k + 1]![i + 1]!, rings[k + 1]![i]!, kind);
      }
    }
  }

  /** The mesh so far: loose triangles with `position`, `normal`, `color` (r, g, b, kind) and `aSurf` (u, v, seed, light). */
  geometry(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.position.slice(0, this.count * 3), 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(this.normal.slice(0, this.count * 3), 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(this.color.slice(0, this.count * 4), 4));
    geometry.setAttribute('aSurf', new THREE.BufferAttribute(this.surf.slice(0, this.count * 4), 4));
    geometry.computeBoundingSphere();
    return geometry;
  }
}
