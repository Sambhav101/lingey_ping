/**
 * The dupatta: light voile worn in the front drape. Its middle hangs in a soft swag across the
 * chest, spread out there and gathered narrow over the shoulders, and both ends are thrown back to
 * hang behind. (It was once a strip of one width with its pleats running parallel the
 * whole way, which read as a collar of tubes and two ribbons.) Two halves meet at the middle of
 * the chest. Each is laid out between its two edges, then pushed out wherever that would put it
 * inside the kurta, so it rests on the body and bridges the hollows. Skinned to the spine above and
 * the pelvis below; what hangs free trails in the wind (materials.ts createDupattaMaterial). Pure;
 * no three.js.
 */
import { clamp, smoothstep } from '../core/math';
import { createRandom, noise3 } from '../core/random';
import type { Vec3 } from '../sim/pose';
import { DUPATTA_END, topShape } from './body';
import { displaceAlongNormals, type PartMesh } from './build';
import { underHair } from './clothMotion';
import { createEvaluator, probeField } from './sdf';
import { BONE, toSeat, type BoneFrame } from './skeleton';
import { cross, norm, sub } from './vec';

/** aRibbon = (across 0 inner edge..1, how deep in a hollow between creases 0..1, how free of the body 0..1). */
export type DupattaHalf = PartMesh & { ribbon: Float32Array; metric: Float32Array };

/** Rows along a half and points across it (odd, so one column runs down its middle). */
const ROWS = 112;
export const DUPATTA_COLS = 33;
const COLS = DUPATTA_COLS;
/** How far outside the kurta's shape it rests, m: its sewn-in drape folds stand up to 5 mm proud. */
const CLEAR = 0.006;
/**
 * Its creases, shared by both halves where they meet: where across (0..1), how far each side of
 * the ridge falls away (steeper on one), and how high it stands (m). They wander and swell on
 * their own along the cloth, so none runs as a rib.
 */
const CREASES = [
  { at: 0.07, near: 0.07, far: 0.05, high: 0.003 },
  { at: 0.3, near: 0.17, far: 0.055, high: 0.0054 },
  { at: 0.46, near: 0.05, far: 0.07, high: 0.0018 },
  { at: 0.66, near: 0.11, far: 0.09, high: 0.0026 },
  { at: 0.79, near: 0.05, far: 0.045, high: 0.0022 },
  { at: 0.93, near: 0.14, far: 0.065, high: 0.0056 },
] as const;
/** How much deeper they hang across the chest, where the cloth falls in a cowl's folds. */
const COWL = 0.2;
/** How far the swag's lower edge drops per metre toward the rider's right. */
const LOPSIDED = 0.1;

const ZERO: Readonly<Vec3> = { x: 0, y: 0, z: 0 };
const add = (a: Vec3, b: Vec3, k = 1): Vec3 => ({ x: a.x + b.x * k, y: a.y + b.y * k, z: a.z + b.z * k });
const mix = (a: Vec3, b: Vec3, t: number): Vec3 => add(a, sub(b, a), t);
const distance = (a: Vec3, b: Vec3): number => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const spline = (a: number, b: number, c: number, d: number, t: number): number =>
  0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
const splinePoint = (a: Vec3, b: Vec3, c: Vec3, d: Vec3, t: number): Vec3 => ({ x: spline(a.x, b.x, c.x, d.x, t), y: spline(a.y, b.y, c.y, d.y, t), z: spline(a.z, b.z, c.z, d.z, t) });

/**
 * The two edges of the right half (inner, by the neck and the spine; outer) from the chest to the
 * hem, seat frame, and how far its middle stands forward of the straight line between them: over
 * the busts it is laid as a bow, so that it bridges them and the hollow between, not wraps them.
 */
function edges(S: BoneFrame, drop: number): [Vec3, Vec3, Vec3][] {
  const P = (x: number, y: number, z: number): Vec3 => toSeat(S, x, y, z, { x: 0, y: 0, z: 0 });
  const O = P(0, 0, 0);
  const bow = (forward: number): Vec3 => sub(P(0, 0, -forward), O);
  const at = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
  const flat = at(0, 0, 0);
  const E = DUPATTA_END;
  return [
    // The swag: some 10 cm from its upper edge, low enough that she sees her kurta and the border
    // inside it when she looks down, to its lower under the bust.
    [P(0, 0.35, -0.122), P(0, 0.254, -0.12), bow(0.012)],
    [P(0.036, 0.36, -0.126), P(0.057, 0.262, -0.118), bow(0.011)],
    [P(0.064, 0.428, -0.092), P(0.115, 0.354, -0.095), bow(0.008)],
    // Gathered over the slope of the shoulder (body.ts SHOULDER_SLOPE).
    [P(0.062, 0.506, -0.038), P(0.126, 0.492, -0.036), flat],
    [P(0.06, 0.521, 0.008), P(0.132, 0.517, 0.008), flat],
    [P(0.058, 0.49, 0.074), P(0.136, 0.475, 0.074), flat],
    // Down the back, opening out again.
    [P(E.x - 0.043, E.y, E.z + 0.005), P(E.x + 0.043, E.y - 0.006, E.z - 0.008), flat],
    [P(0.052, 0.25, 0.121), P(0.15, 0.25, 0.108), flat],
    [P(0.054, 0.12, 0.127), P(0.158, 0.12, 0.122), flat],
    // Behind the plank, hanging; the hem cut on a slant.
    [at(0.056, 0.07, 0.22), at(0.166, 0.07, 0.216), flat],
    [at(0.053, -0.03, 0.226), at(0.173, -0.03, 0.218), flat],
    [at(0.05, -0.03 - drop * 0.5, 0.229), at(0.179, -0.04 - drop * 0.5, 0.22), flat],
    [at(0.047, -0.03 - drop, 0.228), at(0.184, -0.066 - drop, 0.221), flat],
  ];
}
/** The station of `edges` where it leaves the shoulder blade. */
const AT_BLADE = 6;

/** The kurta's distance field, m (negative inside). */
type Field = (x: number, y: number, z: number) => number;

/** One half: `side` = 1 right, -1 left; the two differ in length and gather so they do not mirror each other. */
function dupattaHalf(bind: BoneFrame[], kurta: Field, side: number, seed: number): DupattaHalf {
  const S = bind[BONE.spine]!;
  const random = createRandom(seed);
  const depth = (p: Vec3): number => kurta(p.x, p.y, p.z);
  // (Probed on the right side and mirrored, so the two halves stay exact twins where they meet.)
  const outward = (p: Vec3): Vec3 => {
    const n = { x: 0, y: 0, z: 0 };
    probeField(kurta, p.x * side, p.y, p.z, 0.002, n);
    n.x *= side;
    return n;
  };

  const mirrored = (p: Vec3): Vec3 => ({ x: -p.x, y: p.y, z: p.z });
  const onSide = (p: Vec3): Vec3 => (side > 0 ? p : mirrored(p));
  const path = edges(S, side > 0 ? 0.25 : 0.16);
  const last = path.length - 1;
  // Down the back the two ends are not twins: one falls spread wider than the other, and each
  // strays its own way as it hangs.
  const spread = side > 0 ? 1.18 : 0.84;
  for (let i = AT_BLADE + 1; i <= last; i++) {
    const [a, b] = path[i]!;
    const centre = (a.x + b.x) / 2, stray = i > AT_BLADE + 1 ? (random() - 0.5) * 0.03 : 0;
    a.x = centre + (a.x - centre) * spread + stray;
    b.x = centre + (b.x - centre) * spread + stray;
  }
  const stations = path.map((s) => s.map(onSide));
  // Before the chest's middle comes the other half's mirror image, so the swag is level there.
  const station = (i: number): Vec3[] => (i < 0 ? stations[1]!.map(mirrored) : stations[Math.min(i, last)]!);
  const sample = (f: number): [Vec3, Vec3, Vec3] => {
    const i = Math.min(Math.floor(f), last - 1);
    const q = [station(i - 1), station(i), station(i + 1), station(i + 2)] as const;
    const at = (k: number): Vec3 => splinePoint(q[0][k]!, q[1][k]!, q[2][k]!, q[3][k]!, f - i);
    return [at(0), at(1), at(2)];
  };
  const middle = (f: number): Vec3 => {
    const [inner, outer] = sample(f);
    return mix(inner, outer, 0.5);
  };

  const n = ROWS * COLS;
  const phase = random() * 6;
  // How the hanging end turns about its own length (rad at the tip) and which way.
  const twist = (0.12 + random() * 0.1) * side;
  // Per row: where it is along the path and the cloth, how free, its width, its spine weight.
  const base: Vec3[] = new Array<Vec3>(n);
  const push: Vec3[] = new Array<Vec3>(n);
  const rows: { f: number; along: number; free: number; width: number; spine: number }[] = [];
  let along = 0;
  for (let r = 0; r < ROWS; r++) {
    const f = (r / (ROWS - 1)) * last;
    const [inner, outer, bow] = sample(f);
    const mid = mix(inner, outer, 0.5);
    if (r > 0) along += distance(mid, middle(((r - 1) / (ROWS - 1)) * last));
    const free = f > AT_BLADE ? clamp((0.2 - mid.y) / 0.25, 0, 1) : 0;
    const tangent = norm(sub(middle(Math.min(f + 0.05, last)), f < 0.05 ? mirrored(middle(0.05 - f)) : middle(f - 0.05)));
    // Across, turned about the length as the free end hangs (Rodrigues about the tangent).
    const flat = sub(outer, inner);
    const angle = twist * free * free;
    const turned = add(add(ZERO, flat, Math.cos(angle)), cross(tangent, flat), Math.sin(angle));
    // The edges wander a little off the straight, more where it hangs.
    const wander = (k: number): number => noise3(seed * 0.71 + k, along * 6, 2.9) * (0.07 + 0.08 * free) * clamp(f - 1, 0, 1);
    const from = -0.5 + wander(0), to = 0.5 + wander(7.3);
    rows.push({ f, along, free, width: Math.hypot(flat.x, flat.y, flat.z), spine: smoothstep(0.06, 0.22, mid.y) });
    for (let k = 0; k < COLS; k++) {
      const v = r * COLS + k;
      const u = k / (COLS - 1);
      const p = add(add(mid, turned, from + (to - from) * u), bow, 4 * u * (1 - u));
      // It never hangs level: its lower edge sits a centimetre lower toward one side.
      p.y -= LOPSIDED * p.x * u * (1 - smoothstep(1.5, 3, f));
      const d = depth(p);
      base[v] = p;
      // Out of the kurta wherever it would be inside; over the shoulders also down onto it, where
      // its weight lays it (standing off there it read as a backpack's strap).
      const settle = d < CLEAR ? 1 : smoothstep(2.3, 3, f) * (1 - smoothstep(5.4, AT_BLADE, f));
      push[v] = settle > 0 ? add(ZERO, outward(p), (CLEAR - d) * settle) : ZERO;
    }
  }
  // The push eased over its neighbours, so the cloth rides over the body in one sweep.
  for (let pass = 0; pass < 6; pass++) {
    const was = push.slice();
    for (let r = 0; r < ROWS; r++) {
      for (let k = 0; k < COLS; k++) {
        const v = r * COLS + k;
        const near = [r > 0 ? v - COLS : v, r < ROWS - 1 ? v + COLS : v, k > 0 ? v - 1 : v, k < COLS - 1 ? v + 1 : v];
        let sum = was[v]!;
        for (const w of near) sum = add(sum, was[w]!);
        push[v] = add(ZERO, sum, 0.2);
      }
    }
  }

  // Across the busts it is drawn taut: nowhere from the middle out to a side does it lie further
  // back than it does further out, so it bridges the hollow between them and is not wrapped round.
  const forward = norm(sub(ZERO, sub(toSeat(S, 0, 0, 1, { x: 0, y: 0, z: 0 }), toSeat(S, 0, 0, 0, { x: 0, y: 0, z: 0 }))));
  const taut = rows.findIndex((row) => row.f > 2);
  for (let k = 0; k < COLS; k++) {
    let reach = -Infinity;
    for (let r = taut; r >= 0; r--) {
      const v = r * COLS + k;
      const p = add(base[v]!, push[v]!);
      const here = p.x * forward.x + p.y * forward.y + p.z * forward.z;
      reach = Math.max(reach, here);
      push[v] = add(push[v]!, forward, reach - here);
    }
  }

  // The smooth sheet first: the creases then stand out along its own normals. (Along the way out
  // of the kurta they swung from side to side in the hollow between the busts and pinched off.)
  const positions = new Float32Array(n * 3);
  for (let v = 0; v < n; v++) {
    let p = add(base[v]!, push[v]!);
    // (Easing the push may have left a crown short.)
    const d = depth(p);
    if (d < CLEAR) p = add(p, outward(p), CLEAR - d);
    // The first row lies on the mirror plane where the halves meet.
    positions.set([v < COLS ? 0 : p.x, p.y, p.z], v * 3);
  }
  const indices = new Uint32Array((ROWS - 1) * (COLS - 1) * 6);
  let i = 0;
  for (let r = 0; r + 1 < ROWS; r++) {
    for (let c = 0; c + 1 < COLS; c++) {
      const v = r * COLS + c;
      const quad = side > 0 ? [v, v + COLS, v + 1, v + 1, v + COLS, v + COLS + 1] : [v, v + 1, v + COLS, v + 1, v + COLS + 1, v + COLS];
      indices.set(quad, i);
      i += 6;
    }
  }
  const ribbon = new Float32Array(n * 3);
  const skinIndex = new Uint16Array(n * 4);
  const skinWeight = new Float32Array(n * 4);
  const metric = new Float32Array(n * 3);
  const part = { positions, normals: new Float32Array(n * 3), indices, skinIndex, skinWeight, tags: new Float32Array(0), rightCount: n, bake: null, ribbon, metric };
  displaceAlongNormals(part, () => 0);
  // (The sheet is level across the middle.)
  for (let j = 0; j < COLS * 3; j += 3) {
    const l = Math.hypot(part.normals[j + 1]!, part.normals[j + 2]!) || 1;
    part.normals.set([0, part.normals[j + 1]! / l, part.normals[j + 2]! / l], j);
  }

  const height = new Float32Array(n);
  for (let r = 0; r < ROWS; r++) {
    const row = rows[r]!;
    const { f, free } = row;
    // The creases wander two ways: one that runs across the middle of the chest from one half
    // into the other (so the swag is not its own mirror image), and each half's own further out.
    const own = smoothstep(0, 1.5, f);
    const wavering = (channel: number, per: number): number => noise3(seed * 0.37 + channel, row.along * per, 1.7) * own;
    const across = (channel: number): number => noise3(0.5 + channel, side * row.along * 7, 3.1);
    const cowl = 1 + COWL * Math.max(1 - f / 2.5, 0);
    const creases = CREASES.map((c, j) => ({
      at: c.at + 0.13 * wavering(j * 3.1, 6) + 0.09 * across(j * 2.3),
      near: c.near,
      far: c.far,
      high: c.high * clamp(0.9 + 1.2 * wavering(j * 5.7 + 11, 6) + 0.9 * across(j * 4.1 + 17), 0.4, 1.45) * cowl,
    }));
    // Where it is gathered narrow the creases crowd, and stand lower or they read as cords.
    const gathered = clamp(row.width / 0.12, 0.6, 1);
    for (let k = 0; k < COLS; k++) {
      const v = r * COLS + k;
      const u = k / (COLS - 1);
      let high = 0;
      for (const c of creases) high += c.high * Math.exp(-(((u - c.at) / (u < c.at ? c.near : c.far)) ** 2));
      // Under the hair it lies flatter; hanging free it falls in a few deep soft pleats.
      const flatten = 1 - 0.55 * underHair({ x: positions[v * 3]!, y: positions[v * 3 + 1]!, z: positions[v * 3 + 2]! });
      // (A different count in each end.)
      const pleat = (Math.sin(u * Math.PI * 2 * (side > 0 ? 2.4 : 1.6) + phase + 1.3 * wavering(23, 4)) * 0.5 + 0.5) * 0.024 * free;
      // The swag's lower edge hangs a little off the body with its own weight.
      const sag = u * u * 0.006 * Math.max(0, 1 - f / 2);
      // Where it hangs free the edges curl back, the outer one far more, so that from the side it
      // is a fold of cloth and not a flat blade.
      const curl = (u - 0.5) * (u - 0.5) * row.width * (u > 0.5 ? 1.9 : 0.6) * free;
      height[v] = high * gathered * flatten + pleat + sag + curl;
      ribbon.set([u, 1 - clamp(high / (0.005 * cowl), 0, 1), free], v * 3);
      skinIndex.set([BONE.spine, BONE.pelvis, 0, 0], v * 4);
      skinWeight.set([row.spine, 1 - row.spine, 0, 0], v * 4);
    }
  }
  displaceAlongNormals(part, (v) => height[v]!);

  // aRibbonM = (across from the middle column, along from the chest, to the nearest edge or the
  // hem), metres along the cloth itself: the weave, butti and border are laid out on it unstretched.
  const point = (v: number): Vec3 => ({ x: positions[v * 3]!, y: positions[v * 3 + 1]!, z: positions[v * 3 + 2]! });
  const half = (COLS - 1) / 2;
  const down: number[] = [0];
  for (let r = 1; r < ROWS; r++) down.push(down[r - 1]! + distance(point(r * COLS + half), point((r - 1) * COLS + half)));
  for (let r = 0; r < ROWS; r++) {
    const across: number[] = [0];
    for (let k = 1; k < COLS; k++) across.push(across[k - 1]! + distance(point(r * COLS + k), point(r * COLS + k - 1)));
    const width = across[COLS - 1]!;
    for (let k = 0; k < COLS; k++) {
      const toEdge = Math.min(across[k]!, width - across[k]!, down[ROWS - 1]! - down[r]! + 0.002);
      metric.set([across[k]! - across[half]!, down[r]!, toEdge], (r * COLS + k) * 3);
    }
  }

  return part;
}

/**
 * Both halves, right then left, meeting in one surface down the middle of the chest. Each is laid
 * out seeing only its own side, and the swag is not symmetric, so along the first row they come
 * out a hair apart: they share the mean of their points and normals there.
 */
export function dupattaHalves(bind: BoneFrame[]): readonly [DupattaHalf, DupattaHalf] {
  const kurta = createEvaluator(topShape(bind));
  const field: Field = (x, y, z) => kurta.evaluate(x, y, z);
  const halves = [dupattaHalf(bind, field, 1, 71), dupattaHalf(bind, field, -1, 113)] as const;
  const [right, left] = halves;
  for (let j = 0; j < COLS * 3; j += 3) {
    for (let a = j; a < j + 3; a++) right.positions[a] = left.positions[a] = (right.positions[a]! + left.positions[a]!) / 2;
    const x = right.normals[j]! + left.normals[j]!, y = right.normals[j + 1]! + left.normals[j + 1]!, z = right.normals[j + 2]! + left.normals[j + 2]!;
    const l = Math.hypot(x, y, z) || 1;
    right.normals.set([x / l, y / l, z / l], j);
    left.normals.set([x / l, y / l, z / l], j);
  }
  return halves;
}
