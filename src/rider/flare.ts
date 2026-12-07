/**
 * The loose flared ends of the sleeves and of the suruwal's legs: open sheets of cloth that start
 * a little way down the limb, widen to a free hem and hang off it, for the wind to move (free of the
 * body, not tied to it). Each follows one bone; how it moves is clothMotion.ts flareOffset and its shader
 * twin (materials.ts). Pure; no three.js.
 */
import { PRINT, SLEEVE_END, SURUWAL_HEM } from './body';
import { TAG_COUNT, type PartMesh } from './build';
import { BONE, LEFT, type BoneFrame } from './skeleton';

export interface Flare {
  /** The right side's bone; the left is its twin. */
  bone: number;
  /** Where it starts and where its hem hangs, m along the bone. */
  from: number;
  to: number;
  /** Radius about the bone's axis at the start and at the hem, m. */
  r0: number;
  r1: number;
  /** The limb and what is on it reach this far from the axis, at the start and at the hem: the sheet is never pushed inside. */
  inner0: number;
  inner1: number;
  /** How far the whole sheet has slid down by the hem, and how much further its underside hangs, m (the seat's down). */
  fall: number;
  sag: number;
  /** How far inside its radius it starts, m: the sheet comes out of the cloth under it, with no free edge to stand off it and show as a lip. */
  sink: number;
  /** The share of its length over which it comes out to its radius. */
  sinkLength: number;
  /** The print's nominal radius (body.ts PRINT). */
  print: number;
  /** How deep its gathers are, as a share of the radius. */
  gather: number;
  /** How much of the flare's wind motion (clothMotion.ts FLARE_GAIN) it takes. */
  motion: number;
}

export const FLARES = {
  // From below the elbow to short of her bent fist, clear above the bangles. Her forearms rise to the
  // ropes, so the loose cloth falls back from them. (Slim, and moving little: a wider bell read as
  // too big, and its hem lifting off the wrist as swaying too much.)
  sleeve: { bone: BONE.forearm, from: 0.105, to: 0.182, r0: 0.036, r1: 0.0405, inner0: 0.0345, inner1: 0.0345, fall: 0.008, sag: 0.006, sink: 0.0045, sinkLength: 0.45, print: PRINT.arm, gather: 0.03, motion: 0.22 },
  // From below the calf's fullness down to where the ankle band was.
  leg: { bone: BONE.shin, from: 0.235, to: SURUWAL_HEM - 0.002, r0: 0.0535, r1: 0.058, inner0: 0.052, inner1: 0.041, fall: 0, sag: 0.004, sink: 0.015, sinkLength: 0.14, print: PRINT.shin, gather: 0.055, motion: 1 },
} as const satisfies Record<string, Flare>;

/** Rings along a flare and points round it. */
const RINGS = 26;
const AROUND = 64;
const smoothstep = (a: number, b: number, x: number): number => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
/**
 * How freely the sleeve itself folds and billows `along` m down the forearm: wholly up the arm, not at
 * all from where its flared end begins. (Its ridges, taller than the end's clearance, broke through it.)
 */
export const sleeveEase = (along: number): number => smoothstep(FLARES.sleeve.from, FLARES.sleeve.from - 0.06, along);
/** There it stands this far out all round instead, m: nearly to its end's width, so it does not pinch in. */
export const SLEEVE_PLAIN = 0.0035;
/** That stand-out `along` m down the forearm: drawn back in to the sleeve's open end, deep inside the flared one, where the bangles need the room. */
export const sleevePlain = (along: number): number => SLEEVE_PLAIN * (1 - sleeveEase(along)) * smoothstep(SLEEVE_END, SLEEVE_END - 0.022, along);
/** The last of the way down that is the hem's woven border. */
export const BORDER_FROM = 0.86;

export interface FlareMesh {
  part: PartMesh;
  /** aCloth, aAxis, aSeam and aOrg, four numbers a vertex each, as the cloth materials read them. */
  attributes: Record<'aCloth' | 'aAxis' | 'aSeam' | 'aOrg', [Float32Array, number]>;
}

/**
 * Both sides' flares of one kind, in the bind pose (seat frame). aSeam = (1, how far down the flare
 * 0..1, how far the point stands outside `inner` m, its angle round the limb).
 */
export function flareMesh(bind: readonly BoneFrame[], flare: Flare): FlareMesh {
  const perSide = RINGS * AROUND;
  const n = perSide * 2;
  const positions = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  const skinIndex = new Uint16Array(n * 4);
  const skinWeight = new Float32Array(n * 4);
  const tags = new Float32Array(n * TAG_COUNT);
  const cloth = new Float32Array(n * 4);
  const axis = new Float32Array(n * 4);
  const seam = new Float32Array(n * 4);
  const org = new Float32Array(n * 4);
  const indices = new Uint32Array(2 * (RINGS - 1) * AROUND * 6);
  let k = 0;
  for (let side = 0; side < 2; side++) {
    const bone = flare.bone + side * LEFT;
    const f = bind[bone]!;
    const base = side * perSide;
    for (let j = 0; j < RINGS; j++) {
      const t = j / (RINGS - 1);
      const along = flare.from + (flare.to - flare.from) * t;
      for (let i = 0; i < AROUND; i++) {
        const v = base + j * AROUND + i;
        const angle = (i / AROUND) * Math.PI * 2;
        // Widening to the hem, in soft gathers that deepen with it (and, if it starts sunk, coming out of the cloth under it).
        const sink = flare.sink * (1 - smoothstep(0, flare.sinkLength, t));
        const r = (flare.r0 + (flare.r1 - flare.r0) * t ** 1.4) * (1 + t * flare.gather * (Math.sin(6 * angle + 1.3 + side * 2) + 0.55 * Math.sin(11 * angle + 0.4))) - sink;
        const c = Math.cos(angle), s = Math.sin(angle);
        // The round of it about the axis, then let fall: the underside hangs further.
        const rx = (f.x.x * c + f.z.x * s) * r, ry = (f.x.y * c + f.z.y * s) * r, rz = (f.x.z * c + f.z.z * s) * r;
        const drop = flare.fall * t ** 1.6 + flare.sag * t * t * Math.max(-ry / r, 0);
        // What of the fall runs along the limb, and what takes it off the axis; never into the limb.
        const slid = -drop * f.y.y;
        let ox = rx + drop * f.y.y * f.y.x, oy = ry - drop + drop * f.y.y * f.y.y, oz = rz + drop * f.y.y * f.y.z;
        const least = flare.inner0 + (flare.inner1 - flare.inner0) * t + 0.002 + 0.002 * t - sink;
        const out = Math.hypot(ox, oy, oz) || 1e-6;
        if (out < least) {
          ox *= least / out;
          oy *= least / out;
          oz *= least / out;
        }
        positions[v * 3] = f.o.x + f.y.x * (along + slid) + ox;
        positions[v * 3 + 1] = f.o.y + f.y.y * (along + slid) + oy;
        positions[v * 3 + 2] = f.o.z + f.y.z * (along + slid) + oz;
        skinIndex[v * 4] = bone;
        skinWeight[v * 4] = 1;
        const border = t > BORDER_FROM ? 1 : 0;
        cloth.set([border, 0, 0, 0.8], v * 4);
        axis.set([f.y.x, f.y.y, f.y.z, 0], v * 4);
        seam.set([1, t, Math.max(Math.hypot(ox, oy, oz) - (flare.inner0 + (flare.inner1 - flare.inner0) * t), 0), angle], v * 4);
        org.set([f.o.x, f.o.y, f.o.z, flare.print], v * 4);
      }
    }
    // Normals from the sheet itself, turned outward from the axis.
    for (let j = 0; j < RINGS; j++) {
      for (let i = 0; i < AROUND; i++) {
        const v = base + j * AROUND + i;
        const a = base + j * AROUND + ((i + 1) % AROUND), b = base + j * AROUND + ((i + AROUND - 1) % AROUND);
        const c = base + Math.min(j + 1, RINGS - 1) * AROUND + i, d = base + Math.max(j - 1, 0) * AROUND + i;
        const u = [0, 1, 2].map((q) => positions[a * 3 + q]! - positions[b * 3 + q]!);
        const w = [0, 1, 2].map((q) => positions[c * 3 + q]! - positions[d * 3 + q]!);
        let x = u[1]! * w[2]! - u[2]! * w[1]!, y = u[2]! * w[0]! - u[0]! * w[2]!, z = u[0]! * w[1]! - u[1]! * w[0]!;
        const px = positions[v * 3]! - f.o.x, py = positions[v * 3 + 1]! - f.o.y, pz = positions[v * 3 + 2]! - f.o.z;
        const along = px * f.y.x + py * f.y.y + pz * f.y.z;
        const out = x * (px - f.y.x * along) + y * (py - f.y.y * along) + z * (pz - f.y.z * along);
        const l = (Math.hypot(x, y, z) || 1) * (out < 0 ? -1 : 1);
        x /= l;
        y /= l;
        z /= l;
        normals.set([x, y, z], v * 3);
      }
    }
    for (let j = 0; j + 1 < RINGS; j++) {
      for (let i = 0; i < AROUND; i++) {
        const a = base + j * AROUND + i, b = base + j * AROUND + ((i + 1) % AROUND);
        const c = a + AROUND, d = b + AROUND;
        // Wound to face outward.
        const u = [0, 1, 2].map((q) => positions[b * 3 + q]! - positions[a * 3 + q]!);
        const w = [0, 1, 2].map((q) => positions[c * 3 + q]! - positions[a * 3 + q]!);
        const x = u[1]! * w[2]! - u[2]! * w[1]!, y = u[2]! * w[0]! - u[0]! * w[2]!, z = u[0]! * w[1]! - u[1]! * w[0]!;
        const outward = x * normals[a * 3]! + y * normals[a * 3 + 1]! + z * normals[a * 3 + 2]! > 0;
        indices.set(outward ? [a, b, c, b, d, c] : [a, c, b, b, c, d], k);
        k += 6;
      }
    }
  }
  return {
    part: { positions, normals, indices, skinIndex, skinWeight, tags, rightCount: perSide, bake: null },
    attributes: { aCloth: [cloth, 4], aAxis: [axis, 4], aSeam: [seam, 4], aOrg: [org, 4] },
  };
}
