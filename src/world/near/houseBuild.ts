/**
 * The village's houses, built as Nepali mid-hill houses are (not geometric solid
 * colours and shapes): hand-laid stone footings carried out under a
 * veranda of red clay, two storeys of mud-plastered stone that lean in as they rise and bulge a
 * little, red ochre below and white clay above (or bare stone, or lime wash), small wooden windows
 * set deep in carved frames with lattices and plank shutters, a low door, a lean-to veranda on
 * round posts where the maize hangs to dry in bunches, firewood stacked under it, a doko, a copper
 * water pot and a winnowing tray, a shed against one end, and a sagging gable roof laid sheet by
 * sheet (corrugated metal with poles and stones on it, slate or thatch) on rafters that show under
 * the eaves. Beside the long house there are small ones of one storey and a loft, and round-ended
 * thatched ones.
 *
 * Geometry only gives each surface its shape, its kind (HK) and a coordinate in metres along and
 * up it; houseMaterial.ts draws the stones, the plaster's band and weather, the courses of slate
 * and the corrugations from those. The shadow lines of the eaves and of the veranda's roof under
 * the low sun are worked out here per vertex (no house casts into the shadow map). Houses within
 * FINE_RANGE of the swing are built in full, the rest in a tenth of the pieces. Run in a worker.
 */
import * as THREE from 'three/webgpu';
import { createRandom, fbm2 } from '../../core/random';
import { HOUSE_EAVE, HOUSE_RIDGE, type House, houseScale, padHeight, sunInHouse } from './layout';
import { Mesher, type RGB, type V3, lerp3 } from './mesher';

/**
 * What a house's surface is made of: the whole part of the colour's fourth value. Its tenths pick
 * a variant: plaster .2 red ochre up to the upper floor and a dark skirt, .4 ochre to hip height,
 * .6 a blue skirt, .8 a dark skirt; metal .2 painted; wood .2 carved, .4 painted.
 */
export const HK = { plain: 0, plaster: 1, stone: 2, metal: 3, slate: 4, thatch: 5, wood: 6, rock: 7, maize: 8, logEnd: 9, wicker: 10, copper: 11, dark: 12, earth: 13 } as const;

/** Houses nearer the swing than this are built in full, m. */
const FINE_RANGE = 92;

const rgb = (hex: number, k = 1): RGB => {
  const c = new THREE.Color(hex);
  return [c.r * k, c.g * k, c.b * k];
};
const scale = (c: RGB, k: number): RGB => [c[0] * k, c[1] * k, c[2] * k];
const blend = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const clamp = (x: number, lo: number, hi: number): number => Math.min(Math.max(x, lo), hi);

interface Roofing {
  rgb: RGB;
  kind: number;
  /** Width of one sheet (or one strip of slates or thatch), m, and how unevenly their lower ends lie. */
  sheet: number;
  ragged: number;
}

/** layout.ts `House.roof`: slate, zinc sheet, thatch, blue-painted and red-oxide sheet. */
const ROOFS: readonly Roofing[] = [
  // (Pale warm grey slabs, as the hills split them: dark blue-grey slate in shade under the open sky came out cobalt.)
  { rgb: rgb(0x8c8377), kind: HK.slate, sheet: 0.9, ragged: 0.03 },
  { rgb: rgb(0x9da1a4), kind: HK.metal, sheet: 0.76, ragged: 0.04 },
  { rgb: rgb(0x9c8450), kind: HK.thatch, sheet: 0.8, ragged: 0.07 },
  { rgb: rgb(0x5f7fa0), kind: HK.metal + 0.2, sheet: 0.76, ragged: 0.04 },
  { rgb: rgb(0x8e4a38), kind: HK.metal + 0.2, sheet: 0.76, ragged: 0.04 },
];
/** u of a roof's first sheet: whole sheets of metal, so the material's sheet lines fall on the strips' edges. */
const SHEET_U = 0.76 * 100;

interface Look {
  low: readonly [RGB, number];
  up: readonly [RGB, number];
  trim: RGB;
  trimKind: number;
}

/** The walls of each style (layout.ts `House.style`). */
function look(style: House['style'], random: () => number): Look {
  const stone = rgb(0x8a7f70);
  const brown = rgb(0x5a4230);
  const carved = HK.wood + 0.2;
  switch (style) {
    case 0: {
      const wall = [rgb(0xe0dacb), HK.plaster + (random() < 0.3 ? 0.4 : 0.2)] as const;
      return { low: wall, up: wall, trim: brown, trimKind: carved };
    }
    case 1:
      return { low: [stone, HK.stone], up: [scale(stone, 1.06), HK.stone], trim: brown, trimKind: carved };
    case 2: {
      const wall = [rgb(0xdfd9cc), HK.plaster + 0.6] as const;
      return { low: wall, up: wall, trim: rgb(0x3f6a9a), trimKind: HK.wood + 0.4 };
    }
    case 3: {
      const wall = [rgb(0xab5b37), HK.plaster + 0.8] as const;
      return { low: wall, up: wall, trim: rgb(0x43301f), trimKind: carved };
    }
    case 4:
      return { low: [stone, HK.stone], up: [rgb(0xd8c98e), HK.plaster], trim: brown, trimKind: carved };
  }
}

const STONE: readonly (readonly [number, number])[] = [[0.6, 0], [1, 0.25], [0.75, 0.56], [0, 0.7]];

/** A long two-storey house with a veranda, or a small one of one storey and a loft. */
function buildLong(m: Mesher, house: House, random: () => number, fine: boolean): void {
  const { width: w, depth: d } = house;
  const small = house.form === 1;
  const k = houseScale(house);
  /** Floor level above the yard: the top of the stone plinth. */
  const F = 0.3;
  const low = small ? 2.15 : (HOUSE_EAVE - F) / 2;
  const eaveY = HOUSE_EAVE * k;
  const rise = (HOUSE_RIDGE - HOUSE_EAVE) * k + random() * 0.3;
  const over = small ? 0.85 : 1.0;
  const verge = 0.5;
  const porch = small ? 1.4 : 1.9;
  /** How far the veranda's roof reaches from the wall. */
  const L = porch + 0.35;
  const pitch = rise / (d / 2);
  const R = eaveY + 0.05 + rise;
  const roofY = (z: number): number => R - pitch * Math.abs(z);
  const hd = d / 2 + over;
  const ye = roofY(hd);
  /** Where the veranda's roof meets the wall, and its front edge. */
  const yb = F + low + (small ? 0.15 : 0.4);
  const yv = F + low - 0.18;
  const vRoofY = (z: number): number => yb - ((yb - yv) * (z - d / 2)) / L;
  const postZ = d / 2 + porch - 0.2;
  const roof = ROOFS[house.roof]!;
  const metal = Math.floor(roof.kind) === HK.metal;
  const { low: lowWall, up: upWall, trim, trimKind } = look(house.style, random);
  const pale = blend(trim, rgb(0x8a7354), 0.45);
  const wood = rgb(0x6a5440);
  const darkWood = rgb(0x57452f);
  const dark = rgb(0x17110d);
  const stone = rgb(0x7f766a);
  const sun = sunInHouse(house);

  // No perfect box: the walls lean in as they rise (battered, as stone laid in mud is), every
  // surface wanders a few centimetres, floors and eaves are not quite level, the ridge sags.
  const batter = 0.014 + random() * 0.01;
  const wander = 0.028 + random() * 0.022;
  const sag = 0.05 + random() * 0.11;
  const o = random() * 90;
  const eaveLow = ye - 0.1;
  m.warp = (x, y, z) => {
    const yy = Math.max(y - F, 0);
    const X = x - batter * yy * clamp(x / (w / 2), -1, 1) + wander * fbm2(y * 0.45 + o, z * 0.33 + 1.7, 2);
    const Z = z - batter * yy * clamp(z / (d / 2), -1, 1) + wander * fbm2(x * 0.33 + o + 7.1, y * 0.45 + 4.2, 2);
    let Y = y + 0.6 * wander * fbm2(x * 0.27 + o + 3.3, z * 0.27, 2) * clamp((y - 0.2) / 1.5, 0, 1);
    const up = (y - eaveLow) / (R - eaveLow);
    if (up > 0) Y -= sag * Math.min(up, 1) * Math.max(1 - (x / (w / 2 + verge)) ** 2, 0);
    return [X, Y, Z];
  };

  type Side = 0 | 1 | 2 | 3;
  /** A point on wall `side` (front, right end, back, left end), `a` m along it from its middle (to the right, seen from outside), `y` up, `out` m off it. */
  const on = (side: Side, a: number, y: number, out = 0): V3 =>
    side === 0 ? [a, y, d / 2 + out] : side === 1 ? [w / 2 + out, y, -a] : side === 2 ? [-a, y, -d / 2 - out] : [-w / 2 - out, y, a];
  const normals: readonly V3[] = [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]];
  const along: readonly V3[] = [[1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, 0, 1]];
  /** How squarely each wall faces the sun. */
  const facing = [sun[2], sun[0], -sun[2], -sun[0]] as const;
  const wallU = [0, w, w + d, 2 * w + d] as const;
  const lengthOf = (side: Side): number => (side % 2 === 0 ? w : d);
  /** Height of sunlight left under an edge at `edgeY` that stands `reach` m out from a wall facing the sun by `f`: above 0 lit, below 0 in its shadow. */
  const shade = (y: number, edgeY: number, reach: number, f: number): number => (f > 0.06 ? edgeY - (reach * sun[1]) / f - y : 1);
  const wallLight = (side: Side, a: number, y: number): number => {
    let light = side % 2 === 0 ? shade(y, ye, over, facing[side]) : shade(y, roofY(a), verge, facing[side]);
    if (side === 0 && y < yb) light = Math.min(light, facing[0] > 0.06 ? shade(y, yv, L, facing[0]) : -1);
    return light;
  };
  /** Sunlight under the veranda's roof, q m out from the wall and y up. */
  const porchLight = (y: number, q: number): number => (facing[0] > 0.06 ? yv - ((L - q) * sun[1]) / facing[0] - y : -1);

  const wall = (side: Side, y0: number, y1: number, [color, kind]: readonly [RGB, number]): void => {
    const len = lengthOf(side);
    const nu = Math.max(2, Math.ceil(len / (fine ? 0.9 : 2.6)));
    const nv = Math.max(1, Math.ceil((y1 - y0) / (fine ? 0.8 : 2.6)));
    const height = (t: number): number => y0 + t * (y1 - y0);
    m.patch(
      nu,
      nv,
      (s, t) => on(side, (s - 0.5) * len, height(t)),
      (s, t) => [wallU[side] + s * len, height(t)],
      color,
      kind,
      normals[side]!,
      (s, t) => wallLight(side, (s - 0.5) * len, height(t)),
      // (Less of the sky reaches the wall close under the eaves, and under the veranda's roof.)
      (_s, t) => (0.8 + 0.2 * clamp((eaveY - height(t)) / 0.9, 0, 1)) * (side === 0 && height(t) < yb ? 0.86 : 1),
    );
  };
  wall(0, F, F + low, lowWall);
  wall(0, F + low, yb, upWall);
  wall(0, yb, eaveY, upWall);
  for (const side of [1, 2, 3] as const) {
    wall(side, F, F + low, lowWall);
    wall(side, F + low, eaveY, upWall);
  }
  // The gables, up to the roof's line.
  for (const side of [1, 3] as const) {
    const top = (s: number, t: number): number => eaveY + t * (roofY((s - 0.5) * d) - 0.04 - eaveY);
    m.patch(
      Math.max(2, Math.ceil(d / (fine ? 0.9 : 2.6))),
      fine ? 2 : 1,
      (s, t) => on(side, (s - 0.5) * d, top(s, t)),
      (s, t) => [wallU[side] + s * d, top(s, t)],
      upWall[0],
      upWall[1],
      normals[side]!,
      (s, t) => wallLight(side, (s - 0.5) * d, top(s, t)),
      () => 0.84,
    );
  }

  // The stone plinth, carried well below the yard (on the downhill side it stands as a retaining
  // wall) and out under the veranda, whose floor is red clay smeared by hand.
  const px0 = -w / 2 - 0.3;
  const px1 = w / 2 + 0.3;
  const pz0 = -d / 2 - 0.3;
  const pz1 = d / 2 + 0.3 + porch;
  const foot = -1.3;
  let pu = 3 * (w + d);
  for (const [a, b, out] of [
    [[px0, pz1], [px1, pz1], [0, 0, 1]],
    [[px1, pz1], [px1, pz0], [1, 0, 0]],
    [[px1, pz0], [px0, pz0], [0, 0, -1]],
    [[px0, pz0], [px0, pz1], [-1, 0, 0]],
  ] as const) {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const u0 = pu;
    m.patch(Math.max(1, Math.ceil(len / (fine ? 1.2 : 4))), 1, (s, t) => [a[0] + (b[0] - a[0]) * s, foot + (F - foot) * t, a[1] + (b[1] - a[1]) * s], (s, t) => [u0 + s * len, foot + (F - foot) * t], stone, HK.stone, out);
    pu += len;
  }
  m.patch(
    fine ? 8 : 2,
    fine ? 5 : 2,
    (s, t) => [px0 + (px1 - px0) * s, F, pz0 + (pz1 - pz0) * t],
    (s, t) => [px0 + (px1 - px0) * s + 40, pz0 + (pz1 - pz0) * t + 40],
    rgb(0x8e5c3e),
    HK.earth,
    [0, 1, 0],
    (_s, t) => {
      const q = pz0 + (pz1 - pz0) * t - d / 2;
      return q <= 0 ? 1 : facing[0] > 0.06 ? q - (L - ((yv - F) * facing[0]) / sun[1]) : -1;
    },
  );
  const doorX = -w * 0.18;
  m.box(doorX, 0, pz1 + 0.27, 1.5, 0.16, 0.5, scale(stone, 1.08), HK.stone);

  // The door: a low opening in a heavy frame, a stone threshold, one plank leaf shut and one swung in.
  const doorLit = porchLight(F + 1, 0);
  const front = { up: normals[0]!, lit: doorLit };
  const doorSet = fine ? 0.03 : 0.07;
  m.quad(on(0, doorX - 0.42, F + 0.02, doorSet), on(0, doorX + 0.42, F + 0.02, doorSet), on(0, doorX + 0.42, F + 1.82, doorSet), on(0, doorX - 0.42, F + 1.82, doorSet), dark, HK.dark, [0, 0, 0.84, 1.8], doorLit, normals[0]);
  for (const sgn of [-1, 1]) m.beam(on(0, doorX + sgn * 0.5, F, 0.07), on(0, doorX + sgn * 0.5, F + 1.9, 0.07), 0.16, 0.16, trim, trimKind, front);
  m.beam(on(0, doorX - 0.85, F + 1.97, 0.1), on(0, doorX + 0.85, F + 1.97, 0.1), 0.14, 0.22, trim, trimKind, front);
  if (fine) {
    m.beam(on(0, doorX - 0.66, F + 2.09, 0.11), on(0, doorX + 0.66, F + 2.09, 0.11), 0.07, 0.26, pale, trimKind, front);
    for (let i = 0; i < 11; i++) {
      const a = doorX + ((i + 0.5) / 11 - 0.5) * 1.3;
      m.beam(on(0, a, F + 1.83, 0.1), on(0, a, F + 1.9, 0.1), 0.05, 0.2, pale, HK.wood, front);
    }
    m.box(doorX, F - 0.03, d / 2 + 0.13, 1.4, 0.09, 0.34, scale(stone, 1.1), HK.stone, { lit: doorLit });
    for (let i = 0; i < 3; i++) {
      const a = doorX - 0.35 + i * 0.14;
      m.beam(on(0, a, F + 0.03, 0.06), on(0, a, F + 1.79, 0.06), 0.132, 0.04, scale(wood, 0.8 + random() * 0.35), HK.wood, front);
    }
    for (const y of [0.38, 1.42]) m.beam(on(0, doorX - 0.42, F + y, 0.09), on(0, doorX, F + y, 0.09), 0.07, 0.025, trim, HK.wood, front);
    m.beam(on(0, doorX + 0.4, F + 0.03, -0.2), on(0, doorX + 0.4, F + 1.79, -0.2), 0.04, 0.42, scale(wood, 0.6), HK.wood, front);
  }

  /** A small window: a dark opening set back in a deep frame, lintel and sill running out past it, a lattice, two plank shutters. */
  const windowAt = (side: Side, a: number, y: number, ww: number, wh: number): void => {
    const n = normals[side]!;
    const light = wallLight(side, a, y + wh / 2);
    const piece = { up: n, lit: light };
    const P = (da: number, dy: number, out: number): V3 => on(side, a + da, y + dy, out);
    // (Far houses' openings stand a little further off the wall: at 300 m, 3 cm is within the depth buffer's grain.)
    const set = fine ? 0.035 : 0.07;
    m.quad(P(-ww / 2, 0, set), P(ww / 2, 0, set), P(ww / 2, wh, set), P(-ww / 2, wh, set), dark, HK.dark, [0, 0, ww, wh], light, n);
    for (const sgn of [-1, 1]) m.beam(P(sgn * (ww / 2 + 0.045), -0.02, 0.07), P(sgn * (ww / 2 + 0.045), wh + 0.02, 0.07), 0.09, 0.15, trim, trimKind, piece);
    m.beam(P(-ww / 2 - 0.3, wh + 0.055, 0.1), P(ww / 2 + 0.3, wh + 0.055, 0.1), 0.11, 0.22, trim, trimKind, piece);
    m.beam(P(-ww / 2 - 0.25, -0.035, 0.12), P(ww / 2 + 0.25, -0.035, 0.12), 0.07, 0.26, trim, trimKind, piece);
    if (!fine) {
      for (const sgn of [-1, 1]) m.beam(P(sgn * (ww / 2 + 0.13 + ww / 4), 0, 0.045), P(sgn * (ww / 2 + 0.13 + ww / 4), wh, 0.045), ww / 2, 0.035, pale, HK.wood, piece);
      return;
    }
    m.beam(P(-ww / 2 - 0.18, wh + 0.135, 0.12), P(ww / 2 + 0.18, wh + 0.135, 0.12), 0.05, 0.27, pale, trimKind, piece);
    for (let i = 0; i < 7; i++) {
      const da = ((i + 0.5) / 7 - 0.5) * (ww + 0.36);
      m.beam(P(da, wh - 0.05, 0.1), P(da, wh, 0.1), 0.045, 0.2, pale, HK.wood, piece);
    }
    for (const sgn of [-1, 1]) m.beam(P(sgn * ww * 0.5, -0.17, 0.06), P(sgn * ww * 0.5, -0.07, 0.06), 0.06, 0.12, trim, HK.wood, piece);
    for (let i = 1; i <= 3; i++) m.beam(P((i / 4 - 0.5) * ww, 0, 0.065), P((i / 4 - 0.5) * ww, wh, 0.065), 0.028, 0.03, trim, HK.wood, piece);
    for (const f of [0.3, 0.62]) m.beam(P(-ww / 2, wh * f, 0.07), P(ww / 2, wh * f, 0.07), 0.028, 0.03, trim, HK.wood, piece);
    for (const sgn of [-1, 1]) {
      const leaf = ww / 2;
      const plank = scale(pale, 0.85 + random() * 0.3);
      if (random() < 0.25) {
        // Half closed: swung out from the wall on its hinge.
        const swing = 1.1;
        const t = along[side]!;
        const da = sgn * (ww / 2 + 0.02 + (Math.cos(swing) * leaf) / 2);
        const out = 0.06 + (Math.sin(swing) * leaf) / 2;
        const across: V3 = [-Math.sin(swing) * sgn * t[0] + Math.cos(swing) * n[0], 0, -Math.sin(swing) * sgn * t[2] + Math.cos(swing) * n[2]];
        m.beam(P(da, 0, out), P(da, wh, out), leaf, 0.035, plank, HK.wood, { up: across, lit: light });
      } else {
        const da = sgn * (ww / 2 + 0.14 + leaf / 2);
        m.beam(P(da, 0, 0.045), P(da, wh, 0.045), leaf, 0.035, plank, HK.wood, piece);
        for (const f of [0.2, 0.8]) m.beam(P(da - leaf / 2, wh * f, 0.07), P(da + leaf / 2, wh * f, 0.07), 0.05, 0.02, trim, HK.wood, piece);
      }
    }
  };
  windowAt(0, w * 0.3, F + 0.95, 0.58, 0.7);
  if (small) {
    for (const sx of [-0.3, 0.3]) windowAt(0, sx * w, F + low + 0.45, 0.5, 0.42);
    for (const side of [1, 3] as const) windowAt(side, 0, F + low + 0.5, 0.5, 0.5);
  } else {
    for (const sx of [-0.36, 0.06, 0.32]) windowAt(0, sx * w, F + low + 0.8, 0.62, 0.78);
    for (const side of [1, 3] as const) windowAt(side, (random() - 0.5) * d * 0.4, F + low + 0.85, 0.55, 0.66);
    windowAt(2, (random() - 0.5) * w * 0.5, F + low + 0.85, 0.55, 0.66);
    if (fine) windowAt(2, -w * 0.27, F + 1.0, 0.5, 0.6);
  }
  // The ends of the floor joists show along the back wall.
  if (fine) for (let x = -w / 2 + 0.35; x < w / 2 - 0.2; x += 0.55) m.beam(on(2, x, F + low - 0.05, -0.05), on(2, x, F + low - 0.05, 0.11), 0.09, 0.11, darkWood, HK.wood, { lit: wallLight(2, x, F + low) });

  /** A long timber in lengths of about a stride, so that it follows the roof's sag. */
  const rail = (a: V3, b: V3, wide: number, deep: number, color: RGB, kind: number, options: { up?: V3; lit?: number } = {}): void => {
    const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const n = Math.max(1, Math.round(length / 1.3));
    const u0 = random() * 3;
    for (let i = 0; i < n; i++) m.beam(lerp3(a, b, i / n), lerp3(a, b, (i + 1) / n), wide, deep, color, kind, { ...options, u0: u0 + (i * length) / n });
  };
  /**
   * Roofing laid sheet by sheet (or strip by strip) from a top line to a bottom line: each with its
   * own cast, its lower end a little long or short; on a painted metal roof now and then one
   * replaced in bare zinc or rusted through; thatch with a thick shaggy edge.
   */
  const sheets = (q0: number, q1: number, top: (q: number) => V3, bottom: (q: number, extra: number) => V3, r: Roofing, u0: number, rows: number): void => {
    const sheet = r.sheet * (fine ? 1 : 2);
    const sheetMetal = Math.floor(r.kind) === HK.metal;
    for (let a = q0; a < q1 - 0.05; a += sheet) {
      const b = Math.min(a + sheet, q1);
      const extra = (random() - 0.5) * 2 * r.ragged + (random() < 0.06 ? r.ragged * 2 : 0);
      let color = scale(r.rgb, 0.9 + random() * 0.2);
      let kind = r.kind;
      if (sheetMetal && random() < 0.07) {
        const bare = random() < 0.5;
        color = bare ? rgb(0x9da1a4) : rgb(0x7a5038);
        kind = bare ? HK.metal : r.kind;
      }
      const ta = top(a);
      const tb = top(b);
      const ba = bottom(a, extra);
      const bb = bottom(b, extra);
      const run = Math.hypot(ba[0] - ta[0], ba[1] - ta[1], ba[2] - ta[2]);
      m.patch(1, rows, (s, t) => lerp3(lerp3(ta, tb, s), lerp3(ba, bb, s), t), (s, t) => [u0 + (a - q0) + s * (b - a), t * run], color, kind, [0, 1, 0]);
      if (r.kind === HK.thatch) {
        const outward: V3 = [ba[0] - ta[0], 0, ba[2] - ta[2]];
        m.quad(ba, bb, [bb[0], bb[1] - 0.22, bb[2]], [ba[0], ba[1] - 0.22, ba[2]], scale(r.rgb, 0.5), r.kind, [u0 + (a - q0), run, u0 + (b - q0), run + 0.22], 1, outward);
      }
    }
  };

  // The roof: two slopes, a ridge, bargeboards down the verges, rafters under the eaves.
  const x0 = -w / 2 - verge;
  const x1 = w / 2 + verge;
  for (const sz of [1, -1]) sheets(x0, x1, (x) => [x, R, 0], (x, e) => [x, roofY(hd + e), sz * (hd + e)], roof, sz > 0 ? SHEET_U : 3 * SHEET_U, fine ? 4 : 2);
  if (metal) {
    for (const sz of [1, -1]) {
      m.patch(fine ? 8 : 2, 1, (s, t) => [x0 + (x1 - x0) * s, roofY(0.26 * t) + 0.045 - 0.02 * t, sz * 0.26 * t], (s, t) => [(sz > 0 ? 5 : 7) * SHEET_U + (x1 - x0) * s, 0.26 * t], scale(roof.rgb, 0.92), roof.kind, [0, 1, 0]);
    }
  } else if (roof.kind === HK.slate) {
    rail([x0, R + 0.04, 0], [x1, R + 0.04, 0], 0.3, 0.09, scale(roof.rgb, 0.8), roof.kind);
  } else {
    const n = Math.max(2, Math.round((x1 - x0) / 1.3));
    for (let i = 0; i < n; i++) m.tube([x0 + ((x1 - x0) * i) / n, R + 0.03, 0], [x0 + ((x1 - x0) * (i + 1)) / n, R + 0.03, 0], 0.16, 0.16, 6, scale(roof.rgb, 0.8), roof.kind, { u0: i * 1.3 });
  }
  for (const xe of [x0 - 0.02, x1 + 0.02]) {
    for (const sz of [1, -1]) rail([xe, R - 0.07, 0], [xe, ye - 0.07, sz * hd], 0.035, 0.2, darkWood, HK.wood);
  }
  if (fine) {
    for (let x = -w / 2 + 0.3; x <= w / 2 - 0.2; x += 0.62) {
      for (const sz of [1, -1]) m.beam([x, roofY(d / 2 - 0.15) - 0.085, sz * (d / 2 - 0.15)], [x, roofY(hd - 0.03) - 0.085, sz * (hd - 0.03)], 0.07, 0.1, darkWood, HK.wood, { lit: -1 });
    }
    for (const sgn of [-1, 1]) {
      for (const z of [0, d * 0.27, -d * 0.27]) m.beam([sgn * (w / 2 - 0.1), roofY(z) - 0.13, z], [sgn * (w / 2 + verge - 0.05), roofY(z) - 0.13, z], 0.1, 0.12, darkWood, HK.wood, { lit: -1 });
    }
  }
  // On sheet roofs, poles laid across and stones to hold them down in the wind.
  if (metal) {
    for (const sz of [1, -1]) {
      for (const t of fine ? [0.3, 0.72] : [0.55]) {
        const z = sz * hd * t;
        rail([x0 + 0.25, roofY(z) + 0.04, z], [x1 - 0.25, roofY(z) + 0.04, z], 0.05, 0.05, rgb(0x8a7a55), HK.wood);
        for (let i = 0, count = fine ? 2 + Math.floor(random() * 3) : 1 + Math.floor(random() * 2); i < count; i++) {
          const size = 0.13 + random() * 0.1;
          const x = (random() - 0.5) * (w - 0.6);
          m.lathe(x, roofY(z) + 0.05, z, STONE.map(([r, y]) => [r * size, y * size] as const), fine ? 6 : 5, scale(rgb(0x77706a), 0.75 + random() * 0.4), HK.rock, { squash: [1, 0.7 + random() * 0.4], turn: random() * 6 });
        }
      }
    }
  }
  // Pumpkins ripening on the roof.
  if (fine && roof.kind !== HK.slate && random() < 0.6) {
    for (let i = 0, count = 2 + Math.floor(random() * 2); i < count; i++) {
      const z = hd * (0.45 + random() * 0.35);
      const size = 0.8 + random() * 0.45;
      m.lathe((random() - 0.5) * w * 0.7, roofY(z) + 0.01, z, ([[0.05, 0], [0.17, 0.06], [0.19, 0.14], [0.12, 0.22], [0.02, 0.25]] as const).map(([r, y]) => [r * size, y * size] as const), 8, random() < 0.55 ? rgb(0xc8792a) : rgb(0x8f8c3c), HK.plain);
    }
  }

  // The veranda: a lean-to roof off the front wall on round posts with capitals, a beam along them.
  sheets(-w / 2 - 0.4, w / 2 + 0.4, (x) => [x, yb, d / 2 + 0.02], (x, e) => [x, vRoofY(d / 2 + L + e), d / 2 + L + e], roof, 5 * SHEET_U, fine ? 2 : 1);
  const beamTop = vRoofY(postZ) - 0.04;
  const postLight = porchLight(F + 0.9, porch - 0.2);
  const posts = small ? 3 : 4;
  for (let i = 0; i < posts; i++) {
    const x = (i / (posts - 1) - 0.5) * (w - 0.5);
    if (fine) {
      m.box(x, F, postZ, 0.3, 0.1, 0.3, stone, HK.stone, { lit: postLight });
      m.tube([x, F + 0.1, postZ], [x, beamTop - 0.26, postZ], 0.085, 0.07, 7, darkWood, HK.wood, { lit: postLight });
      m.beam([x - 0.3, beamTop - 0.21, postZ], [x + 0.3, beamTop - 0.21, postZ], 0.16, 0.1, darkWood, HK.wood + 0.2, { lit: postLight });
    } else {
      m.beam([x, F, postZ], [x, beamTop - 0.16, postZ], 0.15, 0.15, darkWood, HK.wood, { lit: postLight });
    }
  }
  rail([-w / 2 - 0.2, beamTop - 0.08, postZ], [w / 2 + 0.2, beamTop - 0.08, postZ], 0.15, 0.16, darkWood, HK.wood, { lit: porchLight(beamTop, porch - 0.2) });
  if (fine) {
    for (let x = -w / 2 + 0.1; x <= w / 2; x += 0.8) m.beam([x, yb - 0.07, d / 2 + 0.02], [x, vRoofY(d / 2 + L - 0.05) - 0.07, d / 2 + L - 0.05], 0.06, 0.09, darkWood, HK.wood, { lit: -1 });
  }

  // Maize drying: cobs tied by their husks in bunches and hung along a pole under the veranda's roof.
  const poleY = beamTop - 0.3;
  const poleZ = postZ - 0.32;
  const maizeLight = porchLight(poleY - 0.25, porch - 0.5);
  if (fine) m.tube([-w / 2 + 0.3, poleY, poleZ], [w / 2 - 0.3, poleY, poleZ], 0.022, 0.022, 5, rgb(0x8a7a52), HK.wood, { lit: maizeLight });
  for (let x = -w / 2 + 0.55; x < w / 2 - 0.4; x += fine ? 0.3 + random() * 0.14 : 1.0 + random() * 0.5) {
    if (random() < 0.28) continue;
    const cast = blend(rgb(0xd9972a), rgb(0xc27a1e), random());
    if (!fine) {
      m.tube([x, poleY - 0.02, poleZ], [x, poleY - 0.5 - random() * 0.15, poleZ], 0.1, 0.06, 5, scale(cast, 0.85 + random() * 0.3), HK.maize, { lit: maizeLight, u0: 0 });
      continue;
    }
    for (let tier = 0, tiers = 3 + Math.floor(random() * 2); tier < tiers; tier++) {
      const top = poleY - 0.05 - tier * 0.085;
      for (let c = 0, cobs = 4 + Math.floor(random() * 2); c < cobs; c++) {
        const angle = (c / cobs) * Math.PI * 2 + tier * 0.9 + random() * 0.5;
        const lean = 0.07 + random() * 0.04;
        const length = 0.16 + random() * 0.05;
        const tone = random();
        const color = scale(blend(cast, tone > 0.9 ? rgb(0xe6c765) : rgb(0xe8b23c), tone * 0.6), 0.8 + random() * 0.35);
        // (A cob: thin where the husk ties it, fattest a third of the way down, blunt at the tip.)
        const head: V3 = [x + Math.cos(angle) * 0.025, top, poleZ + Math.sin(angle) * 0.025];
        const tip: V3 = [x + Math.cos(angle) * lean, top - length, poleZ + Math.sin(angle) * lean];
        const belly = lerp3(head, tip, 0.3);
        // (Seven sides: at five the cobs were flat-sided slats, close under the veranda.)
        m.tube(head, belly, 0.014, 0.031, 7, color, HK.maize, { lit: maizeLight, u0: 0 });
        m.tube(belly, tip, 0.031, 0.018, 7, color, HK.maize, { lit: maizeLight, u0: length * 0.3, caps: 2 });
      }
    }
  }

  // Firewood split and stacked on the veranda against the wall, its sawn ends outward.
  const fx0 = -w / 2 + 0.25;
  const fx1 = doorX - 0.85;
  const woodLight = porchLight(F + 0.4, 0.5);
  if (fx1 - fx0 > 0.8 && fine) {
    let y = F;
    for (let row = 0, rows = 5 + Math.floor(random() * 3); row < rows; row++) {
      let x = fx0 + random() * 0.05 + (row % 2) * 0.04;
      let thickest = 0;
      while (x < fx1 - row * 0.08) {
        const r = 0.035 + random() * 0.028;
        x += r;
        const length = 0.42 + random() * 0.1;
        m.tube([x, y + r, d / 2 + 0.05], [x, y + r, d / 2 + 0.05 + length], r, r * (0.9 + random() * 0.15), 6, scale(rgb(0x5a4632), 0.7 + random() * 0.5), HK.wood, {
          lit: woodLight,
          caps: 2,
          capKind: HK.logEnd,
          capRgb: scale(rgb(0xc2a273), 0.75 + random() * 0.4),
        });
        x += r + 0.004;
        thickest = Math.max(thickest, 2 * r);
      }
      y += thickest * 0.86;
    }
  } else if (fx1 - fx0 > 0.8) {
    m.box((fx0 + fx1) / 2, F, d / 2 + 0.3, fx1 - fx0, 0.55 + random() * 0.2, 0.48, rgb(0x8f7450), HK.logEnd, { lit: woodLight });
  }

  if (fine) {
    // By the door: a copper water pot, a low bench, a winnowing tray leaning on the wall, a doko basket.
    const pots = porchLight(F + 0.3, 0.4);
    m.lathe(doorX + 0.95, F, d / 2 + 0.4, [[0.07, 0], [0.15, 0.04], [0.2, 0.14], [0.19, 0.24], [0.11, 0.31], [0.07, 0.35], [0.075, 0.4], [0.11, 0.43]], 10, rgb(0xb5673a), HK.copper, { lit: pots });
    const bx = w * 0.12;
    m.beam([bx - 0.65, F + 0.4, d / 2 + 0.3], [bx + 0.65, F + 0.4, d / 2 + 0.3], 0.3, 0.05, wood, HK.wood, { lit: pots });
    for (const sgn of [-1, 1]) m.beam([bx + sgn * 0.55, F, d / 2 + 0.3], [bx + sgn * 0.55, F + 0.38, d / 2 + 0.3], 0.06, 0.26, wood, HK.wood, { lit: pots });
    m.tube([bx + 1.25, F + 0.3, d / 2 + 0.1], [bx + 1.25, F + 0.306, d / 2 + 0.124], 0.3, 0.3, 12, rgb(0xb09a62), HK.wicker, { lit: pots, caps: 3, u0: 0 });
    const dx = w * 0.42;
    const dz = d / 2 + 0.75;
    m.lathe(dx, F, dz, [[0.12, 0], [0.2, 0.25], [0.27, 0.5], [0.275, 0.53]], 9, rgb(0xa08a56), HK.wicker, { lit: pots });
    m.lathe(dx, F, dz, [[0, 0.5], [0.265, 0.5]], 9, dark, HK.dark, { lit: pots });
  }

  // A low shed for the buffalo against one end, of bare stone under its own lean-to roof.
  let shedSide = 0;
  if (!small && (fine || random() < 0.75)) {
    const sd = random() < 0.5 ? -1 : 1;
    shedSide = sd;
    const xa = sd * (w / 2 + 0.03);
    const xb = sd * (w / 2 + 2.6);
    const z0 = -d * 0.45;
    const z1 = d * 0.22;
    const hIn = 2.3;
    const hOut = 1.45;
    const top = (x: number): number => hIn + ((hOut - hIn) * (Math.abs(x) - w / 2)) / 2.6;
    const shedStone = rgb(0x7a7166);
    const cells = fine ? 3 : 1;
    m.patch(cells, fine ? 2 : 1, (s, t) => [xb, t * hOut, z0 + (z1 - z0) * s], (s, t) => [600 + s * (z1 - z0), t * hOut], shedStone, HK.stone, [sd, 0, 0]);
    for (const [z, out] of [[z1, 1], [z0, -1]] as const) {
      m.patch(cells, fine ? 2 : 1, (s, t) => [xa + (xb - xa) * s, t * top(xa + (xb - xa) * s), z], (s, t) => [620 + out * 10 + s * 2.6, t * top(xa + (xb - xa) * s)], shedStone, HK.stone, [0, 0, out]);
    }
    m.quad([xa + sd * 0.7, 0.02, z1 + 0.03], [xa + sd * 1.7, 0.02, z1 + 0.03], [xa + sd * 1.7, 1.25, z1 + 0.03], [xa + sd * 0.7, 1.25, z1 + 0.03], dark, HK.dark, [0, 0, 1, 1.25], 1, [0, 0, 1]);
    sheets(z0 - 0.3, z1 + 0.35, (z) => [xa, hIn + 0.22, z], (z, e) => [xb + sd * (0.35 + e), hOut + 0.1, z], house.roof === 2 ? ROOFS[2]! : ROOFS[1]!, 9 * SHEET_U, fine ? 2 : 1);
  }
  if (fine) {
    // A ladder of two poles leaning on the other end, up to the loft.
    const sd = shedSide === 0 ? 1 : -shedSide;
    const footAt = (dz: number): V3 => [sd * (w / 2 + 1.35), 0, 0.6 + dz];
    const headAt = (dz: number): V3 => [sd * (w / 2 + 0.14), eaveY - 0.5, 0.6 + dz];
    for (const dz of [-0.2, 0.2]) m.tube(footAt(dz), headAt(dz), 0.035, 0.03, 5, rgb(0x8f7a55), HK.wood);
    for (let t = 0.08; t < 0.95; t += 0.085) m.beam(lerp3(footAt(-0.2), headAt(-0.2), t), lerp3(footAt(0.2), headAt(0.2), t), 0.03, 0.03, rgb(0x7f6a48), HK.wood);
  }
}

/**
 * A round-ended house under a steep thatch (the old houses of the Gurung and Magar hills): mud
 * walls on a stone foot, red ochre to hip height and white clay above, one low door, a mud step
 * along the front.
 */
function buildRound(m: Mesher, house: House, random: () => number, fine: boolean): void {
  const half = (house.width - house.depth) / 2;
  const r = house.depth / 2;
  const n = fine ? 12 : 7;
  const F = 0.3;
  const top = 2.7;
  const over = 0.75;
  const eave = top - 0.38;
  const ridge = top + 1.9;
  const sun = sunInHouse(house);
  const wander = 0.03 + random() * 0.02;
  const o = random() * 90;
  m.warp = (x, y, z) => [
    x + wander * fbm2(y * 0.5 + o, z * 0.4 + 1.7, 2),
    y + 0.6 * wander * fbm2(x * 0.3 + o + 3.3, z * 0.3, 2) * clamp((y - 0.2) / 1.5, 0, 1) - 0.1 * clamp((y - eave) / (ridge - eave), 0, 1) * Math.max(1 - (x / (half + 0.4)) ** 2, 0),
    z + wander * fbm2(x * 0.4 + o + 7.1, y * 0.5 + 4.2, 2),
  ];
  /** The wall line, `grow` m outside it, round the house: x, z, outward x and z, and the distance run. */
  const outline = (grow: number): { x: number; z: number; nx: number; nz: number; run: number }[] => {
    const points: { x: number; z: number; nx: number; nz: number; run: number }[] = [];
    let run = 0;
    for (let end = 0; end < 2; end++) {
      for (let i = 0; i <= n; i++) {
        const t = -Math.PI / 2 + Math.PI * (end + i / n);
        const x = (end === 0 ? half : -half) + (r + grow) * Math.cos(t);
        const z = (r + grow) * Math.sin(t);
        const last = points[points.length - 1];
        if (last) run += Math.hypot(x - last.x, z - last.z);
        points.push({ x, z, nx: Math.cos(t), nz: Math.sin(t), run });
      }
    }
    // (Closed: the last point is the first again, a back wall further on.)
    const first = points[0]!;
    const last = points[points.length - 1]!;
    points.push({ ...first, run: run + Math.hypot(first.x - last.x, first.z - last.z) });
    return points;
  };
  const shade = (y: number, f: number): number => (f > 0.06 ? eave - (over * sun[1]) / f - y : 1);
  const band = (grow: number, y0: number, y1: number, color: RGB, kind: number, lit: boolean, rows = 1): void => {
    const points = outline(grow);
    const count = points.length - 1;
    const at = (s: number): { x: number; z: number; nx: number; nz: number; run: number } => points[Math.round(s * count)]!;
    m.patch(
      count,
      rows,
      (s, t) => [at(s).x, y0 + (y1 - y0) * t, at(s).z],
      (s, t) => [at(s).run + 8, y0 + (y1 - y0) * t],
      color,
      kind,
      (s) => [at(s).nx, 0, at(s).nz],
      lit ? (s, t) => shade(y0 + (y1 - y0) * t, at(s).nx * sun[0] + at(s).nz * sun[2]) : 1,
    );
  };
  band(0.22, -1.3, F, rgb(0x7f766a), HK.stone, false);
  band(0, F, top, rgb(0xe0dacb), HK.plaster + 0.4, true, fine ? 3 : 1);
  // The thatch: from a short ridge down to a rim 0.75 m past the wall, with a thick shaggy edge.
  const rim = outline(over);
  const count = rim.length - 1;
  const thatch = ROOFS[2]!.rgb;
  const pitch = Math.hypot(ridge - eave, r + over);
  m.patch(
    count,
    fine ? 4 : 2,
    (s, t) => {
      const p = rim[Math.round(s * count)]!;
      const apex = clamp(p.x, -half * 0.8, half * 0.8);
      return [apex + (p.x - apex) * t, ridge + (eave - ridge) * t, p.z * t];
    },
    (s, t) => [rim[Math.round(s * count)]!.run + 8, t * pitch],
    thatch,
    HK.thatch,
    (s) => {
      const p = rim[Math.round(s * count)]!;
      return [p.nx * 0.6, 0.8, p.nz * 0.6];
    },
  );
  band(over, eave - 0.26, eave, scale(thatch, 0.55), HK.thatch, false);
  // The door in the long front wall, a small window at the back, the mud step along the front.
  const trim = rgb(0x4a3526);
  const dark = rgb(0x17110d);
  const doorLit = shade(F + 1, sun[2]);
  const front = { up: [0, 0, 1] as V3, lit: doorLit };
  m.quad([-0.38, F + 0.02, r + 0.03], [0.38, F + 0.02, r + 0.03], [0.38, F + 1.7, r + 0.03], [-0.38, F + 1.7, r + 0.03], dark, HK.dark, [0, 0, 0.76, 1.7], doorLit, [0, 0, 1]);
  for (const sgn of [-1, 1]) m.beam([sgn * 0.46, F, r + 0.06], [sgn * 0.46, F + 1.78, r + 0.06], 0.15, 0.14, trim, HK.wood + 0.2, front);
  m.beam([-0.75, F + 1.84, r + 0.08], [0.75, F + 1.84, r + 0.08], 0.13, 0.2, trim, HK.wood + 0.2, front);
  const back = { up: [0, 0, -1] as V3, lit: shade(F + 1.3, -sun[2]) };
  m.quad([-0.25, 1.3, -r - 0.03], [0.25, 1.3, -r - 0.03], [0.25, 1.8, -r - 0.03], [-0.25, 1.8, -r - 0.03], dark, HK.dark, [0, 0, 0.5, 0.5], back.lit, [0, 0, -1]);
  for (const sgn of [-1, 1]) m.beam([sgn * 0.3, 1.26, -r - 0.05], [sgn * 0.3, 1.84, -r - 0.05], 0.09, 0.1, trim, HK.wood, back);
  for (const y of [1.24, 1.86]) m.beam([-0.42, y, -r - 0.06], [0.42, y, -r - 0.06], 0.08, 0.14, trim, HK.wood, back);
  m.box(0, 0, r + 0.5, Math.max(2 * half, 1.4) + 1.2, 0.34, 0.9, rgb(0x8e5c3e), HK.earth, { lit: doorLit });
}

/** Every house of the near village as one mesh of loose triangles, each standing on its pad. */
export function buildHouses(houses: readonly House[]): THREE.BufferGeometry {
  const m = new Mesher();
  houses.forEach((house, i) => {
    const random = createRandom(900 + i);
    m.seed = random();
    m.place(house.yaw, house.x, padHeight(house), house.z);
    const fine = Math.hypot(house.x, house.z) < FINE_RANGE;
    if (house.form === 2) buildRound(m, house, random, fine);
    else buildLong(m, house, random, fine);
  });
  return m.geometry();
}
