/**
 * The meadow's grass as one static mesh of real blades (no cards): grazed short grass in tufts,
 * taller tussocks, a few seed stems and wildflowers, rank grass and tussocks over the brow and tufts
 * on the ledges and slope below it. Dense by the swing, thinning (and each blade widening, so the
 * cover per pixel stays similar) outward. The meadow thins out over the brow into the tufts of the slope. Pure: returns typed arrays, unit tested.
 */
import { createRandom } from '../../core/random';
import { fbm2 } from '../../core/random';
import { beyondBrow, browAhead } from '../terrain';
import { trodden } from './cover';
import { CHAUTARA, nearHeight, PATH_HALF_WIDTH, pathDistance, sunShade, wear } from './layout';
import { PlantBuilder, lerp3, rgb } from './plantArrays';

export interface BladeField {
  position: Float32Array;
  normal: Float32Array;
  color: Float32Array;
  /** (rootX, rootZ, lift above root, phase) per vertex, for the sway. */
  sway: Float32Array;
  index: Uint32Array;
  blades: number;
  flowers: number;
}

export interface GrassOptions {
  /** Blades per m² by the swing. */
  density: number;
  /** Radius where density starts to fall as 1/r². */
  core: number;
  /** No grass past this radius. */
  radius: number;
  seed: number;
}

export const GRASS_DEFAULTS: GrassOptions = { density: 620, core: 6, radius: 46, seed: 7 };

/** Blades per m² at distance r. */
export function grassDensity(r: number, o: GrassOptions = GRASS_DEFAULTS): number {
  if (r > o.radius) return 0;
  return o.density * Math.min(1, (o.core / Math.max(r, 0.01)) ** 2);
}

// Olive, never lime (ART.md: hue 60-85°, saturation < 45%), drying to straw at the tips.
const ROOT = rgb(0x424b22);
const GREEN = rgb(0x62733a);
const OLIVE = rgb(0x808848);
const STRAW = rgb(0xa9995f);
const PALE = rgb(0xc2b484);
/** Foot of a tall tussock blade: its whole length shows, so it is not dark like the turf's roots. */
const TUSSOCK_ROOT = rgb(0x5e6a34);
const FLOWERS = [rgb(0xe8c33c), rgb(0xeee8d8), rgb(0x9c84b8), rgb(0xd9a22e), rgb(0xe08a1c)];

/** The middle of the swing's track, where no blade roots (x across, z along the track, m). */
export function onBareTrack(x: number, z: number): boolean {
  return Math.abs(x) < 0.32 && Math.abs(z) < 2.1;
}

export function buildGrassField(options: Partial<GrassOptions> = {}): BladeField {
  const o = { ...GRASS_DEFAULTS, ...options };
  const random = createRandom(o.seed);
  const builder = new PlantBuilder();
  const { I } = builder;
  let blades = 0;
  let flowers = 0;
  /** Sunlight reaching the plant being built (the baked shadows of the trees by the swing; the village's crowns and houses shade it from its map: plants.ts `cover`). */
  let shade = 1;

  const vertex = builder.vertex.bind(builder);

  /**
   * Nothing grows on the trodden earth of the footpaths and the yards (cover.ts): a tuft rooted
   * there is built and then taken out again, so the dice roll on exactly as they would without it.
   */
  let undo: number[] | null = null;
  const end = (): void => {
    if (!undo) return;
    builder.P.length = undo[0]!;
    builder.N.length = undo[1]!;
    builder.C.length = undo[2]!;
    builder.S.length = undo[3]!;
    I.length = undo[4]!;
    blades = undo[5]!;
    flowers = undo[6]!;
    undo = null;
  };
  const begin = (x: number, z: number): void => {
    end();
    if (Math.hypot(x, z) > 7 && trodden(x, z) > 0.5 + 0.2 * fbm2(x * 1.9 + 3.3, z * 1.9, 2)) undo = [builder.P.length, builder.N.length, builder.C.length, builder.S.length, I.length, blades, flowers];
  };

  /** One curved, tapering blade from (x, y, z). */
  function blade(x: number, y: number, z: number, height: number, width: number, segments: number, tint: number[], tip: number[], phase: number, root: number[] = ROOT): void {
    const yaw = random() * Math.PI * 2;
    const lean = 0.3 + random() * 0.75;
    const fx = Math.cos(yaw);
    const fz = Math.sin(yaw);
    // The blade's flat face turns a little away from its lean.
    const twist = yaw + Math.PI / 2 + (random() - 0.5) * 0.9;
    const sx = Math.cos(twist) * width * 0.5;
    const sz = Math.sin(twist) * width * 0.5;
    // Lit like a soft upward surface, so both faces read alike (it is drawn double-sided).
    const n = [fx * 0.35, 0.94, fz * 0.35];
    let first = -1;
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      const bend = lean * t * t * height;
      const px = x + fx * bend;
      const pz = z + fz * bend;
      const py = y + height * t * (1 - 0.25 * lean * t);
      const raw = t < 0.5 ? lerp3(root, tint, t * 2) : lerp3(tint, tip, (t - 0.5) * 2);
      const c = [raw[0] * shade, raw[1] * shade, raw[2] * shade];
      const taper = 1 - t ** 1.6;
      if (i === segments) {
        const v = vertex(px, py, pz, n, c, x, z, py - y, phase);
        I.push(first + 2 * (i - 1), first + 2 * (i - 1) + 1, v);
      } else {
        const a = vertex(px - sx * taper, py, pz - sz * taper, n, c, x, z, py - y, phase);
        vertex(px + sx * taper, py, pz + sz * taper, n, c, x, z, py - y, phase);
        if (i === 0) first = a;
        else I.push(a - 2, a - 1, a, a, a - 1, a + 1);
      }
    }
    blades += 1;
  }

  /** A small five-petal head on a thin stem. */
  function flower(x: number, y: number, z: number, height: number, petal: number[], phase: number): void {
    blade(x, y, z, height, 0.0025, 3, GREEN, OLIVE, phase);
    const hx = x + (random() - 0.5) * 0.02;
    const hz = z + (random() - 0.5) * 0.02;
    const hy = y + height;
    const r = 0.008 + random() * 0.008;
    const up = [0, 1, 0];
    const centre = vertex(hx, hy + 0.002, hz, up, lerp3(petal, [0.35, 0.25, 0.05], 0.5), x, z, height, phase);
    const turn = random() * Math.PI;
    const ring: number[] = [];
    for (let k = 0; k < 10; k++) {
      const a = turn + (k / 10) * Math.PI * 2;
      const rr = k % 2 === 0 ? r : r * 0.45;
      ring.push(vertex(hx + Math.cos(a) * rr, hy - 0.002 * (k % 2), hz + Math.sin(a) * rr, up, petal, x, z, height, phase));
    }
    for (let k = 0; k < 10; k++) I.push(centre, ring[(k + 1) % 10]!, ring[k]!);
    flowers += 1;
  }

  // Tufts: candidates uniform in the disc, kept with probability density(r) / peak.
  const bladesPerTuft = 7;
  const area = Math.PI * o.radius * o.radius;
  const candidates = Math.round((area * o.density) / bladesPerTuft);
  for (let n = 0; n < candidates; n++) {
    const r = o.radius * Math.sqrt(random());
    const a = random() * Math.PI * 2;
    if (random() > grassDensity(r, o) / o.density) continue;
    const cx = r * Math.sin(a);
    const cz = -r * Math.cos(a);
    const worn = wear(cx, cz);
    if (random() < worn * 1.15) continue;
    // The meadow runs on over the brow and down the slope under the forward swing, seen close from
    // the top of the swing, thinning a little as the turf gives way to rank grass and scrub.
    const past = beyondBrow(cx, cz);
    if (past > 0 && random() < Math.min(past / 14, 0.8)) continue;
    // Nothing grows on the stone-laid footpaths (a ragged edge) or on the chautara.
    if (cz > 5 && (pathDistance(cx, cz) < PATH_HALF_WIDTH * (0.75 + 0.5 * random()) || Math.hypot(cx - CHAUTARA.x, cz - CHAUTARA.z) < CHAUTARA.half * 1.45)) continue;
    begin(cx, cz);
    const ground = nearHeight(cx, cz);
    shade = 0.35 + 0.65 * sunShade(cx, ground, cz);
    // Patchy meadow: greener hollows, drier straw patches, short grazed ground.
    // (Stronger and at three sizes: at the old strength the hilltop read as one even lawn.)
    const dry = Math.min(1, Math.max(0, 0.5 + 0.8 * fbm2(cx / 3.1 + 11.3, cz / 3.1 - 4.2, 3) + 0.6 * fbm2(cx / 11 - 3.3, cz / 11 + 8.2, 2) + 0.3 * fbm2(cx / 0.9 + 5.1, cz / 0.9 - 1.7, 2)));
    /** Straw-dry patches where the turf is thin over rock, and dark damp ones in the hollows. */
    const straw = Math.max(0, (dry - 0.72) / 0.28);
    const damp = Math.max(0, (0.22 - dry) / 0.22);
    const lush = 0.5 + 0.5 * fbm2(cx / 1.3 - 7.1, cz / 1.3 + 2.9, 2);
    // Uneven: cropped lawns, rank patches the animals leave, and the odd tall tussock.
    const rank = Math.max(0, fbm2(cx / 5.3 + 21.7, cz / 5.3 - 13.1, 3));
    const tussock = random() < 0.012 + 0.09 * rank ? 2 + random() * 1.6 : 1;
    const grazed = (0.4 + 0.5 * lush + 1.3 * rank - 0.35 * worn) * tussock;
    const widen = Math.max(1, r / o.core) ** 0.75;
    const segments = r < 4 ? 4 : r < 10 ? 3 : 2;
    const spread = 0.05 + random() * 0.06;
    const count = Math.max(2, Math.round(bladesPerTuft * (0.6 + random() * 0.8) * (1 - worn * 0.6)));
    for (let b = 0; b < count; b++) {
      const bx = cx + (random() - 0.5) * spread * 2;
      const bz = cz + (random() - 0.5) * spread * 2;
      // The middle of the track is bare: no stray blade from a tuft at its edge roots there.
      if (onBareTrack(bx, bz)) continue;
      const seedStem = random() < 0.025;
      // Broad low leaves (plantain, clover) lie nearly flat between the blades.
      const broad = !seedStem && random() < 0.14;
      const height = seedStem
        ? 0.3 + random() * 0.22
        : broad
          ? 0.035 + random() * 0.03
          : (0.05 + random() * 0.14) * grazed * (0.7 + 0.6 * random());
      const width = (seedStem ? 0.002 : broad ? 0.012 + random() * 0.01 : 0.004 + random() * 0.004) * widen;
      const tone = random();
      const green = lerp3(GREEN, OLIVE, Math.min(1, tone * 0.8 + dry * 0.5));
      const tint = broad ? lerp3(ROOT, GREEN, 0.6 + tone * 0.4) : lerp3(lerp3(green, STRAW, straw * (0.45 + 0.4 * tone)), ROOT, damp * 0.35);
      const dryTip = Math.min(1, dry * 0.9 + random() * 0.5 + straw * 0.4);
      const tip = seedStem ? PALE : broad ? lerp3(GREEN, OLIVE, tone) : lerp3(lerp3(OLIVE, tussock > 1 ? PALE : STRAW, dryTip), GREEN, damp * 0.5);
      blade(bx, ground - 0.01, bz, Math.max(height, 0.03), width, seedStem ? Math.max(segments, 3) : segments, seedStem ? STRAW : tint, tip, random());
    }
  }

  // Rank, ungrazed grass and tussocks over the brow, where the animals do not go: the roll of the
  // ground reads by its texture, not as a drawn line. Sparser across the track.
  for (let n = 0; n < 2600; n++) {
    const cx = (random() - 0.5) * 2 * Math.min(o.radius, 44);
    if (Math.abs(cx) < 1.2 && random() < 0.75) continue;
    const cz = -browAhead(cx) + 0.8 - random() ** 1.4 * 6;
    if (Math.hypot(cx, cz) > o.radius || wear(cx, cz) > 0.3) continue;
    begin(cx, cz);
    const ground = nearHeight(cx, cz);
    shade = 0.35 + 0.65 * sunShade(cx, ground, cz);
    const widen = Math.max(1, Math.hypot(cx, cz) / o.core) ** 0.75;
    const count = 6 + Math.floor(random() * 8);
    const tall = 0.3 + random() * 0.55;
    for (let b = 0; b < count; b++) {
      const bx = cx + (random() - 0.5) * 0.3;
      const bz = cz + (random() - 0.5) * 0.3;
      if (onBareTrack(bx, bz)) continue;
      const tip = lerp3(STRAW, PALE, random());
      blade(bx, ground - 0.02, bz, tall * (0.6 + random() * 0.5), 0.004 * widen, 3, lerp3(GREEN, STRAW, random() * 0.7), tip, random());
    }
  }

  // Big tussocks in clumps over the roll of the brow, where the seated eye's line of sight
  // leaves the ground (a few metres beyond the hanging seat): the edge of the meadow is a ragged line of grass heads, never a ruled one.
  for (let n = 0; n < 400; n++) {
    const cx = (random() - 0.5) * 64;
    if (Math.abs(cx) < 1.3) continue;
    if (fbm2(cx / 2.4 + 5.5, 3.3, 2) < -0.08 && random() < 0.8) continue;
    const cz = -browAhead(cx) - 2.5 - random() ** 1.3 * 7;
    if (Math.hypot(cx, cz) > o.radius || wear(cx, cz) > 0.2) continue;
    begin(cx, cz);
    const ground = nearHeight(cx, cz);
    shade = 0.35 + 0.65 * sunShade(cx, ground, cz);
    const widen = Math.max(1, Math.hypot(cx, cz) / o.core) ** 0.75;
    const count = 20 + Math.floor(random() * 16);
    const tall = 0.5 + random() ** 1.5 * 0.75;
    const green = random() * 0.8;
    for (let b = 0; b < count; b++) {
      const bx = cx + (random() - 0.5) * 0.4;
      const bz = cz + (random() - 0.5) * 0.4;
      blade(bx, ground - 0.03, bz, tall * (0.45 + random() * 0.6), (0.012 + 0.014 * random()) * widen, 4, lerp3(GREEN, STRAW, green * random()), lerp3(STRAW, PALE, random()), random(), TUSSOCK_ROOT);
    }
  }

  // Tufts across the slope below the brow, seen close from the top of the forward swing: scale for the first 60 m.
  for (let n = 0; n < 10000; n++) {
    const cx = (random() - 0.5) * 120;
    const cz = -browAhead(cx) - 3 - random() ** 1.6 * 70;
    begin(cx, cz);
    const ground = nearHeight(cx, cz);
    shade = 0.35 + 0.65 * sunShade(cx, ground, cz);
    const far = Math.max(1, -ground / 5);
    const count = 5 + Math.floor(random() * 6);
    const tall = (0.25 + random() * 0.5) * Math.min(far, 2.2);
    for (let b = 0; b < count; b++) {
      const bx = cx + (random() - 0.5) * 0.35 * far;
      const bz = cz + (random() - 0.5) * 0.35 * far;
      const tip = lerp3(STRAW, PALE, random());
      blade(bx, nearHeight(bx, bz) - 0.03, bz, tall * (0.6 + random() * 0.5), 0.006 * far ** 1.2, 2, lerp3(GREEN, STRAW, random() * 0.8), tip, random(), TUSSOCK_ROOT);
    }
  }
  end();
  shade = 1;

  // Wildflowers: a few loose patches near the swing, none on the track.
  // (More of them, and smaller patches too: the hilltop is what the resting eye sees most of.)
  const patches = 28;
  for (let p = 0; p < patches; p++) {
    const r = 3 + random() * 22;
    const a = random() * Math.PI * 2;
    const px = r * Math.sin(a);
    const pz = -r * Math.cos(a);
    const petal = FLOWERS[Math.floor(random() * FLOWERS.length)]!;
    const many = 8 + Math.floor(random() * 26);
    for (let k = 0; k < many; k++) {
      const fx = px + (random() - 0.5) * 2.4;
      const fz = pz + (random() - 0.5) * 2.4;
      if (wear(fx, fz) > 0.2 || beyondBrow(fx, fz) > -0.3) continue;
      flower(fx, nearHeight(fx, fz) - 0.005, fz, 0.07 + random() * 0.14, petal, random());
    }
  }

  // Weeds in the turf: flat rosettes of broad leaves (dock, plantain) and darker ferny sprays,
  // thicker where the ground is damp and ungrazed.
  for (let n = 0; n < 1000; n++) {
    const r = 1.5 + random() ** 0.8 * Math.min(o.radius - 1.5, 30);
    const a = random() * Math.PI * 2;
    const px = r * Math.sin(a);
    const pz = -r * Math.cos(a);
    if (wear(px, pz) > 0.2 || beyondBrow(px, pz) > 2 || (pz > 5 && pathDistance(px, pz) < PATH_HALF_WIDTH * 1.2)) continue;
    if (fbm2(px / 4.1 + 31.3, pz / 4.1 - 9.9, 2) < -0.05 && random() < 0.7) continue;
    const ground = nearHeight(px, pz);
    shade = 0.35 + 0.65 * sunShade(px, ground, pz);
    const widen = Math.max(1, r / o.core) ** 0.5;
    const fern = random() < 0.35;
    const leaves = fern ? 9 + Math.floor(random() * 6) : 5 + Math.floor(random() * 5);
    const size = fern ? 0.12 + random() * 0.16 : 0.05 + random() * 0.08;
    const phase = random();
    for (let b = 0; b < leaves; b++) {
      const tone = random();
      blade(px + (random() - 0.5) * 0.03, ground - 0.006, pz + (random() - 0.5) * 0.03, size * (0.6 + 0.5 * random()), (fern ? 0.012 : 0.022 + random() * 0.016) * widen, 3, lerp3(ROOT, GREEN, fern ? 0.35 + tone * 0.3 : 0.6 + tone * 0.4), lerp3(GREEN, OLIVE, tone * (fern ? 0.4 : 1)), phase);
    }
  }

  return { ...builder.arrays(), blades, flowers };
}
