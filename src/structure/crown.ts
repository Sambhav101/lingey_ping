/**
 * The leafy top left on each bamboo pole of the swing: a living culm, cut a few days ago. At every node of the free top above the lashing a
 * whorl of thin branches leaves the culm (one long, the others short, alternate nodes facing
 * opposite ways), arches out and hangs; each carries short twigs on alternate sides, and each twig
 * a fan of narrow pointed blades that droop. Real blades (ten vertices each), not cards: the
 * nearest hang 7 m from the eye. Pure geometry into a PlantBuilder, so a crown is lit, glows
 * against the sun and bends in the breeze like every other plant (world/near/plants.ts), and is
 * carried by its own pole's sway as well (`carry`).
 */
import * as THREE from 'three/webgpu';
import { PIVOT_HEIGHT } from '../core/layout';
import { createRandom, type Random } from '../core/random';
import { SEAT } from '../sim/pose';
import { lerp3, rgb, type PlantBuilder, type RGB } from '../world/near/plantArrays';
import type { Culm } from './plan';

/** How far a pole's free top bends in the breeze (wind.ts: bigger = stiffer), and its branches and blades on it. */
export const CULM_STIFFNESS = 220;
export const CROWN_STIFFNESS = 60;
/** The lashing holds the culm this far past its crossing, m: nothing below moves, nothing branches. */
const HELD = 0.12;
/** No branch grows nearer the crossing than this, m along the culm (the lashing and its straw are there). */
const CLEAR = 0.4;

// Fresh bamboo leaf: deep to bright green, a few gone yellow or straw since the culm was cut.
const GREENS = [0x47672a, 0x52732e, 0x5d7e33, 0x678837, 0x73903c, 0x809842, 0x8fa049].map(rgb);
const TURNED = [0xa3a04e, 0xb5a45c].map(rgb);
const BRANCH = rgb(0x5c7034);
const TWIG = rgb(0x7a8c44);

const UP = new THREE.Vector3(0, 1, 0);
const DOWN = new THREE.Vector3(0, -1, 0);
const X = new THREE.Vector3(1, 0, 0);

/** What a pole's free top sways about: the point it is lashed at, and its own rhythm. */
export interface PoleSway {
  x: number;
  z: number;
  phase: number;
}

export function poleSway(culm: Culm, index: number): PoleSway {
  const p = culm.pointAt(culm.crossingAt, new THREE.Vector3());
  return { x: p.x, z: p.z, phase: (0.17 + index * 0.23) % 1 };
}

/** Free length of the culm above its lashing at distance s from the foot, m: the lift its sway goes by. */
export function freeLift(culm: Culm, s: number): number {
  return Math.max(s - culm.crossingAt - HELD, 0);
}

/**
 * Where no branch may reach (its twigs and blades stand out and hang another 0.4 m): down to the
 * crossbar anywhere, or in between the two crossings just over it.
 */
export function inTheSwing(p: THREE.Vector3): boolean {
  return p.y < PIVOT_HEIGHT + 0.1 || (Math.abs(p.x) < 0.7 && p.y < PIVOT_HEIGHT + 0.5);
}

/** Where no blade may hang: about the ropes where they leave the crossbar. */
function amongRopes(p: THREE.Vector3): boolean {
  return Math.abs(p.x) < SEAT.ropeHalfSpacing + 0.2 && p.y < PIVOT_HEIGHT + 0.45;
}

export interface CrownCount {
  branches: number;
  twigs: number;
  leaves: number;
}

/** A thin round stalk through `points` (three-sided: it is millimetres across), `lift0` m from the culm at its foot. */
function stalk(builder: PlantBuilder, points: THREE.Vector3[], r0: number, r1: number, c0: RGB, c1: RGB, sway: PoleSway, lift0: number, phase: number): void {
  const t = new THREE.Vector3();
  const n = new THREE.Vector3();
  const b = new THREE.Vector3();
  const first = builder.P.length / 3;
  const last = points.length - 1;
  let lift = lift0;
  for (let i = 0; i <= last; i++) {
    const p = points[i]!;
    t.subVectors(points[Math.min(i + 1, last)]!, points[Math.max(i - 1, 0)]!).normalize();
    n.crossVectors(t, Math.abs(t.y) < 0.95 ? UP : X).normalize();
    b.crossVectors(t, n);
    if (i > 0) lift += p.distanceTo(points[i - 1]!);
    const r = r0 + (r1 - r0) * (i / last);
    const c = lerp3(c0, c1, i / last);
    for (let k = 0; k < 3; k++) {
      const angle = (k / 3) * Math.PI * 2;
      const nx = n.x * Math.cos(angle) + b.x * Math.sin(angle);
      const ny = n.y * Math.cos(angle) + b.y * Math.sin(angle);
      const nz = n.z * Math.cos(angle) + b.z * Math.sin(angle);
      builder.vertex(p.x + nx * r, p.y + ny * r, p.z + nz * r, [nx, ny, nz], c, sway.x, sway.z, lift, phase);
    }
    if (i > 0) {
      const v = first + i * 3;
      for (let k = 0; k < 3; k++) {
        const k1 = (k + 1) % 3;
        builder.I.push(v - 3 + k, v - 3 + k1, v + k, v + k, v - 3 + k1, v + k1);
      }
    }
  }
}

/** Stations along a blade (fraction of its length) and its width at each (fraction of its greatest): lanceolate, long-pointed. */
const BLADE_AT = [0, 0.2, 0.45, 0.72, 1] as const;
const BLADE_WIDE = [0.2, 0.86, 1, 0.62, 0.03] as const;

/** One leaf blade from `at` along `dir`: arcs down toward its tip, channelled along the midrib, rolled its own way. */
function blade(builder: PlantBuilder, at: THREE.Vector3, dir: THREE.Vector3, length: number, width: number, colour: RGB, random: Random, sway: PoleSway, lift0: number, phase: number): void {
  const across = new THREE.Vector3().crossVectors(dir, UP);
  if (across.lengthSq() < 1e-4) across.copy(X);
  across.normalize().applyAxisAngle(dir, (random() - 0.5) * 1.7);
  const sag = (0.2 + 0.55 * random()) * length;
  const cup = 0.2 + 0.3 * random();
  const t = new THREE.Vector3();
  const n = new THREE.Vector3();
  const c = new THREE.Vector3();
  // One face is the upper one along the whole blade (decided at its middle), so its light does not flip half way.
  t.copy(dir).multiplyScalar(length).addScaledVector(DOWN, sag).normalize();
  const flip = n.crossVectors(across, t).y < 0 ? -1 : 1;
  const first = builder.P.length / 3;
  for (let i = 0; i < BLADE_AT.length; i++) {
    const v = BLADE_AT[i]!;
    c.copy(at).addScaledVector(dir, v * length).addScaledVector(DOWN, sag * v * v);
    t.copy(dir).multiplyScalar(length).addScaledVector(DOWN, 2 * sag * v).normalize();
    n.crossVectors(across, t).normalize().multiplyScalar(flip);
    const half = (width / 2) * BLADE_WIDE[i]!;
    // Darker at the stalk, paler toward the tip; the blades are the floppiest part, so they flutter most.
    const shade = 0.74 + 0.38 * v;
    const lift = lift0 + v * length * 1.6;
    for (const sign of [-1, 1]) {
      const nx = n.x - across.x * sign * 0.5;
      const ny = n.y - across.y * sign * 0.5;
      const nz = n.z - across.z * sign * 0.5;
      const l = Math.hypot(nx, ny, nz);
      const tone = shade * (1 + 0.06 * sign);
      builder.vertex(
        c.x + across.x * half * sign + n.x * half * cup,
        c.y + across.y * half * sign + n.y * half * cup,
        c.z + across.z * half * sign + n.z * half * cup,
        [nx / l, ny / l, nz / l],
        [colour[0] * tone, colour[1] * tone, colour[2] * tone],
        sway.x,
        sway.z,
        lift,
        phase,
      );
    }
    if (i > 0) {
      const k = first + i * 2;
      builder.I.push(k - 2, k - 1, k, k, k - 1, k + 1);
    }
  }
}

/** A blade's colour: `depth` 0 in the heart of the crown (darker), 1 at its outside. */
function leafColour(random: Random, depth: number): RGB {
  const turned = random() < 0.05;
  const base = turned ? TURNED[Math.floor(random() * TURNED.length)]! : GREENS[Math.floor(random() ** 1.3 * GREENS.length)]!;
  const light = (0.66 + 0.34 * depth) * (0.86 + 0.28 * random());
  return [base[0] * light, base[1] * light, base[2] * light];
}

/** How far down from its tip a pole still carries branches and leaves, m. */
const TOP = 0.9;

/** A twig with its fan of blades: alternate sides along it, one at its end. */
function twig(builder: PlantBuilder, from: THREE.Vector3, dir: THREE.Vector3, length: number, size: number, depth: number, random: Random, sway: PoleSway, lift0: number, phase: number, count: CrownCount): void {
  const points: THREE.Vector3[] = [];
  for (let j = 0; j <= 3; j++) {
    const u = (j / 3) * length;
    points.push(from.clone().addScaledVector(dir, u).addScaledVector(DOWN, (0.3 * u * u) / length));
  }
  stalk(builder, points, 0.0024, 0.0011, TWIG, TWIG, sway, lift0, phase);
  count.twigs++;
  const lateral = new THREE.Vector3().crossVectors(dir, UP);
  if (lateral.lengthSq() < 1e-4) lateral.copy(X);
  lateral.normalize();
  const blades = 4 + Math.floor(random() * 3);
  const d = new THREE.Vector3();
  const at = new THREE.Vector3();
  const tip = new THREE.Vector3();
  let side = random() < 0.5 ? 1 : -1;
  for (let i = 0; i < blades; i++) {
    const end = i === blades - 1;
    const f = end ? 1 : 0.2 + (0.8 * i) / (blades - 1);
    at.copy(from).addScaledVector(dir, f * length).addScaledVector(DOWN, 0.3 * f * f * length);
    d.copy(dir)
      .multiplyScalar(end ? 1 : 0.6)
      .addScaledVector(lateral, end ? 0.2 * (random() - 0.5) : side * (0.55 + 0.3 * random()))
      .addScaledVector(DOWN, 0.15 + 0.45 * random())
      .add(new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(0.3))
      .normalize();
    const long = (0.14 + 0.11 * random()) * size;
    if (amongRopes(at) || amongRopes(tip.copy(at).addScaledVector(d, long).addScaledVector(DOWN, 0.75 * long))) continue;
    blade(builder, at, d, long, long * (0.115 + 0.04 * random()), leafColour(random, depth), random, sway, lift0 + f * length, (phase + (random() - 0.5) * 0.06 + 1) % 1);
    count.leaves++;
    side = -side;
  }
}

/** The line of one branch from the culm at `from`: out at `azimuth` round the culm (its direction `along`), arching over and hanging. */
function branchLine(from: THREE.Vector3, along: THREE.Vector3, azimuth: number, length: number, radius: number, random: Random, atTip: boolean): THREE.Vector3[] {
  const e1 = new THREE.Vector3().crossVectors(along, Math.abs(along.y) < 0.95 ? UP : X).normalize();
  const e2 = new THREE.Vector3().crossVectors(along, e1);
  const side = e1.multiplyScalar(Math.cos(azimuth)).addScaledVector(e2, Math.sin(azimuth));
  // 40-60 degrees off the culm (the last sprays run on with it).
  const open = atTip ? 0.3 + 0.5 * random() : 0.7 + 0.35 * random();
  const d = along.clone().multiplyScalar(Math.cos(open)).addScaledVector(side, Math.sin(open));
  const hang = 0.7 + 0.6 * random();
  const start = from.clone().addScaledVector(side, radius);
  const points: THREE.Vector3[] = [];
  const segments = 10;
  for (let j = 0; j <= segments; j++) {
    const v = j / segments;
    points.push(start.clone().addScaledVector(d, v * length).addScaledVector(DOWN, length * hang * (0.18 * v * v + 0.3 * v * v * v)));
  }
  return points;
}

/** A branch along `line`: its stalk, twigs on alternate sides from a little way out, a spray of blades at its end. */
function branch(builder: PlantBuilder, line: THREE.Vector3[], radius: number, size: number, random: Random, sway: PoleSway, phase: number, count: CrownCount): void {
  stalk(builder, line, radius, 0.0018, BRANCH, TWIG, sway, 0, phase);
  count.branches++;
  const arc = [0];
  for (let i = 1; i < line.length; i++) arc.push(arc[i - 1]! + line[i]!.distanceTo(line[i - 1]!));
  const total = arc[arc.length - 1]!;
  const p = new THREE.Vector3();
  const t = new THREE.Vector3();
  const lateral = new THREE.Vector3();
  const d = new THREE.Vector3();
  const place = (u: number): void => {
    let i = 1;
    while (i < arc.length - 1 && arc[i]! < u) i++;
    t.subVectors(line[i]!, line[i - 1]!);
    p.copy(line[i - 1]!).addScaledVector(t, (u - arc[i - 1]!) / Math.max(arc[i]! - arc[i - 1]!, 1e-6));
    t.normalize();
    lateral.crossVectors(t, UP);
    if (lateral.lengthSq() < 1e-4) lateral.copy(X);
    lateral.normalize();
  };
  let side = random() < 0.5 ? 1 : -1;
  for (let u = Math.min(0.14 + 0.1 * random(), total * 0.3); u < total - 0.03; u += 0.043 + 0.037 * random()) {
    place(u);
    d.copy(t)
      .multiplyScalar(0.5 + 0.3 * random())
      .addScaledVector(lateral, side * (0.6 + 0.35 * random()))
      .addScaledVector(UP, 0.3 * (random() - 0.35))
      .normalize();
    twig(builder, p, d, (0.09 + 0.15 * random()) * (1 - 0.3 * (u / total)), size, 0.35 + 0.65 * (u / total), random, sway, u, phase, count);
    side = -side;
  }
  // Its end is itself a twig, running on.
  place(total);
  twig(builder, p, t, 0.08 + 0.08 * random(), size, 1, random, sway, total, phase, count);
}

/**
 * Grows the crown of one pole into `builder`: branches at every node of its free top from CLEAR
 * above the crossing, and a last spray at the tip. Nothing hangs among the ropes (`inTheSwing`).
 */
export function growCrown(builder: PlantBuilder, culm: Culm, seed: number, sway: PoleSway): CrownCount {
  const random = createRandom(seed);
  const count: CrownCount = { branches: 0, twigs: 0, leaves: 0 };
  // Leaves only at the very top: the last TOP metres of the pole carry branches, the rest is bare.
  const first = Math.max(culm.crossingAt + CLEAR, culm.length - TOP);
  const stations = culm.nodes.filter((s) => s > first && s < culm.length - 0.15);
  stations.push(culm.length - 0.03);
  const from = new THREE.Vector3();
  const along = new THREE.Vector3();
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  stations.forEach((s, k) => {
    culm.pointAt(s, from);
    along.subVectors(culm.pointAt(Math.min(s + 0.05, culm.length), a), culm.pointAt(s - 0.05, b)).normalize();
    const up = (s - first) / Math.max(culm.length - first, 1e-6);
    const atTip = k === stations.length - 1;
    builder.carrier = [freeLift(culm, s), sway.phase];
    // Alternate nodes face opposite ways; the long branch first, shorter ones either side of it.
    const facing = seed + k * Math.PI + (random() - 0.5) * 1.3;
    // (Two branches at a node, sometimes three: the tops were too full, twice over.)
    const many = atTip ? 2 : 2 + (random() < 0.5 ? 1 : 0);
    // Blades are largest low on the top and smaller toward the tip.
    const size = 1.12 - 0.3 * up;
    for (let n = 0; n < many; n++) {
      const length = (atTip ? 0.5 : 1.3 - 0.75 * up ** 1.2) * (n === 0 ? 1 : 0.42 + 0.3 * random()) * (0.8 + 0.4 * random());
      const beside = n === 0 ? 0 : (n % 2 === 1 ? 1 : -1) * Math.ceil(n / 2) * (0.5 + 0.5 * random());
      const phase = (sway.phase + 0.31 * n + 0.13 * k + random() * 0.2) % 1;
      for (let attempt = 0; attempt < 8; attempt++) {
        const line = branchLine(from, along, facing + beside + attempt * 2.1, length, culm.radiusAt(s) * 0.9, random, atTip);
        // (Tried again facing another way; a branch that fits nowhere is left off.)
        if (line.slice(1).some(inTheSwing)) continue;
        branch(builder, line, Math.min(0.0034 + 0.0028 * length, culm.radiusAt(s) * 0.4), size, random, sway, phase, count);
        break;
      }
    }
  });
  builder.carrier = null;
  return count;
}
