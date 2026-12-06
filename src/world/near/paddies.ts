/**
 * The rice terraces of the near ground, painted per pixel from the step count (layout.ts
 * `terrace`) on the mesh's own treads and walls, which the sun lights (ground.ts, stepMesh.ts).
 * Across one step, going downhill:
 * - the foot of the wall above: damp, rank, in its shade;
 * - the paddy, cut into plots by earth bunds, here and there split lengthwise too;
 * - the lip: a thin bund of dry grass;
 * - the riser: turf, earth and stone, darker toward its foot.
 * Every edge is as wide as the pixel at least, and where steps are only a few pixels apart they give
 * way to their mean: nothing here repeats at or below the pixel's size.
 */
import { color, float, floor, fract, hash, mix, positionWorld, select, smoothstep } from 'three/tsl';
import type { N } from '../../render/tsl';
import { LIP } from './layout';

/** The share of the paddies still green; up to RIPE_TO they stand ripe gold, then stubble, then ploughed. */
const GREEN_SHARE = 0.3;
const RIPE_TO = 0.82;

export interface PaddyInput {
  /** Step count here, and how many steps one pixel spans (taken in uniform control flow). */
  step: N;
  stepsAcross: N;
  /** Metres one pixel spans on the ground (likewise). */
  pixel: N;
  /** Samples of the baked noise: features of a few metres, of half a metre, of a few centimetres. */
  broad: N;
  mid: N;
  close: N;
}

export function paddyColor({ step, stepsAcross, pixel, broad, mid, close }: PaddyInput): N {
  const p = positionWorld;
  // (The count from 4096 up: what is hashed must stay positive.)
  const t: N = step.add(4096);
  const k: N = floor(t);
  const f: N = fract(t);
  const soft: N = stepsAcross.mul(0.7).max(0.006);
  const edge = (at: N | number): N => smoothstep(float(at).sub(soft), float(at).add(soft), f);

  // Plots: each step is parted by bunds at its own spacing, on a grid turned off both the contours
  // and the mesh (a field's end is seldom square to its wall).
  const length: N = hash(k.mul(3).add(1)).mul(10).add(11);
  const wander: N = broad.b.sub(0.5).mul(0.35);
  const u: N = p.x.mul(0.83).add(p.z.mul(0.56)).div(length).add(hash(k.mul(5).add(2)).mul(7)).add(wander).add(64);
  const v: N = p.z.mul(0.83).sub(p.x.mul(0.56)).div(length).add(hash(k.mul(7).add(3)).mul(7)).sub(wander).add(64);
  const plot: N = k.mul(131).add(floor(u).mul(17)).add(floor(v).mul(1009));
  // Some are split along the step as well, into a wider and a narrower bed.
  const split: N = hash(plot.add(7)).mul(0.24).add(0.24);
  const splits: N = hash(plot.add(19)).greaterThan(0.7).toFloat();
  /** 1 below the lengthwise bund. */
  const past: N = edge(split);
  const half: N = past.mul(splits);
  const id: N = plot.mul(2).add(select(f.greaterThan(split), splits, float(0)));

  // Late October, the rice harvest: paddies still deep green or ripe gold, some cut to pale
  // stubble, a few ploughed. One holding's neighbouring fields are often at the same work, so the
  // colours come in patches. (Strong: the tone curve takes some of it back. Without strong
  // colour the terrace fields looked bare, and a half-green mix was too green.)
  const holding: N = floor(p.x.div(34).add(broad.g).add(64)).mul(13).add(floor(p.z.div(34).add(broad.r).add(64)).mul(7919)).add(floor(k.div(3)).mul(977));
  const roll: N = select(hash(id.add(5)).greaterThan(0.45), hash(holding), hash(id.add(11)));
  const shade: N = hash(id.add(31));
  const green: N = mix(color(0x485e22), color(0x748a30), shade);
  const gold: N = mix(color(0xae9028), color(0xd2b044), shade);
  const ripe: N = mix(green, gold, smoothstep(GREEN_SHARE - 0.02, GREEN_SHARE + 0.02, roll));
  const cut: N = mix(ripe, color(0xb49a58), smoothstep(RIPE_TO - 0.02, RIPE_TO + 0.02, roll));
  const own: N = mix(cut, color(0x855a34), smoothstep(0.93, 0.95, roll));
  const grown: N = own
    .mul(broad.a.mul(0.2).add(0.96))
    .mul(mid.a.mul(0.24).add(0.88))
    .mul(close.g.mul(0.2).add(0.9));
  // (Standing water gone, the crop thins and browns in patches.)
  const crop: N = mix(grown, color(0x8a7230), smoothstep(0.55, 0.95, mid.g.mul(0.5).add(broad.r.mul(0.5))).mul(0.22));

  // The foot of the wall above, damp and rank in its shade.
  const foot: N = smoothstep(0, soft.add(0.12), f).oneMinus();
  const tread: N = mix(crop, color(0x2c3a14), foot.mul(0.55));
  // Bunds across the paddy, and the lengthwise one.
  const metres: N = fract(u).min(fract(u).oneMinus()).min(fract(v).min(fract(v).oneMinus())).mul(length);
  const crossBund: N = smoothstep(0.25, pixel.add(0.55), metres).oneMinus().mul(smoothstep(2.5, 1, pixel));
  const bundColor: N = mix(color(0x4c5624), color(0x93823e), mid.g);
  // (The lengthwise one is a low step of its own: a lit edge, and shade just under it.)
  const lengthBund: N = edge(split.sub(0.04)).sub(past).mul(splits);
  const lengthShade: N = past.sub(edge(split.add(0.05))).mul(splits);
  const parted: N = mix(tread.mul(half.mul(-0.08).add(1)), bundColor, crossBund.mul(0.85));
  const paddy: N = mix(mix(parted, color(0x34391e), lengthShade.mul(0.55)), color(0x9a8c50), lengthBund.mul(0.8));
  // The lip: dry grass on the outer bund, a thin light line along the top of the wall, thick in
  // places and grazed away in others. (Its patches, and the scrub's, come from the broad sample:
  // the finer one repeats every few metres and beaded every lip like a dotted line.)
  const ragged: N = mid.b.sub(0.5).mul(0.03);
  const tuft: N = smoothstep(0.35, 0.65, broad.r);
  const lip: N = edge(ragged.add(LIP - 0.075));
  const lipColor: N = mix(color(0x66722e), color(0xa8944a), tuft).mul(close.r.mul(0.16).add(0.92));
  const topped: N = mix(paddy, lipColor, lip.mul(tuft.mul(0.5).add(0.45)));
  // The wall: mostly turf, earth and stone showing; one plot's wall grassed over, the next one's
  // bare. (Dark: a wall that faces the low sun takes nearly three times the light a tread does.)
  const bare: N = smoothstep(0.38, 0.86, mid.g.add(hash(plot.add(23)).sub(0.5).mul(1.1)));
  const turf: N = mix(color(0x263412), color(0x4c561e), smoothstep(0.3, 0.7, mid.a));
  const earth: N = mix(color(0x433322), color(0x3f3d33), smoothstep(0.4, 0.7, broad.r));
  const down: N = smoothstep(LIP, 1, f);
  const wall: N = mix(turf, earth, bare).mul(mix(float(0.92), float(0.55), down)).mul(close.b.mul(0.4).add(0.8));
  // Scrub rooted in the wall, in long patches.
  const scrub: N = smoothstep(0.55, 0.72, broad.a.mul(0.7).add(mid.g.mul(0.3)));
  const riser: N = mix(wall, color(0x1c2710).mul(close.r.mul(0.6).add(0.7)), scrub.mul(0.85));
  const stepped: N = mix(topped, riser, edge(ragged.add(LIP + 0.012)));

  // Where the steps cannot be told apart (far off, or edge-on): one tone over broad patches. (Not
  // each step's own crop: sub-pixel steps of unlike colours broke up into brickwork.)
  const mean: N = mix(color(0x93802e), color(0x5c6428), smoothstep(0.3, 0.7, broad.a)).mul(mid.a.mul(0.2).add(0.9));
  return mix(stepped, mean, smoothstep(0.16, 0.4, stepsAcross));
}
