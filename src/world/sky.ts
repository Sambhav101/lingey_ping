/**
 * Sky radiance and the colour of distant haze, as TSL functions of a world direction. The sky dome,
 * the image-based light and the aerial-perspective fog all call these, so a ridge fading into haze
 * fades to exactly the sky behind it.
 */
import * as THREE from 'three/webgpu';
import { Fn, If, atan, color, dot, float, floor, fract, fwidth, hash, int, max, mix, pow, select, smoothstep, texture, uniformArray, vec2, vec3 } from 'three/tsl';
import { SUN_COLOR, SUN_DIRECTION } from '../core/sun';
import { turnBack, type Air } from './air';
import type { N } from '../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

export const SUN = new THREE.Vector3(SUN_DIRECTION.x, SUN_DIRECTION.y, SUN_DIRECTION.z).normalize();
export const sunDirection = vec3(SUN.x, SUN.y, SUN.z);

/** Linear radiance scale of the sky; the sun's DirectionalLight intensity is set against it. */
export const SKY_SCALE = 1.0;

// Deep clean blue zenith, pale grey-blue horizon (ART.md section 2), warm sun.
const zenith = color(0x2f62ae);
const midSky = color(0x6696d2);
const horizon = color(0xc6d4e2);
const warmHorizon = color(0xf0dcc0);
const sunTint = color(SUN_COLOR);

/** Henyey-Greenstein phase, unnormalised: the bright glow round the sun. */
const glow = (cosAngle: N, g: number): N =>
  float((1 - g * g) / (4 * Math.PI)).div(pow(float(1 + g * g).sub(cosAngle.mul(2 * g)), 1.5));

/** Sky radiance seen along unit direction `dir` (no sun disc). */
export const skyRadiance = Fn(([dir]: [N]) => {
  const up = max(dir.y, 0);
  const cosSun = dot(dir, sunDirection);
  // Two-stage gradient: a thin pale band at the horizon over a clean blue dome.
  const lower = pow(float(1).sub(up), 7);
  const upper = pow(float(1).sub(up), 2.5);
  const dome = mix(zenith, midSky, upper);
  const towardSun = pow(cosSun.mul(0.5).add(0.5), 3);
  const band = mix(horizon, warmHorizon, towardSun.mul(0.7));
  let sky = mix(dome, band, lower);
  // Brighter and warmer toward the sun along the horizon, plus a soft forward-scatter glow.
  sky = sky.mul(float(1).add(towardSun.mul(lower).mul(0.6)));
  // Round the sun the sky goes warm white, never lavender: the glow replaces the blue instead of
  // being added to it, with a tight bright core.
  const halo = glow(cosSun, 0.78).mul(0.3);
  sky = mix(sky, vec3(1.0, 0.92, 0.76).mul(1.5), halo.mul(0.75).min(0.85));
  sky = sky.add(sunTint.mul(glow(cosSun, 0.94)).mul(0.035));
  return sky.mul(SKY_SCALE);
});

/** Colour of the air between the eye and a far surface along `dir` (in-scattered light). */
export const hazeColor = Fn(([dir]: [N]) => {
  const level = vec3(dir.x, max(dir.y, 0).mul(0.25).add(0.01), dir.z).normalize();
  // A little bluer and dimmer than the horizon behind: distant ridges stand blue against the sky.
  return skyRadiance(level).mul(vec3(0.75, 0.87, 1.04));
});

/** The sun disc itself, for the visible dome only. */
export const sunDisc = Fn(([dir]: [N]) => {
  const cosSun = dot(dir, sunDirection);
  return sunTint.mul(smoothstep(Math.cos(0.29 * THREE.MathUtils.DEG2RAD), Math.cos(0.25 * THREE.MathUtils.DEG2RAD), cosSun)).mul(60);
});

/** How fast the wind carries the cirrus, in units of its deck's height a second. */
const CIRRUS_SPEED = 0.0045;

/**
 * High cirrus for the visible dome: long wind-combed streaks and mare's tails well above the
 * peaks, brighter and warmer toward the sun. Sampled from the baked noise texture; carried by the
 * wind more slowly than the lower cloud (it is three times as high), its streaks, the patches
 * they come in and their fibres each a little differently, so the streaks form and thin as they go.
 */
export function cirrus(sky: N, dir: N, noise: THREE.Texture, air: Air): N {
  const up = max(dir.y, 0.03);
  // Project onto a flat cloud deck; the divide gathers the streaks toward the horizon.
  const deck = vec2(dir.x, dir.z).div(up.add(0.16));
  const streak = texture(noise, vec2(deck.x.mul(0.05).add(deck.y.mul(0.021)), deck.y.mul(0.19).sub(deck.x.mul(0.06))).add(air.carried([0.05, 0.021, -0.06, 0.19], CIRRUS_SPEED)));
  const broad = texture(noise, deck.mul(0.043).add(0.37).add(air.carried([0.043, 0, 0, 0.043], CIRRUS_SPEED * 0.75, 0.2)));
  const fibre = texture(noise, vec2(deck.x.mul(0.11).add(deck.y.mul(0.05)), deck.y.mul(0.9).sub(deck.x.mul(0.3))).add(air.carried([0.11, 0.05, -0.3, 0.9], CIRRUS_SPEED * 1.12, -0.12)));
  const cover = smoothstep(0.5, 0.8, broad.g.mul(0.6).add(streak.g.mul(0.4)));
  const wisp = cover.mul(streak.b.mul(0.55).add(fibre.a.mul(0.45))).mul(smoothstep(0.17, 0.36, dir.y));
  const cosSun = dot(dir, sunDirection);
  const lit = horizon.mul(1.25).add(sunTint.mul(pow(cosSun.mul(0.5).add(0.5), 4).mul(0.9)));
  return mix(sky, lit, wisp.mul(0.62));
}

/** A far ridge line: how often its shape repeats round the horizon, where in the noise, how far its crest stands over (or under) the near hills' line and how much it rises and falls (tangents of elevation), how far it is lost in the haze. */
interface FarRidge {
  turns: number;
  at: readonly [number, number];
  lift: number;
  rise: number;
  veil: number;
}
const FAR_RIDGES: readonly FarRidge[] = [
  { turns: 3.6, at: [0.83, 0.27], lift: 0.005, rise: 0.045, veil: 0.88 },
  { turns: 2.9, at: [0.52, 0.91], lift: -0.004, rise: 0.042, veil: 0.79 },
  { turns: 2.3, at: [0.19, 0.58], lift: -0.013, rise: 0.042, veil: 0.69 },
];
/** How far the highest snow top stands over the near hills' line (tangent), and nothing of the far country stands higher. */
const SNOW_RISE = 0.085;
/** How fast the far country's mist and cloud banks go round the horizon, rad/s (10 m/s at 20 km), and slide through the noise, tiles/s. */
const FAR_TURN = 0.0005;
const FAR_SLIDE = [0.0006, -0.00035] as const;

/**
 * The far country, right round the horizon (mountains all around,
 * but visible only a little): three ridge lines, each higher and paler than the one in front, and
 * behind them a far snow range whose tops come in groups with long gaps. All of it rides on
 * `skyline`, the near land's own line against the sky by bearing (horizon.ts), so that whichever
 * way the head turns the ridges show in the notches between the hills and the snow tops clear them
 * by a degree or two: low, half hidden and deep in the haze. Too far for anything but its outline
 * and its light to show, so it is drawn in the sky itself as functions of the bearing: no mesh, no
 * load time, an outline as fine as the screen. The snow takes the sun on the flanks turned to it,
 * lies above a ragged line and is broken by rock; mist lies in the valley in front of each ridge
 * and in a few long banks between them. Ahead, the snow range of the mesh stands in front of it.
 * Behind the rider the snow range is not drawn at all (`snow`, 0..1 by bearing, horizon.ts
 * `snowShare`); the ridges are.
 * Call inside a Fn.
 */
export function farCountry(sky: N, dir: N, noise: THREE.Texture, skyline: Float32Array, snow: Float32Array, air: Air): N {
  const flat = vec2(dir.x, dir.z).length().max(1e-3);
  // The bearing as a point on the unit circle (noise read along a circle closes on itself), and the
  // tangent of the elevation.
  const c = vec2(dir.x, dir.z).div(flat).toVar();
  const e = dir.y.div(flat).toVar();
  // One pixel, in the same measure (taken out here: derivatives are not allowed in the branch).
  const pixel = fwidth(e).toVar();
  // The near hills' line here, between the two tabulated bearings either side.
  const table: N = uniformArray(Array.from(skyline), 'float');
  const snowTable: N = uniformArray(Array.from(snow), 'float');
  const steps = skyline.length;
  const turn = atan(c.x, c.y.negate()).div(2 * Math.PI).add(0.5).mul(steps).toVar();
  const first = int(floor(turn));
  const between = (values: N): N => mix(values.element(first.mod(steps)), values.element(first.add(1).mod(steps)), fract(turn));
  const line = between(table).toVar();
  const result = vec3(sky).toVar();
  If(e.lessThan(line.add(SNOW_RISE + 0.012)), () => {
    // (Always magnified: one turn of the finest line is 11,600 texels, a 4K frame 18,000 pixels round.)
    const read = (where: N, turns: number, at: readonly [number, number]): N => texture(noise, where.mul(turns).add(vec2(at[0], at[1]))).level(float(0));
    const haze = hazeColor(dir).toVar();
    const right = vec2(c.y.negate(), c.x);
    const sunFlat = vec2(SUN.x, SUN.z);
    // How far the faces turned to the eye take the sun here, and how far a flank facing right does.
    const facing = c.dot(sunFlat).negate();
    const raking = right.dot(sunFlat);
    // Height over the near hills' line: everything below is laid out in it.
    const over = e.sub(line).toVar();
    // Mottling, laid out in bearing and elevation (long and flat): the ragged snow line, which stays put.
    const m = read(c.mul(over.mul(6).add(1)), 1.4, [0.21, 0.63]).toVar();
    // The mist before each ridge and the banks of cloud, laid out the same way: these go round with
    // the wind and change as they go (the layout turns, and slides through the noise).
    const mm = texture(noise, turnBack(c, air.turn(FAR_TURN)).mul(over.mul(6).add(1)).mul(1.4).add(vec2(0.21, 0.63)).add(air.drift(FAR_SLIDE[0], FAR_SLIDE[1]))).level(float(0)).toVar();

    // The far snow range: pointed tops with straight flanks that rise about a third as far as
    // they run, a few great ones in groups with gaps between and lesser tops on their shoulders
    // (each a tent of its own place, height and width by its cell's dice, 22 and 57 cells round the
    // horizon: shapes read from the
    // noise were needles when read sharp and mounds of cloud when read blurred). Ahead it keeps
    // low, behind the range of the mesh.
    const ahead = smoothstep(0.55, 0.85, c.y.negate());
    // (Height and slope together, as vec2: the slope is the winning tent's own, so the crest is
    // worked out once, not twice a step apart.)
    const tents = (cells: number, seed: number): N => {
      const x = turn.mul(cells / steps);
      const cell = floor(x);
      const best: N = vec2(0, 0).toVar();
      for (let k = -1; k <= 1; k++) {
        // (Kept positive: `hash` reads its seed as an unsigned integer.)
        const id = cell.add(k + cells).mod(cells).add(seed);
        const height = hash(id).mul(1.2).sub(0.2).max(0);
        const half = hash(id.add(131)).mul(0.5).add(0.6);
        const from = x.sub(cell.add(k)).sub(hash(id.add(257)).mul(0.6).add(0.2));
        const tent = from.abs().div(half).oneMinus().mul(height);
        // Rise per radian of bearing: down away from the top, on either side.
        const fall = from.sign().negate().mul(height).div(half).mul(cells / (2 * Math.PI));
        best.assign(select(tent.greaterThan(best.x), vec2(tent, fall), best));
      }
      return best;
    };
    // The great ones are the massifs (broad, low); the tops that show are the lesser ones on them.
    const great = tents(22, 400);
    const lesser = tents(57, 900);
    const low = ahead.mul(-0.7).add(1);
    const fine = read(c, 1.9, [0.71, 0.45]).b.sub(0.5).mul(0.007);
    const top = great.x.mul(0.25).add(lesser.x.mul(great.x.mul(0.5).add(0.25))).mul(SNOW_RISE).add(0.006).mul(low).add(fine).toVar();
    const slope = great.y.mul(lesser.x.mul(0.5).add(0.25)).add(lesser.y.mul(great.x.mul(0.5).add(0.25))).mul(SNOW_RISE).mul(low).toVar();
    // Where it is not to show, the whole range sinks behind the hills in front (never half faded).
    const below = mix(float(-SNOW_RISE), top, between(snowTable)).sub(over).toVar();
    // Its faces: beds of rock and snow lying along under the crest (long along it, thin down it).
    const face = read(c.mul(below.mul(7).add(1)), 1.4, [0.21, 0.63]).toVar();
    // Lit where a flank faces the sun, the two sides of every top apart; the line between them
    // wanders with the beds (ruled straight down from each top and each col, the lit flanks stood
    // out as boxes), and the beds stand for the relief of the face toward the eye.
    const turned = smoothstep(-0.6, 0.6, slope.add(face.g.sub(0.5).mul(1.6))).sub(0.5);
    const light = facing.mul(0.6).add(0.34).sub(turned.mul(raking).mul(1.1)).add(face.b.sub(0.5).mul(0.35)).clamp(0.05, 1.05);
    // Snow down to a ragged line a little over the ridges, broken by rock, more of it lower down.
    const snowLine = m.g.sub(0.5).mul(0.014).add(0.01);
    const rocky = smoothstep(0.6, 0.72, face.a.mul(0.5).add(face.b.mul(0.5)).add(below.mul(4)));
    const white = smoothstep(snowLine.sub(0.003), snowLine.add(0.003), over).mul(rocky.mul(0.85).oneMinus());
    const rock = vec3(0.17, 0.19, 0.22).mul(light).add(vec3(0.02, 0.035, 0.06));
    const snowColor = vec3(2.4, 1.6, 0.92).mul(light).add(vec3(0.3, 0.46, 0.8));
    // The line of sight to a high top leaves the haze sooner than one to the foot of the range.
    const lost = mix(0.92, 0.66, smoothstep(0, 0.045, over));
    result.assign(mix(result, mix(mix(rock, snowColor, white), haze, lost), smoothstep(pixel.negate(), pixel, below.div(slope.abs().add(1)))));

    // The ridges, far to near: forest gone blue, the foot of each dissolving in the mist before it.
    const forest = vec3(0.045, 0.07, 0.06);
    for (const [k, ridge] of FAR_RIDGES.entries()) {
      const n = read(c, ridge.turns, ridge.at);
      const crestLine = n.r.mul(0.45).add(n.g.mul(0.3)).add(n.b.mul(0.17)).add(n.a.mul(0.08)).sub(0.5).mul(ridge.rise).add(ridge.lift);
      const under = crestLine.sub(over);
      const mist = smoothstep(0, 0.035, under).mul(mm.r.mul(0.6).add(0.2));
      const tone = mix(forest, haze.mul(1.06), mist.mul(1 - ridge.veil).add(ridge.veil));
      result.assign(mix(result, tone, smoothstep(pixel.mul(-1.5), pixel.mul(1.5), under)));
      if (k === 0) {
        // Long banks of low cloud between the last ridge and the next.
        const bank = smoothstep(0.57, 0.74, mm.r.mul(0.5).add(mm.g.mul(0.3)).add(mm.b.mul(0.2))).mul(smoothstep(-0.02, -0.005, over)).mul(smoothstep(0.03, 0.012, over));
        result.assign(mix(result, mix(vec3(1.2, 1.12, 1.02), haze, 0.55), bank.mul(0.55)));
      }
    }
  });
  return result;
}
