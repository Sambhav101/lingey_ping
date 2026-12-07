/**
 * Aerial perspective: the air between the eye and every surface, integrated along the view ray.
 * Clean air thinning with height, haze pooled in the valleys between the ridge layers, a thin veil
 * far out below the snowline, and patches of low cloud and mist lying in the gorges far up the
 * valley, against the far hills, and along the shoulders of the snow range (`createMist`: thin
 * shells of its own, drawn over land and sky alike after everything solid, so that only the pixels
 * a patch could be in pay for it; worked into the fog of every surface it cost 0.7 ms a frame).
 */
import * as THREE from 'three/webgpu';
import { Fn, Loop, cameraPosition, exp, float, fog, mix, positionWorld, smoothstep, texture, vec2, vec3 } from 'three/tsl';
import { turnBack, type Air } from './air';
import { hazeColor } from './sky';
import type { N } from '../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

/** Extinction of clean air at the swing's height, per metre. */
const AIR = 5.0e-5;
/** Scale height of the air's haze, m. */
const AIR_HEIGHT = 1100;
/** Extra extinction in the haze lying between the ridge layers, per metre. */
const VALLEY = 1.3e-4;
/** Extra extinction in the far band below the snowline, per metre. */
const BAND = 1.6e-4;
/** How much of the far ridges' and the snow range's feet the haze pooled there hides, at most. */
const FOOT = 0.6;
/** Blue afternoon haze pooled in the valley under the swing, per metre. */
const DEEP = 0.5e-4;
const STEPS = 3;

const density = Fn(([p]: [N]) => {
  const y = p.y;
  const air = exp(y.negate().div(AIR_HEIGHT)).mul(AIR);
  const range = vec2(p.x, p.z).length();
  // Haze lies in the valleys between the ridge layers: below a line that climbs with distance
  // roughly 400 m under the successive crests, so each crest stands clear of the haze behind it.
  const hazeTop = range.sub(3000).max(0).mul(0.1).sub(520);
  const valley = smoothstep(hazeTop, hazeTop.sub(450), y).mul(VALLEY);
  const far = smoothstep(11000, 21000, range);
  // Only the massif's lower part sinks into it: the snow above stands clear.
  const band = smoothstep(900, 1900, y).mul(smoothstep(3000, 2200, y)).mul(far).mul(BAND);
  // Thickest on the valley floor, gone 350 m above it: looking down, the depths go blue.
  const deep = smoothstep(-380, -760, y).mul(smoothstep(9500, 5000, range)).mul(DEEP);
  return air.add(valley).add(band).add(deep);
});

/** 1 - transmittance from the camera to the shaded point. */
export const fogFactor = Fn(() => {
  const ray = positionWorld.sub(cameraPosition);
  const length = ray.length();
  const tau = float(0).toVar();
  Loop(STEPS, ({ i }: { i: N }) => {
    const t = float(i).add(0.5).div(STEPS);
    tau.addAssign(density(cameraPosition.add(ray.mul(t))));
  });
  const along = exp(tau.mul(length).div(STEPS).negate()).oneMinus();
  // The haze pooled at the feet of the far ridges and of the snow range: thick low down, thinning
  // out by the snowline, so that their feet go plain and soft in it. (Worked out at the surface
  // itself, not along the ray, which three steps would sample only at its far end.)
  const foot = smoothstep(11000, 14000, vec2(positionWorld.x, positionWorld.z).length()).mul(smoothstep(2300, 500, positionWorld.y)).mul(FOOT);
  return along.oneMinus().mul(foot.oneMinus()).oneMinus();
});

type RGB = readonly [number, number, number];

/**
 * Low cloud standing at one distance from the swing: flat-based, lens-shaped patches drawn on an
 * upright shell round it (a strip of a cylinder, see `createMist`). Seen from the swing (which
 * moves a few metres, against kilometres) a patch that thin in depth is told from a real one only
 * by where the hills stand in front of it, and the depth buffer does that.
 */
interface Shell {
  /** Distance from the swing, m. */
  range: number;
  /** Height of the patches' flat bases, m above the swing ground, and how far it wanders from one to the next. */
  base: number;
  wander: number;
  /** Thickness of the thickest patch, m. */
  thick: number;
  /** The noise level a patch starts at (0.5: half the bearings hold cloud; 0.6: under a third). */
  level: number;
  /** How often the patches' layout repeats round the horizon. */
  turns: number;
  /** Where round the horizon: none beyond the bearing whose cosine (from straight ahead) is `wide`, all within `narrow`. */
  wide: number;
  narrow: number;
  /** How much of what is behind a thick patch it hides. */
  opacity: number;
  /** Radiance of its sunlit top and of its shaded base. */
  lit: RGB;
  shade: RGB;
  offset: readonly [number, number];
  /** The wind across the line of sight that carries its patches round the swing, m/s. */
  wind: number;
}

// (Mist down in the gorges is sheltered and creeps; the cloud on the open hills and along the range goes with the wind aloft.)
const GORGE = { wide: -0.6, narrow: -0.25, opacity: 0.7, lit: [0.92, 0.95, 1.0], shade: [0.42, 0.5, 0.64], wind: 7 } as const;
const HILLS = { wide: -0.6, narrow: -0.25, opacity: 0.72, lit: [1.16, 1.08, 0.97], shade: [0.44, 0.52, 0.67], wind: 13 } as const;
const BELT = { wide: 0.5, narrow: 0.78, opacity: 0.74, lit: [1.25, 1.16, 1.04], shade: [0.5, 0.58, 0.72], wind: 11 } as const;

/**
 * Nearest first (they are composited in this order). None stands nearer than 5.6 km: the river in
 * sight (to about 4.7 km) and the valley under the swing are never behind one.
 */
const SHELLS: readonly Shell[] = [
  // Mist hanging in the gorges far up the valley and against the feet of the far hills, seen from above.
  { ...GORGE, range: 5600, base: -400, wander: 90, thick: 150, level: 0.57, turns: 1.9, offset: [0.17, 0.43] },
  { ...GORGE, range: 7600, base: -330, wander: 110, thick: 170, level: 0.55, turns: 2.2, offset: [0.71, 0.29] },
  // Low cloud lying against the far hills, and between the head of the valley and the first ridges.
  { ...HILLS, range: 8300, base: 170, wander: 130, thick: 210, level: 0.6, turns: 1.8, offset: [0.61, 0.09] },
  { ...HILLS, range: 11300, base: 520, wander: 160, thick: 260, level: 0.57, turns: 2.1, offset: [0.05, 0.83] },
  // The belt lying in front of the foot of the snow range (the forested ridge under it stands at
  // 12-14 km; nearer, the air is free): broken, with the walls showing between.
  // (Low on purpose: at 1,120-1,240 m their tops lay on the snow faces themselves, as pale scraps
  // the shape of a U.)
  { ...BELT, range: 11500, base: 900, wander: 170, thick: 260, level: 0.52, turns: 2.0, offset: [0.33, 0.77] },
  { ...BELT, range: 12300, base: 1000, wander: 200, thick: 290, level: 0.54, turns: 2.3, offset: [0.49, 0.21] },
];

/** Extinction of the air in front of a patch, per metre (a plain average: the patches are far and pale). */
const VEIL = 3.4e-5;
/** The wisps: how often they repeat round the horizon, and the height (m) one noise tile covers. */
const WISP_TURNS = 3;
const WISP_HEIGHT = 2900;
/**
 * The low cloud and mist: one strip of an upright cylinder per shell, as high as its patches can
 * stand and as far round as they are found, see-through except where a patch lies. Each patch is
 * laid out by bearing (where the cloud is and how thick, from a soft level of the noise, so that
 * every patch is several times longer than it is deep: narrow ones stood up as scraps) and by
 * bearing and height (its billows and wisps, filtered by the pixel's own footprint). Drawn after
 * everything solid, far shells first; the hills in front hide what is behind them.
 *
 * They drift, so the clouds and fog move too: each shell's layout goes
 * round the swing at its own wind over its own distance (under a tenth of a degree a second),
 * and slides through the noise as it goes, so patches thicken, thin and part; the billows and wisps
 * slide a little faster, so the tops work. The shells themselves stand still.
 */
export function createMist(noise: THREE.Texture, air: Air): THREE.Group {
  const group = new THREE.Group();
  group.name = 'mist';
  for (const [index, shell] of SHELLS.entries()) {
    const floor = shell.base - shell.wander * 0.5 - shell.thick * 0.2;
    const ceiling = shell.base + shell.wander * 0.5 + shell.thick * 1.5;
    const half = Math.acos(shell.wide);
    // (Open-ended; the cylinder's angle runs from +z, behind the swing: straight ahead is PI.)
    const geometry = new THREE.CylinderGeometry(shell.range, shell.range, ceiling - floor, Math.ceil((half * 2) / 0.045), 1, true, Math.PI - half, half * 2);
    geometry.translate(0, (floor + ceiling) / 2, 0);
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, fog: false });
    const p = positionWorld;
    // Where on the shell (a point of the unit circle), and how high.
    const u = p.xz.div(p.xz.length()).toVar();
    const y = p.y;
    // Where in the layout: the bearing turned back by as far as the wind has carried the patches round.
    const carried = turnBack(u, air.turn(shell.wind / shell.range)).toVar();
    const slide = 0.00024 * (1 + 0.3 * (index % 3));
    const lay = texture(noise, carried.mul(shell.turns).add(vec2(shell.offset[0], shell.offset[1])).add(air.drift(slide, -0.6 * slide))).level(float(3.5)).toVar();
    const wisp = texture(noise, carried.mul(y.div(WISP_HEIGHT).add(WISP_TURNS)).add(vec2(shell.offset[1], shell.offset[0])).add(air.drift(-0.0011, 0.0016 + 0.0003 * (index % 2)))).toVar();
    // A lens: thick where the layout runs high, drawn out to nothing at both ends, on a flat base.
    const full = smoothstep(shell.level, shell.level + 0.22, lay.r.mul(0.6).add(lay.g.mul(0.4))).toVar();
    const thick = full.mul(shell.thick).max(1);
    const base = lay.b.sub(0.5).mul(shell.wander).add(shell.base);
    const v = y.sub(base).div(thick).toVar();
    // Soft all round, as mist is: its base a little, its top in billows and wisps over most of its
    // depth (thin patches less torn: scraps of them read as claws).
    const top = wisp.b.sub(0.5).mul(0.5).add(wisp.a.sub(0.5).mul(0.12)).mul(smoothstep(0.25, 0.75, full));
    const body = smoothstep(-0.5, 0.3, v).mul(smoothstep(1.1, 0.25, v.add(top)));
    const where = smoothstep(shell.wide, shell.narrow, u.y.negate());
    // (Thinner and thicker within a patch, so the hill shows through it in places: of an even
    // density the patches read as flat white cut-outs laid over the range.)
    material.opacityNode = body.mul(smoothstep(0.3, 0.8, full)).mul(wisp.g.mul(0.5).add(0.5)).mul(wisp.a.mul(0.3).add(0.75).min(1)).mul(where).mul(shell.opacity);
    // Lit on top and on its billows, blue-grey beneath and in the folds between billows; paled by the air in front of it.
    const glow = smoothstep(0.0, 1, v.add(wisp.b.sub(0.5).mul(1.0)).add(wisp.a.sub(0.5).mul(0.35))).mul(lay.a.mul(0.3).add(0.75).min(1));
    const ray = p.sub(cameraPosition);
    material.colorNode = mix(hazeColor(ray.normalize()), mix(vec3(...shell.shade), vec3(...shell.lit), glow), exp(ray.length().mul(-VEIL)));
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = `mist-${index}`;
    mesh.renderOrder = 2000 - index;
    mesh.matrixAutoUpdate = false;
    group.add(mesh);
  }
  return group;
}

/** The air over every surface: haze by the distance and the height of the ray. */
export function createFogNode(): N {
  const dir = positionWorld.sub(cameraPosition).normalize();
  return fog(hazeColor(dir), fogFactor());
}
