/**
 * Soft cloud for the visible sky dome: thin sheets and long drifts of high cloud, as on a clear
 * late-autumn afternoon, drawn in the sky itself (no cards, so no edges). Sampled from the baked
 * noise texture on a flat deck far overhead; lit warm on the side toward the sun, blue-grey away
 * from it, thinning to nothing at its edges and into the haze at the horizon. The wind carries it
 * (air.ts): the broad sheets, the drifts in them and their wisps each at their own speed and a
 * little off each other's line, so the cloud travels as one and slowly changes shape as it goes.
 */
import * as THREE from 'three/webgpu';
import { color, dot, mix, pow, smoothstep, texture, vec2 } from 'three/tsl';
import { SUN_COLOR } from '../core/sun';
import type { Air } from './air';
import { SUN, sunDirection } from './sky';
import type { N } from '../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

/** How much of the sky the soft cloud covers, roughly (0..1). */
export const CLOUD_COVER = 0.2;

/**
 * How fast the wind carries the soft cloud, in units of the deck's height a second (0.008 is
 * 24 m/s at 3 km up: a brisk day, about half a degree a second overhead and a tenth near the hills).
 */
const SOFT_SPEED = 0.008;

export function softClouds(sky: N, dir: N, noise: THREE.Texture, air: Air): N {
  const up = dir.y.max(0.02);
  // The deck's perspective: sheets overhead, long thin bands toward the horizon.
  const deck = vec2(dir.x, dir.z).div(up.add(0.1));
  const broadAt = air.carried([0.031, 0, 0, 0.031], SOFT_SPEED);
  const driftAt = air.carried([0.05, 0.02, -0.03, 0.12], SOFT_SPEED * 1.45, 0.22);
  const wispAt = air.carried([0.23, 0, 0, 0.23], SOFT_SPEED * 0.62, -0.3);
  const broad = (at: N): N => texture(noise, at.mul(0.031).add(vec2(0.13, 0.71)).add(broadAt)).r.mul(0.5);
  const drift = texture(noise, vec2(deck.x.mul(0.05).add(deck.y.mul(0.02)), deck.y.mul(0.12).sub(deck.x.mul(0.03))).add(driftAt));
  const wisp = texture(noise, deck.mul(0.23).add(wispAt));
  const body = broad(deck);
  const here = body.add(drift.g.mul(0.32)).add(wisp.b.mul(0.18));
  // Which side of a cloud faces the sun: the broad shape a little way sunward is enough to tell.
  const sunward = here.sub(body).add(broad(deck.add(vec2(SUN.x, SUN.z).normalize().mul(0.55))));
  const edge = 1 - CLOUD_COVER;
  const cover = smoothstep(edge - 0.17, edge + 0.1, here).mul(smoothstep(0.03, 0.14, dir.y));
  const lit = smoothstep(-0.1, 0.12, here.sub(sunward));
  const towardSun = pow(dot(dir, sunDirection).mul(0.5).add(0.5), 3);
  const bright = color(0xf6f1ea).mul(1.25).add(color(SUN_COLOR).mul(towardSun.mul(0.9)));
  const shaded = color(0xa9b6c8);
  const cloud = mix(shaded, bright, lit.mul(0.7).add(0.3));
  return mix(sky, cloud, cover.mul(0.62));
}
