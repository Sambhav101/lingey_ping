/**
 * The village's masonry other than its houses (dry-stone walls, the chautara, path stones, straw
 * stacks, maize racks: village.ts): painted boxes whose vertex colours carry what each surface is
 * made of, and the one material that draws them. (The houses themselves: houseBuild.ts,
 * houseMaterial.ts.)
 */
import * as THREE from 'three/webgpu';
import { attribute, mix, mx_noise_float, normalWorldGeometry, positionWorld, smoothstep, vec2, vec3 } from 'three/tsl';
import type { N } from '../../render/tsl';

export const tint = (hex: number): THREE.Color => new THREE.Color(hex);

/**
 * What a surface is made of; the material draws each differently (stored in the colour's 4th value).
 * (1..4 were plaster, coursed stone, corrugated metal and slate, which only the houses use now: houseMaterial.ts.)
 */
export const KIND = { plain: 0, thatch: 5, wood: 6, rock: 7, slab: 8 } as const;
export type Kind = (typeof KIND)[keyof typeof KIND];

export function painted(geometry: THREE.BufferGeometry, c: THREE.Color, kind: Kind = KIND.plain): THREE.BufferGeometry {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  const n = g.getAttribute('position').count;
  const colors = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) colors.set([c.r, c.g, c.b, kind], i * 4);
  g.setAttribute('color', new THREE.BufferAttribute(colors, 4));
  g.deleteAttribute('uv');
  return g;
}

export function box(w: number, h: number, d: number, x: number, y: number, z: number, c: THREE.Color, kind: Kind = KIND.plain): THREE.BufferGeometry {
  return painted(new THREE.BoxGeometry(w, h, d).translate(x, y + h / 2, z), c, kind);
}

/**
 * Everything the village's masonry is built of, drawn from the colour's kind: natural stone
 * (mottled, lichen, moss on top), thatch and straw, weathered wood; plain painted otherwise.
 */
export function createMasonryMaterial(): THREE.MeshStandardNodeMaterial {
  const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.92, metalness: 0, side: THREE.DoubleSide });
  const paint = attribute('color', 'vec4');
  const kind = paint.w;
  const is = (k: Kind): N => kind.sub(k).abs().lessThan(0.5).toFloat();
  const p = positionWorld;
  const n = normalWorldGeometry;
  // Along the wall (or the eaves) and up it, whichever way the surface faces.
  const flat = vec2(n.z.add(1e-4), n.x.negate()).normalize();
  const u = p.x.mul(flat.x).add(p.z.mul(flat.y));
  const grime = mx_noise_float(p.mul(1.7)).mul(0.12).add(mx_noise_float(p.mul(0.35)).mul(0.1)).add(0.95);
  const fine = mx_noise_float(p.mul(9));

  // Thatch and straw: stalks lying down the slope.
  const stalk = mx_noise_float(vec3(u.mul(26), p.y.mul(2.5), 1.3)).mul(0.5).add(0.5);
  const thatch = stalk.mul(0.5).add(0.72).mul(mx_noise_float(p.mul(1.1)).mul(0.14).add(1));

  // Wood: grain along the piece, sun-bleached.
  const grain = mx_noise_float(vec3(u.mul(3), p.y.mul(22), p.z.mul(3))).mul(0.18).add(1);

  let tone: N = vec3(1);
  tone = mix(tone, vec3(thatch), is(KIND.thatch));
  tone = mix(tone, vec3(grain), is(KIND.wood));
  // Natural stones (walls, the chautara, path slabs): mottled, lichen-spotted, moss and soil on
  // what faces the sky and in the hollows.
  const mottle = mx_noise_float(p.mul(4.3)).mul(0.2).add(mx_noise_float(p.mul(21)).mul(0.12)).add(1);
  const lichen = smoothstep(0.25, 0.6, mx_noise_float(p.mul(6.7).add(11.1)));
  const rock = mix(vec3(mottle), vec3(1.25, 1.22, 1.0).mul(mottle), lichen.mul(0.35));
  const isRock = is(KIND.rock).add(is(KIND.slab)).min(1);
  tone = mix(tone, rock, isRock);
  const mossy = smoothstep(0.35, 0.85, n.y.add(mx_noise_float(p.mul(2.6).add(3.3)).mul(0.9)).sub(0.25)).mul(is(KIND.rock).mul(0.85).add(is(KIND.slab).mul(0.3)));
  const moss = mix(vec3(0.1, 0.16, 0.04), vec3(0.2, 0.26, 0.07), fine.mul(0.5).add(0.5));
  material.colorNode = mix(paint.rgb.mul(tone).mul(grime), moss, mossy);
  return material;
}
