/**
 * Materials of the swing: fresh-cut green bamboo, hand-twisted grass rope, jute lashing cord, the worn
 * plank, and vertex-coloured straw/leaves that sway in the breeze. All noise comes from one small
 * tileable texture made in code (src/world/near/noiseTexture.ts).
 */
import * as THREE from 'three/webgpu';
import {
  attribute,
  clamp,
  color,
  float,
  fwidth,
  mix,
  normalWorld,
  positionLocal,
  positionWorld,
  smoothstep,
  step,
  texture,
  uv,
  vec2,
  vec3,
  vertexColor,
} from 'three/tsl';
import { SEAT } from '../sim/pose';
import { bumpNormal } from '../world/land';
import { swayPosition, type WindState } from '../world/near/wind';
import type { N } from '../render/tsl';
import { CULM_STIFFNESS } from './crown';

/**
 * Bamboo: aNode = (node proximity 0..1, internode random, culm tone, waxy band below the node).
 * uv: x around, y metres along. A living culm cut a few days ago: deep to bright green, each culm with its own cast and each internode
 * drifting from it, going yellow-green in patches; the white bloom of a young culm in a ring under
 * every node and in drifts between; the sheath scar a brown ridge at the node; a waxy skin. The
 * crossbar is last year's culm, seasoned straw-yellow (its tone is stored as 2 + tone). The poles'
 * free tops sway (aSway; the rest of the frame has lift 0 and stands still).
 */
export function createBambooMaterial(noise: THREE.Texture, wind: WindState): THREE.MeshStandardNodeMaterial {
  // A thin clear wax over the green: a second, sharper highlight running down each culm (plain
  // roughness gave the even sheen of plastic pipe). The poles are a small part of the frame.
  const m = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, clearcoat: 0.45, clearcoatRoughness: 0.32 });
  const node: N = attribute('aNode', 'vec4');
  const t: N = uv();
  const seasoned: N = step(1.5, node.z);
  const cast: N = node.z.sub(seasoned.mul(2));
  const blotch: N = texture(noise, vec2(t.x.mul(2).add(cast.mul(3.7)), t.y.mul(0.09).add(cast))).r;
  const patch: N = texture(noise, vec2(t.x.mul(3).add(0.31), t.y.mul(0.23).add(node.y))).g;
  const streak: N = texture(noise, vec2(t.x.mul(9), t.y.mul(0.006).add(cast.mul(5)))).a;
  const fine: N = texture(noise, vec2(t.x.mul(24), t.y.mul(0.03))).b;
  const spots: N = texture(noise, vec2(t.x.mul(5).add(node.y), t.y.mul(0.6))).a;
  const bands: N = texture(noise, vec2(t.x.mul(4).add(cast), t.y.mul(0.02))).g;

  // Each culm has its own cast; each internode drifts from it; big soft blotches drift again.
  const tone: N = clamp(cast.add(node.y.sub(0.5).mul(0.8)).add(blotch.sub(0.5).mul(0.7)), 0, 1);
  let c: N = mix(mix(color(0x3a5a2a), color(0x4e7234), smoothstep(0.0, 0.5, tone)), color(0x6f8a40), smoothstep(0.45, 1.0, tone));
  // Older internodes are going yellow-green, in patches.
  c = mix(c, color(0x979c4a), smoothstep(0.5, 0.9, patch).mul(0.5));
  // The seasoned crossbar: straw and tan, with what is left of its green in the stripes.
  c = mix(c, mix(mix(color(0xa9955a), color(0xc2ab72), smoothstep(0.0, 0.6, tone)), color(0x9a9c5c), smoothstep(0.55, 0.85, bands).mul(0.5)), seasoned);
  // The bloom: white wax in a powdery ring under each node and in drifts over the internode,
  // rubbed off along the grain. Gone from the old crossbar.
  const bloom: N = clamp(node.w.add(smoothstep(0.5, 0.85, bands).mul(0.25)), 0, 1).mul(float(0.5).add(streak.mul(0.7))).mul(float(1).sub(seasoned.mul(0.8)));
  c = mix(c, color(0xbccabb), bloom.mul(0.7));
  // Long fine streaks along the grain, and small dark sooty spots.
  c = c.mul(float(0.8).add(streak.mul(0.36)));
  c = mix(c, color(0x2b3319), smoothstep(0.8, 0.93, spots).mul(0.45));
  // Node: the scar of the fallen sheath, a brown ridge.
  c = mix(c, color(0x5c4a2c), node.x.mul(0.72));
  // Soil splashed up the bottom of the poles.
  const dirt: N = smoothstep(0.55, 0.02, positionWorld.y).mul(float(0.55).add(blotch.mul(0.45)));
  c = mix(c, color(0x6b5a46), dirt);
  // Scuffs where the poles were dragged and climbed: the green skin scraped pale.
  const scuff: N = smoothstep(0.7, 0.9, texture(noise, vec2(t.x.mul(3).add(0.7), t.y.mul(0.35))).b);
  c = mix(c, color(0xb9bd8e), scuff.mul(0.3));
  m.colorNode = c;
  // A living culm's skin is waxy and shines; the bloom, the scar, the dirt and the old bar are matt.
  m.roughnessNode = clamp(float(0.4).add(streak.mul(0.12)).add(bloom.mul(0.4)).add(node.x.mul(0.2)).add(dirt.mul(0.45)).add(scuff.mul(0.2)).add(seasoned.mul(0.22)), 0, 1);
  // Fine fibre ridges along the grain (they break the highlight into a satin streak), faded with distance.
  const grainSeen: N = smoothstep(0.004, 0.0012, fwidth(t.y));
  m.normalNode = bumpNormal(streak.mul(0.0003).add(fine.mul(0.00016).mul(grainSeen)).sub(node.x.mul(0.0004)));
  // The wax is worn off where the bloom, scar, dirt and scuffs are, and the old bar has none.
  m.clearcoatNode = clamp(float(0.5).sub(bloom.mul(0.4)).sub(dirt.mul(0.5)).sub(scuff.mul(0.3)).sub(seasoned.mul(0.4)), 0, 1);
  m.positionNode = swayPosition(wind, CULM_STIFFNESS);
  return m;
}

/**
 * The crossbar: a rough-barked log of seasoned hardwood, brown, furrowed along its length, silvered a
 * little by weather. uv: x around, y metres along.
 */
export function createLogMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const t: N = uv();
  // Furrows run the length of the log and wander round it; plates between them.
  const wander: N = texture(noise, vec2(t.x.mul(2), t.y.mul(0.35))).g.sub(0.5);
  const ridge: N = texture(noise, vec2(t.x.mul(11).add(wander.mul(1.6)), t.y.mul(0.1))).r;
  const fine: N = texture(noise, vec2(t.x.mul(30), t.y.mul(0.5))).b;
  const weather: N = smoothstep(0.55, 0.9, texture(noise, vec2(t.x.mul(3).add(0.4), t.y.mul(0.25))).a);
  const furrow: N = smoothstep(0.55, 0.25, ridge);
  let c: N = mix(color(0x6a4e36), color(0x8c6a48), ridge);
  c = mix(c, color(0x2a1d14), furrow.mul(0.7));
  c = mix(c, color(0x8a7d6c), weather.mul(0.3));
  m.colorNode = c.mul(float(0.85).add(fine.mul(0.3)));
  m.roughnessNode = float(0.92);
  m.normalNode = bumpNormal(ridge.mul(0.006).add(fine.mul(0.0012)));
  return m;
}

/** The sawn end of the log: pale heartwood in growth rings, a dark rim of bark. uv: the cap disc's (0..1). */
export function createLogEndMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide });
  const d: N = uv().sub(0.5).mul(2);
  const r: N = d.length();
  const jitter: N = texture(noise, d.mul(0.7).add(0.5)).g.sub(0.5);
  const ring: N = r.mul(34).add(jitter.mul(3.2)).sin().mul(0.5).add(0.5);
  let c: N = mix(color(0xa2764a), color(0x835a36), ring);
  c = mix(c, color(0x3a2a1c), smoothstep(0.9, 0.97, r));
  m.colorNode = c;
  m.roughnessNode = float(0.9);
  return m;
}

/**
 * Twisted grass rope strands. uv: x around the strand, y metres along it; aRope = how much this
 * surface faces out of the rope (1) or into the crevice between strands (-1).
 */
export function createRopeMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const t: N = uv();
  const rope: N = attribute('aRope', 'vec2');
  const out: N = rope.x;
  // Fibres in a strand lie at about 25 degrees to it (the counter-twist).
  const around: N = t.x.mul(0.058);
  const across: N = around.mul(0.906).sub(t.y.mul(0.423));
  const along: N = around.mul(0.423).add(t.y.mul(0.906));
  const fibres: N = texture(noise, vec2(across.mul(21), along.mul(0.35))).a;
  const fibres2: N = texture(noise, vec2(across.mul(9).add(0.5), along.mul(0.8))).b;
  const clumps: N = texture(noise, vec2(t.x.mul(1), t.y.mul(0.9))).g;

  const p: N = positionLocal;
  // Darker and smoother where the hands grip.
  const grip: N = smoothstep(
    0.13,
    0.03,
    vec3(p.x.abs().sub(SEAT.gripX), p.y.sub(SEAT.gripY), p.z.sub(SEAT.gripZ)).length(),
  );
  const crevice: N = smoothstep(-0.7, 0.75, out);
  // Babiyo grass and jute: dun brown, sun-bleached straw in patches, grey with weather higher up.
  const bleach: N = texture(noise, vec2(t.x.mul(0.5).add(rope.y), t.y.mul(0.13))).r;
  let c: N = color(0x94794e).mul(float(0.7).add(clumps.mul(0.3)).add(rope.y.mul(0.2)));
  c = mix(c, color(0xb8a476), smoothstep(0.5, 0.8, bleach).mul(0.6));
  c = mix(c, color(0x5a4a34), smoothstep(0.45, 0.2, bleach).mul(0.4));
  c = mix(c, color(0x8f8a74), smoothstep(2.5, 6.5, p.y).mul(0.35));
  c = c.mul(float(0.72).add(fibres.mul(0.38)).add(fibres2.mul(0.12)));
  c = mix(c, color(0x4e3f2b), grip.mul(0.85));
  c = c.mul(float(0.22).add(crevice.mul(0.78)));
  m.colorNode = c;
  m.roughnessNode = clamp(float(0.9).sub(grip.mul(0.3)), 0, 1);
  m.normalNode = bumpNormal(fibres.mul(0.00035).add(fibres2.mul(0.0002)).mul(float(1).sub(grip.mul(0.6))));
  return m;
}

/** Lashing cord: one tube, the lay drawn as grooves. uv: x around, y metres along. */
export function createCordMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const t: N = uv();
  // Three strands, 40 mm lay: a groove where (3 * around + along / lay) crosses an integer.
  const lay: N = t.x.mul(3).add(t.y.div(0.04)).fract();
  const groove: N = smoothstep(0.0, 0.18, lay).mul(smoothstep(1.0, 0.82, lay));
  const fibres: N = texture(noise, vec2(t.x.mul(8).add(t.y.mul(30)), t.y.mul(0.4))).a;
  const tone: N = texture(noise, vec2(t.x, t.y.mul(0.5))).g;
  let c: N = mix(color(0x8f7850), color(0x6a5c44), tone);
  c = c.mul(float(0.45).add(groove.mul(0.45)).add(fibres.mul(0.2)));
  m.colorNode = c;
  m.roughnessNode = float(0.92);
  m.normalNode = bumpNormal(groove.mul(0.0012).add(fibres.mul(0.0003)));
  return m;
}

/** Sun-greyed plank, grain along x (seat frame). */
export function createPlankMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const p: N = positionLocal;
  const warp: N = texture(noise, vec2(p.x.mul(0.6), p.z.mul(0.5))).r;
  const grain: N = texture(noise, vec2(p.x.mul(0.25), p.y.add(p.z).mul(3.2).add(warp.mul(0.4)))).a;
  const rings: N = p.y.add(p.z.mul(0.6)).mul(90).add(warp.mul(9)).sin().mul(0.5).add(0.5);
  const stain: N = texture(noise, vec2(p.x.mul(1.3).add(0.2), p.z.mul(2.5))).g;
  // Sal or chilaune wood: brown, greyed by sun on top, paler where edges are knocked and worn.
  let c: N = mix(color(0x7a5a3a), color(0x5e4630), stain);
  c = mix(c, color(0x8a7a66), smoothstep(0.0, 0.004, p.y).mul(stain.mul(0.5).add(0.25)));
  const pores: N = texture(noise, vec2(p.x.mul(0.9), p.y.add(p.z).mul(14).add(warp.mul(1.5)))).b;
  c = c.mul(float(0.62).add(grain.mul(0.5)).add(rings.mul(0.14))).mul(float(0.8).add(pores.mul(0.35)));
  // End grain: growth rings on the sawn ends.
  const endFace: N = smoothstep(SEAT.width / 2 - 0.006, SEAT.width / 2 - 0.001, p.x.abs());
  const growth: N = vec2(p.y.add(0.06), p.z.mul(0.7).add(0.03)).length().mul(220).add(warp.mul(5)).sin().mul(0.5).add(0.5);
  c = mix(c, color(0x6b4f34).mul(float(0.7).add(growth.mul(0.45))), endFace);
  const edge: N = smoothstep(SEAT.depth / 2 - 0.012, SEAT.depth / 2 - 0.002, p.z.abs()).mul(smoothstep(-0.03, -0.004, p.y));
  c = mix(c, color(0xa08a6a), edge.mul(0.45).mul(pores));
  // Polished darker where it is sat on.
  const seat: N = smoothstep(0.2, 0.0, p.x.abs()).mul(smoothstep(-0.005, 0.0, p.y));
  c = mix(c, color(0x4a3826), seat.mul(0.5));
  m.colorNode = c;
  m.roughnessNode = clamp(float(0.82).sub(seat.mul(0.25)).add(grain.mul(0.1)), 0, 1);
  m.normalNode = bumpNormal(grain.mul(0.0011).add(rings.mul(0.0002)).add(pores.mul(0.0005)));
  return m;
}

/** Footings: trodden spoil (aKind 0) and wedge stones (aKind 1); vertex colours, noise from world position. */
export function createFootingMaterial(noise: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const stone: N = attribute('aKind', 'float');
  const p: N = positionWorld;
  const grit: N = texture(noise, vec2(p.x.add(p.y.mul(0.7)), p.z.add(p.y.mul(0.4))).mul(1.9)).a;
  const clod: N = texture(noise, vec2(p.x, p.z).mul(0.45)).r;
  const lichen: N = smoothstep(0.55, 0.8, texture(noise, vec2(p.x.add(p.y), p.z).mul(1.3)).g).mul(stone).mul(smoothstep(0.2, 0.8, normalWorld.y));
  let c: N = vertexColor().mul(float(0.7).add(grit.mul(0.35)).add(clod.mul(0.25)));
  c = mix(c, color(0x8f9478), lichen.mul(0.5));
  // Soil trodden against the stones' feet.
  c = mix(c, color(0x6f5b44), stone.mul(smoothstep(0.75, 0.2, normalWorld.y.abs().add(grit.mul(0.3)))).mul(0.35));
  m.colorNode = c;
  m.roughnessNode = mix(float(0.97), float(0.8), stone);
  m.normalNode = bumpNormal(grit.mul(mix(float(0.004), float(0.0012), stone)).add(clod.mul(0.006).mul(float(1).sub(stone))));
  return m;
}

/** Straw, leaves, string: vertex colours, both sides, bending with the breeze. */
export function createSwayMaterial(wind: WindState, stiffness: number): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, roughness: 0.72 });
  m.colorNode = vertexColor();
  m.positionNode = swayPosition(wind, stiffness);
  return m;
}

/** Fuzz on the ropes: vertex colours, both sides, no sway (they are millimetres long). */
export function createFuzzMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, roughness: 0.8 });
  m.colorNode = vertexColor();
  return m;
}
