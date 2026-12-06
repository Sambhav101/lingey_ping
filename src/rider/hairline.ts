/**
 * The front hairline's fine hairs (laid out by hairlineRoots.ts): static ribbons in the head
 * frame, carried by the head bone and lit as the hair is.
 */
import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cameraProjectionMatrix,
  color,
  cross,
  float,
  Fn,
  mix,
  modelViewMatrix,
  modelWorldMatrixInverse,
  normalize,
  positionGeometry,
  positionPrevious,
  positionWorld,
  screenSize,
  smoothstep,
  transformNormalToView,
  vec3,
  vec4,
} from 'three/tsl';
import type { N } from '../render/tsl';
import { sunDirection } from '../world/sky';
import { HairMaterial } from './hair';
import type { HairlineLayout } from './hairlineRoots';

/** The hairs as ribbons two vertices wide, turned to the viewer in the vertex shader. */
export function hairlineGeometry(layout: HairlineLayout): THREE.BufferGeometry {
  const { count, points: P, position } = layout;
  const verts = count * P * 2;
  const pos = new Float32Array(verts * 3);
  const tangent = new Float32Array(verts * 3);
  const out = new Float32Array(verts * 3);
  const data = new Float32Array(verts * 3);
  const index = new Uint32Array(count * (P - 1) * 6);
  for (let s = 0, v = 0, k = 0; s < count; s++) {
    for (let i = 0; i < P; i++) {
      const at = (s * P + i) * 3;
      const a = (s * P + Math.max(i - 1, 0)) * 3, b = (s * P + Math.min(i + 1, P - 1)) * 3;
      const tx = position[b]! - position[a]!, ty = position[b + 1]! - position[a + 1]!, tz = position[b + 2]! - position[a + 2]!;
      const l = Math.hypot(tx, ty, tz) || 1;
      for (let side = -1; side <= 1; side += 2, v++) {
        pos.set([position[at]!, position[at + 1]!, position[at + 2]!], v * 3);
        tangent.set([tx / l, ty / l, tz / l], v * 3);
        out.set(layout.normal.subarray(s * 3, s * 3 + 3), v * 3);
        data.set([side, i / (P - 1), layout.random[s]!], v * 3);
      }
      if (i + 1 < P) {
        const q = v - 2;
        index.set([q, q + 1, q + 2, q + 2, q + 1, q + 3], k);
        k += 6;
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(out, 3));
  g.setAttribute('aTangent', new THREE.BufferAttribute(tangent, 3));
  g.setAttribute('aData', new THREE.BufferAttribute(data, 3));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  return g;
}

/** Lit as the hair is; finest at the tips, browner and fainter where it leaves the skin. */
export function createHairlineMaterial(): HairMaterial {
  const data: N = attribute('aData', 'vec3');
  const along: N = attribute('aTangent', 'vec3');
  const t: N = data.y;
  const rnd: N = data.z;
  const c: N = mix(color(0x3a281e), color(0x1b1410), smoothstep(0, 0.35, t)).mul(rnd.mul(0.25).add(0.88));
  const m = new HairMaterial({
    tangent: normalize((modelViewMatrix as N).mul(vec4(along, 0)).xyz),
    shift: rnd.sub(0.5).mul(0.16),
    occlusion: float(0.8),
    // (Little light through: against the sun the fringe glowed orange, a band apart from the rest.)
    thin: float(0.25),
    tint: vec3(0.52, 0.32, 0.19),
  });
  m.positionNode = Fn(() => {
    const at: N = positionGeometry;
    const toCam: N = (modelWorldMatrixInverse as N).mul(vec4(cameraPosition, 1)).xyz.sub(at);
    const side: N = normalize(cross(along, toCam));
    // About a tenth of a millimetre at the root, and never under two fifths of a pixel.
    const pixel: N = float(2).div((cameraProjectionMatrix as N).element(1).element(1).mul(screenSize.y));
    const width: N = mix(float(0.00013), float(0.00004), t).max(toCam.length().mul(pixel).mul(mix(float(0.55), float(0.25), t)));
    const moved: N = at.add(side.mul(width.mul(0.5).mul(data.x)));
    // (Still on the head: the head's own motion is all it has, for the temporal anti-aliasing.)
    (positionPrevious as N).assign(moved);
    return moved;
  })();
  m.normalNode = transformNormalToView(attribute('normal', 'vec3') as N).normalize();
  m.colorNode = c;
  m.roughness = 0.6;
  m.specularIntensity = 0;
  m.emissiveNode = c.mul(vec3(0.5, 0.62, 0.85)).mul(0.12);
  // (Looked up a little toward the sun: a hair a pixel wide shadows itself otherwise.)
  m.receivedShadowPositionNode = positionWorld.add(sunDirection.mul(0.004));
  return m;
}
