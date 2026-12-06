/**
 * Shared mesh + material for any static plant geometry with per-vertex colour, normal and an
 * `aSway` anchor (grass, flowers, leaves, bamboo): one double-sided lit material that bends with
 * the breeze and keeps both faces lit alike.
 */
import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, cameraViewMatrix, color, dot, float, mix, normalGeometry, positionWorld, smoothstep, texture, varying, vec4 } from 'three/tsl';
import { SUN_COLOR } from '../../core/sun';
import { sunDirection } from '../sky';
import { COVER } from './cover';
import { swayPosition, type WindState } from './wind';

export interface PlantArrays {
  position: Float32Array;
  normal: Float32Array;
  color: Float32Array;
  sway: Float32Array;
  index: Uint32Array;
  /** Per vertex (lift along its carrier, the carrier's phase), for plants that grow on something that sways itself. */
  carry?: Float32Array;
  /** Per vertex (how far out on its leaf, in 0..1, and the leaf's own phase): the leaf flaps and its bough swings (wind.ts). */
  flutter?: Float32Array;
}

export interface PlantOptions {
  /** How far it bends (bigger = stiffer); see wind.ts. */
  stiffness: number;
  /** Stiffness of what the plants stand on, for arrays that have `carry`. */
  carrier?: number;
  /**
   * The village's map (ground.ts createCoverTexture), for plants rooted on the near ground (grass):
   * each is lit by the sunlight its root's texel keeps (A: the long shadows of the village's crowns
   * and houses), as the ground under it is.
   */
  cover?: THREE.Texture;
  /**
   * For a mesh not split by cellMeshes: its bounding sphere, grown by this much (m) for the sway.
   * Without it there is none: every other plant mesh is split by cellMeshes, whose cells carry their own.
   */
  swayRoom?: number;
}

export function createPlantMesh(arrays: PlantArrays, wind: WindState, options: PlantOptions): THREE.Mesh {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(arrays.position, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(arrays.normal, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(arrays.color, 3));
  geometry.setAttribute('aSway', new THREE.BufferAttribute(arrays.sway, 4));
  if (arrays.carry) geometry.setAttribute('aCarry', new THREE.BufferAttribute(arrays.carry, 2));
  if (arrays.flutter) geometry.setAttribute('aFlutter', new THREE.BufferAttribute(arrays.flutter, 2));
  geometry.setIndex(new THREE.BufferAttribute(arrays.index, 1));
  if (options.swayRoom !== undefined) {
    geometry.computeBoundingSphere();
    geometry.boundingSphere!.radius += options.swayRoom;
  }

  // Lambert: thin leaves and blades are drawn many times per pixel at their edges, so they get
  // the cheapest lit material. No fog: they all stand within ~60 m, where the haze is under 1%.
  const material = new THREE.MeshLambertNodeMaterial({ side: THREE.DoubleSide, fog: false });
  // (In shadow, as sunShade's baked shade is: grassField.ts. Sampled per blade root in the vertex stage.)
  const vertexColor = attribute('color', 'vec3');
  const root = attribute('aSway', 'vec4').xy.add(COVER.half).div(COVER.half * 2);
  const albedo = options.cover ? vertexColor.mul(varying(mix(float(0.35), float(1), texture(options.cover, root).a))) : vertexColor;
  material.colorNode = albedo;
  // Thin leaves and blades let sunlight through: faces turned from the sun glow faintly, and more
  // so when the eye looks toward the sun through them. (Unshadowed; kept weak.)
  const facing = dot(normalGeometry, sunDirection);
  const towardSun = dot(positionWorld.sub(cameraPosition).normalize(), sunDirection).max(0);
  // (Only what is green or straw-coloured is thin: grey-brown bark lets nothing through, or a
  // trunk seen against the sun glows orange.)
  const thin = smoothstep(0.02, 0.07, albedo.g.sub(albedo.b));
  material.emissiveNode = albedo.mul(color(SUN_COLOR)).mul(facing.negate().max(0).mul(0.35).add(towardSun.pow(4).mul(0.6))).mul(thin);
  // The same normal on both faces: a blade or leaf is lit by which way it faces the sky, not by
  // which face the camera happens to see.
  material.normalNode = cameraViewMatrix.mul(vec4(normalGeometry, float(0))).xyz.normalize();
  material.positionNode = swayPosition(wind, options.stiffness, arrays.carry ? options.carrier : undefined, arrays.flutter !== undefined);

  const mesh = new THREE.Mesh(geometry, material);
  mesh.matrixAutoUpdate = false;
  mesh.receiveShadow = true;
  return mesh;
}
