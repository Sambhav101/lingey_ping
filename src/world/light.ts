/**
 * The sun as a DirectionalLight with one fixed, tight shadow map round the swing (stable: it never
 * moves, so edges never crawl), and image-based sky light captured once from the sky functions.
 */
import * as THREE from 'three/webgpu';
import { Fn, color, frameId, interleavedGradientNoise, mix, positionWorld, screenCoordinate, smoothstep, texture, vec2, vogelDiskSample } from 'three/tsl';
import { SUN_COLOR } from '../core/sun';
import { SUN, skyRadiance } from './sky';

/** Irradiance of the low sun against the sky's radiance (key:fill about 9:1 on a sun-facing wall). */
export const SUN_INTENSITY = 8.5;

/** Shadow casters live in this box: the frame, ropes, rider and near meadow (x±6, z±10, y 0..11). */
const CASTERS = new THREE.Box3(new THREE.Vector3(-7, -0.5, -11), new THREE.Vector3(7, 11.5, 11));
/** The soft filter's reach is set against this side whatever the map's own, so a smaller map keeps the same softness. */
const SHADOW_MAP = 4096;
const SHADOW_RADIUS = 5;

/**
 * three's 5-tap rotated-disk shadow filter, with the disk turned differently every frame as well
 * as every pixel. The stock filter's rotation is fixed per pixel, so its noise never averages
 * out: every soft shadow edge (and the whole of any surface near the terminator, such as a hand)
 * kept a fine cross-hatch. Turning it per frame lets the temporal anti-aliasing resolve it.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const softShadow = Fn(({ depthTexture, shadowCoord }: any) => {
  const spread = SHADOW_RADIUS / SHADOW_MAP;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const turn: any = interleavedGradientNoise(screenCoordinate.xy.add(vec2(frameId.mod(32)).mul(vec2(5.588238, 3.14159)))).mul(6.28318530718);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let sum: any = null;
  for (let i = 0; i < 5; i++) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const lit: any = (texture(depthTexture, shadowCoord.xy.add((vogelDiskSample as any)(i, 5, turn).mul(spread))) as any).compare(shadowCoord.z);
    sum = sum ? sum.add(lit) : lit;
  }
  return sum.mul(1 / 5);
});

/** `detail` below 1 (medium quality) halves the shadow map's side, a quarter of its memory. */
export function createSun(scene: THREE.Scene, detail = 1): THREE.DirectionalLight {
  const mapSize = detail < 1 ? SHADOW_MAP / 2 : SHADOW_MAP;
  const sun = new THREE.DirectionalLight(new THREE.Color(SUN_COLOR), SUN_INTENSITY);
  const center = CASTERS.getCenter(new THREE.Vector3());
  sun.target.position.copy(center);
  sun.position.copy(center).addScaledVector(SUN, 60);
  sun.castShadow = true;

  // Fit the orthographic shadow camera to the caster box as the sun sees it.
  const view = new THREE.Matrix4().lookAt(sun.position, center, new THREE.Vector3(0, 1, 0));
  const toLight = view.clone().setPosition(sun.position).invert();
  const bounds = new THREE.Box3();
  const corner = new THREE.Vector3();
  for (let i = 0; i < 8; i++) {
    corner.set(
      i & 1 ? CASTERS.max.x : CASTERS.min.x,
      i & 2 ? CASTERS.max.y : CASTERS.min.y,
      i & 4 ? CASTERS.max.z : CASTERS.min.z,
    );
    bounds.expandByPoint(corner.applyMatrix4(toLight));
  }
  const camera = sun.shadow.camera;
  camera.left = bounds.min.x;
  camera.right = bounds.max.x;
  camera.bottom = bounds.min.y;
  camera.top = bounds.max.y;
  camera.near = 1;
  // Long enough to reach receivers ~40 m down-sun of the frame (its shadow at 20 degrees).
  camera.far = -bounds.min.z + 120;
  camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(mapSize, mapSize);
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.015;
  // A ~0.5 degree sun gives centimetre penumbrae at rope-to-ground distances.
  // (A wider filter than that: the crossbar's shadow falls from 7 m up and is soft in life.)
  sun.shadow.radius = SHADOW_RADIUS;
  // Perf probe: ?stockshadow=1 keeps three's own filter.
  const stock = typeof location !== 'undefined' && new URLSearchParams(location.search).has('stockshadow');
  if (!stock) (sun.shadow as unknown as { filterNode: unknown }).filterNode = softShadow;
  scene.add(sun, sun.target);
  return sun;
}

/** Captures the sky (and a sunlit ground below the horizon) into a PMREM for ambient light. */
export function createSkyLight(renderer: THREE.WebGPURenderer, scene: THREE.Scene): THREE.RenderTarget {
  const envScene = new THREE.Scene();
  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, fog: false });
  material.colorNode = Fn(() => {
    const dir = positionWorld.normalize();
    // Ground bounce: olive-brown land lit by sun and sky, albedo ~0.18.
    const ground = color(0x7a7250).mul(0.75);
    return mix(ground, skyRadiance(dir), smoothstep(-0.04, 0.02, dir.y));
  })();
  envScene.add(new THREE.Mesh(new THREE.SphereGeometry(100, 64, 32), material));
  const pmrem = new THREE.PMREMGenerator(renderer);
  const target = pmrem.fromScene(envScene, 0, 0.1, 1000);
  scene.environment = target.texture;
  scene.environmentIntensity = 1;
  pmrem.dispose();
  return target;
}
