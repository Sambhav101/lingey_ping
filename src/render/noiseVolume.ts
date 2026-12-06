/**
 * The baked gradient noise (core/gradientNoise.ts) as a tiling 3D texture, and its lookup:
 * noise3d(p) is mx_noise_float(p) in one fetch, where the shader's own costs some two hundred
 * operations a call and skin asks for a dozen a pixel. It repeats every NOISE_PERIOD units, and
 * has no mip levels: like the computed noise, it must be faded out by whoever would alias it.
 * Its texels are baked in a build worker and given to it with fillNoise, before the first frame.
 */
import * as THREE from 'three/webgpu';
import { texture3D } from 'three/tsl';
import { NOISE_PERIOD, NOISE_SIZE } from '../core/gradientNoise';
import type { N } from './tsl';

function createVolume(): THREE.Data3DTexture {
  const texture = new THREE.Data3DTexture(new Uint16Array(NOISE_SIZE ** 3), NOISE_SIZE, NOISE_SIZE, NOISE_SIZE);
  texture.format = THREE.RedFormat;
  texture.type = THREE.HalfFloatType;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.wrapR = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.NoColorSpace;
  return texture;
}

let volume: THREE.Data3DTexture | null = null;
const noiseVolume = (): THREE.Data3DTexture => (volume ??= createVolume());

/** The baked tile (bakeNoise), once it is ready. */
export function fillNoise(texels: Uint16Array): void {
  const texture = noiseVolume();
  texture.image.data = texels;
  texture.needsUpdate = true;
}

/** The noise at `p` (a vec3 node). */
export const noise3d = (p: N): N => (texture3D(noiseVolume(), p.div(NOISE_PERIOD)) as N).r;
