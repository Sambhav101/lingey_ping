/**
 * The far world: sky, sun and shadows, sky light, aerial perspective, and the land from the
 * swing's meadow out to the snow range. The meadow, trees and houses are added by other parts.
 */
import * as THREE from 'three/webgpu';
import { Fn, cameraPosition, positionWorld } from 'three/tsl';
import { job, toGeometry } from '../app/jobs';
import { geometryScale } from '../app/quality';
import type { Celled, GeometryData } from '../app/jobRunner';
import { cellMeshes } from '../render/cells';
import { createNear } from './near';
import type { BuildContext, Part } from '../core/types';
import { createAir, type Air } from './air';
import { createFogNode, createMist } from './atmosphere';
import { nearSkyline, snowShare } from './horizon';
import { softClouds } from './clouds';
import { createHillMap, createHillProps } from './hillProps';
import { BANDS, createLandMaterial } from './land';
import { createSkyLight, createSun } from './light';
import { createNoiseTexture } from './near/noiseTexture';
import { cirrus, farCountry, skyRadiance, sunDisc } from './sky';

export { groundHeight } from './terrain';

function createSkyDome(noise: THREE.Texture, air: Air): THREE.Mesh {
  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, fog: false, depthWrite: false });
  const skyline = nearSkyline();
  const snow = snowShare();
  material.colorNode = Fn(() => {
    const dir = positionWorld.sub(cameraPosition).normalize().toVar();
    return farCountry(softClouds(cirrus(skyRadiance(dir), dir, noise, air), dir, noise, air), dir, noise, skyline, snow, air).add(sunDisc(dir));
  })();
  // Inside the camera's far plane (60 km); static, so motion vectors stay right (its cloud drifts
  // a small fraction of a pixel a frame, which the temporal anti-aliasing takes as a change of light).
  const dome = new THREE.Mesh(new THREE.SphereGeometry(55000, 96, 48), material);
  dome.name = 'sky';
  // Drawn after everything solid, behind it in depth: only the sky that shows is shaded (it was
  // drawn first, under all the land and the meadow, most of the frame).
  dome.renderOrder = 1000;
  dome.frustumCulled = false;
  return dome;
}

/**
 * Starts every slow world geometry build in the workers and returns the band jobs by band index.
 * The workers take them longest first by their measured cost (src/app/jobs.ts `jobCost`, the one
 * table of timings), whatever order they are asked for in here; this order only breaks ties of
 * equal cost. Jobs are memoised, so calling it again (createWorld does) is free.
 */
export function prefetchWorld(detail = 1): Promise<Celled<GeometryData>>[] {
  const scale = geometryScale(detail);
  const band = (index: number): void => void job('band', { index, scale });
  band(2);
  // (The hills' houses, tracks and trees.)
  void job('hills', null);
  band(0);
  void job('ground', { scale });
  // (The village: its houses and masonry, the ground's map, where every shrub and tree stands.)
  void job('village', null);
  void job('grass', { scale });
  band(1);
  void job('trees', { scale });
  band(3);
  return BANDS.map((_, index) => job('band', { index, scale }));
}

export async function createWorld({ renderer, rig, detail }: BuildContext): Promise<Part> {
  const bandJobs = prefetchWorld(detail);
  const { scene } = rig;
  const noise = createNoiseTexture();
  // The wind aloft: the sky's cloud and the mist on the hills drift with it.
  const air = createAir();
  scene.add(createSkyDome(noise, air));
  createSun(scene, detail);
  createSkyLight(renderer, scene);
  scene.fogNode = createFogNode();
  scene.add(createMist(noise, air));

  const [bands, hills, village] = await Promise.all([Promise.all(bandJobs), job('hills', null), job('village', null)]);
  // What stands on the hills across the valley, and the map of its tracks and yards for their surface.
  const hillMap = createHillMap(hills.map);
  // (With them, drawn the same way, the houses of our own village beyond the near ground: near/villageBuild.ts.)
  const houses = new Float32Array(hills.houses.length + village.far.length);
  houses.set(hills.houses);
  houses.set(village.far, hills.houses.length);
  scene.add(...createHillProps({ ...hills, houses }));
  for (const [i, band] of BANDS.entries()) {
    const mesh = new THREE.Mesh(toGeometry(bands[i]!, false), createLandMaterial(band, noise, air, hillMap));
    mesh.name = band.name;
    mesh.receiveShadow = band === BANDS[0];
    mesh.matrixAutoUpdate = false;
    // Culled in cells: the bands wrap far round the swing, and most of each is out of view.
    scene.add(cellMeshes(mesh, bands[i]!.cells));
  }
  const near = await createNear(scene, noise, detail);
  return {
    update(frame) {
      air.update(frame.time);
      near.update?.(frame);
    },
  };
}
