/**
 * Everything within ~300 m of the swing: the ground (meadow, worn track, the brow and the long
 * slope below it, rice terraces cut into it), grass and wildflowers, pebbles, trees and houses,
 * plus the props that give the drop its scale out to the valley floor (props.ts).
 * One breeze moves the plants.
 */
import * as THREE from 'three/webgpu';
import { job, toGeometry } from '../../app/jobs';
import { geometryScale } from '../../app/quality';
import { cellMeshes } from '../../render/cells';
import type { Frame, Part } from '../../core/types';
import { createCoverTexture, createGroundMaterial } from './ground';
import { createHouseMaterial } from './houseMaterial';
import { createMasonryMaterial } from './houses';
import { createPebbles } from './pebbles';
import { createPlantMesh } from './plants';
import { createProps } from './props';
import { createTrees } from './trees';
import { createWind } from './wind';

/** `noise` is the shared baked noise texture every ground material samples. */
export async function createNear(scene: THREE.Scene, noise: THREE.Texture, detail = 1): Promise<Part> {
  const wind = createWind();
  const scale = geometryScale(detail);
  const [groundData, grassField, treeArrays, village] = await Promise.all([job('ground', { scale }), job('grass', { scale }), job('trees', { scale }), job('village', null)]);

  const cover = createCoverTexture(village.map);
  const ground = new THREE.Mesh(toGeometry(groundData, false), createGroundMaterial(noise, cover));
  ground.name = 'near-ground';
  ground.receiveShadow = true;
  ground.matrixAutoUpdate = false;
  scene.add(cellMeshes(ground, groundData.cells));

  const grass = createPlantMesh(grassField, wind, { stiffness: 0.9, cover });
  grass.name = 'grass';
  scene.add(cellMeshes(grass, grassField.cells));

  scene.add(cellMeshes(createTrees(wind, treeArrays), treeArrays.cells));
  // The village: its houses, and its walls, stacks and path stones, each one mesh drawn in cells.
  // What is drawn in cells or sectors is drawn whole for the first frames (`warm`), so that its
  // buffers and pipelines are made behind the loading screen and not the first time the rider looks round.
  const culled: THREE.Object3D[] = [];
  const materials = { houses: createHouseMaterial(noise), village: createMasonryMaterial() };
  for (const [name, data] of [['houses', village.houses], ['village', village.masonry]] as const) {
    const mesh = new THREE.Mesh(toGeometry(data, false), materials[name]);
    mesh.name = name;
    mesh.matrixAutoUpdate = false;
    mesh.receiveShadow = true;
    const cells = cellMeshes(mesh, data.cells);
    culled.push(...cells.children);
    scene.add(cells);
  }
  const props = createProps(noise, village.rocks, village.crowns);
  culled.push(...props.filter((prop) => prop.name.startsWith('crowns')));
  for (const object of culled) object.frustumCulled = false;
  let warm = 4;
  scene.add(...createPebbles(), ...props);

  // Perf probe: ?hide=crowns,village,grass hides every scene object whose name starts with one.
  const hide = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('hide');
  if (hide) {
    const names = hide.split(',');
    for (const child of scene.children) if (names.some((name) => name !== '' && child.name.startsWith(name))) child.visible = false;
  }

  return {
    update(frame: Frame) {
      if (warm > 0 && --warm === 0) for (const object of culled) object.frustumCulled = true;
      wind.update(frame);
    },
  };
}
