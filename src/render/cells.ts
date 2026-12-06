/**
 * Frustum culling for large ring- and disc-shaped meshes: one mesh becomes a group of meshes, one
 * per polar cell, sharing the vertex buffers and the material. Off-screen cells then skip the
 * vertex shader entirely (most of this scene's cost at a fixed resolution is vertex work).
 */
import * as THREE from 'three/webgpu';
import type { Cell } from '../core/cells';

/** `cells` come from splitIntoCells over this mesh's positions and index (done in the build worker). */
export function cellMeshes(mesh: THREE.Mesh, cells: readonly Cell[]): THREE.Group {
  const source = mesh.geometry;
  const group = new THREE.Group();
  group.name = mesh.name;
  group.matrixAutoUpdate = false;
  mesh.updateMatrix();
  for (const cell of cells) {
    const geometry = new THREE.BufferGeometry();
    for (const [name, attribute] of Object.entries(source.attributes)) geometry.setAttribute(name, attribute);
    geometry.setIndex(new THREE.BufferAttribute(cell.index, 1));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(...cell.center), cell.radius);
    const part = new THREE.Mesh(geometry, mesh.material);
    part.name = `${mesh.name}-cell`;
    part.matrixAutoUpdate = false;
    part.matrix.copy(mesh.matrix);
    part.castShadow = mesh.castShadow;
    part.receiveShadow = mesh.receiveShadow;
    part.renderOrder = mesh.renderOrder;
    group.add(part);
  }
  return group;
}
