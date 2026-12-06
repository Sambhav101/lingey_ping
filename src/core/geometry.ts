/**
 * Geometry helpers shared by the structure and the village. (three's BufferGeometryUtils imports
 * plain 'three', which would load a second copy next to 'three/webgpu'.)
 */
import * as THREE from 'three/webgpu';

/**
 * Concatenates geometries that share the same Float32 attributes. When the parts are indexed, the
 * indices are concatenated too (offset by each part's first vertex).
 */
export function mergeGeometries(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const names = Object.keys(parts[0]!.attributes);
  const out = new THREE.BufferGeometry();
  let total = 0;
  for (const g of parts) total += g.getAttribute('position').count;
  for (const name of names) {
    const size = parts[0]!.getAttribute(name).itemSize;
    const data = new Float32Array(total * size);
    let offset = 0;
    for (const g of parts) {
      const a = g.getAttribute(name);
      data.set(a.array as Float32Array, offset * size);
      offset += a.count;
    }
    out.setAttribute(name, new THREE.BufferAttribute(data, size));
  }
  if (parts[0]!.getIndex()) {
    let indices = 0;
    for (const g of parts) indices += g.getIndex()!.count;
    const index = new Uint32Array(indices);
    let at = 0;
    let base = 0;
    for (const g of parts) {
      const src = g.getIndex()!;
      for (let i = 0; i < src.count; i++) index[at++] = src.getX(i) + base;
      base += g.getAttribute('position').count;
    }
    out.setIndex(new THREE.BufferAttribute(index, 1));
  }
  out.computeBoundingSphere();
  return out;
}
