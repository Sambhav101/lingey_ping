/** Pebbles and a few stones on the track and round the pole feet, half sunk in the dust. */
import * as THREE from 'three/webgpu';
import { createRandom } from '../../core/random';
import { nearHeight, placePebbles } from './layout';

/** A lumpy stone: an icosphere pushed in and out, flattened a little. */
export function stoneGeometry(seed: number, detail = 1): THREE.BufferGeometry {
  const random = createRandom(seed);
  const g = new THREE.IcosahedronGeometry(0.5, detail);
  const p = g.getAttribute('position');
  const v = new THREE.Vector3();
  const bumps = [0, 1, 2].map(() => new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize());
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    let r = 0.5;
    for (const b of bumps) r += 0.09 * Math.max(v.dot(b), 0) ** 2 - 0.04 * (random() - 0.5);
    v.multiplyScalar(r);
    v.y *= 0.62;
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
}

/**
 * A broken rock: a lump split along a handful of flat joints, so it has faces, edges and corners
 * instead of a pebble's roundness. Unit size (about 1 across); faceted normals.
 */
export function rockGeometry(seed: number, detail = 2): THREE.BufferGeometry {
  const random = createRandom(seed);
  const g = new THREE.IcosahedronGeometry(0.5, detail);
  const p = g.getAttribute('position');
  const v = new THREE.Vector3();
  const stretch = new THREE.Vector3(0.8 + random() * 0.5, 0.55 + random() * 0.35, 0.8 + random() * 0.5);
  // Joints: mostly two families of near-parallel planes (bedding and a cross joint), plus strays.
  const bed = new THREE.Vector3(random() - 0.5, 1.6, random() - 0.5).normalize();
  const cross = new THREE.Vector3(random() - 0.5, (random() - 0.5) * 0.4, random() - 0.5).normalize();
  const planes: [THREE.Vector3, number][] = [];
  for (let k = 0; k < 11; k++) {
    const family = k < 3 ? bed : k < 6 ? cross : new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize();
    const n = family.clone().multiplyScalar(k % 2 ? -1 : 1).add(new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(0.3)).normalize();
    planes.push([n, 0.24 + random() * 0.2]);
  }
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    for (const [n, d] of planes) {
      const over = v.dot(n) - d;
      if (over > 0) v.addScaledVector(n, -over);
    }
    p.setXYZ(i, v.x * stretch.x * 1.5, v.y * stretch.y * 1.5, v.z * stretch.z * 1.5);
  }
  g.computeVertexNormals();
  return g;
}

const COLORS = [0x8a7a64, 0x6f6352, 0xa08e74, 0x5e5446, 0x94806a];

export function createPebbles(): THREE.InstancedMesh[] {
  const pebbles = placePebbles();
  const variants = 3;
  const meshes: THREE.InstancedMesh[] = [];
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  const s = new THREE.Vector3();
  const t = new THREE.Vector3();
  const c = new THREE.Color();
  for (let k = 0; k < variants; k++) {
    const mine = pebbles.filter((_, i) => i % variants === k);
    const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.85, metalness: 0, fog: false });
    const mesh = new THREE.InstancedMesh(stoneGeometry(300 + k), material, mine.length);
    mine.forEach((p, i) => {
      e.set((p.tone - 0.5) * 0.5, p.yaw, (p.tone - 0.5) * 0.3);
      q.setFromEuler(e);
      s.set(p.size * (0.8 + p.tone * 0.5), p.size, p.size * (1.2 - p.tone * 0.4));
      // Sunk by about a third of its height.
      t.set(p.x, nearHeight(p.x, p.z) + p.size * 0.12, p.z);
      mesh.setMatrixAt(i, m.compose(t, q, s));
      mesh.setColorAt(i, c.setHex(COLORS[Math.floor(p.tone * COLORS.length) % COLORS.length]!));
    });
    mesh.name = `pebbles-${k}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    meshes.push(mesh);
  }
  return meshes;
}
