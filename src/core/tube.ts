/**
 * A tube swept along a path with a radius that may vary around and along it: bamboo poles, rope
 * strands, lashings, straps. `update` rewrites the same buffers, so a bending rope costs no
 * allocation.
 */
import * as THREE from 'three/webgpu';

export interface TubeOptions {
  /** Points along the path. */
  segments: number;
  /** Vertices around. */
  sides: number;
  /** Radius at fraction `t` along the path and angle `angle` around it, metres. */
  radius: (t: number, angle: number) => number;
  /** Close the two ends with a flat fan. */
  caps?: boolean;
}

export interface Tube {
  geometry: THREE.BufferGeometry;
  /** `path(t, out)` writes the point at fraction t into `out`. */
  update(path: (t: number, out: THREE.Vector3) => void): void;
  /** The path station (0..segments) a vertex belongs to; cap vertices belong to their end. */
  station(vertex: number): number;
}

/**
 * uv: x = around (0..1, with a duplicated seam vertex), y = metres along the path, measured when
 * `update` is first called.
 */
export function createTube(
  options: TubeOptions,
  path: (t: number, out: THREE.Vector3) => void,
): Tube {
  const { segments, sides, radius, caps = false } = options;
  const ring = sides + 1;
  const bodyVertices = (segments + 1) * ring;
  const vertices = bodyVertices + (caps ? 2 * (ring + 1) : 0);
  const position = new THREE.BufferAttribute(new Float32Array(vertices * 3), 3);
  const normal = new THREE.BufferAttribute(new Float32Array(vertices * 3), 3);
  const uv = new THREE.BufferAttribute(new Float32Array(vertices * 2), 2);

  const index: number[] = [];
  for (let i = 0; i < segments; i++) {
    for (let j = 0; j < sides; j++) {
      const a = i * ring + j;
      const b = a + ring;
      index.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  if (caps) {
    for (let end = 0; end < 2; end++) {
      const start = bodyVertices + end * (ring + 1);
      const centre = start + ring;
      for (let j = 0; j < sides; j++) {
        if (end === 0) index.push(centre, start + j + 1, start + j);
        else index.push(centre, start + j, start + j + 1);
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', position);
  geometry.setAttribute('normal', normal);
  geometry.setAttribute('uv', uv);
  geometry.setIndex(index);

  const point = new THREE.Vector3();
  const ahead = new THREE.Vector3();
  const behind = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const side = new THREE.Vector3();
  const other = new THREE.Vector3();
  const out = new THREE.Vector3();
  let measured = false;

  function update(next: (t: number, out: THREE.Vector3) => void): void {
    let length = 0;
    const step = 0.5 / segments;
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      next(t, point);
      next(Math.min(t + step, 1), ahead);
      next(Math.max(t - step, 0), behind);
      tangent.subVectors(ahead, behind).normalize();
      // Carry the frame along the path (parallel transport) so the tube does not twist.
      if (i === 0) {
        side.set(Math.abs(tangent.x) < 0.9 ? 1 : 0, Math.abs(tangent.x) < 0.9 ? 0 : 1, 0);
      } else if (!measured) {
        next((i - 1) / segments, behind);
        length += behind.distanceTo(point);
      }
      side.addScaledVector(tangent, -side.dot(tangent)).normalize();
      other.crossVectors(tangent, side);
      for (let j = 0; j <= sides; j++) {
        const angle = (j / sides) * Math.PI * 2;
        out.copy(side).multiplyScalar(Math.cos(angle)).addScaledVector(other, Math.sin(angle));
        const r = radius(t, angle % (Math.PI * 2));
        const v = i * ring + j;
        position.setXYZ(v, point.x + out.x * r, point.y + out.y * r, point.z + out.z * r);
        normal.setXYZ(v, out.x, out.y, out.z);
        if (!measured) uv.setXY(v, j / sides, length);
        if (caps && (i === 0 || i === segments)) {
          const end = i === 0 ? 0 : 1;
          const start = bodyVertices + end * (ring + 1);
          const sign = end === 0 ? -1 : 1;
          position.setXYZ(start + j, point.x + out.x * r, point.y + out.y * r, point.z + out.z * r);
          normal.setXYZ(start + j, tangent.x * sign, tangent.y * sign, tangent.z * sign);
          uv.setXY(start + j, 0.5 + 0.5 * Math.cos(angle), 0.5 + 0.5 * Math.sin(angle));
          position.setXYZ(start + ring, point.x, point.y, point.z);
          normal.setXYZ(start + ring, tangent.x * sign, tangent.y * sign, tangent.z * sign);
          uv.setXY(start + ring, 0.5, 0.5);
        }
      }
    }
    measured = true;
    position.needsUpdate = true;
    normal.needsUpdate = true;
    uv.needsUpdate = true;
    geometry.computeBoundingSphere();
  }

  function station(vertex: number): number {
    return vertex < bodyVertices ? Math.floor(vertex / ring) : vertex < bodyVertices + ring + 1 ? 0 : segments;
  }

  update(path);
  return { geometry, update, station };
}
