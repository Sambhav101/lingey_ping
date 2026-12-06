/**
 * Thin ribbons merged into one geometry: straw in the lashings, bamboo leaves, rope fuzz, the red
 * string. Each ribbon follows a polyline and may carry a sway anchor (attribute aSway, see
 * src/world/near/wind.ts) so the breeze can move it.
 */
import * as THREE from 'three/webgpu';

export class Strips {
  private positions: number[] = [];
  private normals: number[] = [];
  private colors: number[] = [];
  private sway: number[] = [];
  private index: number[] = [];
  private vertices = 0;
  private readonly t = new THREE.Vector3();
  private readonly n = new THREE.Vector3();
  private readonly e = new THREE.Vector3();

  /**
   * Add a ribbon along `points`, `widths[i]` wide, spread along `across` (re-orthogonalised per
   * point). `round` (0..1) tilts the edge normals outward so a flat strip shades like a stalk.
   * `sway` = [rootX, rootZ, phase]; lift is the distance along the ribbon plus `lift0`.
   * `shadeNormal`, if given, replaces the ribbon's own normal (fibres shade like the rope they leave).
   */
  add(
    points: THREE.Vector3[],
    widths: number[],
    across: THREE.Vector3,
    color: THREE.Color,
    round: number,
    sway: [number, number, number] | null,
    lift0 = 0,
    shadeNormal: THREE.Vector3 | null = null,
  ): void {
    const start = this.vertices;
    let lift = lift0;
    for (let i = 0; i < points.length; i++) {
      const p = points[i]!;
      const a = points[Math.max(i - 1, 0)]!;
      const b = points[Math.min(i + 1, points.length - 1)]!;
      this.t.subVectors(b, a).normalize();
      if (i > 0) lift += p.distanceTo(points[i - 1]!);
      this.e.copy(across).addScaledVector(this.t, -across.dot(this.t)).normalize();
      this.n.crossVectors(this.t, this.e).normalize();
      const w = widths[i]! / 2;
      for (const sign of [-1, 1]) {
        this.positions.push(p.x + this.e.x * w * sign, p.y + this.e.y * w * sign, p.z + this.e.z * w * sign);
        const base = shadeNormal ?? this.n;
        const nx = base.x + this.e.x * sign * round;
        const ny = base.y + this.e.y * sign * round;
        const nz = base.z + this.e.z * sign * round;
        const l = Math.hypot(nx, ny, nz) || 1;
        this.normals.push(nx / l, ny / l, nz / l);
        this.colors.push(color.r, color.g, color.b);
        if (sway) this.sway.push(sway[0], sway[1], lift, sway[2]);
        else this.sway.push(p.x, p.z, 0, 0);
      }
      if (i > 0) {
        const v = start + i * 2;
        this.index.push(v - 2, v - 1, v, v, v - 1, v + 1);
      }
    }
    this.vertices += points.length * 2;
  }

  build(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.positions, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.normals, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.colors, 3));
    g.setAttribute('aSway', new THREE.Float32BufferAttribute(this.sway, 4));
    g.setIndex(this.index);
    g.computeBoundingSphere();
    return g;
  }
}

/** A box with every edge rounded to `radius`, normals smooth across the rounds. */
export function roundedBox(width: number, height: number, depth: number, radius: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(width, height, depth, 40, 4, 12);
  const pos = g.getAttribute('position');
  const nor = g.getAttribute('normal');
  const inner = new THREE.Vector3(width / 2 - radius, height / 2 - radius, depth / 2 - radius);
  const p = new THREE.Vector3();
  const c = new THREE.Vector3();
  for (let v = 0; v < pos.count; v++) {
    p.set(pos.getX(v), pos.getY(v), pos.getZ(v));
    c.set(
      Math.min(Math.max(p.x, -inner.x), inner.x),
      Math.min(Math.max(p.y, -inner.y), inner.y),
      Math.min(Math.max(p.z, -inner.z), inner.z),
    );
    p.sub(c).normalize();
    nor.setXYZ(v, p.x, p.y, p.z);
    pos.setXYZ(v, c.x + p.x * radius, c.y + p.y * radius, c.z + p.z * radius);
  }
  return g;
}
