/**
 * The path of each swing rope in the seat frame (src/sim/pose.ts): one and a half turns round the
 * plank, up through the hand along ropeCentre(), then two and a half turns round the crossbar.
 * Plus the three-strand twist laid along it. Pure geometry, unit-tested.
 */
import * as THREE from 'three/webgpu';
import { ROPE_LENGTH } from '../core/layout';
import { noise3 } from '../core/random';
import { ROPE_RADIUS, ropeCentre } from '../core/rope';
import type { Vec3 } from '../sim/pose';
import { SEAT } from '../sim/pose';
import { BAR_RADIUS } from './plan';

/** Three-strand rope: strand radius and its offset from the rope's centre, so the outer radius is ROPE_RADIUS. */
export const STRAND_RADIUS = ROPE_RADIUS / (1 + 2 / Math.sqrt(3));
export const STRAND_OFFSET = ROPE_RADIUS - STRAND_RADIUS;
/** Length of rope for one full turn of the lay, metres. */
export const LAY_PITCH = 0.058;

/** Arc-length-sampled centreline with a twist-free frame. */
export interface RopeLine {
  length: number;
  step: number;
  points: THREE.Vector3[];
  tangents: THREE.Vector3[];
  normals: THREE.Vector3[];
  binormals: THREE.Vector3[];
}

/** Rounded-rectangle loop round the plank's cross-section (y-z), at the rope centre's distance. */
function plankLoop(phase: number, out: THREE.Vector3): THREE.Vector3 {
  // phase 0 = top centre, increasing toward the front (-z), down, under, up the back.
  const hz = SEAT.depth / 2;
  const hy = SEAT.thickness / 2;
  const corner = 0.012;
  const r = corner + ROPE_RADIUS * 1.15;
  const az = hz - corner;
  const ay = hy - corner;
  const straightZ = 2 * az;
  const straightY = 2 * ay;
  const arc = (Math.PI / 2) * r;
  const perimeter = 2 * straightZ + 2 * straightY + 4 * arc;
  let d = (((phase % 1) + 1) % 1) * perimeter;
  const cy = -hy;
  // Segments in order from the top centre heading to -z.
  const segs: [number, (f: number) => [number, number]][] = [
    [az, (f) => [-f * az, cy + ay + r]],
    [arc, (f) => [-az - r * Math.sin((f * Math.PI) / 2), cy + ay + r * Math.cos((f * Math.PI) / 2)]],
    [straightY, (f) => [-az - r, cy + ay - f * straightY]],
    [arc, (f) => [-az - r * Math.cos((f * Math.PI) / 2), cy - ay - r * Math.sin((f * Math.PI) / 2)]],
    [straightZ, (f) => [-az + f * straightZ, cy - ay - r]],
    [arc, (f) => [az + r * Math.sin((f * Math.PI) / 2), cy - ay - r * Math.cos((f * Math.PI) / 2)]],
    [straightY, (f) => [az + r, cy - ay + f * straightY]],
    [arc, (f) => [az + r * Math.cos((f * Math.PI) / 2), cy + ay + r * Math.sin((f * Math.PI) / 2)]],
    [az, (f) => [az - f * az, cy + ay + r]],
  ];
  for (let i = 0; i < segs.length; i++) {
    const [len, at] = segs[i]!;
    if (d <= len || i === segs.length - 1) {
      const [z, y] = at(Math.min(d / len, 1));
      return out.set(out.x, y, z);
    }
    d -= len;
  }
  return out;
}

/** Control points for one rope, side -1 (left) or 1 (right). */
export function ropeControlPoints(side: -1 | 1): THREE.Vector3[] {
  const pts: THREE.Vector3[] = [];
  const x0 = side * SEAT.ropeHalfSpacing;
  // Round the plank, listed from the tail (tucked under the plank, inboard) to where the standing
  // part leaves the plank top.
  const turns = 1.6;
  const plankPts: THREE.Vector3[] = [];
  for (let i = 0; i <= 48; i++) {
    const f = i / 48;
    const phase = -turns * f; // backwards from top centre
    const p = plankLoop(phase, new THREE.Vector3());
    // Inner turn first (the tail), the last turn is where the standing rope comes in.
    p.x = x0 - side * 0.036 * f;
    plankPts.push(p);
  }
  // Tail first.
  pts.push(...plankPts.reverse());
  // Leaving the plank top, bending up into the standing part.
  const c = { x: 0, y: 0, z: 0 } as Vec3;
  pts.push(new THREE.Vector3(x0, ROPE_RADIUS + 0.014, -0.012));
  const R = BAR_RADIUS + ROPE_RADIUS * 0.95;
  // Straight runs, densely sampled so nothing between samples can bulge.
  const reach = ROPE_LENGTH - R - 0.02;
  for (let h = 0.06; h < reach; h += 0.01) {
    ropeCentre(side, h, c);
    // Above the hand the rope runs straight to where it leaves the bar's front (a linear ramp
    // added to a straight run keeps it straight).
    const ramp = Math.max(h - SEAT.gripY, 0) / (ROPE_LENGTH - SEAT.gripY);
    pts.push(new THREE.Vector3(c.x, c.y, c.z - R * ramp));
  }
  // Round the bar: start at its front (-z), over the top, two and a half turns working outward.
  const barTurns = 2.5;
  const n = 120;
  for (let i = 0; i <= n; i++) {
    const f = i / n;
    const a = f * barTurns * Math.PI * 2; // 0 = front
    pts.push(
      new THREE.Vector3(
        x0 + side * ROPE_RADIUS * 2.1 * f * barTurns,
        ROPE_LENGTH + R * Math.sin(a),
        -R * Math.cos(a),
      ),
    );
  }
  // Light smoothing takes the corners off the joins between the pieces.
  for (let pass = 0; pass < 4; pass++) {
    const copy = pts.map((p) => p.clone());
    for (let i = 1; i < pts.length - 1; i++) {
      pts[i]!.copy(copy[i]!).multiplyScalar(0.5).addScaledVector(copy[i - 1]!, 0.25).addScaledVector(copy[i + 1]!, 0.25);
    }
  }
  return pts;
}

/** Sample the control points at even arc length with parallel-transported frames. */
export function sampleRopeLine(controls: THREE.Vector3[], step = 0.004): RopeLine {
  const cumulative = [0];
  for (let i = 1; i < controls.length; i++) cumulative.push(cumulative[i - 1]! + controls[i]!.distanceTo(controls[i - 1]!));
  const length = cumulative[cumulative.length - 1]!;
  const count = Math.ceil(length / step) + 1;
  const points: THREE.Vector3[] = [];
  const tangents: THREE.Vector3[] = [];
  const normals: THREE.Vector3[] = [];
  const binormals: THREE.Vector3[] = [];
  let j = 1;
  for (let i = 0; i < count; i++) {
    const s = (i / (count - 1)) * length;
    while (j < controls.length - 1 && cumulative[j]! < s) j++;
    const f = (s - cumulative[j - 1]!) / Math.max(cumulative[j]! - cumulative[j - 1]!, 1e-9);
    points.push(new THREE.Vector3().lerpVectors(controls[j - 1]!, controls[j]!, Math.min(Math.max(f, 0), 1)));
  }
  for (let i = 0; i < count; i++) {
    const a = points[Math.max(i - 2, 0)]!;
    const b = points[Math.min(i + 2, count - 1)]!;
    tangents.push(b.clone().sub(a).normalize());
  }
  const n = new THREE.Vector3(1, 0, 0);
  n.addScaledVector(tangents[0]!, -n.dot(tangents[0]!)).normalize();
  for (let i = 0; i < count; i++) {
    const t = tangents[i]!;
    n.addScaledVector(t, -n.dot(t));
    // Guard against a frame collapsing onto the tangent.
    if (n.lengthSq() < 1e-8) n.set(t.y, -t.x, 0);
    if (n.lengthSq() < 1e-8) n.set(0, t.z, -t.y);
    n.normalize();
    normals.push(n.clone());
    binormals.push(new THREE.Vector3().crossVectors(t, n));
  }
  return { length, step: length / (count - 1), points, tangents, normals, binormals };
}

/** Linear lookup into the sampled line at arc length s: centre and frame. */
export function lineFrame(
  line: RopeLine,
  s: number,
  point: THREE.Vector3,
  normal: THREE.Vector3,
  binormal: THREE.Vector3,
): void {
  const x = Math.min(Math.max(s / line.step, 0), line.points.length - 1.0001);
  const i = Math.floor(x);
  const f = x - i;
  point.lerpVectors(line.points[i]!, line.points[i + 1]!, f);
  normal.lerpVectors(line.normals[i]!, line.normals[i + 1]!, f).normalize();
  binormal.lerpVectors(line.binormals[i]!, line.binormals[i + 1]!, f).normalize();
}

/** Lay angle at arc length s: a hand-twisted rope's pitch wanders a little. */
export function layAngle(s: number, seed: number): number {
  return (2 * Math.PI * s) / LAY_PITCH + 1.4 * noise3(s * 2.1, seed);
}

/** Centre of strand k (0..2) at arc length s. */
export function strandPoint(line: RopeLine, k: number, s: number, seed: number, out: THREE.Vector3): THREE.Vector3 {
  const p = new THREE.Vector3();
  const n = new THREE.Vector3();
  const b = new THREE.Vector3();
  lineFrame(line, s, p, n, b);
  const a = layAngle(s, seed) + (k * 2 * Math.PI) / 3;
  return out.copy(p).addScaledVector(n, Math.cos(a) * STRAND_OFFSET).addScaledVector(b, Math.sin(a) * STRAND_OFFSET);
}
