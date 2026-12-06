import * as THREE from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { PIVOT_HEIGHT, POLE_FOOT_X, POLE_FOOT_Y, POLE_FOOT_Z, ROPE_LENGTH } from '../src/core/layout';
import { ROPE_RADIUS, ropeCentre } from '../src/core/rope';
import { SEAT } from '../src/sim/pose';
import { CROWN_STIFFNESS, CULM_STIFFNESS, freeLift, growCrown, inTheSwing, poleSway } from '../src/structure/crown';
import { PlantBuilder } from '../src/world/near/plantArrays';
import {
  BAR_RADIUS,
  culmStations,
  lashingLoop,
  lineDistance,
  nearestNode,
  nodeSwelling,
  planBar,
  planFrame,
} from '../src/structure/plan';
import {
  STRAND_OFFSET,
  STRAND_RADIUS,
  lineFrame,
  ropeControlPoints,
  sampleRopeLine,
  strandPoint,
} from '../src/structure/ropePlan';
import { mergeGeometries } from '../src/core/geometry';
import { Strips, roundedBox } from '../src/structure/strips';

const v = (): THREE.Vector3 => new THREE.Vector3();

describe('swing frame plan', () => {
  const pairs = planFrame();

  it('stands all four feet at the same height, two ahead of the seat and two behind', () => {
    // The front legs stand on the same ground as the back two, not in the slope.
    const feet = pairs.flatMap((pair) => pair.poles.map((pole) => pole.pointAt(0, v())));
    expect(feet).toHaveLength(4);
    for (const foot of feet) expect(foot.y).toBe(feet[0]!.y);
    expect(feet.filter((foot) => foot.z < 0)).toHaveLength(2);
    expect(feet.filter((foot) => foot.z > 0)).toHaveLength(2);
    // So the four poles are one length from foot to crossing (the front pair was 0.5 m longer).
    const reach = pairs.flatMap((pair) => pair.poles.map((pole) => pole.crossingAt));
    for (const r of reach) expect(Math.abs(r - reach[0]!)).toBeLessThan(0.05);
  });

  it('puts four poles on their feet, crossing in pairs above head height', () => {
    expect(pairs).toHaveLength(2);
    for (const pair of pairs) {
      for (const pole of pair.poles) {
        const foot = pole.pointAt(0, v());
        expect(Math.abs(Math.abs(foot.x) - POLE_FOOT_X)).toBeLessThan(1e-6);
        expect(Math.abs(Math.abs(foot.z) - POLE_FOOT_Z)).toBeLessThan(1e-6);
        // Sunk a little into its footing in the level hilltop.
        expect(foot.y).toBeLessThan(POLE_FOOT_Y - 0.1);
        expect(foot.y).toBeGreaterThan(POLE_FOOT_Y - 0.4);
        const tip = pole.pointAt(pole.length, v());
        expect(tip.y).toBeGreaterThan(PIVOT_HEIGHT + 0.8);
        expect(tip.y).toBeLessThan(11.5);
        expect(pole.radiusAt(0)).toBeGreaterThan(0.054);
        expect(pole.radiusAt(pole.length)).toBeLessThan(0.032);
      }
      expect(pair.crossing.y).toBeLessThan(PIVOT_HEIGHT);
      expect(pair.crossing.y).toBeGreaterThan(PIVOT_HEIGHT - 0.6);
    }
  });

  it('spaces bamboo nodes 0.2-0.45 m apart and rings them densely', () => {
    for (const pole of pairs.flatMap((p) => p.poles)) {
      for (let i = 1; i < pole.nodes.length; i++) {
        const gap = pole.nodes[i]! - pole.nodes[i - 1]!;
        expect(gap).toBeGreaterThan(0.19);
        expect(gap).toBeLessThan(0.45);
      }
      const stations = culmStations(pole);
      for (let i = 1; i < stations.length; i++) expect(stations[i]!).toBeGreaterThan(stations[i - 1]!);
      for (const n of pole.nodes) expect(stations.some((s) => Math.abs(s - n) < 1e-4)).toBe(true);
    }
  });

  it('is crooked but passes exactly through its crossing', () => {
    for (const pair of pairs) {
      for (const pole of pair.poles) {
        const foot = pole.pointAt(0, v());
        const s = pair.crossing.clone().sub(foot).dot(pole.axis);
        const at = pole.pointAt(s, v());
        // Within the half pass-gap of the pair's mid-point (each pole passes to one side).
        expect(at.distanceTo(pair.crossing)).toBeLessThan(0.07);
        // Up to the crossing it is a nearly straight leg; the free top above it bows over under
        // its own weight (the real poles' leafy tops do), but stays a pole, not a hook.
        let bend = 0;
        let bow = 0;
        for (let t = 0; t <= pole.length; t += 0.25) {
          const p = pole.pointAt(t, v());
          const straight = foot.clone().addScaledVector(pole.axis, t);
          if (t <= pole.crossingAt) bend = Math.max(bend, p.distanceTo(straight));
          else bow = Math.max(bow, p.distanceTo(straight));
        }
        expect(bend).toBeGreaterThan(0.002);
        expect(bend).toBeLessThan(0.15);
        expect(bow).toBeGreaterThan(0.1);
        expect(bow).toBeLessThan(1.2);
      }
    }
  });

  it('rests the crossbar on both poles of each pair without passing through them', () => {
    const bar = new THREE.Vector3(0, PIVOT_HEIGHT, 0);
    const x = new THREE.Vector3(1, 0, 0);
    for (const pair of pairs) {
      for (const pole of pair.poles) {
        const d = lineDistance(pole.pointAt(0, v()), pole.axis, bar, x);
        const r = pole.radiusAt(pole.length - 1.6);
        expect(d).toBeGreaterThan(BAR_RADIUS + r);
        expect(d).toBeLessThan(BAR_RADIUS + r + 0.03);
      }
    }
    const crossbar = planBar();
    expect(crossbar.pointAt(crossbar.length / 2, v()).y).toBeCloseTo(PIVOT_HEIGHT, 2);
  });

  it('raises a ring at each node', () => {
    expect(nodeSwelling(0)).toBeGreaterThan(1.04);
    expect(Math.abs(nodeSwelling(0.15) - 1)).toBeLessThan(0.001);
    expect(nearestNode([1, 1.4], 1.3)).toBeCloseTo(-0.1, 6);
  });
});

describe('lashing loop', () => {
  it('wraps round every cylinder it crosses, a cord radius clear', () => {
    const cylinders = [
      { point: new THREE.Vector3(0, 0, 0), axis: new THREE.Vector3(0, 1, 0), radius: 0.06 },
      { point: new THREE.Vector3(0.11, 0, 0), axis: new THREE.Vector3(0.2, 1, 0.1).normalize(), radius: 0.05 },
    ];
    const cord = 0.0075;
    const loop = lashingLoop(cylinders, new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 1, 0), cord, 64);
    expect(loop).toHaveLength(64);
    for (const p of loop) {
      expect(Math.abs(p.y)).toBeLessThan(1e-9);
      for (const c of cylinders) {
        const w = p.clone().sub(c.point);
        const radial = w.sub(c.axis.clone().multiplyScalar(w.dot(c.axis))).length();
        expect(radial).toBeGreaterThan(c.radius + cord * 0.9);
      }
    }
    // Encloses both axes: every centre is on the inner side of each hull edge (convex, CCW or CW).
    const signs = new Set<number>();
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i]!;
      const b = loop[(i + 1) % loop.length]!;
      if (a.distanceTo(b) < 1e-6) continue;
      for (const c of [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.11, 0, 0)]) {
        const cross = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
        signs.add(Math.sign(cross));
      }
    }
    expect(signs.size).toBe(1);
  });
});

describe('rope path', () => {
  for (const side of [-1, 1] as const) {
    const line = sampleRopeLine(ropeControlPoints(side));

    it(`side ${side}: follows ropeCentre through the hand and runs straight to the bar`, () => {
      const c = { x: 0, y: 0, z: 0 };
      // Through the grip, within 3 mm.
      ropeCentre(side, SEAT.gripY, c);
      const grip = new THREE.Vector3(c.x, c.y, c.z);
      const nearest = Math.min(...line.points.map((p) => p.distanceTo(grip)));
      expect(nearest).toBeLessThan(0.003);
      // Straight from 0.2 m above the hand to 0.3 m below the bar: no point off the chord by > 2 mm.
      const run = line.points.filter((p) => p.y > SEAT.gripY + 0.2 && p.y < ROPE_LENGTH - 0.3);
      const a = run[0]!;
      const b = run[run.length - 1]!;
      const dir = b.clone().sub(a).normalize();
      for (const p of run) {
        const w = p.clone().sub(a);
        expect(w.sub(dir.clone().multiplyScalar(w.clone().dot(dir))).length()).toBeLessThan(0.002);
      }
    });

    it(`side ${side}: wraps the bar and the plank without passing through either`, () => {
      const R = BAR_RADIUS + ROPE_RADIUS;
      const top = line.points.filter((p) => p.y > ROPE_LENGTH - 0.05);
      expect(top.length).toBeGreaterThan(50);
      for (const p of top) expect(Math.hypot(p.y - ROPE_LENGTH, p.z)).toBeGreaterThan(R * 0.9);
      // Under the plank somewhere, and never inside the board.
      expect(Math.min(...line.points.map((p) => p.y))).toBeLessThan(-SEAT.thickness);
      for (const p of line.points) {
        const inside =
          Math.abs(p.x) < SEAT.width / 2 && p.y < 0 && p.y > -SEAT.thickness && Math.abs(p.z) < SEAT.depth / 2;
        expect(inside).toBe(false);
      }
    });

    it(`side ${side}: lays three strands round the centre`, () => {
      const p = v();
      const n = v();
      const bb = v();
      lineFrame(line, 3, p, n, bb);
      expect(n.length()).toBeCloseTo(1, 5);
      const strands = [0, 1, 2].map((k) => strandPoint(line, k, 3, 1, v()));
      for (const s of strands) expect(s.distanceTo(p)).toBeCloseTo(STRAND_OFFSET, 4);
      expect(strands[0]!.distanceTo(strands[1]!)).toBeGreaterThan(STRAND_RADIUS * 1.9);
      expect(STRAND_OFFSET + STRAND_RADIUS).toBeCloseTo(ROPE_RADIUS, 6);
    });
  }
});

describe('strips and geometry helpers', () => {
  it('builds ribbons with sway anchors and merges geometries', () => {
    const strips = new Strips();
    const pts = [v(), new THREE.Vector3(0, 0.1, 0), new THREE.Vector3(0, 0.2, 0.01)];
    strips.add(pts, [0.01, 0.01, 0.005], new THREE.Vector3(1, 0, 0), new THREE.Color(1, 0, 0), 0.5, [1, 2, 0.3]);
    const g = strips.build();
    expect(g.getAttribute('position').count).toBe(6);
    expect(g.getIndex()!.count).toBe(12);
    const sway = g.getAttribute('aSway');
    expect(sway.getX(5)).toBe(1);
    expect(sway.getZ(5)).toBeCloseTo(0.2 + Math.hypot(0, 0.01) - 0.01 + 0.0, 1);
    const merged = mergeGeometries([g, g]);
    expect(merged.getAttribute('position').count).toBe(12);
    expect(merged.getIndex()!.getX(12)).toBe(g.getIndex()!.getX(0) + 6);
  });

  it('rounds the plank to its stated size', () => {
    const box = roundedBox(SEAT.width, SEAT.thickness, SEAT.depth, 0.009);
    box.computeBoundingBox();
    const size = box.boundingBox!.getSize(v());
    expect(size.x).toBeCloseTo(SEAT.width, 4);
    expect(size.y).toBeCloseTo(SEAT.thickness, 4);
    expect(size.z).toBeCloseTo(SEAT.depth, 4);
  });
});

describe('leafy crowns on the poles', () => {
  const poles = planFrame().flatMap((pair) => pair.poles);
  const grow = (): { builder: PlantBuilder; counts: ReturnType<typeof growCrown>[] } => {
    const builder = new PlantBuilder();
    return { builder, counts: poles.map((pole, i) => growCrown(builder, pole, 300 + i, poleSway(pole, i))) };
  };
  const { builder, counts } = grow();
  const arrays = builder.arrays();

  it('gives every pole a leafy crown, not a heavy one: branches at each node of its free top, twigs, many hundreds of blades', () => {
    // Fuller crowns at first (each pole had 9-13 twigs with about a hundred leaves between them),
    // then trimmed back because the crowns were too heavy (it was 1247-1782 a pole, 6082 in all).
    for (const [i, count] of counts.entries()) {
      const nodes = poles[i]!.nodes.filter((s) => s > poles[i]!.crossingAt + 0.4).length;
      expect(count.branches).toBeGreaterThanOrEqual(nodes * 2);
      expect(count.twigs).toBeGreaterThan(90);
      expect(count.leaves).toBeGreaterThan(700);
      expect(count.leaves).toBeLessThan(1450);
    }
    const all = counts.reduce((sum, count) => sum + count.leaves, 0);
    expect(all).toBeGreaterThan(3500);
    expect(all).toBeLessThan(4900);
  });

  it('keeps every crown on its free top: over the crossbar, out of the ropes, within reach of its culm', () => {
    const p = arrays.position;
    for (let v = 0; v < p.length; v += 3) {
      const x = p[v]!;
      const y = p[v + 1]!;
      const z = p[v + 2]!;
      expect(Number.isFinite(x + y + z)).toBe(true);
      // (Blades hang up to 0.45 m under the branch that carries them.)
      expect(y).toBeGreaterThan(PIVOT_HEIGHT - 0.4);
      expect(y).toBeLessThan(12.6);
      expect(Math.abs(x)).toBeLessThan(3.2);
      expect(Math.abs(z)).toBeLessThan(4);
      // Nothing about the ropes where they leave the crossbar.
      if (y < PIVOT_HEIGHT + 0.4) expect(Math.abs(x)).toBeGreaterThan(SEAT.ropeHalfSpacing + 0.1);
    }
    expect(inTheSwing(new THREE.Vector3(0.3, PIVOT_HEIGHT + 0.2, 0))).toBe(true);
    expect(inTheSwing(new THREE.Vector3(1.4, PIVOT_HEIGHT + 1, 0.5))).toBe(false);
  });

  it('sways with its pole: every vertex carries its lift along the branch and along the culm', () => {
    const vertices = arrays.position.length / 3;
    expect(arrays.sway.length).toBe(vertices * 4);
    expect(arrays.carry!.length).toBe(vertices * 2);
    let far = 0;
    for (let v = 0; v < vertices; v++) {
      const lift = arrays.sway[v * 4 + 2]!;
      const carried = arrays.carry![v * 2]!;
      expect(lift).toBeGreaterThanOrEqual(0);
      expect(lift).toBeLessThan(2.6);
      expect(carried).toBeGreaterThan(0.2);
      expect(carried).toBeLessThan(4.2);
      far = Math.max(far, lift);
    }
    expect(far).toBeGreaterThan(1);
    // Held at the lashing: no lift there, growing with the free length above it.
    for (const pole of poles) {
      expect(freeLift(pole, pole.crossingAt)).toBe(0);
      expect(freeLift(pole, pole.length)).toBeGreaterThan(2.2);
    }
    // The blades bend more easily than the culm that carries them.
    expect(CROWN_STIFFNESS).toBeLessThan(CULM_STIFFNESS);
  });

  it('is the same every time', () => {
    expect(grow().builder.arrays().position).toEqual(arrays.position);
  });
});
