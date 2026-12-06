import { describe, expect, it } from 'vitest';
import { ROPE_RADIUS, ropeCentre } from '../src/core/rope';
import { createPose, poseFromLean, SEAT } from '../src/sim/pose';
import { bindInverses, createColliders, riderColliders, skinMatrices } from '../src/rider/anchors';
import { buildPart, skinVertex } from '../src/rider/build';
import { CHAIN_RADIUS, SOLE_Z, STRAP, buildFoot, buildFootwear, upperHull } from '../src/rider/foot';
import { buildHand, tangentStep } from '../src/rider/hand';
import { lightPast } from '../src/rider/handShadow';
import { dist } from './helpers';
import { norm, sub, toSegment } from '../src/rider/vec';
import { createEvaluator, roundCone, surfaceNets } from '../src/rider/sdf';
import { skinAttributes } from '../src/rider/skin';
import { BIND_LEAN, BONE, bindFrames, createFrames, solveBones, toSeat } from '../src/rider/skeleton';
import { hairCapShape, headShape, topShape, trouserShape } from '../src/rider/body';

/** Edges of a triangle mesh used by only one triangle: each is a slit the background shows through. */
function openEdges(indices: ArrayLike<number>): number {
  const uses = new Map<number, number>();
  for (let t = 0; t < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[t + k]!, b = indices[t + ((k + 1) % 3)]!;
      const key = Math.min(a, b) * 4194304 + Math.max(a, b);
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  let open = 0;
  for (const n of uses.values()) if (n === 1) open++;
  return open;
}

describe('rider meshes', () => {
  // The cell sizes riderSurfaces builds at full detail. (A slit in the hand, a strip of cells the
  // mesher skipped because the field overestimated their distance from the surface, showed the sky
  // through the back of each hand.)
  const { frames } = bindFrames();
  const parts = {
    hands: [buildHand(frames[BONE.hand]!, frames[BONE.forearm]!.o).shape, 0.0012],
    head: [headShape(frames), 0.002],
    top: [topShape(frames), 0.006],
    trousers: [trouserShape(frames), 0.0042],
    feet: [buildFoot(frames).shape, 0.0022],
    cap: [hairCapShape(frames), 0.004],
  } as const;
  it.each(Object.keys(parts))('the %s are closed: no slits', (name) => {
    const [shape, h] = parts[name as keyof typeof parts];
    expect(openEdges(buildPart(shape, h, false, 0).indices)).toBe(0);
  });
});

/** Signed distance from a point to the right rope's surface. */
function ropeDistance(p: { x: number; y: number; z: number }): number {
  let best = Infinity;
  const a = { x: 0, y: 0, z: 0 };
  for (let y = SEAT.gripY - 0.2; y <= SEAT.gripY + 0.2; y += 0.0005) {
    ropeCentre(1, y, a);
    best = Math.min(best, Math.hypot(p.x - a.x, p.y - a.y, p.z - a.z));
  }
  return best - ROPE_RADIUS;
}

describe('surface nets', () => {
  it('meshes a sphere closed, on the surface, wound outward', () => {
    const shape = { prims: [roundCone({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }, 0.1, 0.1, { bone: 0 })], groupK: [0], mirror: false };
    const m = surfaceNets(shape, { x: -0.12, y: -0.12, z: -0.12 }, { x: 0.12, y: 0.12, z: 0.12 }, 0.01);
    for (let i = 0; i < m.positions.length; i += 3) {
      expect(Math.abs(Math.hypot(m.positions[i]!, m.positions[i + 1]!, m.positions[i + 2]!) - 0.1)).toBeLessThan(2e-4);
    }
    const edges = new Map<string, number>();
    for (let t = 0; t < m.indices.length; t += 3) {
      for (let e = 0; e < 3; e++) {
        const a = m.indices[t + e]!, b = m.indices[t + ((e + 1) % 3)]!;
        const key = a < b ? `${a},${b}` : `${b},${a}`;
        edges.set(key, (edges.get(key) ?? 0) + 1);
      }
      // Outward winding: face normal agrees with the position (sphere centre at origin).
      const [a, b, c] = [0, 1, 2].map((k) => m.indices[t + k]! * 3);
      const p = (i: number, k: number): number => m.positions[i + k]!;
      const ux = p(b!, 0) - p(a!, 0), uy = p(b!, 1) - p(a!, 1), uz = p(b!, 2) - p(a!, 2);
      const vx = p(c!, 0) - p(a!, 0), vy = p(c!, 1) - p(a!, 1), vz = p(c!, 2) - p(a!, 2);
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      expect(nx * p(a!, 0) + ny * p(a!, 1) + nz * p(a!, 2)).toBeGreaterThan(0);
    }
    expect([...edges.values()].every((n) => n === 2)).toBe(true);
  });

  it('lays a finger chain tangent to the rope', () => {
    const rho = 0.027;
    const [x, z] = tangentStep(0.03, -0.012, 0.045, rho, -1);
    // The segment from (0.03,-0.012) to (x,z) touches the circle once: closest approach = rho.
    const dx = x - 0.03, dz = z + 0.012;
    const t = Math.max(0, Math.min(1, -(0.03 * dx + -0.012 * dz) / (dx * dx + dz * dz)));
    expect(Math.hypot(0.03 + dx * t, -0.012 + dz * t)).toBeCloseTo(rho, 4);
  });
});

describe('skeleton', () => {
  it('skins the bind pose to itself and follows the joints', () => {
    const { frames } = bindFrames();
    const inv = bindInverses(frames);
    const m = skinMatrices(frames, inv, new Float32Array(frames.length * 16));
    for (let b = 0; b < frames.length; b++) {
      for (let i = 0; i < 16; i++) expect(m[b * 16 + i]!).toBeCloseTo(i % 5 === 0 ? 1 : 0, 5);
    }
    const pose = poseFromLean(0.95, createPose());
    const f = solveBones(pose, createFrames());
    expect(f[BONE.shin]!.o.z).toBeCloseTo(pose.right.knee.z, 6);
    expect(f[BONE.shin + 6]!.o.x).toBeCloseTo(pose.left.knee.x, 6);
    // Right-handed bases on both sides.
    for (const fr of f) {
      const c = fr.x.y * fr.y.z - fr.x.z * fr.y.y;
      expect(c * fr.z.x + (fr.x.z * fr.y.x - fr.x.x * fr.y.z) * fr.z.y + (fr.x.x * fr.y.y - fr.x.y * fr.y.x) * fr.z.z).toBeCloseTo(1, 5);
    }
  });

  it('gives the hair builder colliders that follow the head', () => {
    const c = createColliders();
    const a = riderColliders(poseFromLean(0, createPose()), c).head.origin.z;
    const b = riderColliders(poseFromLean(1, createPose()), c).head.origin.z;
    expect(b - a).toBeGreaterThan(0.3);
    const pose = poseFromLean(BIND_LEAN, createPose());
    riderColliders(pose, c);
    expect(Math.hypot(c.head.origin.x - pose.head.x, c.head.origin.y - pose.head.y, c.head.origin.z - pose.head.z)).toBeLessThan(0.03);
  });
});

describe('hands on the rope', () => {
  const { frames } = bindFrames();
  const model = buildHand(frames[BONE.hand]!, frames[BONE.forearm]!.o);
  const mesh = buildPart(model.shape, 0.0012, false);
  const inv = bindInverses(frames);
  const matrices = new Float32Array(frames.length * 16);
  const p = { x: 0, y: 0, z: 0 };

  it.each([0, 0.25, BIND_LEAN, 0.75, 1])('every finger touches the rope and nothing sinks in (lean %s)', (lean) => {
    const pose = poseFromLean(lean, createPose());
    skinMatrices(solveBones(pose, createFrames()), inv, matrices);
    let deepest = 0;
    const nearNail = model.nails.map(() => Infinity);
    for (let v = 0; v < mesh.rightCount; v++) {
      const bx = mesh.positions[v * 3]!, by = mesh.positions[v * 3 + 1]!, bz = mesh.positions[v * 3 + 2]!;
      skinVertex(mesh, v, matrices, p);
      const d = ropeDistance(p);
      deepest = Math.min(deepest, d);
      model.nails.forEach((n, i) => {
        if (Math.hypot(bx - n.x, by - n.y, bz - n.z) < 0.035) nearNail[i] = Math.min(nearNail[i]!, Math.abs(d));
      });
    }
    // No interpenetration beyond a millimetre (mesh facets and the rope's strands are coarser).
    expect(deepest).toBeGreaterThan(-0.001);
    // Contact: each finger and the thumb come within half a millimetre of the rope.
    for (const gap of nearNail) expect(gap).toBeLessThan(0.0005);
  });

  /** The skin's masks with nothing marked as palm, contact or zone. */
  const unmasked = () => skinAttributes(mesh, model, { palmar: () => 0, contact: () => 0, zone: () => 0 });
  /** A plate reaches no further than this from its nail's centre: its own half diagonal (the thumb's is 10.3 mm). */
  const NAIL_REACH = 0.0105;

  it('draws each nail on the back of its own fingertip and nowhere else', () => {
    const { aSkin3 } = unmasked();
    const seen = model.nails.map(() => 0);
    for (let v = 0; v < mesh.rightCount; v++) {
      const u = aSkin3[v * 4]!, w = aSkin3[v * 4 + 1]!, gate = aSkin3[v * 4 + 2]!;
      const x = mesh.positions[v * 3]!, y = mesh.positions[v * 3 + 1]!, z = mesh.positions[v * 3 + 2]!;
      const d = model.nails.map((n) => Math.hypot(x - n.x, y - n.y, z - n.z));
      const near = Math.min(...d);
      // The material draws the plate where |u| and |v| are under 1 and the gate is open.
      if (gate > 0.05 && Math.abs(u) < 1 && Math.abs(w) < 1) expect(near).toBeLessThan(NAIL_REACH);
      if (gate > 0.95 && Math.abs(u) < 0.5 && Math.abs(w) < 0.5) seen[d.indexOf(near)]! += 1;
    }
    expect(model.nails).toHaveLength(5);
    for (const count of seen) expect(count).toBeGreaterThan(5);
    // Nor between the vertices: a triangle with corners on two fingers' nails swept through a
    // patch of plate on neither (a small triangle of nail on the middle finger of both hands).
    const t = mesh.indices;
    for (let i = 0; i < t.length; i += 3) {
      const corners = [t[i]!, t[i + 1]!, t[i + 2]!];
      if (corners.some((c) => c >= mesh.rightCount)) continue;
      for (const weights of [[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [0.5, 0.5, 0]]) {
        const mix = (of: ArrayLike<number>, size: number, k: number): number => corners.reduce((sum, c, j) => sum + of[c * size + k]! * weights[j]!, 0);
        if (mix(aSkin3, 4, 2) <= 0.05 || Math.abs(mix(aSkin3, 4, 0)) >= 1 || Math.abs(mix(aSkin3, 4, 1)) >= 1) continue;
        const x = mix(mesh.positions, 3, 0), y = mix(mesh.positions, 3, 1), z = mix(mesh.positions, 3, 2);
        expect(Math.min(...model.nails.map((n) => Math.hypot(x - n.x, y - n.y, z - n.z)))).toBeLessThan(NAIL_REACH);
      }
    }
  });

  it('keeps the fingers short, their backs never rising at a joint (not too long, joints not blobs)', () => {
    model.nails.slice(0, 4).forEach((nail, i) => {
      const bones = nail.bones;
      let length = 0;
      for (let j = 1; j < bones.length; j++) length += dist(bones[j]!, bones[j - 1]!);
      expect(length).toBeLessThan(0.0725);
      // How far its back stands from the bone, the finger alone (no neighbour, palm or rope), root
      // to tip: lumps at the joints raised it by 0.8 mm.
      const own = createEvaluator({ ...model.shape, prims: model.shape.prims.filter((prim) => prim.group === i + 1) });
      const centre = { x: 0, y: 0, z: 0 };
      let narrowest = Infinity;
      for (let j = 1; j < bones.length; j++) {
        const a = bones[j - 1]!, b = bones[j]!;
        const t = norm(sub(b, a));
        // (The first sample would be inside the knuckle's rounded end.)
        for (const u of j === 1 ? [0.2, 0.4, 0.6, 0.8] : [0, 0.2, 0.4, 0.6, 0.8]) {
          const at = { x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, z: a.z + (b.z - a.z) * u };
          // The finger's back faces away from the rope it curls round.
          ropeCentre(1, at.y, centre);
          const away = norm({ x: at.x - centre.x, y: 0, z: at.z - centre.z });
          const along = away.x * t.x + away.z * t.z;
          const back = norm({ x: away.x - t.x * along, y: -t.y * along, z: away.z - t.z * along });
          let reach = 0;
          while (reach < 0.014 && own.evaluate(at.x + back.x * reach, at.y + back.y * reach, at.z + back.z * reach) < 0) reach += 0.00005;
          expect(reach).toBeLessThan(narrowest + 0.0003);
          narrowest = Math.min(narrowest, reach);
        }
      }
    });
  });

  it('ends the thumbnail at the end of the thumb and marks it, alone, as one (a correct thumbnail)', () => {
    const thumb = model.nails[4]!;
    expect(model.nails.map((n) => n.thumb ?? false)).toEqual([false, false, false, false, true]);
    // On from the plate's far end along the thumb: barely any fingertip is left past it.
    const field = createEvaluator(model.shape);
    const under = 0.0012;
    let past = 0;
    while (past < 0.01) {
      const s = thumb.hl + past;
      const x = thumb.x + thumb.t.x * s - thumb.n.x * under, y = thumb.y + thumb.t.y * s - thumb.n.y * under, z = thumb.z + thumb.t.z * s - thumb.n.z * under;
      if (field.evaluate(x, y, z) > 0) break;
      past += 0.0001;
    }
    expect(past).toBeLessThan(0.0015);
    const { aSkin3 } = unmasked();
    // Wherever a plate is drawn, it is drawn the thumb's way on the thumb's nail and nowhere else.
    let marked = 0;
    for (let v = 0; v < mesh.rightCount; v++) {
      const [u, w, gate, mark] = [0, 1, 2, 3].map((k) => aSkin3[v * 4 + k]!) as [number, number, number, number];
      if (gate < 0.05 || Math.abs(u) >= 1 || Math.abs(w) >= 1) continue;
      const d = dist({ x: mesh.positions[v * 3]!, y: mesh.positions[v * 3 + 1]!, z: mesh.positions[v * 3 + 2]! }, thumb);
      expect(mark === 1).toBe(d < NAIL_REACH);
      marked += mark;
    }
    expect(marked).toBeGreaterThan(20);
  });

  it('shades the skin behind a digit from the sun, never a digit from itself (for more realistic fingers)', () => {
    // A capsule lying along x with the sun straight up.
    const digit = { a: { x: 0, y: 0, z: 0 }, b: { x: 0.03, y: 0, z: 0 }, r: 0.008, digit: true };
    const up = { x: 0, y: 1, z: 0 };
    expect(lightPast({ x: 0.015, y: -0.02, z: 0 }, up, digit)).toBeLessThan(0.02);
    expect(lightPast({ x: 0.015, y: -0.02, z: 0.02 }, up, digit)).toBe(1);
    // Above it, nothing is between.
    expect(lightPast({ x: 0.015, y: 0.02, z: 0 }, up, digit)).toBe(1);
    // Its own far side is the lighting's business: shading it too turned the skin grey.
    expect(lightPast({ x: 0.015, y: -digit.r - 0.001, z: 0 }, up, digit)).toBe(1);
    // On the hand: twelve finger segments, three of the thumb, and the rope.
    expect(model.shades).toHaveLength(16);
    // The rope shades the very skin that grips it (the pass over its own skin is for digits alone).
    const rope = model.shades[15]!;
    expect(rope.digit).toBe(false);
    const middle = { x: (rope.a.x + rope.b.x) / 2, y: (rope.a.y + rope.b.y) / 2, z: (rope.a.z + rope.b.z) / 2 };
    expect(lightPast({ x: middle.x + ROPE_RADIUS, y: middle.y, z: middle.z }, { x: -1, y: 0, z: 0 }, rope)).toBeLessThan(0.1);
    // With the sun beyond the thumb from the index finger's middle, the thumb throws its shadow there.
    const mid = (c: (typeof model.shades)[number]) => ({ x: (c.a.x + c.b.x) / 2, y: (c.a.y + c.b.y) / 2, z: (c.a.z + c.b.z) / 2 });
    const index = model.shades[1]!;
    const thumb = model.shades[14]!;
    const from = mid(index), to = mid(thumb);
    const l = norm(sub(to, from));
    const skin = { x: from.x + l.x * index.r, y: from.y + l.y * index.r, z: from.z + l.z * index.r };
    expect(lightPast(skin, l, thumb)).toBeLessThan(0.5);
    // No digit shades its own skin, whatever its pads and knuckles add to the capsule: looked at
    // straight through itself from every vertex of every segment.
    const segments = model.shades.slice(0, 15);
    let own = 0, shaded = 0;
    for (let v = 0; v < mesh.rightCount; v++) {
      const at = { x: mesh.positions[v * 3]!, y: mesh.positions[v * 3 + 1]!, z: mesh.positions[v * 3 + 2]! };
      const nearest = segments.reduce((best, c) => (toSegment(at, c.a, c.b) - c.r < toSegment(at, best.a, best.b) - best.r ? c : best));
      if (toSegment(at, nearest.a, nearest.b) - nearest.r > 0.0015) continue;
      own++;
      if (lightPast(at, norm({ x: -mesh.normals[v * 3]!, y: -mesh.normals[v * 3 + 1]!, z: -mesh.normals[v * 3 + 2]! }), nearest) < 0.9) shaded++;
    }
    expect(own).toBeGreaterThan(2000);
    expect(shaded / own).toBeLessThan(0.01);
  });

  it('bakes the creases between fingers as closed and the fingers as thin', () => {
    const bake = mesh.bake!;
    let shut = 0, open = 0, tips = 0, tipThin = 0, arm = 0, armThin = 0;
    for (let v = 0; v < mesh.rightCount; v++) {
      const o = bake[v * 2]!, t = bake[v * 2 + 1]!;
      expect(o).toBeGreaterThanOrEqual(0);
      expect(o).toBeLessThanOrEqual(1);
      open += o / mesh.rightCount;
      if (o < 0.3) shut++;
      const x = mesh.positions[v * 3]!, y = mesh.positions[v * 3 + 1]!, z = mesh.positions[v * 3 + 2]!;
      if (model.nails.some((n) => Math.hypot(x - n.x, y - n.y, z - n.z) < 0.008)) {
        tips++;
        tipThin += t;
      }
      if (mesh.skinIndex[v * 4] === BONE.forearm && mesh.skinWeight[v * 4]! > 0.95) {
        arm++;
        armThin += t;
      }
    }
    // Mostly open skin, with real creases; light comes through a fingertip, not through the forearm.
    expect(open).toBeGreaterThan(0.7);
    expect(shut).toBeGreaterThan(200);
    expect(tipThin / tips).toBeGreaterThan(0.5);
    expect(armThin / arm).toBeLessThan(0.15);
  });
});

describe('feet in chappals', () => {
  const { frames } = bindFrames();
  const foot = buildFoot(frames);
  const wear = buildFootwear(frames, foot.shape);
  const skin = createEvaluator(foot.shape);
  const D = frames[BONE.foot]!;
  /** A seat-frame point in the foot's own frame (x outward, y to the toes, z up). */
  const local = (p: { x: number; y: number; z: number }) => {
    const d = { x: p.x - D.o.x, y: p.y - D.o.y, z: p.z - D.o.z };
    return { x: d.x * D.x.x + d.y * D.x.y + d.z * D.x.z, y: d.x * D.y.x + d.y * D.y.y + d.z * D.y.z, z: d.x * D.z.x + d.y * D.z.y + d.z * D.z.z };
  };
  const solid = (x: number, y: number, z: number): number => {
    const p = toSeat(D, x, y, z, { x: 0, y: 0, z: 0 });
    return skin.evaluate(p.x, p.y, p.z);
  };

  it('takes the upper hull of a profile (a taut strap over a foot)', () => {
    const hull = upperHull([0, 1, 2, 3, 4, 5], [0, 5, 1, 1, 4, 0]);
    [0, 5, 14 / 3, 13 / 3, 4, 0].forEach((h, i) => expect(hull[i]!).toBeCloseTo(h, 9));
  });

  it('is a foot: on the footbed, a heel to toes length, an arch off the ground on the inside only', () => {
    const mesh = buildPart(foot.shape, 0.003, false);
    let low = Infinity, heel = Infinity, toes = -Infinity;
    for (let v = 0; v < mesh.rightCount; v++) {
      const q = local({ x: mesh.positions[v * 3]!, y: mesh.positions[v * 3 + 1]!, z: mesh.positions[v * 3 + 2]! });
      low = Math.min(low, q.z);
      heel = Math.min(heel, q.y);
      toes = Math.max(toes, q.y);
    }
    // The sole is pressed flat on the footbed's top: nothing below it, and it reaches it.
    expect(Math.abs(low - SOLE_Z)).toBeLessThan(0.0004);
    // A woman's foot.
    expect(toes - heel).toBeGreaterThan(0.23);
    expect(toes - heel).toBeLessThan(0.25);
    // 6 mm above the footbed, midway along: air under the inner arch, flesh at the outer border.
    expect(solid(-0.03, 0.04, SOLE_Z + 0.006)).toBeGreaterThan(0);
    expect(solid(0.025, 0.04, SOLE_Z + 0.006)).toBeLessThan(0);
    expect(foot.nails).toHaveLength(5);
  });

  it('lays each strap on the skin from its anchor in the sole to the toe post', () => {
    expect(wear.straps).toHaveLength(2);
    for (const line of wear.straps) {
      // It starts on the footbed, clear of the foot.
      expect(local(line[0]!).z).toBeCloseTo(SOLE_Z, 4);
      let touching = 0, over = 0;
      for (let i = Math.round(line.length * 0.35); i < line.length; i++) {
        const p = line[i]!;
        const d = skin.evaluate(p.x, p.y, p.z);
        // Once on the foot it never sinks under the skin (beyond its own bedding and the easing
        // of its line).
        expect(d).toBeGreaterThan(-STRAP.bed - 0.0006);
        if (i < Math.round(line.length * 0.62)) {
          // Across the instep its middle lies on the skin.
          expect(d).toBeLessThan(0.0015);
          over++;
          if (d < 0.0008) touching++;
        } else {
          // Toward the post it is pulled taut: it bridges the dip behind the toes' knuckles (up
          // to 4.5 mm) and rides on the two toes either side of the post, its middle over the
          // cleft between them: not down in the cleft, where the toes would hide it (5 mm to
          // either side at its height is then deep inside a toe).
          expect(d).toBeLessThan(0.006);
          const q = local(p), r = local(line[i - 1]!);
          const l = Math.hypot(q.x - r.x, q.y - r.y);
          for (const side of [-1, 1]) {
            expect(solid(q.x - ((q.y - r.y) / l) * 0.005 * side, q.y + ((q.x - r.x) / l) * 0.005 * side, q.z + 0.001)).toBeGreaterThan(-0.002);
          }
        }
      }
      expect(touching / over).toBeGreaterThan(0.8);
    }
  });

  it('hangs the anklet round the ankle: on the skin, never cut into it', () => {
    let length = 0, touching = 0;
    wear.anklet.forEach((p, i) => {
      const q = wear.anklet[(i + 1) % wear.anklet.length]!;
      length += Math.hypot(q.x - p.x, q.y - p.y, q.z - p.z);
      const clear = skin.evaluate(p.x, p.y, p.z) - CHAIN_RADIUS;
      // At most half a millimetre of the chain beds into soft skin.
      expect(clear).toBeGreaterThan(-0.0005);
      if (clear < 0.0015) touching++;
    });
    expect(length).toBeGreaterThan(0.22);
    expect(length).toBeLessThan(0.27);
    // A snug chain bears on the ankle bones, the instep and the heel cord.
    expect(touching / wear.anklet.length).toBeGreaterThan(0.25);
  });

  it('builds the sole wound outward and of a sole\'s size', () => {
    const { positions: p, indices } = wear.mesh;
    let volume = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t]! * 3, b = indices[t + 1]! * 3, c = indices[t + 2]! * 3;
      volume += (p[a]! * (p[b + 1]! * p[c + 2]! - p[b + 2]! * p[c + 1]!) + p[a + 1]! * (p[b + 2]! * p[c]! - p[b]! * p[c + 2]!) + p[a + 2]! * (p[b]! * p[c + 1]! - p[b + 1]! * p[c]!)) / 6;
    }
    // Nearly all of it is the sole: about 185 cm2 by 10 to 13.5 mm.
    expect(volume).toBeGreaterThan(1.6e-4);
    expect(volume).toBeLessThan(3.2e-4);
    expect(wear.acc).toHaveLength((p.length / 3) * 4);
  });
});

describe('cloth', () => {
  it('tags each part by its print radius: arms and shins mirrored, thighs and body not, the body apart', async () => {
    // (The material reads the part from the radius: a thigh slimmed past the bound was mirrored.)
    const { PRINT } = await import('../src/rider/body');
    for (const limb of [PRINT.arm, PRINT.shin]) expect(limb).toBeLessThan(PRINT.mirroredBelow);
    expect(PRINT.thigh).toBeGreaterThan(PRINT.mirroredBelow);
    expect(PRINT.thigh).toBeLessThan(PRINT.torsoFrom);
    expect(PRINT.torso).toBeGreaterThan(PRINT.torsoFrom);
    // The debug colouring tells the arms from the shins.
    expect(PRINT.arm).toBeLessThan((PRINT.arm + PRINT.shin) / 2);
  });

  // (Until the sleeves were made free, this was the fitted cuff hugging the wrist.)
  it('hangs open sleeves and trouser ends: clear all round of the limb under them, the arm covered to where they start', async () => {
    const { topShape, trouserShape, SLEEVE_END } = await import('../src/rider/body');
    const { flareMesh, FLARES } = await import('../src/rider/flare');
    const { createEvaluator } = await import('../src/rider/sdf');
    const { frames } = bindFrames();
    const arm = createEvaluator(buildHand(frames[BONE.hand]!, frames[BONE.forearm]!.o).shape);
    for (const [flare, under] of [[FLARES.sleeve, createEvaluator(topShape(frames))], [FLARES.leg, createEvaluator(trouserShape(frames))]] as const) {
      const sheet = flareMesh(frames, flare);
      const p = sheet.part.positions, f = frames[flare.bone]!;
      let nearest = Infinity, widest = 0;
      for (let v = 0; v < sheet.part.rightCount; v++) {
        const t = sheet.attributes.aSeam[0][v * 4 + 1]!;
        const d = under.evaluate(p[v * 3]!, p[v * 3 + 1]!, p[v * 3 + 2]!);
        // Nowhere inside the garment under it (nor the arm).
        nearest = Math.min(nearest, d, flare === FLARES.sleeve ? arm.evaluate(p[v * 3]!, p[v * 3 + 1]!, p[v * 3 + 2]!) : Infinity);
        if (t === 1) {
          const dx = p[v * 3]! - f.o.x, dy = p[v * 3 + 1]! - f.o.y, dz = p[v * 3 + 2]! - f.o.z;
          const along = dx * f.y.x + dy * f.y.y + dz * f.y.z;
          widest = Math.max(widest, Math.hypot(dx - f.y.x * along, dy - f.y.y * along, dz - f.y.z * along));
        }
      }
      expect(nearest).toBeGreaterThan(0);
      // An open hem with room round the limb, but no bell (the sleeves must not be too big).
      expect(widest).toBeGreaterThan(flare.inner1 + 0.006);
      expect(widest).toBeLessThan(flare.inner1 + 0.024);
    }
    // The sleeve under the flare covers the arm's skin, which starts 12 cm up from the wrist.
    expect(SLEEVE_END).toBeGreaterThan(0.255 - 0.118);
    const top = createEvaluator(topShape(frames));
    const A = frames[BONE.forearm]!;
    for (let t = 0.137; t <= SLEEVE_END - 0.01; t += 0.007) {
      for (let k = 0; k < 24; k++) {
        const a = (k / 24) * Math.PI * 2;
        // Where the arm is solid, the sleeve reaches at least as far out.
        let r = 0.06;
        const at = (e: ReturnType<typeof createEvaluator>, q: number): number =>
          e.evaluate(A.o.x + A.y.x * t + (A.x.x * Math.cos(a) + A.z.x * Math.sin(a)) * q, A.o.y + A.y.y * t + (A.x.y * Math.cos(a) + A.z.y * Math.sin(a)) * q, A.o.z + A.y.z * t + (A.x.z * Math.cos(a) + A.z.z * Math.sin(a)) * q);
        while (r > 0 && at(arm, r) >= 0) r -= 0.0002;
        if (r > 0) expect(at(top, r)).toBeLessThan(0);
      }
    }
  });

  it('bump-only folds stay gentle (steep bump slopes band into contour lines)', async () => {
    const { FOLDS, FOLD_MAX_SLOPE } = await import('../src/rider/materials');
    // Steepest slope of the (0.5 + 0.5 cos)^2 fold profile per radian, numerically.
    let profile = 0;
    for (let i = 0; i < 1000; i++) {
      const t = (i / 1000) * Math.PI * 2;
      profile = Math.max(profile, Math.abs((1 + Math.cos(t)) * Math.sin(t)) / 2);
    }
    for (const f of [FOLDS.ring, FOLDS.lap]) expect(f.depth * profile * ((2 * Math.PI) / f.period)).toBeLessThan(FOLD_MAX_SLOPE);
    // exp(-(n/w)^2) peaks in slope at sqrt(2)/w * e^-1/2; gradient noise changes by at most
    // ~2.5 per unit of its input (MaterialX Perlin), so ~2.5 * scale per metre.
    const c = FOLDS.crease;
    expect(c.depth * (Math.SQRT2 / c.width) * Math.exp(-0.5) * 2.5 * c.scale).toBeLessThan(FOLD_MAX_SLOPE);
  });

  it('the baked knee drape is a few soft folds (steep ones drew crumpled paper and jagged self-shadow)', async () => {
    const { kneeDrape } = await import('../src/rider/drape');
    const r = bindFrames().pose.right;
    const unit = (a: { x: number; y: number; z: number }) => {
      const l = Math.hypot(a.x, a.y, a.z);
      return { x: a.x / l, y: a.y / l, z: a.z / l };
    };
    const toHip = unit({ x: r.hip.x - r.knee.x, y: r.hip.y - r.knee.y, z: r.hip.z - r.knee.z });
    const toAnkle = unit({ x: r.ankle.x - r.knee.x, y: r.ankle.y - r.knee.y, z: r.ankle.z - r.knee.z });
    const { fold } = kneeDrape(r, unit({ x: 0, y: toHip.y + toAnkle.y, z: toHip.z + toAnkle.z }));
    // Steepest slope and largest height in the shell where the cloth lies (3.5-7 cm from the
    // thigh and shin bones) within 20 cm of the knee, by central differences.
    const toSeg = (p: { x: number; y: number; z: number }, a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) => {
      const d = { x: b.x - a.x, y: b.y - a.y, z: b.z - a.z };
      const t = Math.min(Math.max(((p.x - a.x) * d.x + (p.y - a.y) * d.y + (p.z - a.z) * d.z) / (d.x * d.x + d.y * d.y + d.z * d.z), 0), 1);
      return Math.hypot(p.x - a.x - d.x * t, p.y - a.y - d.y * t, p.z - a.z - d.z * t);
    };
    const h = 0.001;
    let slope = 0, peak = 0;
    for (let i = 0; i < 40; i++) for (let j = 0; j < 40; j++) for (let k = 0; k < 40; k++) {
      const x = r.knee.x - 0.2 + (i / 39) * 0.4, y = r.knee.y - 0.2 + (j / 39) * 0.4, z = r.knee.z - 0.2 + (k / 39) * 0.4;
      const p = { x, y, z };
      const d = Math.min(toSeg(p, r.hip, r.knee), toSeg(p, r.knee, r.ankle));
      if (d < 0.035 || d > 0.07) continue;
      const gx = (fold(x + h, y, z) - fold(x - h, y, z)) / (2 * h);
      const gy = (fold(x, y + h, z) - fold(x, y - h, z)) / (2 * h);
      const gz = (fold(x, y, z + h) - fold(x, y, z - h)) / (2 * h);
      slope = Math.max(slope, Math.hypot(gx, gy, gz));
      peak = Math.max(peak, Math.abs(fold(x, y, z)));
    }
    expect(peak).toBeGreaterThan(0.002);
    expect(slope).toBeLessThan(0.6);
  });
});
