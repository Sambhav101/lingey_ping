import { describe, expect, it } from 'vitest';
import { FLARES } from '../src/rider/flare';
import { clothOffset, createClothAir, createClothMemory, offBody, scarfOffset, SLEEVE_LIFT, stepCloth, torsoLift, type ClothAir, flareOffset } from '../src/rider/clothMotion';
import { topShape, trouserShape } from '../src/rider/body';
import { buildPart, type PartMesh } from '../src/rider/build';
import { dupattaHalves } from '../src/rider/dupatta';
import { SCARF_HINGE } from '../src/rider/materials';
import { createEvaluator } from '../src/rider/sdf';
import { bindFrames } from '../src/rider/skeleton';
import { ROPE_LENGTH } from '../src/core/layout';
import { createBreeze, updateBreeze } from '../src/sim/breeze';
import { GRAVITY, type SwingState } from '../src/sim/swing';
import type { Vec3 } from '../src/sim/pose';

declare const process: { env: Record<string, string | undefined> };
const DEG = Math.PI / 180;

/**
 * The cloth's air frame by frame at 60 Hz with the swing held, as the review shots hold it: at rest
 * on the hilltop, and through the bottom of the arc at full speed (about 10 m/s). Settled for 5 s,
 * then sampled for 2 s.
 */
function airSeries(theta: number, omega: number): ClothAir[] {
  const swing = { time: 0, theta, omega, alpha: (-GRAVITY / ROPE_LENGTH) * Math.sin(theta), lean: 0, leanVelocity: 0, amplitude: 0, tension: GRAVITY, pumping: false } as SwingState;
  const breeze = createBreeze();
  const memory = createClothMemory();
  const air = createClothAir();
  const out: ClothAir[] = [];
  for (let i = 0; i < 7 * 60; i++) {
    const t = 15 + i / 60;
    updateBreeze(t, swing, ROPE_LENGTH, breeze);
    stepCloth(memory, air, breeze, t, 1 / 60);
    if (i >= 5 * 60) out.push(structuredClone(air));
  }
  return out;
}
const REST = airSeries(2 * DEG, 0.02);
const SPEED = airSeries(4 * DEG, 1.45);

/** How far a point's displacement wanders over the series: the diagonal of the box it stays in, m. */
function range(series: ClothAir[], at: (air: ClothAir, out: Vec3) => Vec3): number {
  const lo = { x: Infinity, y: Infinity, z: Infinity }, hi = { x: -Infinity, y: -Infinity, z: -Infinity };
  const o = { x: 0, y: 0, z: 0 };
  for (const air of series) {
    at(air, o);
    for (const k of ['x', 'y', 'z'] as const) {
      lo[k] = Math.min(lo[k], o[k]);
      hi[k] = Math.max(hi[k], o[k]);
    }
  }
  return Math.hypot(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
}
const unit = (x: number, y: number, z: number): Vec3 => {
  const l = Math.hypot(x, y, z);
  return { x: x / l, y: y / l, z: z / l };
};

/** Points of the kurta and suruwal (bind frame, seat frame metres) with their normal and wind rig (lever, lift, held). */
const CLOTH: Record<string, { p: Vec3; n: Vec3; rig: [number, number, number]; legs: boolean; rest: number }> = {
  // Loose cloth over the small of the back, on the lee side of the breeze.
  'kurta back': { p: { x: 0.06, y: 0.18, z: 0.12 }, n: unit(0, 0, 1), rig: [0, 0.6, 0], legs: false, rest: 0.004 },
  'kurta sleeve': { p: { x: 0.2, y: 0.45, z: 0.02 }, n: unit(0.6, 0, 0.8), rig: [0, 0.6, 0], legs: false, rest: 0.004 },
  // The front panel on the lap near its hem, and the back panel's hem behind the plank.
  'kurta lap hem': { p: { x: 0.1, y: 0.08, z: -0.3 }, n: unit(0, 1, 0), rig: [0, 1.3, 0.17], legs: false, rest: 0.01 },
  'kurta back hem': { p: { x: 0.05, y: -0.1, z: 0.2 }, n: unit(0, 0, 1), rig: [0.13, 1.3, 0.15], legs: false, rest: 0.015 },
  'suruwal calf': { p: { x: 0.1, y: -0.2, z: -0.42 }, n: unit(0, 0, 1), rig: [0, 0.55, 0], legs: true, rest: 0.004 },
  'suruwal knee': { p: { x: 0.15, y: 0.05, z: -0.38 }, n: unit(1, 0, 0.3), rig: [0, 0.35, 0], legs: true, rest: 0.003 },
};

const { frames } = bindFrames();
const halves = dupattaHalves(frames);
type Half = (typeof halves)[number];
const vec = (a: Float32Array, v: number): Vec3 => ({ x: a[v * 3]!, y: a[v * 3 + 1]!, z: a[v * 3 + 2]! });
const scarfAt = (half: Half, v: number) => (air: ClothAir, out: Vec3): Vec3 =>
  scarfOffset(vec(half.positions, v), vec(half.normals, v), half.ribbon[v * 3]!, half.ribbon[v * 3 + 2]!, vec(half.metric, v), SCARF_HINGE, air, out);
/** The right half's vertex nearest a place on it (along = metres from the chest's middle; across 0..1). */
function scarfVertex(along: number, across: number): number {
  const h = halves[0];
  let best = 0, bd = Infinity;
  for (let v = 0; v < h.ribbon.length / 3; v++) {
    const d = Math.abs(h.metric[v * 3 + 1]! - along) + Math.abs(h.ribbon[v * 3]! - across) * 0.1;
    if (d < bd) (bd = d), (best = v);
  }
  return best;
}
const SCARF: Record<string, { v: number; rest: number }> = {
  'dupatta chest loop': { v: scarfVertex(0.01, 0.5), rest: 0.008 },
  'dupatta shoulder': { v: scarfVertex(0.29, 0.5), rest: 0.004 },
  'dupatta back edge': { v: scarfVertex(0.55, 1), rest: 0.008 },
  'dupatta end': { v: scarfVertex(10, 0.5), rest: 0.02 },
};

describe('all the clothing sways', () => {
  it('every garment, and the dupatta where it lies on the body, moves plainly in the hilltop breeze and more at swing speed', () => {
    const report: string[] = [];
    const check = (name: string, rest: number, at: (air: ClothAir, out: Vec3) => Vec3): void => {
      const r = range(REST, at), s = range(SPEED, at);
      report.push(`${name.padEnd(20)} rest ${(r * 1000).toFixed(1).padStart(5)} mm   speed ${(s * 1000).toFixed(1).padStart(5)} mm`);
      expect(r, name).toBeGreaterThan(rest);
      expect(s, name).toBeGreaterThan(r);
    };
    for (const [name, c] of Object.entries(CLOTH)) check(name, c.rest, (air, out) => clothOffset(c.p, c.n, ...c.rig, air, c.legs, out));
    for (const [name, c] of Object.entries(SCARF)) check(name, c.rest, scarfAt(halves[0], c.v));
    if (process.env.CLOTH_REPORT) console.log(report.join('\n'));
  });

  it('the dupatta lifts off the body but never sinks into the kurta, at rest or at speed', () => {
    const kurta = createEvaluator(topShape(frames));
    const o = { x: 0, y: 0, z: 0 };
    let lowest = Infinity;
    for (const half of halves) {
      for (let v = 0; v < half.ribbon.length / 3; v += 3) {
        // Only where it lies on the body (the free ends hang behind the plank).
        if (half.ribbon[v * 3 + 2]! > 0.05) continue;
        const p = vec(half.positions, v);
        const still = kurta.evaluate(p.x, p.y, p.z);
        for (const air of [...REST, ...SPEED].filter((_, i) => i % 6 === 0)) {
          scarfAt(half, v)(air, o);
          // Never deeper into the kurta than it lies at rest (it lies on it, 3 mm out and more).
          lowest = Math.min(lowest, kurta.evaluate(p.x + o.x, p.y + o.y, p.z + o.z) - Math.min(still, 0.002));
        }
      }
    }
    expect(lowest).toBeGreaterThan(-0.0005);
  });

  it('the kurta and suruwal are never pressed into the body by more than 5 mm (inside their ease of about a centimetre)', () => {
    const o = { x: 0, y: 0, z: 0 };
    for (const [name, c] of Object.entries(CLOTH)) {
      // The same cloth facing the other way (windward), too.
      for (const n of [c.n, { x: -c.n.x, y: -c.n.y, z: -c.n.z }]) {
        for (const air of [...REST, ...SPEED]) {
          clothOffset(c.p, n, ...c.rig, air, c.legs, o);
          if (c.rig[0] > 0) continue; // (the hanging back panel swings, it has no body behind it)
          expect(o.x * n.x + o.y * n.y + o.z * n.z, name).toBeGreaterThan(-0.005);
        }
      }
    }
  });
});

/** The kurta and suruwal as the rider builds them (src/rider/index.ts, the 'part' jobs), built once. */
const garments = (() => {
  let built: { name: string; mesh: PartMesh; legs: boolean }[] | undefined;
  return () =>
    (built ??= [
      { name: 'kurta', mesh: buildPart(topShape(frames), 0.006, false, 8), legs: false },
      { name: 'suruwal', mesh: buildPart(trouserShape(frames), 0.0042, false, 6), legs: true },
    ]);
})();
const at3 = (a: Float32Array, v: number): Vec3 => ({ x: a[v * 3]!, y: a[v * 3 + 1]!, z: a[v * 3 + 2]! });
/** offBody at every vertex of a garment in the bind pose, xyz per vertex. */
function offBodyField(mesh: PartMesh): Float32Array {
  const n = mesh.positions.length / 3;
  const dir = new Float32Array(n * 3);
  const o = { x: 0, y: 0, z: 0 };
  for (let v = 0; v < n; v++) {
    offBody(at3(mesh.positions, v), at3(mesh.normals, v), mesh.skinIndex, mesh.skinWeight, v, frames, o);
    dir.set([o.x, o.y, o.z], v * 3);
  }
  return dir;
}
/** Calls `fn` with the two ends of every triangle edge (shared edges twice). */
function eachEdge(mesh: PartMesh, fn: (a: number, b: number) => void): void {
  const I = mesh.indices;
  for (let t = 0; t < I.length; t += 3) for (let e = 0; e < 3; e++) fn(I[t + e]!, I[t + ((e + 1) % 3)]!);
}

describe('the way the kurta and suruwal stand off the body (offBody)', () => {
  // Where a bone's axis runs on past its joint out through the cloth (the top of a bent knee on the
  // shin's, the elbows, the seat on the pelvis's) and across the garments' closed ends, the outward
  // direction from the axis spun right round between neighbouring vertices (up to 177°), and cloth
  // displaced centimetres along it tore into a lit sawtooth sliver over the knee.
  it('turns smoothly from vertex to vertex: never more than 45° between neighbours', () => {
    for (const { name, mesh } of garments()) {
      const dir = offBodyField(mesh);
      let worst = 0;
      eachEdge(mesh, (a, b) => {
        const c = dir[a * 3]! * dir[b * 3]! + dir[a * 3 + 1]! * dir[b * 3 + 1]! + dir[a * 3 + 2]! * dir[b * 3 + 2]!;
        worst = Math.max(worst, Math.acos(Math.min(Math.max(c, -1), 1)) / DEG);
      });
      // (The kurta's sleeve cuffs reach 39°: a square rim 1.5 cm from the forearm's axis.)
      expect(worst, name).toBeLessThan(45);
    }
  }, 60_000);

  it('cloth displaced along it at swing speed, loose everywhere, never tears apart between neighbouring vertices', () => {
    for (const { name, mesh, legs } of garments()) {
      const dir = offBodyField(mesh);
      const n = mesh.positions.length / 3;
      const off = new Float32Array(n * 3);
      const o = { x: 0, y: 0, z: 0 };
      let worst = 0;
      for (const air of SPEED.filter((_, i) => i % 30 === 0)) {
        for (let v = 0; v < n; v++) {
          clothOffset(at3(mesh.positions, v), at3(dir, v), 0, 1, 0, air, legs, o);
          off.set([o.x, o.y, o.z], v * 3);
        }
        eachEdge(mesh, (a, b) => {
          const apart = Math.hypot(mesh.positions[a * 3]! - mesh.positions[b * 3]!, mesh.positions[a * 3 + 1]! - mesh.positions[b * 3 + 1]!, mesh.positions[a * 3 + 2]! - mesh.positions[b * 3 + 2]!);
          if (apart < 0.002) return; // (slivers the mesher leaves)
          worst = Math.max(worst, Math.hypot(off[a * 3]! - off[b * 3]!, off[a * 3 + 1]! - off[b * 3 + 1]!, off[a * 3 + 2]! - off[b * 3 + 2]!) / apart);
        });
      }
      // How far neighbours part per metre apart: about 6.5 now (the seat's underside, where it turns
      // to the pelvis's axis), over 20 when the direction spun round.
      expect(worst, name).toBeLessThan(10);
    }
  }, 60_000);
});

/**
 * How a point of cloth moves over a series, as a viewer sees it: how far its surface tilts back and
 * forth (deg; the folds' light moving over it) and how far it glides along the body (m; its print
 * shifting): the range of the slope of its displacement along `n` across 5 cm (folds a hand's
 * breadth apart, not the fine ripples, whose light only shimmers), and the diagonal of the box its
 * displacement along the body stays in.
 */
function seen(series: ClothAir[], p: Vec3, n: Vec3, lift: number): { tilt: number; glide: number } {
  // A direction along the cloth.
  const t = unit(n.y, -n.x + n.z, -n.y);
  const ta = unit(t.y * n.z - t.z * n.y, t.z * n.x - t.x * n.z, t.x * n.y - t.y * n.x);
  const o = { x: 0, y: 0, z: 0 };
  let lo = Infinity, hi = -Infinity;
  const glo = { x: Infinity, y: Infinity, z: Infinity }, ghi = { x: -Infinity, y: -Infinity, z: -Infinity };
  for (const air of series) {
    for (const d of [t, ta]) {
      clothOffset({ x: p.x - d.x * 0.025, y: p.y - d.y * 0.025, z: p.z - d.z * 0.025 }, n, 0, lift, 0, air, false, o);
      const h0 = o.x * n.x + o.y * n.y + o.z * n.z;
      clothOffset({ x: p.x + d.x * 0.025, y: p.y + d.y * 0.025, z: p.z + d.z * 0.025 }, n, 0, lift, 0, air, false, o);
      const slope = Math.atan((o.x * n.x + o.y * n.y + o.z * n.z - h0) / 0.05) / DEG;
      lo = Math.min(lo, slope);
      hi = Math.max(hi, slope);
    }
    clothOffset(p, n, 0, lift, 0, air, false, o);
    const h = o.x * n.x + o.y * n.y + o.z * n.z;
    for (const k of ['x', 'y', 'z'] as const) {
      const g = o[k] - n[k] * h;
      glo[k] = Math.min(glo[k], g);
      ghi[k] = Math.max(ghi[k], g);
    }
  }
  return { tilt: hi - lo, glide: Math.hypot(ghi.x - glo.x, ghi.y - glo.y, ghi.z - glo.z) };
}

describe('the kurta body and sleeves sway where a viewer sees it', () => {
  // Places with the lift the mesh gives them (index.ts topRig): the drape's looseness there, and the
  // body's or the sleeve's rule. (Normal both ways: the lee side and the windward side.) The breeze
  // on the hilltop comes up the slope from ahead: it runs along the sides and the sleeves, which
  // glide with it, and meets the front and back head on, which only fold.
  const PLACES: Record<string, { p: Vec3; n: Vec3; lift: number; along: boolean }> = {
    'waist side': { p: { x: 0.15, y: 0.15, z: 0 }, n: unit(1, 0, 0), lift: torsoLift({ x: 0.15, y: 0.15, z: 0 }, 1), along: true },
    'under the arm': { p: { x: 0.14, y: 0.3, z: 0 }, n: unit(1, 0, 0.2), lift: torsoLift({ x: 0.14, y: 0.3, z: 0 }, 0.6), along: true },
    'small of the back': { p: { x: 0.06, y: 0.18, z: 0.12 }, n: unit(0, 0, 1), lift: torsoLift({ x: 0.06, y: 0.18, z: 0.12 }, 1), along: false },
    belly: { p: { x: 0.02, y: 0.15, z: -0.13 }, n: unit(0, 0.2, -1), lift: torsoLift({ x: 0.02, y: 0.15, z: -0.13 }, 1), along: false },
    sleeve: { p: { x: 0.2, y: 0.45, z: 0.02 }, n: unit(0.6, 0, 0.8), lift: SLEEVE_LIFT * 0.6, along: true },
  };
  it('in the hilltop breeze its folds tilt the cloth back and forth by 15° and more, and it glides 5 mm and more along the breeze', () => {
    const report: string[] = [];
    const seenAt: [string, boolean, { tilt: number; glide: number }][] = [];
    for (const [name, c] of Object.entries(PLACES)) {
      for (const n of [c.n, { x: -c.n.x, y: -c.n.y, z: -c.n.z }]) {
        const s = seen(REST, c.p, n, c.lift);
        seenAt.push([name, c.along, s]);
        report.push(`${name.padEnd(18)} lift ${c.lift.toFixed(2)} tilt ${s.tilt.toFixed(1).padStart(5)} deg  glide ${(s.glide * 1000).toFixed(1).padStart(5)} mm`);
      }
    }
    if (process.env.CLOTH_REPORT) console.log(report.join('\n'));
    for (const [name, along, s] of seenAt) {
      expect(s.tilt, name).toBeGreaterThan(15);
      if (along) expect(s.glide, name).toBeGreaterThan(0.005);
    }
  });
});

describe('the flared ends of sleeves and trouser legs hang free', () => {
  const axis = unit(0, 0.3, -1);
  const radial = (angle: number): Vec3 => {
    const e1 = unit(1, 0, 0), e2 = unit(0, 1, 0.3);
    return unit(e1.x * Math.cos(angle) + e2.x * Math.sin(angle), e1.y * Math.cos(angle) + e2.y * Math.sin(angle), e1.z * Math.cos(angle) + e2.z * Math.sin(angle));
  };
  const hem = (angle: number) => (air: ClothAir, out: Vec3): Vec3 => flareOffset(1, 0.025, angle, axis, radial(angle), air, out);

  it('stay put where they are sewn on', () => {
    const o = { x: 0, y: 0, z: 0 };
    for (const air of [...REST, ...SPEED].filter((_, i) => i % 7 === 0)) {
      flareOffset(0, 0.003, 1, axis, radial(1), air, o);
      expect(Math.hypot(o.x, o.y, o.z)).toBe(0);
    }
  });

  it('sway at the hem by centimetres in the hilltop breeze, further at swing speed', () => {
    for (const angle of [0, 1.6, 3.1, 4.7]) {
      const rest = range(REST, hem(angle)), speed = range(SPEED, hem(angle));
      expect(rest).toBeGreaterThan(0.008);
      expect(speed).toBeGreaterThan(rest);
    }
  });

  it('move far less at the wrists than at the ankles (a sleeve sways only slightly)', () => {
    const sleeve = (angle: number) => (air: ClothAir, out: Vec3): Vec3 => flareOffset(1, 0.006, angle, axis, radial(angle), air, out, FLARES.sleeve.motion);
    for (const angle of [0, 1.6, 3.1, 4.7]) {
      // Still alive in the breeze, and under 1.5 cm in the gale at the bottom of the swing.
      expect(range(REST, sleeve(angle))).toBeGreaterThan(0.0015);
      expect(range(SPEED, sleeve(angle))).toBeLessThan(0.015);
    }
  });

  it('are never pushed into the limb under them', () => {
    const o = { x: 0, y: 0, z: 0 };
    for (let k = 0; k < 16; k++) {
      const angle = (k / 16) * Math.PI * 2, n = radial(angle);
      for (const air of [...REST, ...SPEED].filter((_, i) => i % 3 === 0)) {
        flareOffset(1, 0.01, angle, axis, n, air, o);
        expect(o.x * n.x + o.y * n.y + o.z * n.z).toBeGreaterThan(-0.01 - 1e-9);
      }
    }
  });
});

