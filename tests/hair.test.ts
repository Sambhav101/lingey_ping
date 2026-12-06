import { describe, expect, it } from 'vitest';
import { createPose, NEUTRAL_LEAN, poseFromLean, type Vec3 } from '../src/sim/pose';
import { windAt } from '../src/sim/breeze';
import { collidersFromFrames, createColliders } from '../src/rider/anchors';
import { createFrames, solveBones } from '../src/rider/skeleton';
import {
  createHairShapes,
  createHairSim,
  FACE_SPHERES_LOCAL,
  hairShapes,
  HAIR_MARGIN,
  onScalp,
  SCALP_CENTRE,
  SCALP_RADII,
  scalpDirections,
  type HairInput,
  type HairSim,
} from '../src/rider/hairSim';
import { createCapDistance, layoutLocks, layoutStrands, LOCKS_PER_GUIDE, PARTING, RIBBONS_PER_GUIDE } from '../src/rider/hairRoots';
import { dist } from './helpers';
import { HAIR_SHINE } from '../src/rider/hair';

const G = 9.81;

function input(lean: number, gravity: Vec3, wind: Vec3, turbulence = 0): HairInput {
  const pose = poseFromLean(lean, createPose());
  const frames = solveBones(pose, createFrames());
  const rc = collidersFromFrames(frames, createColliders());
  const h = rc.head;
  const spheres = FACE_SPHERES_LOCAL.map((s) => ({
    c: {
      x: h.origin.x + h.x.x * s.c.x + h.y.x * s.c.y + h.z.x * s.c.z,
      y: h.origin.y + h.x.y * s.c.x + h.y.y * s.c.y + h.z.y * s.c.z,
      z: h.origin.z + h.x.z * s.c.x + h.y.z * s.c.y + h.z.z * s.c.z,
    },
    r: s.r,
  }));
  return {
    head: h,
    gravity,
    omega: 0,
    alpha: 0,
    wind,
    time: 0,
    capsules: hairShapes(pose, frames, rc, createHairShapes()),
    spheres,
    turbulence,
  };
}

function run(sim: HairSim, inp: HairInput, seconds: number): void {
  for (let t = 0; t < seconds; t += 1 / 60) {
    inp.time = t;
    sim.step(inp, 1 / 60);
  }
}

const at = (sim: HairSim, g: number, i: number): Vec3 => {
  const o = (g * sim.points + i) * 3;
  return { x: sim.position[o]!, y: sim.position[o + 1]!, z: sim.position[o + 2]! };
};

function maxLengthError(sim: HairSim): number {
  let worst = 0;
  for (let g = 0; g < sim.guides; g++)
    for (let i = 1; i < sim.points; i++) worst = Math.max(worst, Math.abs(dist(at(sim, g, i), at(sim, g, i - 1)) - sim.segment[g]!));
  return worst;
}

/** Deepest penetration of any free particle into the head ellipsoid or a body shape, metres. */
function maxPenetration(sim: HairSim, inp: HairInput): number {
  let worst = 0;
  const h = inp.head;
  for (let g = 0; g < sim.guides; g++) {
    for (let i = 2; i < sim.points; i++) {
      const p = at(sim, g, i);
      const d = { x: p.x - h.origin.x, y: p.y - h.origin.y, z: p.z - h.origin.z };
      const lx = d.x * h.x.x + d.y * h.x.y + d.z * h.x.z - SCALP_CENTRE.x;
      const ly = d.x * h.y.x + d.y * h.y.y + d.z * h.y.z - SCALP_CENTRE.y;
      const lz = d.x * h.z.x + d.y * h.z.y + d.z * h.z.z - SCALP_CENTRE.z;
      const e = Math.hypot(lx / SCALP_RADII.x, ly / SCALP_RADII.y, lz / SCALP_RADII.z);
      if (e < 1) worst = Math.max(worst, (1 - e) * SCALP_RADII.x);
      for (const c of inp.capsules) {
        const ab = { x: c.b.x - c.a.x, y: c.b.y - c.a.y, z: c.b.z - c.a.z };
        const ab2 = ab.x ** 2 + ab.y ** 2 + ab.z ** 2;
        const t = Math.min(Math.max(((p.x - c.a.x) * ab.x + (p.y - c.a.y) * ab.y + (p.z - c.a.z) * ab.z) / ab2, 0), 1);
        const q = { x: c.a.x + ab.x * t, y: c.a.y + ab.y * t, z: c.a.z + ab.z * t };
        worst = Math.max(worst, c.r - dist(p, q));
      }
    }
  }
  return worst;
}

const CASES: Array<[string, number, Vec3, Vec3]> = [
  ['hanging still', 0.35, { x: 0, y: -G, z: 0 }, { x: 0.5, y: 0, z: 1 }],
  ['bottom, going forward', 0.85, { x: 0, y: -2.65 * G, z: 0 }, { x: 1.5, y: 0.2, z: 10.5 }],
  ['bottom, going back', 0.15, { x: 0, y: -2.65 * G, z: 0 }, { x: 1.5, y: 0.2, z: -9 }],
  ['peak', 0.9, { x: 0, y: -0.17 * G, z: 9.6 }, { x: 1, y: 1, z: 2 }],
];

describe('hair simulation', () => {
  it('grows only on the scalp, never on the face', () => {
    expect(onScalp({ x: 0, y: 1, z: 0 })).toBe(true);
    expect(onScalp({ x: 0, y: 0, z: 1 })).toBe(true);
    expect(onScalp({ x: 0, y: 0, z: -1 })).toBe(false);
    expect(onScalp({ x: 0, y: 0.3, z: -0.95 })).toBe(false);
    expect(onScalp({ x: 1, y: -0.1, z: -0.1 })).toBe(false);
    expect(scalpDirections(100)).toHaveLength(100);
  });

  for (const [name, lean, gravity, wind] of CASES) {
    it(`keeps length and stays out of the body: ${name}`, () => {
      const sim = createHairSim({ guides: 48 });
      const inp = input(lean, gravity, wind, 1);
      sim.reset(inp);
      run(sim, inp, 3);
      expect(maxLengthError(sim)).toBeLessThan(1e-5);
      expect(maxPenetration(sim, inp)).toBeLessThan(HAIR_MARGIN * 0.6);
      for (const v of sim.position) expect(Number.isFinite(v)).toBe(true);
    });
  }

  it('settles in still conditions', () => {
    const sim = createHairSim({ guides: 32 });
    const inp = input(0.35, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 0 });
    sim.reset(inp);
    run(sim, inp, 8);
    // Follow-the-leader keeps a phantom velocity on a hanging chain, so judge by positions.
    const before = sim.position.slice();
    run(sim, inp, 1);
    let moved = 0;
    for (let k = 0; k < before.length; k++) moved = Math.max(moved, Math.abs(sim.position[k]! - before[k]!));
    expect(moved).toBeLessThan(0.001);
  });

  const tipZ = (lean: number, gravity: Vec3, wind: Vec3): { z: number; y: number } => {
    const sim = createHairSim({ guides: 48 });
    const inp = input(lean, gravity, wind);
    sim.reset(inp);
    run(sim, inp, 4);
    let z = 0, y = 0;
    for (let g = 0; g < sim.guides; g++) {
      const p = at(sim, g, sim.points - 1);
      z += p.z - inp.head.origin.z;
      y += p.y - inp.head.origin.y;
    }
    return { z: z / sim.guides, y: y / sim.guides };
  };

  it('streams back going forward, whips forward going back, floats at the peak', () => {
    const still = tipZ(0.35, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 0 });
    const forward = tipZ(0.85, { x: 0, y: -2.65 * G, z: 0 }, { x: 0, y: 0, z: 10 });
    const back = tipZ(0.15, { x: 0, y: -2.65 * G, z: 0 }, { x: 0, y: 0, z: -10 });
    // At a peak gravity falls to 0.17 g: the same light air lifts the hair further than at rest.
    // (Round 6: this compared against still air and asked for 15 cm of lift from 2 m/s, which only
    // an overstated drag gave; that drag held the hair out as a stiff wedge at rest. Review 7: the
    // round-6 bar of 2 cm over the breezy hang let almost any sim pass; the sim gives 4.1 cm over
    // it and 3.7 cm over still air, so the bars sit just under those. HISTORY.md, 15 cm -> these.)
    const breezy = tipZ(0.35, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 2 });
    const peak = tipZ(0.35, { x: 0, y: -0.17 * G, z: 0 }, { x: 0, y: 0, z: 2 });
    expect(forward.z).toBeGreaterThan(still.z + 0.15);
    expect(back.z).toBeLessThan(0);
    expect(peak.y).toBeGreaterThan(breezy.y + 0.035);
    expect(peak.y).toBeGreaterThan(still.y + 0.03);
  });

  it('hangs nearly straight in a light breeze at rest (round 6: no stiff wedge)', () => {
    // 3 m/s from ahead at full gravity: a lock of hair (drag ~0.2 v^2) swings only 5-15 degrees.
    const still = tipZ(0.35, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 0 });
    const breeze = tipZ(0.35, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 3 });
    expect(breeze.z - still.z).toBeGreaterThan(0.01);
    expect(breeze.z - still.z).toBeLessThan(0.11);
  });

  it('stirs and swings in the resting breeze but keeps hanging (round 7: a still, stiff curtain)', () => {
    // The real breeze at rest (1.2-3.8 m/s from ahead), over the 1.2 s of the motion review shots.
    const run = (turbulence: number): { stir: number; behind: number } => {
      const sim = createHairSim();
      const inp = input(NEUTRAL_LEAN, { x: 0, y: -G, z: 0 }, { x: 0, y: 0, z: 0 }, turbulence);
      windAt(18.3, inp.wind);
      sim.reset(inp);
      let prev: Vec3[] = [];
      let stir = 0, behind = 0;
      for (let k = 1; k <= 252; k++) {
        inp.time = 18.3 + k / 60;
        windAt(inp.time, inp.wind);
        sim.step(inp, 1 / 60);
        if (k < 180) continue;
        const tips = Array.from({ length: sim.guides }, (_, g) => at(sim, g, sim.points - 1));
        if (prev.length) {
          // Path of each tip across the view from behind (x, y), less the motion of the whole mass.
          const mx = tips.reduce((s, p, g) => s + p.x - prev[g]!.x, 0) / sim.guides;
          const my = tips.reduce((s, p, g) => s + p.y - prev[g]!.y, 0) / sim.guides;
          stir += tips.reduce((s, p, g) => s + Math.hypot(p.x - prev[g]!.x - mx, p.y - prev[g]!.y - my), 0) / sim.guides;
        }
        behind += tips.reduce((s, p) => s + p.z - inp.head.origin.z, 0) / sim.guides / 73;
        prev = tips;
      }
      return { stir, behind };
    };
    const still = run(0);
    const live = run(1);
    // Each tip wanders some 10 cm on its own across the view in that time (before: 2 cm) ...
    expect(live.stir).toBeGreaterThan(0.06);
    // ... while the mass hangs about as far back as it would in air without eddies.
    expect(live.behind - still.behind).toBeLessThan(0.02);
  });

  it('is repeatable and does nothing when time stands still', () => {
    const make = (): HairSim => {
      const sim = createHairSim({ guides: 24 });
      const inp = input(0.6, { x: 0, y: -2 * G, z: 1 }, { x: 1, y: 0, z: 6 }, 1);
      sim.reset(inp);
      run(sim, inp, 1);
      const before = sim.position.slice();
      sim.step(inp, 0);
      expect(sim.position).toEqual(before);
      return sim;
    };
    expect(make().position).toEqual(make().position);
  });
});

describe('strand layout', () => {
  const sim = createHairSim({ guides: 128 });
  const layout = layoutStrands(sim, 2500);

  it('roots every strand on the hair cap, hairline included, and leaves the parting clear', () => {
    const distance = createCapDistance();
    let forehead = 0;
    for (let s = 0; s < layout.count; s++) {
      const x = layout.root[s * 3]!, y = layout.root[s * 3 + 1]!, z = layout.root[s * 3 + 2]!;
      expect(Math.abs(distance(x, y, z))).toBeLessThan(0.0015);
      // Over the forehead, ahead of where the scalp ellipsoid ends: the band that used to be bare.
      if (z < -0.08 && y > 0) forehead++;
      // On top of the head, back to the crown.
      if (y > 0.06 && z < 0.03) expect(Math.abs(x)).toBeGreaterThanOrEqual(PARTING);
    }
    expect(forehead).toBeGreaterThan(layout.count * 0.01);
  });

  it('gathers each strand into the nearest of its guide\'s locks, and cuts the locks to different lengths', () => {
    const locks = new Map<number, Set<string>>();
    const key = (s: number): string => `${layout.lock[s * 3]},${layout.lock[s * 3 + 1]},${layout.lock[s * 3 + 2]}`;
    for (let s = 0; s < layout.count; s++) {
      const g = layout.guide[s]!;
      if (!locks.has(g)) locks.set(g, new Set());
      locks.get(g)!.add(key(s));
    }
    for (let s = 0; s < layout.count; s++) {
      const mine = locks.get(layout.guide[s]!)!;
      expect(mine.size).toBeLessThanOrEqual(LOCKS_PER_GUIDE);
      const to = (k: string): number => {
        const [x, y, z] = k.split(',').map(Number) as [number, number, number];
        return Math.hypot(layout.offset[s * 3]! - x, layout.offset[s * 3 + 1]! - y, layout.offset[s * 3 + 2]! - z);
      };
      for (const other of mine) expect(to(key(s))).toBeLessThanOrEqual(to(other) + 1e-9);
    }
    // Ends of differing length: the full hairs spread over a fifth of their length or more.
    const lengths = [...layout.length].filter((_, s) => !layout.fly[s]).sort((a, b) => a - b);
    const at = (f: number): number => lengths[Math.floor(f * (lengths.length - 1))]!;
    expect(at(0.05)).toBeGreaterThan(0.2);
    expect(at(1)).toBeLessThanOrEqual(1);
    expect(at(0.95) - at(0.05)).toBeGreaterThan(0.2 * at(0.5));
  });

  it('is repeatable', () => {
    expect(layoutStrands(sim, 200).offset).toEqual(layoutStrands(sim, 200).offset);
  });
});

describe('lock layout', () => {
  const sim = createHairSim({ guides: 128 });
  const locks = layoutLocks(sim);

  it('roots each lock by its guide, sets a guide\'s locks at their own depths and cuts them to differing lengths', () => {
    expect(locks.count).toBe(sim.guides * RIBBONS_PER_GUIDE);
    for (let g = 0; g < sim.guides; g++) {
      const layers = Array.from({ length: RIBBONS_PER_GUIDE }, (_, j) => locks.layer[g * RIBBONS_PER_GUIDE + j]!).sort((a, b) => a - b);
      for (let j = 1; j < layers.length; j++) expect(layers[j]! - layers[j - 1]!).toBeGreaterThan(0.03);
    }
    for (let k = 0; k < locks.count; k++) {
      expect(locks.guide[k]).toBe(Math.floor(k / RIBBONS_PER_GUIDE));
      expect(locks.width[k]!).toBeGreaterThanOrEqual(0.008);
      expect(Math.hypot(locks.offset[k * 3]!, locks.offset[k * 3 + 1]!, locks.offset[k * 3 + 2]!)).toBeLessThan(0.035);
    }
    const lengths = [...locks.length].sort((a, b) => a - b);
    const at = (f: number): number => lengths[Math.floor(f * (lengths.length - 1))]!;
    expect(at(0)).toBeGreaterThan(0.15);
    expect(at(1)).toBeLessThanOrEqual(1);
    expect(at(0.9) - at(0.1)).toBeGreaterThan(0.2 * at(0.5));
  });
});

describe('hair shading', () => {
  it('keeps the strands\' surface highlight no stronger than the cuticle reflects (round 6: silver-blonde from above)', () => {
    // Keratin, n = 1.55: ((n - 1) / (n + 1))^2 at normal incidence.
    const f0 = ((1.55 - 1) / (1.55 + 1)) ** 2;
    expect(HAIR_SHINE.r).toBeLessThanOrEqual(f0);
    expect(HAIR_SHINE.r).toBeGreaterThan(f0 / 2);
  });

});
