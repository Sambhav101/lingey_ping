import { describe, expect, it } from 'vitest';
import { createBreeze, updateBreeze } from '../src/sim/breeze';
import {
  BODY,
  MASS_COUNT,
  PLANK_MASS,
  RIDER_MASS,
  SEAT,
  createMasses,
  createPose,
  massesFromPose,
  poseFromLean,
} from '../src/sim/pose';
import { GRAVITY, createSwing, type Swing, type SwingConfig } from '../src/sim/swing';
import { dist } from './helpers';

const DEG = 180 / Math.PI;
const FREE: Partial<SwingConfig> = { dragArea: 0, pivotDamping: 0, pivotFriction: 0, push: 0 };

/** Run for `seconds`, returning the largest |theta| and lowest tension seen. */
function run(swing: Swing, seconds: number, pumping: boolean) {
  let peak = 0;
  let lowestTension = Infinity;
  for (let t = 0; t < seconds; t += 1 / 60) {
    swing.advance(1 / 60, pumping);
    peak = Math.max(peak, Math.abs(swing.state.theta));
    lowestTension = Math.min(lowestTension, swing.state.tension);
  }
  return { peak, lowestTension };
}

/** Time between successive upward zero crossings. */
function measurePeriod(swing: Swing): number {
  const crossings: number[] = [];
  let previous = swing.state.theta;
  while (crossings.length < 2 && swing.state.time < 60) {
    swing.advance(1 / 240, false);
    const now = swing.state.theta;
    if (previous < 0 && now >= 0) crossings.push(swing.state.time);
    previous = now;
  }
  return crossings[1]! - crossings[0]!;
}

describe('pose', () => {
  it('keeps limb lengths and hands on the ropes at every lean', () => {
    const pose = createPose();
    for (let lean = 0; lean <= 1.0001; lean += 0.05) {
      poseFromLean(lean, pose);
      for (const [side, limb] of [[-1, pose.left], [1, pose.right]] as const) {
        expect(dist(limb.shoulder, limb.elbow)).toBeCloseTo(BODY.upperArm, 5);
        expect(dist(limb.elbow, limb.hand)).toBeCloseTo(BODY.forearm, 5);
        expect(limb.hand).toEqual({ x: side * SEAT.gripX, y: SEAT.gripY, z: SEAT.gripZ });
      }
    }
  });

  it('moves the legs forward and the head back as lean grows', () => {
    const tucked = poseFromLean(0, createPose());
    const out = poseFromLean(1, createPose());
    expect(out.left.ankle.z).toBeLessThan(tucked.left.ankle.z - 0.4);
    expect(out.head.z).toBeGreaterThan(tucked.head.z + 0.3);
  });

  it('accounts for the whole rider and the plank', () => {
    const masses = massesFromPose(createPose(), createMasses());
    expect(masses).toHaveLength(MASS_COUNT);
    expect(masses.reduce((sum, m) => sum + m.mass, 0)).toBeCloseTo(RIDER_MASS + PLANK_MASS, 6);
  });
});

describe('swing', () => {
  it('swings freely with the period of a pendulum of its length', () => {
    const swing = createSwing(FREE);
    swing.place(0.1, 0, 0.35);
    const period = measurePeriod(swing);
    // The centre of mass sits above the plank, so slightly shorter than 2π√(L/g) at L = 6.5.
    const full = 2 * Math.PI * Math.sqrt(6.5 / GRAVITY);
    expect(period).toBeGreaterThan(full * 0.93);
    expect(period).toBeLessThan(full);
  });

  it('keeps its height without friction and a still body', () => {
    const swing = createSwing(FREE);
    swing.place(1, 0, 0.35);
    run(swing, 2, false);
    const { peak } = run(swing, 60, false);
    expect(Math.abs(peak - 1) * DEG).toBeLessThan(1.5);
  });

  it('slows down when released', () => {
    const swing = createSwing();
    swing.place(1.2, 0, 0.35);
    run(swing, 30, false);
    const { peak } = run(swing, 8, false);
    expect(peak).toBeLessThan(0.8);
  });

  it('starts from rest and climbs when pumping', () => {
    const swing = createSwing();
    const { peak } = run(swing, 30, true);
    expect(peak * DEG).toBeGreaterThan(25);
  });

  it('gets much higher, in reasonable time, without ever slackening the ropes or looping', () => {
    const swing = createSwing();
    const { peak, lowestTension } = run(swing, 150, true);
    expect(peak * DEG).toBeGreaterThan(70);
    expect(peak * DEG).toBeLessThan(86);
    expect(lowestTension).toBeGreaterThan(0);
  });

  it('times the lean and kick so the body motion alone adds height (a little)', () => {
    const swing = createSwing(FREE);
    swing.place(10 / DEG, 0, 0.35);
    const { peak } = run(swing, 90, true);
    expect(peak * DEG).toBeGreaterThan(12);
    // Documents why `push` exists: seated pumping is weak on a long rope.
    expect(peak * DEG).toBeLessThan(30);
  });

  it('gives the same result however the time is sliced', () => {
    const a = createSwing();
    const b = createSwing();
    for (let i = 0; i < 600; i++) a.advance(1 / 60, true);
    for (let i = 0; i < 1200; i++) b.advance(1 / 120, true);
    expect(a.state.theta).toBeCloseTo(b.state.theta, 6);
  });
});

describe('breeze', () => {
  it('lets hair hang along the ropes on a free swing', () => {
    const swing = createSwing(FREE);
    swing.place(1.1, 0, 0.35);
    const breeze = createBreeze();
    for (let i = 0; i < 240; i++) {
      swing.advance(1 / 60, false);
      updateBreeze(swing.state.time, swing.state, swing.config.ropeLength, breeze);
      // Small remainder because the centre of mass is above the plank.
      expect(Math.abs(breeze.apparentGravity.z)).toBeLessThan(1);
      expect(breeze.apparentGravity.y).toBeLessThan(0);
    }
  });

  it('blows from the front going forward and from behind going back', () => {
    const swing = createSwing(FREE);
    const breeze = createBreeze();
    swing.place(0, 1.2, 0.35);
    updateBreeze(0, swing.state, swing.config.ropeLength, breeze);
    expect(breeze.relative.z).toBeGreaterThan(5);
    swing.place(0, -1.2, 0.35);
    updateBreeze(0, swing.state, swing.config.ropeLength, breeze);
    expect(breeze.relative.z).toBeLessThan(-3);
  });
});
