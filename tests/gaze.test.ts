import { describe, expect, it } from 'vitest';
import { aimAt, BLINK_EVERY, eyeYaw, FIXATION, FOLLOW, gazeAt, WANDER, type Aim, type Gaze } from '../src/rider/gaze';
import { SHOTS } from '../src/app/shots';

// The mouth and eyes must not look dead: the gaze keeps moving.
const at = (time: number, viewer: Aim | null = null): Gaze => ({ ...gazeAt(time, viewer, { blink: 0, yaw: 0, pitch: 0 }) });

describe('living eyes', () => {
  it('blinks every few seconds, shut for an instant', () => {
    let blinks = 0;
    let shutFor = 0;
    let open = true;
    let most = 0;
    for (let t = 0; t < 20 * BLINK_EVERY; t += 0.005) {
      const { blink } = at(t);
      expect(blink).toBeGreaterThanOrEqual(0);
      expect(blink).toBeLessThanOrEqual(1);
      most = Math.max(most, blink);
      if (open && blink > 0.5) blinks++;
      if (blink > 0.5) shutFor += 0.005;
      open = blink <= 0.5;
    }
    expect(blinks).toBe(20);
    expect(most).toBeGreaterThan(0.97);
    expect(shutFor / blinks).toBeLessThan(0.15);
  });

  it('keeps the review renders\' instants open-eyed, and gives the same still for the same instant', () => {
    for (const shot of Object.values(SHOTS)) expect(at(shot.time).blink).toBe(0);
    expect(at(37.81)).toEqual(at(37.81));
  });

  it('jumps from place to place, resting between, never far from straight ahead', () => {
    const places = new Set<string>();
    for (let slot = 0; slot < 40; slot++) {
      const a = at((slot + 0.3) * FIXATION);
      const b = at((slot + 0.9) * FIXATION);
      expect(b.yaw).toBe(a.yaw);
      expect(b.pitch).toBe(a.pitch);
      expect(Math.abs(a.yaw)).toBeLessThanOrEqual(WANDER.yaw);
      expect(a.pitch).toBeGreaterThanOrEqual(-WANDER.down);
      expect(a.pitch).toBeLessThanOrEqual(WANDER.up);
      places.add(`${a.yaw.toFixed(3)} ${a.pitch.toFixed(3)}`);
    }
    expect(places.size).toBeGreaterThan(35);
  });

  it('meets a viewer in front of her much of the time, and no one behind', () => {
    const viewer = { yaw: 0.2, pitch: -0.05 };
    let met = 0;
    for (let slot = 0; slot < 60; slot++) {
      const g = at((slot + 0.5) * FIXATION, viewer);
      if (g.yaw === viewer.yaw && g.pitch === viewer.pitch) met++;
    }
    expect(met).toBeGreaterThan(30);
    expect(met).toBeLessThan(55);
    const far = at(0.5 * FIXATION, { yaw: 2, pitch: 2 });
    expect(Math.abs(far.yaw)).toBeLessThanOrEqual(FOLLOW.yaw);
    expect(Math.abs(far.pitch)).toBeLessThanOrEqual(FOLLOW.pitch);
    const aim = { yaw: 0, pitch: 0 };
    expect(aimAt(0, 0, -1, aim)).not.toBeNull();
    expect(Math.abs(aim.yaw) + Math.abs(aim.pitch)).toBe(0);
    expect(aimAt(0.2, 0, 1, aim)).toBeNull();
    // A viewer toward -x is a positive yaw.
    expect(aimAt(-0.3, 0, -1, aim)!.yaw).toBeGreaterThan(0);
  });

  it('turns the two eyes in, not out (turned out, they stared past everything)', () => {
    const ahead = { blink: 0, yaw: 0, pitch: 0 };
    for (const side of [1, -1]) {
      // The eye looks along -z turned by yaw about y: its x is -sin(yaw). Inward is against `side`.
      expect(-Math.sin(eyeYaw(side, ahead)) * side).toBeLessThan(0);
    }
  });
});
