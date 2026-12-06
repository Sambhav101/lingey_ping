import { describe, expect, it } from 'vitest';
import { clampLook } from '../src/app/cameraPose';
import { SHOTS } from '../src/app/shots';

describe('review shots', () => {
  // A look past its view's limits is clamped when the shot is taken, so such a shot silently
  // repeats another (the behind view's down55 and down75 were copies of its down38).
  it('look only where a viewer can look', () => {
    for (const [name, shot] of Object.entries(SHOTS)) {
      const look = clampLook(shot.view, { yaw: shot.lookYaw, pitch: shot.lookPitch }, { yaw: 0, pitch: 0 });
      expect([name, look.yaw, look.pitch]).toEqual([name, shot.lookYaw, shot.lookPitch]);
    }
  });
});
