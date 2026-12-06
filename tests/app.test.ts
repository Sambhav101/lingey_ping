import { describe, expect, it, vi } from 'vitest';
import { endJobs, job } from '../src/app/jobs';
import {
  DESIGN_ASPECT,
  NECK_DOWN,
  NECK_UP,
  VIEWS,
  cameraForward,
  cameraPose,
  clampLook,
  createCameraPose,
  fovForAspect,
  turn,
  type CameraPose,
  type Look,
} from '../src/app/cameraPose';
import { createResolutionScaler, fullPixelRatio } from '../src/app/resolution';
import { createPose, poseFromLean, type Vec3 } from '../src/sim/pose';
import { createSwing } from '../src/sim/swing';

/** Normalised screen position on a 16:9 screen; both within ±1 means visible. */
function project(point: Vec3, camera: CameraPose): { x: number; y: number; ahead: boolean } {
  const local = { x: point.x - camera.x, y: point.y - camera.y, z: point.z - camera.z };
  // Undo the rig's rotations in reverse order: tilt, then yaw, then pitch.
  turn(local, -camera.tilt, 0, local);
  turn(local, 0, -camera.yaw, local);
  turn(local, -camera.pitch, 0, local);
  const half = Math.tan((camera.fov * Math.PI) / 360);
  return { x: local.x / (-local.z * half * (16 / 9)), y: local.y / (-local.z * half), ahead: local.z < 0 };
}

const STRAIGHT: Look = { yaw: 0, pitch: 0 };
/** Elevation of the camera's aim above the world horizon: the seat frame tilted back by theta. */
function aim(camera: CameraPose, theta: number): number {
  const forward = cameraForward(camera, { x: 0, y: 0, z: 0 });
  turn(forward, theta, 0, forward);
  return Math.asin(forward.y);
}

const visible = (p: ReturnType<typeof project>): boolean => p.ahead && Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1;

describe('camera', () => {
  const swing = createSwing();

  it('keeps both hands and knees in your own view when leaning back', () => {
    for (const lean of [0.4, 0.7, 1]) {
      const pose = poseFromLean(lean, createPose());
      swing.place(0, 0, lean);
      const camera = cameraPose('eyes', pose, swing.state, STRAIGHT, createCameraPose());
      for (const limb of [pose.left, pose.right]) {
        expect(visible(project(limb.hand, camera)), `hand at lean ${lean}`).toBe(true);
        expect(visible(project(limb.knee, camera)), `knee at lean ${lean}`).toBe(true);
      }
    }
  });

  it('keeps the whole rider in frame from behind at every height', () => {
    for (const theta of [-1.35, -0.7, 0, 0.7, 1.35]) {
      swing.place(theta, 0, 0.6);
      const pose = poseFromLean(0.6, createPose());
      const camera = cameraPose('behind', pose, swing.state, STRAIGHT, createCameraPose());
      for (const point of [pose.head, pose.pelvis, pose.left.hand, pose.right.hand]) {
        expect(visible(project(point, camera)), `theta ${theta}`).toBe(true);
      }
    }
  });

  it('looks into the drop on the way out and never bends the neck through the body', () => {
    const pose = poseFromLean(0.9, createPose());
    const camera = createCameraPose();
    for (let degrees = -78; degrees <= 78; degrees += 2) {
      const theta = (degrees * Math.PI) / 180;
      swing.place(theta, 0, 0.9);
      cameraPose('eyes', pose, swing.state, STRAIGHT, camera);
      // Within a few degrees of the neck limits (their corners are rounded).
      expect(camera.tilt).toBeGreaterThan(-NECK_DOWN - 0.06);
      expect(camera.tilt).toBeLessThan(NECK_UP + 0.06);
      if (degrees >= 0 && degrees <= 30) expect(aim(camera, theta)).toBeLessThan(0);
    }
  });

  it('keeps the view from behind aimed below the horizon at every height', () => {
    const camera = createCameraPose();
    for (const theta of [-1.35, -0.6, 0, 0.6, 1.35]) {
      swing.place(theta, 0, 0.6);
      cameraPose('behind', createPose(), swing.state, STRAIGHT, camera);
      expect(aim(camera, theta)).toBeLessThan(-0.05);
      expect(aim(camera, theta)).toBeGreaterThan(-0.6);
    }
  });

  it('lets you turn your head down and round, within limits', () => {
    const pose = poseFromLean(0.35, createPose());
    swing.place(0, 0, 0.35);
    const at = (look: Look) => ({ ...cameraPose('eyes', pose, swing.state, look, createCameraPose()) });
    const ahead = at(STRAIGHT);
    const down = at({ yaw: 0, pitch: -1.1 });
    expect(aim(down, 0)).toBeLessThan(aim(ahead, 0) - 0.9);
    // Nodding down carries the eyes forward and lower, over the lap.
    expect(down.z).toBeLessThan(ahead.z);
    expect(down.y).toBeLessThan(ahead.y);
    const left = at({ yaw: 1.5, pitch: 0 });
    expect(cameraForward(left, { x: 0, y: 0, z: 0 }).x).toBeLessThan(-0.8);
    const far = clampLook('eyes', { yaw: 9, pitch: -9 }, { yaw: 0, pitch: 0 });
    expect(far).toEqual({ yaw: VIEWS.eyes.limits.yaw, pitch: -VIEWS.eyes.limits.down });
  });

  it('orbits from behind with the rider still in view', () => {
    const camera = createCameraPose();
    const pose = poseFromLean(0.6, createPose());
    for (const yaw of [-2.4, -1, 1, 2.4]) {
      for (const pitch of [-0.6, 0.3]) {
        swing.place(0.8, 0, 0.6);
        cameraPose('behind', pose, swing.state, { yaw, pitch }, camera);
        expect(visible(project(pose.chest, camera)), `yaw ${yaw} pitch ${pitch}`).toBe(true);
      }
    }
  });

  it('widens the vertical view on narrower screens only', () => {
    expect(fovForAspect(70, DESIGN_ASPECT)).toBe(70);
    expect(fovForAspect(70, 21 / 9)).toBe(70);
    expect(fovForAspect(70, 4 / 3)).toBeGreaterThan(80);
    expect(fovForAspect(70, 0.5)).toBe(100);
  });
});

describe('resolution', () => {
  it('never renders more than 3840×2160', () => {
    expect(fullPixelRatio(2560, 1440, 2)).toBeCloseTo(1.5);
    expect(fullPixelRatio(1440, 900, 2)).toBe(2);
  });

  it('drops pixels when frames are slow and recovers slowly', () => {
    const scaler = createResolutionScaler();
    for (let i = 0; i < 45; i++) scaler.sample(33);
    expect(scaler.scale).toBeCloseTo(0.9);
    for (let i = 0; i < 45 * 5; i++) scaler.sample(16.7);
    expect(scaler.scale).toBeCloseTo(0.9);
    for (let i = 0; i < 45; i++) scaler.sample(16.7);
    expect(scaler.scale).toBeCloseTo(0.95);
    for (let i = 0; i < 45 * 20; i++) scaler.sample(40);
    expect(scaler.scale).toBeCloseTo(0.5);
  });

  it('gives the pixels back when the browser is simply capped at 30 frames a second', () => {
    const scaler = createResolutionScaler();
    for (let i = 0; i < 45 * 3; i++) scaler.sample(1000 / 30);
    expect(scaler.scale).toBeCloseTo(0.7);
    for (let i = 0; i < 45 * 10; i++) scaler.sample(1000 / 30);
    expect(scaler.scale).toBe(1);
    // Real overload afterwards still lowers it.
    for (let i = 0; i < 45; i++) scaler.sample(45);
    expect(scaler.scale).toBeCloseTo(0.9);
  });
});

describe('build workers', () => {
  it('fails the waiting jobs, rather than hanging, when a worker cannot load', async () => {
    class Broken {
      onmessage: unknown = null;
      onerror: (() => void) | null = null;
      onmessageerror: unknown = null;
      postMessage(): void {
        queueMicrotask(() => this.onerror?.());
      }
      terminate(): void {}
    }
    vi.stubGlobal('Worker', Broken);
    try {
      await expect(job('ground', null)).rejects.toThrow('a build worker failed');
    } finally {
      endJobs();
      vi.unstubAllGlobals();
    }
  });
});
