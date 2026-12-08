/**
 * Camera placement for each view, as plain numbers in the seat frame. A view is a config of one
 * rig: add a view by adding an entry here. No three.js.
 *
 * Orientation is three rotations applied in order: `tilt` about the seat's x axis (the automatic
 * part), then `yaw` about the tilted up axis, then `pitch` about the camera's own x axis. Positive
 * pitch looks up; positive yaw turns left.
 */
import type { ViewName } from '../core/types';
import type { RiderPose, Vec3 } from '../sim/pose';
import type { SwingState } from '../sim/swing';
import { DEG, clamp } from '../core/math';
import { PIVOT_HEIGHT, ROPE_LENGTH } from '../core/layout';


export interface CameraPose {
  /** Position in the seat frame. */
  x: number;
  y: number;
  z: number;
  tilt: number;
  yaw: number;
  pitch: number;
  /** Vertical field of view in degrees, for a 16:9 screen. */
  fov: number;
}

/** Where the viewer has turned their head (or orbit), relative to the automatic gaze. */
export interface Look {
  yaw: number;
  pitch: number;
  /** How far out the orbit is, times its usual distance (the scroll wheel; only the view from behind uses it). */
  zoom: number;
}

export interface LookLimits {
  yaw: number;
  down: number;
  up: number;
  /** The orbit goes all the way round: yaw wraps instead of stopping. */
  wrap?: boolean;
}

/** The scroll wheel's range for the view from behind: about 1.7 to 4.4 m out. */
export const ZOOM_MIN = 0.7;
export const ZOOM_MAX = 1.8;
/** The camera from behind keeps at least this far above the ground (flat at y = 0 round the swing), m. */
const GROUND_CLEARANCE = 0.3;
/** Its usual distance from the rider's middle, m. */
const BEHIND_DISTANCE = 2.45;
/** The rider's middle, up the seat frame, m; the orbit's centre is ORBIT_DROP above it. */
const MIDDLE_UP = 0.45;
const ORBIT_DROP = 0.08;

/** An angle brought into [-pi, pi). */
export function wrapAngle(a: number): number {
  return a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
}

export interface ViewConfig {
  fov: number;
  limits: LookLimits;
  place(pose: Readonly<RiderPose>, swing: Readonly<SwingState>, look: Readonly<Look>, out: CameraPose): void;
}


/** A clamp with rounded corners, so the gaze never stops with a jerk. */
function softClamp(v: number, low: number, high: number, knee = 10 * DEG): number {
  const softMin = (a: number, b: number): number => {
    const h = Math.max(knee - Math.abs(a - b), 0) / knee;
    return Math.min(a, b) - (h * h * knee) / 4;
  };
  return -softMin(-softMin(v, high), -low);
}

/** Rotate `v` about x (pitch), then about y (yaw), into `out` (which may be `v`). */
export function turn(v: Vec3, pitch: number, yaw: number, out: Vec3): Vec3 {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const y = cp * v.y - sp * v.z;
  const z = sp * v.y + cp * v.z;
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const x = cy * v.x + sy * z;
  out.z = -sy * v.x + cy * z;
  out.x = x;
  out.y = y;
  return out;
}

/** How far the neck and back let the gaze drop below, or rise above, the body's own forward. */
export const NECK_DOWN = 32 * DEG;
export const NECK_UP = 45 * DEG;

const offset: Vec3 = { x: 0, y: 0, z: 0 };

export const VIEWS: Record<ViewName, ViewConfig> = {
  eyes: {
    fov: 74,
    limits: { yaw: 130 * DEG, down: 75 * DEG, up: 70 * DEG },
    place(pose, swing, look, out) {
      const theta = swing.theta;
      // Going out over the drop the gaze stays low to take in the depth; going back it follows the
      // ground. `follow` is the share of the swing angle the head keeps.
      const forwardness = 0.5 + 0.5 * Math.tanh(theta / (12 * DEG));
      const follow = 0.62 - 0.27 * forwardness;
      const wanted = -19 * DEG + follow * theta + 0.2 * (pose.torsoAngle - 12 * DEG);
      // The head can only bend so far against the body it sits on.
      const gaze = softClamp(wanted, theta - NECK_DOWN, theta + NECK_UP);
      out.tilt = softClamp(gaze, -62 * DEG, 62 * DEG) - theta;
      out.yaw = look.yaw;
      out.pitch = look.pitch;
      // The eyes ride on a neck: turning or nodding moves them, not just their aim.
      offset.x = pose.eye.x - pose.neck.x;
      offset.y = pose.eye.y - pose.neck.y;
      offset.z = pose.eye.z - pose.neck.z;
      turn(offset, 0.4 * out.tilt + 0.6 * look.pitch, look.yaw, offset);
      // Looking down, by choice or because the body is lying back, the head also comes forward
      // and clears the chest.
      const folded = clamp((-out.tilt - 22 * DEG) / (NECK_DOWN - 22 * DEG), 0, 1);
      const crane = 0.07 * clamp(-look.pitch / (60 * DEG), 0, 1) + 0.11 * folded;
      out.x = pose.neck.x + offset.x - Math.sin(look.yaw) * crane;
      out.y = pose.neck.y + offset.y;
      out.z = pose.neck.z + offset.z - Math.cos(look.yaw) * crane;
      out.fov = this.fov;
    },
  },
  behind: {
    fov: 52,
    // All the way round her (owner, 2026-12-08: it used to stop at 150 degrees each way; looking
    // far down and far up was tried and dropped).
    limits: { yaw: Math.PI, down: 38 * DEG, up: 22 * DEG, wrap: true },
    place(_pose, swing, look, out) {
      // A camera that stays level with the world behind the rider, so that out over the drop the
      // valley is under them instead of sky.
      const theta = swing.theta;
      const yaw = 7 * DEG + look.yaw;
      // Pitched so the snow summit (about 16.5 degrees up) stays inside the top of the 52 degree frame.
      const pitch = -8 * DEG + 0.03 * theta + look.pitch;
      offset.x = 0;
      offset.y = 0;
      offset.z = BEHIND_DISTANCE * look.zoom;
      turn(offset, pitch, yaw, offset);
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);
      // Looking up from below, it would go into the ground: it comes in toward her along its line
      // instead, so it stays above it. (The seat hangs ROPE_LENGTH below the pivot.)
      const middle = PIVOT_HEIGHT - ROPE_LENGTH * cos + MIDDLE_UP * cos;
      const lowest = GROUND_CLEARANCE - ORBIT_DROP - middle;
      if (offset.y < lowest) {
        const k = lowest / offset.y;
        offset.x *= k;
        offset.y *= k;
        offset.z *= k;
      }
      const height = offset.y + ORBIT_DROP;
      // World offset from the rider's middle, expressed in the seat frame (which is tilted theta).
      out.x = offset.x + 0.06;
      out.y = MIDDLE_UP + cos * height + sin * offset.z;
      out.z = -sin * height + cos * offset.z;
      out.tilt = -theta;
      out.yaw = yaw;
      out.pitch = pitch;
      out.fov = this.fov;
    },
  },
};

export function createCameraPose(): CameraPose {
  return { x: 0, y: 0, z: 0, tilt: 0, yaw: 0, pitch: 0, fov: 60 };
}

export function clampLook(view: ViewName, look: Readonly<Look>, out: Look): Look {
  const { yaw, down, up, wrap } = VIEWS[view].limits;
  out.yaw = wrap ? wrapAngle(look.yaw) : clamp(look.yaw, -yaw, yaw);
  out.pitch = clamp(look.pitch, -down, up);
  out.zoom = clamp(look.zoom, ZOOM_MIN, ZOOM_MAX);
  return out;
}

const clamped: Look = { yaw: 0, pitch: 0, zoom: 1 };

export function cameraPose(
  view: ViewName,
  pose: Readonly<RiderPose>,
  swing: Readonly<SwingState>,
  look: Readonly<Look>,
  out: CameraPose,
): CameraPose {
  VIEWS[view].place(pose, swing, clampLook(view, look, clamped), out);
  return out;
}

/** The direction the camera faces, in the seat frame. */
export function cameraForward(camera: Readonly<CameraPose>, out: Vec3): Vec3 {
  out.x = 0;
  out.y = 0;
  out.z = -1;
  turn(out, camera.pitch, camera.yaw, out);
  return turn(out, camera.tilt, 0, out);
}

/** The screen shape the views are composed for: 16:9. */
export const DESIGN_ASPECT = 16 / 9;

/**
 * The widest the vertical view gets on a narrow screen, degrees. A flat projection stretches what
 * lies at the top and bottom edges by 1 / cos(angle) squared: 2.4 times at 50 degrees (a near-square
 * window at 100), 1.7 at 40.
 */
export const MAX_VERTICAL_FOV = 80;

/** Keep the horizontal view on screens narrower than DESIGN_ASPECT (up to MAX_VERTICAL_FOV). */
export function fovForAspect(fov: number, aspect: number): number {
  if (aspect >= DESIGN_ASPECT) return fov;
  const vertical = (2 * Math.atan((Math.tan((fov * DEG) / 2) * DESIGN_ASPECT) / aspect)) / DEG;
  return Math.max(fov, Math.min(vertical, MAX_VERTICAL_FOV));
}
