/**
 * What keeps a face from looking dead: the eyes blink every few seconds and jump from one place to
 * another, and meet the viewer's when there is one in front of them. Worked out from the time alone, so a still of one instant is always the same
 * and nothing drifts however long the page stays open. No three.js, no allocation.
 */
import { clamp, smoothstep } from '../core/math';
import { hash } from '../core/random';

/** A direction from the eyes, from straight ahead, rad: + toward the head's -x, and + up. */
export interface Aim {
  yaw: number;
  pitch: number;
}

/** Where the eyes point, and how far the lids are shut. */
export interface Gaze extends Aim {
  /** 0 open .. 1 shut. */
  blink: number;
}

/** Each eye turned in this much, rad, so the two meet a little over a metre ahead. */
const CONVERGE = 0.025;
/** The yaw of one eye (`side` 1: the one at +x; -1: at -x) for a gaze. */
export const eyeYaw = (side: number, gaze: Readonly<Gaze>): number => gaze.yaw + side * CONVERGE;
/** Where a point seen from between the eyes lies (head frame: face toward -z), or null when it is not in front of the face. */
export function aimAt(dx: number, dy: number, dz: number, out: Aim): Aim | null {
  out.yaw = Math.atan2(-dx, -dz);
  out.pitch = Math.atan2(dy, Math.hypot(dx, dz));
  return Math.abs(out.yaw) < 0.7 && Math.abs(out.pitch) < 0.5 ? out : null;
}

/** One blink in each stretch this long, s, somewhere in its first part. */
export const BLINK_EVERY = 4.2;
const BLINK_WITHIN = 2.8;
/** The lid falls faster than it lifts, s. */
const BLINK_CLOSE = 0.07;
const BLINK_OPEN = 0.12;
/** How long the eyes rest on one place, and how long they take to jump to the next, s. */
export const FIXATION = 1.7;
const SACCADE = 0.05;
/** How far the eyes wander from straight ahead, and how far they follow a viewer, rad. */
// (Kept small: at 0.13 rad a still caught both irises off to one side; they should sit
// near the middle.)
export const WANDER = { yaw: 0.025, down: 0.02, up: 0.015 } as const;
export const FOLLOW = { yaw: 0.28, pitch: 0.16 } as const;
/** The share of fixations spent on a viewer who is there to be looked at. */
const MEETS = 0.65;

/** 0..1 by the slot and the use it is put to. */
const dice = (slot: number, use: number): number => hash(slot, use, 7);

function blinkAt(time: number): number {
  const slot = Math.floor(time / BLINK_EVERY);
  const since = time - (slot * BLINK_EVERY + 0.6 + dice(slot, 1) * BLINK_WITHIN);
  if (since <= 0) return 0;
  return since < BLINK_CLOSE ? smoothstep(0, BLINK_CLOSE, since) : 1 - smoothstep(0, BLINK_OPEN, since - BLINK_CLOSE);
}

/** Where the eyes rest during `slot`, into `out`. */
function fixation(slot: number, viewer: Readonly<Aim> | null, out: Aim): Aim {
  if (viewer && dice(slot, 2) < MEETS) {
    out.yaw = clamp(viewer.yaw, -FOLLOW.yaw, FOLLOW.yaw);
    out.pitch = clamp(viewer.pitch, -FOLLOW.pitch, FOLLOW.pitch);
  } else {
    out.yaw = (dice(slot, 3) * 2 - 1) * WANDER.yaw;
    out.pitch = -WANDER.down + dice(slot, 4) * (WANDER.down + WANDER.up);
  }
  return out;
}

const from: Aim = { yaw: 0, pitch: 0 };
const to: Aim = { yaw: 0, pitch: 0 };

/** The face's eyes at `time` seconds; `viewer` is where someone looking at them is, or null. */
export function gazeAt(time: number, viewer: Readonly<Aim> | null, out: Gaze): Gaze {
  const slot = Math.floor(time / FIXATION);
  fixation(slot - 1, viewer, from);
  fixation(slot, viewer, to);
  const u = smoothstep(0, SACCADE, time - slot * FIXATION);
  out.yaw = from.yaw + (to.yaw - from.yaw) * u;
  out.pitch = from.pitch + (to.pitch - from.pitch) * u;
  out.blink = blinkAt(time);
  return out;
}
