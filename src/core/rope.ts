/**
 * Where each rope runs, in the seat frame. Shared so the rope that is drawn and the hands that
 * hold it agree. No three.js.
 */
import { SEAT, type Vec3 } from '../sim/pose';
import { ROPE_LENGTH } from './layout';

/** Rope radius: a 24 mm hand-twisted rope (real photos show thin ropes; a hand closes right round it). */
export const ROPE_RADIUS = 0.012;
/** Height over which the bend at the hand is rounded off, metres. */
const BEND = 0.09;

/**
 * Centre of the rope on `side` (-1 left, 1 right) at height `y` above the plank top, from 0 (plank)
 * to ROPE_LENGTH (crossbar). Straight from plank to hand and from hand to bar.
 */
export function ropeCentre(side: -1 | 1, y: number, out: Vec3): Vec3 {
  const h = Math.min(Math.max(y, 0), ROPE_LENGTH);
  const end = SEAT.ropeHalfSpacing;
  const { gripX, gripY, gripZ } = SEAT;
  // 0 at the plank and the bar, 1 at the grip; rounded where the two straight runs meet.
  const lower = h / gripY;
  const upper = (ROPE_LENGTH - h) / (ROPE_LENGTH - gripY);
  const blend = Math.max(BEND - Math.abs(h - gripY), 0) / BEND;
  const rounding = blend * blend * BEND * 0.25 * (1 / gripY + 1 / (ROPE_LENGTH - gripY));
  const pull = Math.min(lower, upper) - rounding;
  out.x = side * (end + (gripX - end) * pull);
  out.y = h;
  out.z = gripZ * pull;
  return out;
}
