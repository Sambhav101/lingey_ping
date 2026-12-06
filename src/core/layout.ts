/**
 * World frame: metres, +y up, the swing moves in y-z, the rider faces -z (toward the valley and
 * the snow range), +x is the rider's right. Ground is flat at y = 0 under and behind the swing and
 * rolls over into a long slope just beyond the front poles.
 */
import { DEFAULT_SWING } from '../sim/swing';

export const ROPE_LENGTH = DEFAULT_SWING.ropeLength;
/** Height of the plank top when hanging still. */
export const SEAT_REST_HEIGHT = 0.7;
/** Height of the crossbar the ropes hang from. */
export const PIVOT_HEIGHT = SEAT_REST_HEIGHT + ROPE_LENGTH;

/**
 * The swing stands out on the brow of the hill, so that swinging forward shows the depths beneath,
 * where the level hilltop rolls over a soft brow into a long reclining slope (no sharp drop). The ground is exactly
 * flat (y = 0) for |x| <= FLAT_HALF_X from the brow ahead to FLAT_HALF_Z behind the seat (see `beyondBrow` in src/world/terrain.ts).
 */
export const FLAT_HALF_X = 5;
export const FLAT_HALF_Z = 8;

/** Where the four bamboo poles meet the ground: (±POLE_FOOT_X, POLE_FOOT_Y, ±POLE_FOOT_Z). */
export const POLE_FOOT_X = 2.6;
export const POLE_FOOT_Z = 3.3;
/**
 * All four stand on the one level hilltop, not the front pair down the slope (they once stood on
 * pads cut 0.55 m down the brow).
 */
export const POLE_FOOT_Y = 0;
/** The hilltop is dead level at least this far round every pole's foot (its heap of spoil is about a metre across), m. */
export const POLE_FOOT_LEVEL = 0.7;

/**
 * The level ground starts to roll over this far ahead of the hanging seat: just beyond the front
 * poles' footings and no further (the brow itself wanders by 0.1 m), so the seat still passes out
 * over the slope from about 40 degrees of swing. (While the front poles stood down the slope it
 * ran under the seat, 0.15 m ahead.)
 */
export const BROW_AHEAD = POLE_FOOT_Z + POLE_FOOT_LEVEL + 0.15;
/** How far ahead of the seat the flat swing rectangle reaches (the brow takes over before it), m. */
export const FLAT_FRONT = BROW_AHEAD + 2;
/** The crossbar spans x = ±CROSSBAR_HALF at PIVOT_HEIGHT. */
export const CROSSBAR_HALF = 0.8;
