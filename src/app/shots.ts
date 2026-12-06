/** Fixed review views, so renders are comparable from one change to the next. */
import type { ViewName } from '../core/types';
import { DEG } from '../core/math';
import { CROSSBAR_HALF, POLE_FOOT_X, POLE_FOOT_Z } from '../core/layout';
import { NEUTRAL_LEAN, SEAT } from '../sim/pose';
import { HOUSES } from '../world/near/layout';

export interface Shot {
  view: ViewName;
  /** Head turn (or orbit) in radians. */
  lookYaw: number;
  lookPitch: number;
  theta: number;
  omega: number;
  lean: number;
  time: number;
}

const STATES = {
  rest: { theta: 2 * DEG, omega: 0.02, lean: NEUTRAL_LEAN },
  forward: { theta: 74 * DEG, omega: 0.12, lean: 0.9 },
  back: { theta: -74 * DEG, omega: -0.12, lean: 0.12 },
  bottom: { theta: 4 * DEG, omega: 1.45, lean: 0.85 },
  mid: { theta: 38 * DEG, omega: 1.0, lean: 0.9 },
} as const;

const ahead = { lookYaw: 0, lookPitch: 0 };

/** Head turns that must hold up: down into the drop, to the sides, back, and an orbit from behind. */
const LOOKS: Record<string, Shot> = {
  'eyes-down': { view: 'eyes', time: 21.3, ...STATES.rest, lookYaw: 0, lookPitch: -65 * DEG },
  'eyes-depth': { view: 'eyes', time: 21.3, ...STATES.mid, theta: 30 * DEG, lookYaw: 0, lookPitch: -32 * DEG },
  // Near the top of the forward swing, looking down to the left past the arm (straight ahead the
  // rider's own legs fill the frame): the slope falling away below, the valley beyond.
  'eyes-peak-down': { view: 'eyes', time: 21.3, ...STATES.forward, theta: 65 * DEG, omega: 0.6, lookYaw: 60 * DEG, lookPitch: -55 * DEG },
  'eyes-left': { view: 'eyes', time: 21.3, ...STATES.rest, lookYaw: 90 * DEG, lookPitch: -12 * DEG },
  'eyes-right': { view: 'eyes', time: 21.3, ...STATES.mid, lookYaw: -80 * DEG, lookPitch: -25 * DEG },
  'eyes-lookback': { view: 'eyes', time: 21.3, ...STATES.rest, lookYaw: 125 * DEG, lookPitch: -8 * DEG },
  'eyes-up': { view: 'eyes', time: 21.3, ...STATES.back, lookYaw: 0, lookPitch: 55 * DEG },
  // The hamlet: houses, the stone-laid footpaths, the chautara, walls and straw stacks.
  'eyes-village-left': { view: 'eyes', time: 21.3, ...STATES.rest, lookYaw: 112 * DEG, lookPitch: -7 * DEG },
  'eyes-village-right': { view: 'eyes', time: 21.3, ...STATES.rest, lookYaw: -118 * DEG, lookPitch: -7 * DEG },
  'eyes-path': { view: 'eyes', time: 21.3, ...STATES.back, theta: -40 * DEG, lookYaw: 130 * DEG, lookPitch: -22 * DEG },
  'behind-orbit': { view: 'behind', time: 21.3, ...STATES.mid, lookYaw: 70 * DEG, lookPitch: -8 * DEG },
  // From the side at rest: all four poles on the level hilltop, the brow rolling over just beyond the front pair.
  'behind-side': { view: 'behind', time: 21.3, ...STATES.rest, lookYaw: 80 * DEG, lookPitch: -20 * DEG },
};

/**
 * From behind, looking down the slope under the swing at the top of the forward swing, half way up
 * and at the top of the back swing (a swing high enough to look far down shows a house on a
 * tower of bare earth). The behind view
 * looks down at most 38 degrees (cameraPose.ts), so each is taken there, straight ahead and turned
 * 60 degrees to either side: every house of the slope and the terraces below passes through one.
 */
const DOWN_LOOKS: Record<string, Shot> = Object.fromEntries(
  (['forward', 'mid', 'back'] as const).flatMap((name) =>
    ([['', 0], ['-left', 60], ['-right', -60]] as const).map(([side, yaw]) => [
      `behind-${name}-down${side}`,
      { view: 'behind' as const, time: 21.3, ...STATES[name], lookYaw: yaw * DEG, lookPitch: -38 * DEG },
    ]),
  ),
);

export const SHOTS: Record<string, Shot> = {
  ...Object.fromEntries(
    (['eyes', 'behind'] as const).flatMap((view) =>
      Object.entries(STATES).map(([name, state]) => [`${view}-${name}`, { view, time: 21.3, ...ahead, ...state }]),
    ),
  ),
  ...LOOKS,
  ...DOWN_LOOKS,
};

/** The shot the close-ups are taken on (in the eyes view the rider's own eyes are hidden). */
export const CLOSE_SHOT = 'behind-rest';

/**
 * Standard close-ups for tools/capture.mjs --close, as ?cam=x,y,z,tx,ty,tz,fov in the seat frame
 * (origin on the plank top, +y up the ropes, +z behind the rider).
 */
export const CLOSE_CAMERAS: Record<string, readonly number[]> = {
  face: [0.12, 0.722, -0.4, 0, 0.742, 0.16, 30],
  // The face straight on and from three-quarters on its sunlit side, with a long lens.
  'face-front': [0, 0.757, -0.62, 0, 0.742, 0.1, 17],
  'face-3q': [0.42, 0.767, -0.46, 0, 0.742, 0.02, 19],
  // In profile on the sunlit side, and from below the chin (round 6: a beak of a chin from below).
  'face-side': [0.6, 0.747, 0.12, 0, 0.737, 0.12, 20],
  'face-low': [0.06, 0.48, -0.3, 0, 0.673, 0.02, 30],
  front: [0, 0.75, -1.3, 0, 0.5, 0, 45],
  side: [1.5, 0.5, 0.1, 0, 0.42, 0, 42],
  back: [0.25, 0.6, 1.5, 0, 0.4, 0, 42],
  // At the right hand's grip: from outside and ahead (the back of the hand), from the rider's own
  // eye (the fingers), from inside and ahead (the knuckle row), from above (the thumb).
  hand: [0.5, 0.78, -0.42, SEAT.gripX, 0.62, -0.12, 28],
  'hand-eye': [0, 0.8075, 0.103, SEAT.gripX, 0.615, -0.115, 28],
  'hand-in': [-0.03, 0.74, -0.42, SEAT.gripX, 0.615, -0.115, 26],
  'hand-top': [0.2, 0.93, -0.02, SEAT.gripX, 0.62, -0.115, 30],
  feet: [0.55, -0.25, -0.95, 0.1, -0.33, -0.45, 34],
  // Down on the toes and straps; the right ankle and anklet from outside.
  'feet-top': [0.02, 0.12, -0.86, 0, -0.31, -0.53, 30],
  ankle: [0.52, -0.2, -0.6, 0.12, -0.3, -0.5, 26],
  // Cloth and hair: the lap and knees from just ahead of the face; the kurta's hem and the suruwal
  // from ahead; the back panel and the dupatta's ends; the hair from behind and from the side.
  lap: [0, 0.84, -0.16, 0, 0.1, -0.36, 40],
  knees: [0.32, 0.5, -0.82, 0.02, 0.1, -0.36, 30],
  hems: [0.55, 0.05, 0.85, 0.02, -0.02, 0.2, 30],
  hair: [0.12, 0.72, 0.85, 0, 0.56, 0.12, 30],
  'hair-side': [0.75, 0.74, 0.32, 0, 0.62, 0.12, 30],
  plank: [0.75, -0.1, 0.75, 0, 0.05, 0, 40],
  // Up at the crossbar's end.
  lashing: [-1.6, 6.0, 2.2, CROSSBAR_HALF, 7.3, 0, 38],
  frame: [-9, 2.2, 9, 0, 4.6, 0, 52],
  // At a front pole's foot.
  'pole-foot': [1.2, -0.25, -1.7, POLE_FOOT_X, -0.62, -POLE_FOOT_Z, 45],
  // The second house: its veranda from the yard; its roof and gable from above; the first house's
  // front; a house's end with its shed; the village up the hill behind, through a long lens.
  house: [-22, 3, 24, HOUSES[1]!.x, 2.2, HOUSES[1]!.z, 40],
  'house-roof': [-17, 10.5, 33, HOUSES[1]!.x, 3.4, HOUSES[1]!.z, 36],
  'house-front': [19.5, 2.4, 16.5, HOUSES[0]!.x, 2.6, HOUSES[0]!.z, 44],
  'house-wall': [-27.5, 1.9, 17.6, HOUSES[1]!.x + 1.5, 2.0, HOUSES[1]!.z - 1, 30],
  village: [0, 7, 4, -18, 12, 150, 26],
  'village-right': [0, 7, 4, 75, 8, 110, 26],
};
