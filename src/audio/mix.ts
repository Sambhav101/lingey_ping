/**
 * What the rider should hear, as numbers: a pure mapping from the swing and breeze to levels and
 * events, so it can be tested without a sound card.
 */
import type { Breeze } from '../sim/breeze';
import type { SwingState } from '../sim/swing';
import { clamp } from '../core/math';

export interface WindMix {
  /** Broadband rush in the ears, 0..1. */
  rush: number;
  /** Low-pass corner of the rush, Hz. */
  brightness: number;
  /** Low turbulent buffeting, 0..1. */
  rumble: number;
  /** -1 (left) .. 1 (right): the side the air comes from. */
  pan: number;
  /** Cloth flapping, 0..1, and how fast, Hz. */
  flutter: number;
  flutterRate: number;
  /** Grass and bamboo leaves moving in the ambient gust, 0..1. */
  rustle: number;
}

export function createWindMix(): WindMix {
  return { rush: 0, brightness: 400, rumble: 0, pan: 0, flutter: 0, flutterRate: 4, rustle: 0 };
}

/** Speed at the bottom of a swing at full height, m/s. */
const TOP_SPEED = 11;

export function windMix(breeze: Readonly<Breeze>, swing: Readonly<SwingState>, out: WindMix): WindMix {
  const speed = breeze.airSpeed;
  const loud = clamp(speed / TOP_SPEED, 0, 1.2);
  // Aerodynamic noise grows steeply with speed; a floor keeps the breeze felt when hanging still.
  out.rush = clamp(0.06 + 0.94 * loud ** 2.2, 0, 1);
  out.brightness = 280 + 2600 * clamp(loud, 0, 1) ** 1.5;
  out.rumble = clamp((speed - 4) / 7, 0, 1) ** 1.5;
  out.pan = clamp((breeze.relative.x / Math.max(speed, 2)) * 0.7, -0.7, 0.7);
  out.flutter = clamp((speed - 3) / 7, 0, 1);
  out.flutterRate = 3 + 5 * clamp(loud, 0, 1);
  // Leaves around the swing answer the weather, not the rider's speed; they fall away as you rise.
  const height = 1 - Math.cos(swing.theta);
  out.rustle = clamp(breeze.gust * (1 - 0.6 * clamp(height, 0, 1)), 0, 1);
  return out;
}

export type CreakKind = 'load' | 'turn';

export interface CreakEvent {
  kind: CreakKind;
  /** 0..1 */
  strength: number;
}

/**
 * The lashings groan as the load peaks (passing the bottom) and the bamboo knocks as the swing
 * turns round. Returns a detector to call once per frame.
 */
export function createCreakDetector(): (swing: Readonly<SwingState>) => CreakEvent | null {
  let theta: number | null = null;
  let omega = 0;
  let quietUntil = 0;
  return (swing) => {
    let event: CreakEvent | null = null;
    if (theta !== null && swing.time >= quietUntil) {
      const size = clamp(swing.amplitude / 1.3, 0, 1);
      if (theta * swing.theta < 0) event = { kind: 'load', strength: 0.15 + 0.85 * size };
      else if (omega * swing.omega < 0 && size > 0.25) event = { kind: 'turn', strength: size };
      if (event) quietUntil = swing.time + 0.5;
    }
    theta = swing.theta;
    omega = swing.omega;
    return event;
  };
}
