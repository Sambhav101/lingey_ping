/**
 * The one sun, shared by sky, lighting, shadows and any custom shading: late afternoon in
 * mid-October, about 88° to the rider's left and 20° up (ART.md section 1).
 * Direction points from the scene toward the sun.
 */
import { DEG } from './math';

const AZIMUTH_LEFT_OF_FORWARD = 88 * DEG;
const ELEVATION = 20 * DEG;

export const SUN_DIRECTION = {
  x: -Math.sin(AZIMUTH_LEFT_OF_FORWARD) * Math.cos(ELEVATION),
  y: Math.sin(ELEVATION),
  z: -Math.cos(AZIMUTH_LEFT_OF_FORWARD) * Math.cos(ELEVATION),
} as const;

/** Warm low-sun colour (linear-ish sRGB hex). */
export const SUN_COLOR = 0xffd2a1;
