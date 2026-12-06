/** Small scalar helpers shared by the CPU-side code (the GPU side uses TSL's own). */

export const DEG = Math.PI / 180;

export const clamp = (v: number, low: number, high: number): number => Math.min(Math.max(v, low), high);

/** Hermite step from 0 at e0 to 1 at e1 (GLSL's smoothstep). */
export const smoothstep = (e0: number, e1: number, x: number): number => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};
