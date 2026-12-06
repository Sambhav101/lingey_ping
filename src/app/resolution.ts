/** Render-resolution controller: trade pixels for frame rate in small steps. No DOM, no three.js. */

export const MAX_WIDTH = 3840;
export const MAX_HEIGHT = 2160;

/** The pixel ratio for full quality: the display's own, capped at 3840×2160. */
export function fullPixelRatio(cssWidth: number, cssHeight: number, devicePixelRatio: number): number {
  return Math.min(devicePixelRatio, MAX_WIDTH / cssWidth, MAX_HEIGHT / cssHeight);
}

export interface ResolutionScaler {
  readonly scale: number;
  /** Feed one frame interval in ms. Returns true when the scale changed. */
  sample(frameMs: number): boolean;
}

/** Power-saving modes cap the browser at 30 frames a second; drawing fewer pixels cannot help that. */
const CAP_MS = 1000 / 30;
const atCap = (ms: number): boolean => Math.abs(ms - CAP_MS) < 1.5;
/** Drops tried at a steady 30 fps before concluding it is a cap, not the GPU. */
const CAP_TRIES = 3;

export function createResolutionScaler(targetMs = 1000 / 60, min = 0.5): ResolutionScaler {
  let scale = 1;
  let total = 0;
  let count = 0;
  /** Windows in a row with spare time, so we climb slower than we drop. */
  let calm = 0;
  /** Scale before the first drop made at 30 fps, how many were made, and whether it proved a cap. */
  let beforeCap = 1;
  let capDrops = 0;
  let capped = false;
  return {
    get scale() {
      return scale;
    },
    sample(frameMs) {
      // Hitches such as tab switches say nothing about the GPU.
      if (frameMs > 250) return false;
      total += frameMs;
      count += 1;
      if (count < 45) return false;
      const mean = total / count;
      total = 0;
      count = 0;
      const before = scale;
      if (!atCap(mean)) {
        capDrops = 0;
        capped = false;
      }
      if (mean > targetMs * 1.12) {
        calm = 0;
        if (atCap(mean)) {
          if (capped) return false;
          if (capDrops === 0) beforeCap = scale;
          if (capDrops === CAP_TRIES) {
            // Three drops and still exactly 30 fps: give the pixels back.
            capped = true;
            scale = beforeCap;
            return scale !== before;
          }
          capDrops += 1;
        }
        scale = Math.max(min, scale - 0.1);
      } else if (mean < targetMs * 1.04) {
        calm += 1;
        // With vsync a fast frame still reads as one interval, so probe upward now and then.
        if (calm >= 6) {
          calm = 0;
          scale = Math.min(1, scale + 0.05);
        }
      } else {
        calm = 0;
      }
      return scale !== before;
    },
  };
}
