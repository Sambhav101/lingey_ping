/** Render-resolution controller: trade pixels for frame rate in small steps. No DOM, no three.js. */

export const MAX_WIDTH = 3840;
export const MAX_HEIGHT = 2160;

/** The pixel ratio for full quality: the display's own, capped at 3840×2160 (or at the given size). */
export function fullPixelRatio(cssWidth: number, cssHeight: number, devicePixelRatio: number, maxWidth = MAX_WIDTH, maxHeight = MAX_HEIGHT): number {
  return Math.min(devicePixelRatio, maxWidth / cssWidth, maxHeight / cssHeight);
}

export interface ResolutionScaler {
  readonly scale: number;
  /**
   * Feed one frame interval in ms. Returns true when the scale changed. Until `settled` (the first
   * seconds, with the shaders still compiling) only a crawl counts, not the ordinary frame times.
   */
  sample(frameMs: number, settled?: boolean): boolean;
}

/** Power-saving modes cap the browser at 30 frames a second; drawing fewer pixels cannot help that. */
const CAP_MS = 1000 / 30;
const atCap = (ms: number): boolean => Math.abs(ms - CAP_MS) < 1.5;
/** Drops tried at a steady 30 fps before concluding it is a cap, not the GPU. */
const CAP_TRIES = 3;
/** A frame this slow is a hitch (a tab switch) if alone; this many in a row is the GPU, as on a phone that cannot draw the scene. */
const CRAWL_MS = 250;
const CRAWL_FRAMES = 3;
/** Each crawl cuts the pixels to this share: a crawl needs more than the small steps below. */
const CRAWL_STEP = 0.7;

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
  let crawl = 0;
  return {
    get scale() {
      return scale;
    },
    sample(frameMs, settled = true) {
      if (frameMs > CRAWL_MS) {
        // A lone hitch such as a tab switch says nothing about the GPU; a run of them does.
        crawl += 1;
        if (crawl < CRAWL_FRAMES) return false;
        crawl = 0;
        total = 0;
        count = 0;
        const before = scale;
        scale = Math.max(min, scale * CRAWL_STEP);
        return scale !== before;
      }
      crawl = 0;
      if (!settled) return false;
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
