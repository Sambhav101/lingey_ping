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
/** Frames averaged per decision, and how many of the slowest are left out (a hitch says nothing about the GPU). */
const WINDOW = 45;
const TRIM = 3;
/** Too slow above this share of the target, spare time below this one (between, it holds). */
const SLOW = 1.05;
const SPARE = 1.02;
/** A drop takes away about as many pixels as the frames are over (time grows with pixels), within these. */
const MIN_STEP = 0.04;
const MAX_STEP = 0.15;
/** Windows with spare time before trying more pixels, and how much more. */
const CALM_WINDOWS = 6;
const CLIMB = 0.04;
/**
 * A climb is undone if this many windows after it are slow; that size is then not tried again for
 * BACKOFF windows, twice as long each time it fails again (a failed try is a moment of stutter).
 */
const FAILED_WITHIN = 2;
const BACKOFF = 40;
const MAX_BACKOFF = 640;

export function createResolutionScaler(targetMs = 1000 / 60, min = 0.5): ResolutionScaler {
  let scale = 1;
  const frames: number[] = [];
  /** Windows in a row with spare time, so we climb slower than we drop. */
  let calm = 0;
  /** Scale before the first drop made at 30 fps, how many were made, and whether it proved a cap. */
  let beforeCap = 1;
  let capDrops = 0;
  let capped = false;
  let crawl = 0;
  /** The last climb: from what scale, and for how many more windows a slow one undoes it. */
  let climbedFrom = 1;
  let probing = 0;
  /** The last scale a climb failed at, how long it is kept from each time, and for how many more windows. */
  let failed = Infinity;
  let penalty = 0;
  let backoff = 0;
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
        frames.length = 0;
        const before = scale;
        scale = Math.max(min, scale * CRAWL_STEP);
        return scale !== before;
      }
      crawl = 0;
      if (!settled) return false;
      frames.push(frameMs);
      if (frames.length < WINDOW) return false;
      frames.sort((a, b) => a - b);
      let total = 0;
      for (let i = 0; i < WINDOW - TRIM; i++) total += frames[i]!;
      const mean = total / (WINDOW - TRIM);
      frames.length = 0;
      if (probing > 0) probing -= 1;
      if (backoff > 0) backoff -= 1;
      const before = scale;
      if (!atCap(mean)) {
        capDrops = 0;
        capped = false;
      }
      if (mean > targetMs * SLOW) {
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
        if (probing > 0) {
          // The last climb was one step too far: back to where it was fine, and stay under it a while.
          penalty = Math.abs(scale - failed) < 1e-9 ? Math.min(MAX_BACKOFF, penalty * 2) : BACKOFF;
          failed = scale;
          backoff = penalty;
          scale = climbedFrom;
          probing = 0;
        } else {
          const step = Math.min(MAX_STEP, Math.max(MIN_STEP, scale * (1 - Math.sqrt(targetMs / mean))));
          scale = Math.max(min, scale - step);
        }
      } else if (mean < targetMs * SPARE) {
        calm += 1;
        // With vsync a fast frame still reads as one interval, so probe upward now and then.
        if (calm >= CALM_WINDOWS && scale < 1 && (backoff === 0 || scale + CLIMB < failed - 1e-9)) {
          calm = 0;
          climbedFrom = scale;
          // (Counted down at the start of each window, so the FAILED_WITHIN windows after this one.)
          probing = FAILED_WITHIN + 1;
          scale = Math.min(1, scale + CLIMB);
        }
      } else {
        calm = 0;
      }
      return scale !== before;
    },
  };
}
