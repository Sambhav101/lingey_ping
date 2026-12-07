/** Quality presets: what to spend on a big screen and what to save on a small one. No DOM, no three.js. */

export type QualityName = 'full' | 'medium';

export interface Quality {
  name: QualityName;
  /** The most pixels drawn across and down (the display's own, up to this). */
  maxWidth: number;
  maxHeight: number;
  /** Fraction of full detail for the rider and the ropes' fibres (0..1). */
  detail: number;
}

export const QUALITY: Record<QualityName, Quality> = {
  full: { name: 'full', maxWidth: 3840, maxHeight: 2160, detail: 1 },
  medium: { name: 'medium', maxWidth: 1920, maxHeight: 1080, detail: 0.5 },
};

/**
 * How finely the land, the meadow and the grass are built, 0.625 at medium, 1 at full, from the detail: a medium build
 * has well under half the vertices to compute (the load is mostly that, in workers), and the far land
 * is seen small on a phone.
 */
export function geometryScale(detail: number): number {
  return Math.min(1, 0.25 + 0.75 * detail);
}

/** What a `geometryScale` does to a count over an area (triangles in a grid, grass blades per square metre). */
export function areaScale(scale: number): number {
  return scale * scale;
}

/** ?quality=full|medium wins; otherwise a touch screen (a phone or tablet) gets medium. */
export function pickQuality(search: string, coarsePointer: boolean): Quality {
  const asked = new URLSearchParams(search).get('quality');
  if (asked === 'full' || asked === 'medium') return QUALITY[asked];
  return coarsePointer ? QUALITY.medium : QUALITY.full;
}
