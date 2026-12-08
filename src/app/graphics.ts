/**
 * Graphics levels the visitor can choose (DESIGN.md D8): what each draws and whether the resolution
 * follows the frame rate. No DOM, no three.js; the choice is remembered by the caller.
 */
import { QUALITY, pickQuality, type Quality } from './quality';

export const GRAPHICS_LEVELS = ['auto', 'high', 'balanced', 'low'] as const;
export type GraphicsLevel = (typeof GRAPHICS_LEVELS)[number];

export interface Graphics {
  level: GraphicsLevel;
  /** The build (detail) and the most pixels drawn. */
  quality: Quality;
  /** Whether the resolution drops (and climbs back) to hold 60 frames a second. */
  adapt: boolean;
}

/** The level's name as the menu and the notice show it: Auto, High, Balanced, Low. */
export const graphicsLabel = (level: GraphicsLevel): string => level[0]!.toUpperCase() + level.slice(1);

const LEVELS: Record<GraphicsLevel, Graphics> = {
  auto: { level: 'auto', quality: QUALITY.full, adapt: true },
  high: { level: 'high', quality: QUALITY.full, adapt: false },
  balanced: { level: 'balanced', quality: { ...QUALITY.full, maxWidth: 2560, maxHeight: 1440 }, adapt: true },
  low: { level: 'low', quality: QUALITY.medium, adapt: true },
};

export function graphicsFor(level: GraphicsLevel): Graphics {
  return LEVELS[level];
}

const isLevel = (value: string | null | undefined): value is GraphicsLevel => (GRAPHICS_LEVELS as readonly string[]).includes(value ?? '');

/**
 * The level to start at: ?graphics= wins, then ?quality=full|medium (as Auto and Low), then the
 * visitor's remembered choice, then Low on a touch screen and Auto otherwise.
 */
export function pickGraphics(search: string, coarsePointer: boolean, remembered: string | null): Graphics {
  const params = new URLSearchParams(search);
  const asked = params.get('graphics');
  if (isLevel(asked)) return LEVELS[asked];
  if (params.has('quality')) return pickQuality(search, coarsePointer).name === 'full' ? LEVELS.auto : LEVELS.low;
  if (isLevel(remembered)) return LEVELS[remembered];
  return coarsePointer ? LEVELS.low : LEVELS.auto;
}

/**
 * The address after the visitor chooses a level. One that chose a level itself (?graphics= or the
 * older ?quality=) now names the new one, else it would win again at the next load; any other is left alone.
 */
export function addressFor(href: string, level: GraphicsLevel): string {
  const url = new URL(href);
  if (!url.searchParams.has('graphics') && !url.searchParams.has('quality')) return href;
  url.searchParams.delete('quality');
  url.searchParams.set('graphics', level);
  return url.href;
}

/** The level after this one, for the G key: Auto, High, Balanced, Low, then Auto again. */
export function nextGraphics(level: GraphicsLevel): GraphicsLevel {
  return GRAPHICS_LEVELS[(GRAPHICS_LEVELS.indexOf(level) + 1) % GRAPHICS_LEVELS.length]!;
}

/** Whether going from one level to another needs the world built again (its detail is fixed then). */
export function needsRebuild(from: GraphicsLevel, to: GraphicsLevel): boolean {
  return LEVELS[from].quality.detail !== LEVELS[to].quality.detail;
}
