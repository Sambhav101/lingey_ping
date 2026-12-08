/**
 * The graphics control (DESIGN.md D8): a small button in the top right corner, shown only while the
 * pointer is free (before the first click, or after Escape), with a menu of the levels; and a
 * short notice when the level changes. While the pointer is captured nothing is drawn over the scene.
 */
import { element } from './dom';
import { graphicsLabel, type GraphicsLevel } from './graphics';

export interface GraphicsControl {
  /** Whether the button may show at all (not while loading, recording or taking review shots). */
  setAvailable(available: boolean): void;
  /** Mark the level in use. */
  setLevel(level: GraphicsLevel): void;
  /** Show a notice for a moment, e.g. "Graphics: High". */
  say(text: string): void;
}

const NOTICE_MS = 1800;
const STORAGE_KEY = 'lingey-graphics';

// (Storage can be refused, e.g. in some private windows: then nothing is remembered.)
/** The level the visitor chose last time, if any (unchecked: pickGraphics ignores a stale value). */
export function loadGraphicsLevel(): string | null {
  try {
    return localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}
export function saveGraphicsLevel(level: GraphicsLevel): void {
  try {
    localStorage.setItem(STORAGE_KEY, level);
  } catch {
    // Not remembered; the choice still applies now.
  }
}

/** Name the level in use wherever the page shows it (the controls under the title, the corner button). */
export function showGraphicsLevel(level: GraphicsLevel): void {
  const label = graphicsLabel(level);
  for (const el of document.querySelectorAll<HTMLElement>('[data-graphics-label]')) el.textContent = label;
  document.getElementById('gfx')?.setAttribute('aria-label', `Graphics: ${label} (G)`);
}

export function createGraphicsControl(level: GraphicsLevel, onChoose: (level: GraphicsLevel) => void): GraphicsControl {
  const button = element('gfx');
  const menu = element('gfx-menu');
  const notice = element('notice');
  const items = [...menu.querySelectorAll<HTMLElement>('[data-level]')];
  for (const item of items) {
    item.addEventListener('click', () => {
      close();
      onChoose(item.dataset.level as GraphicsLevel);
    });
  }
  let available = false;
  let noticeTimer = 0;

  const close = (): void => {
    menu.hidden = true;
    button.setAttribute('aria-expanded', 'false');
  };
  const update = (): void => {
    const free = document.pointerLockElement === null;
    button.hidden = !(available && free);
    if (button.hidden) close();
  };

  // (The page captures the pointer on any press; a press on the control must not reach it.)
  for (const part of [button, menu]) part.addEventListener('pointerdown', (event) => event.stopPropagation());
  button.addEventListener('click', () => {
    const opening = menu.hidden;
    menu.hidden = !opening;
    button.setAttribute('aria-expanded', String(opening));
  });
  window.addEventListener('pointerdown', (event) => {
    if (!menu.hidden && !menu.contains(event.target as Node) && event.target !== button) close();
  });
  window.addEventListener('keydown', (event) => {
    if (event.code === 'Escape') close();
  });
  document.addEventListener('pointerlockchange', update);

  const control: GraphicsControl = {
    setAvailable(value) {
      available = value;
      update();
    },
    setLevel(current) {
      for (const item of items) item.setAttribute('aria-checked', String(item.dataset.level === current));
      showGraphicsLevel(current);
    },
    say(text) {
      notice.textContent = text;
      notice.classList.add('on');
      window.clearTimeout(noticeTimer);
      noticeTimer = window.setTimeout(() => notice.classList.remove('on'), NOTICE_MS);
    },
  };
  control.setLevel(level);
  return control;
}
