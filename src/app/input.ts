/**
 * Two things you can do: swing higher (hold Space; on a touch screen, hold a finger on it) and look
 * around (mouse movement once captured, otherwise dragging or swiping; arrow keys too). A double tap
 * changes the view. A mouse drag never makes the swing go higher. The scroll wheel moves the view
 * from behind in and out.
 */
import type { Look } from './cameraPose';

export interface Input {
  readonly pumping: boolean;
  /** Where the viewer wants to be looking; the app clamps and smooths it. */
  readonly look: Look;
  /** Advance key-driven looking. */
  update(dt: number): void;
}

export interface InputHandlers {
  /** First key press, click or touch; browsers only allow sound to start from one. */
  onGesture(): void;
  /** V, or a double tap, swaps the view. */
  onToggleView(): void;
  onToggleStats(): void;
  /** M mutes and unmutes the sound. */
  onToggleMute(): void;
  /** G moves to the next graphics level. */
  onCycleGraphics(): void;
}

const MOUSE_SPEED = 0.0023; // radians per pixel
const DRAG_SPEED = 0.0042;
const KEY_SPEED = 1.6; // radians per second
/** Two taps this close in time (ms) and place (px) make a double tap; a tap moves less than TAP_SLOP and lasts under TAP_MS. */
const DOUBLE_TAP_MS = 320;
const TAP_SLOP = 12;
const TAP_MS = 250;

export function createInput(surface: HTMLElement, handlers: InputHandlers): Input {
  let key = false;
  const pointers = new Map<number, { x: number; y: number }>();
  /** Fingers on the screen (where and when each went down), and the last tap, for the double tap. */
  const down = new Map<number, { x: number; y: number; at: number }>();
  let lastTap: { x: number; y: number; at: number } | null = null;
  const arrows = new Set<string>();
  const look: Look = { yaw: 0, pitch: 0, zoom: 1 };

  const turnBy = (yaw: number, pitch: number): void => {
    // (Unbounded here: the app clamps it to the view, or wraps it where the view goes all the way round.)
    look.yaw += yaw;
    look.pitch = Math.min(Math.max(look.pitch + pitch, -Math.PI / 2), Math.PI / 2);
  };
  const locked = (): boolean => document.pointerLockElement === surface;

  // macOS sends no keyup for keys let go while Command is down, so drop them with it.
  const releaseKeys = (): void => {
    key = false;
    arrows.clear();
  };

  window.addEventListener('keydown', (event) => {
    if (event.key === 'Meta') releaseKeys();
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    handlers.onGesture();
    if (event.code === 'Space') {
      key = true;
      event.preventDefault();
    } else if (event.code.startsWith('Arrow')) {
      arrows.add(event.code);
      event.preventDefault();
    } else if (event.code === 'KeyV' && !event.repeat) {
      handlers.onToggleView();
    } else if (event.code === 'KeyH' && !event.repeat) {
      handlers.onToggleStats();
    } else if (event.code === 'KeyM' && !event.repeat) {
      handlers.onToggleMute();
    } else if (event.code === 'KeyG' && !event.repeat) {
      handlers.onCycleGraphics();
    }
  });
  window.addEventListener('keyup', (event) => {
    if (event.key === 'Meta') releaseKeys();
    if (event.code === 'Space') key = false;
    arrows.delete(event.code);
  });

  // Out and in by the same factor per notch, whatever the zoom: about 12% a notch of a mouse wheel.
  // (Unbounded here too: the app clamps it to its range.)
  surface.addEventListener(
    'wheel',
    (event) => {
      event.preventDefault();
      const notches = event.deltaY * (event.deltaMode === 1 ? 1 / 3 : event.deltaMode === 2 ? 10 : 1 / 100);
      look.zoom *= Math.exp(notches * 0.12);
    },
    { passive: false },
  );
  surface.addEventListener('pointerdown', (event) => {
    handlers.onGesture();
    if (event.button !== 0) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (event.pointerType === 'touch') {
      down.set(event.pointerId, { x: event.clientX, y: event.clientY, at: event.timeStamp });
    }
    // A mouse click captures the pointer so that moving it turns the head. Escape lets go.
    if (event.pointerType === 'mouse' && !locked()) {
      void Promise.resolve(surface.requestPointerLock?.()).catch(() => {
        // Refused (for example straight after Escape): dragging still looks around.
      });
    }
  });
  window.addEventListener('pointermove', (event) => {
    if (locked()) {
      turnBy(-event.movementX * MOUSE_SPEED, -event.movementY * MOUSE_SPEED);
      return;
    }
    const last = pointers.get(event.pointerId);
    if (!last) return;
    // Dragging pulls the scene with the finger, as in a panorama.
    turnBy((event.clientX - last.x) * DRAG_SPEED, (event.clientY - last.y) * DRAG_SPEED);
    last.x = event.clientX;
    last.y = event.clientY;
  });
  const lift = (event: PointerEvent): void => {
    pointers.delete(event.pointerId);
    down.delete(event.pointerId);
  };
  window.addEventListener('pointerup', (event) => {
    handlers.onGesture();
    const start = down.get(event.pointerId);
    if (start && event.pointerType === 'touch') {
      const tap = event.timeStamp - start.at < TAP_MS && Math.hypot(event.clientX - start.x, event.clientY - start.y) < TAP_SLOP;
      if (!tap) lastTap = null;
      else if (lastTap && event.timeStamp - lastTap.at < DOUBLE_TAP_MS && Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < TAP_SLOP * 4) {
        lastTap = null;
        handlers.onToggleView();
      } else lastTap = { x: event.clientX, y: event.clientY, at: event.timeStamp };
    }
    lift(event);
  });
  window.addEventListener('pointercancel', (event) => {
    lastTap = null;
    lift(event);
  });
  window.addEventListener('blur', () => {
    releaseKeys();
    pointers.clear();
    down.clear();
    lastTap = null;
  });
  surface.addEventListener('contextmenu', (event) => event.preventDefault());

  return {
    get pumping() {
      return key || down.size > 0;
    },
    look,
    update(dt) {
      const step = KEY_SPEED * dt;
      if (arrows.has('ArrowLeft')) turnBy(step, 0);
      if (arrows.has('ArrowRight')) turnBy(-step, 0);
      if (arrows.has('ArrowUp')) turnBy(0, step);
      if (arrows.has('ArrowDown')) turnBy(0, -step);
    },
  };
}
