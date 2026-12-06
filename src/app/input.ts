/**
 * Two things you can do: hold Space to swing higher, and look around (mouse movement once captured,
 * otherwise dragging; arrow keys too). Only Space swings; dragging never
 * makes the swing go higher.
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
  /** Prototype only: V swaps the view so the views can be compared. */
  onToggleView(): void;
  onToggleStats(): void;
}

const MOUSE_SPEED = 0.0023; // radians per pixel
const DRAG_SPEED = 0.0042;
const KEY_SPEED = 1.6; // radians per second

export function createInput(surface: HTMLElement, handlers: InputHandlers): Input {
  let key = false;
  const pointers = new Map<number, { x: number; y: number }>();
  const arrows = new Set<string>();
  const look: Look = { yaw: 0, pitch: 0 };

  const turnBy = (yaw: number, pitch: number): void => {
    look.yaw = Math.min(Math.max(look.yaw + yaw, -Math.PI), Math.PI);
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
    }
  });
  window.addEventListener('keyup', (event) => {
    if (event.key === 'Meta') releaseKeys();
    if (event.code === 'Space') key = false;
    arrows.delete(event.code);
  });

  surface.addEventListener('pointerdown', (event) => {
    handlers.onGesture();
    if (event.button !== 0) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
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
  };
  window.addEventListener('pointerup', (event) => {
    handlers.onGesture();
    lift(event);
  });
  window.addEventListener('pointercancel', lift);
  window.addEventListener('blur', () => {
    releaseKeys();
    pointers.clear();
  });
  surface.addEventListener('contextmenu', (event) => event.preventDefault());

  return {
    get pumping() {
      return key;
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
