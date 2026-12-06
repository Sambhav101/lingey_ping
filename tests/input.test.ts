import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createInput } from '../src/app/input';

const send = (target: EventTarget, type: string, props: object = {}): void => {
  target.dispatchEvent(Object.assign(new Event(type), props));
};

describe('input', () => {
  const window = new EventTarget();
  const surface = new EventTarget() as unknown as HTMLElement;
  beforeEach(() => {
    vi.stubGlobal('window', window);
    vi.stubGlobal('document', { pointerLockElement: null });
  });
  afterEach(() => vi.unstubAllGlobals());

  it('swings higher on Space only: holding or dragging the pointer just looks', () => {
    const input = createInput(surface, { onGesture() {}, onToggleView() {}, onToggleStats() {} });
    send(surface, 'pointerdown', { button: 0, pointerId: 1, pointerType: 'touch', clientX: 100, clientY: 100 });
    send(window, 'pointermove', { pointerId: 1, clientX: 160, clientY: 100 });
    expect(input.pumping).toBe(false);
    expect(input.look.yaw).toBeGreaterThan(0);
    send(window, 'keydown', { code: 'Space', key: ' ' });
    expect(input.pumping).toBe(true);
    send(window, 'keyup', { code: 'Space', key: ' ' });
    expect(input.pumping).toBe(false);
  });
});
