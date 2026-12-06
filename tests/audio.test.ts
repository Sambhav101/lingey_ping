import { describe, expect, it } from 'vitest';
import { createCreakDetector, createWindMix, windMix } from '../src/audio/mix';
import { birdSound, creakSound, knockSound, pinkNoise } from '../src/audio/synth';
import { createRandom } from '../src/core/random';
import { createBreeze, updateBreeze } from '../src/sim/breeze';
import { createSwing } from '../src/sim/swing';

describe('wind mix', () => {
  const swing = createSwing();
  const breeze = createBreeze();
  const at = (theta: number, omega: number) => {
    swing.place(theta, omega, 0.5);
    updateBreeze(5, swing.state, swing.config.ropeLength, breeze);
    return { ...windMix(breeze, swing.state, createWindMix()) };
  };

  it('roars at the bottom of a high swing and hushes at the peaks', () => {
    const peak = at(1.4, 0);
    const bottom = at(0, 1.6);
    expect(bottom.rush).toBeGreaterThan(peak.rush * 5);
    expect(bottom.brightness).toBeGreaterThan(peak.brightness * 2);
    expect(bottom.rumble).toBeGreaterThan(0.5);
    expect(peak.rumble).toBe(0);
    expect(peak.rush).toBeGreaterThan(0);
  });

  it('comes from the left at rest, where the breeze is', () => {
    expect(at(0, 0).pan).not.toBe(0);
    expect(Math.abs(at(0, 1.6).pan)).toBeLessThan(0.2);
  });
});

describe('creaks', () => {
  it('groans passing the bottom and knocks turning round, once each', () => {
    const swing = createSwing();
    swing.place(1.2, 0, 0.35);
    const detect = createCreakDetector();
    const kinds: string[] = [];
    for (let i = 0; i < 60 * 11; i++) {
      swing.advance(1 / 60, false);
      const event = detect(swing.state);
      if (event) {
        kinds.push(event.kind);
        expect(event.strength).toBeGreaterThan(0);
        expect(event.strength).toBeLessThanOrEqual(1);
      }
    }
    // About two full periods: four passes and four turns.
    expect(kinds.filter((k) => k === 'load').length).toBeGreaterThanOrEqual(3);
    expect(kinds.filter((k) => k === 'turn').length).toBeGreaterThanOrEqual(3);
    expect(kinds.length).toBeLessThanOrEqual(10);
  });

  it('stays silent when hanging still', () => {
    const detect = createCreakDetector();
    const swing = createSwing();
    swing.place(0, 0, 0.35);
    let events = 0;
    for (let i = 0; i < 300; i++) if (detect(swing.state)) events++;
    expect(events).toBe(0);
  });
});

describe('synth', () => {
  it('makes bounded, non-silent, finite sounds', () => {
    const random = createRandom(3);
    const sounds = [
      pinkNoise(48000, random),
      creakSound(48000, random),
      knockSound(48000, random),
      birdSound(48000, random),
    ];
    for (const samples of sounds) {
      let peak = 0;
      for (const v of samples) peak = Math.max(peak, Math.abs(v));
      expect(peak).toBeGreaterThan(0.99);
      expect(peak).toBeLessThanOrEqual(1);
      expect(samples.every(Number.isFinite)).toBe(true);
    }
  });
});
