/** Sample generators: every sound is computed here, nothing is loaded. No Web Audio types. */
import type { Random } from '../core/random';

/** Pink-ish noise (-3 dB per octave), normalised to ±1, with a seamless loop point. */
export function pinkNoise(length: number, random: Random): Float32Array<ArrayBuffer> {
  const out = new Float32Array(length);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let i = 0; i < length; i++) {
    const white = random() * 2 - 1;
    b0 = 0.99765 * b0 + white * 0.099046;
    b1 = 0.963 * b1 + white * 0.2965164;
    b2 = 0.57 * b2 + white * 1.0526913;
    out[i] = b0 + b1 + b2 + white * 0.1848;
  }
  // Cross-fade the tail into the head so looping does not click.
  const fade = Math.min(Math.floor(length / 8), 4096);
  for (let i = 0; i < fade; i++) {
    const t = i / fade;
    out[i] = out[i]! * t + out[length - fade + i]! * (1 - t);
  }
  return normalise(out.slice(0, length - fade));
}

function normalise(samples: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
  let peak = 0;
  for (const v of samples) peak = Math.max(peak, Math.abs(v));
  if (peak > 0) for (let i = 0; i < samples.length; i++) samples[i] = samples[i]! / peak;
  return samples;
}

/** A damped ringing, added into `out` from `start`. */
function ring(out: Float32Array, start: number, rate: number, hz: number, decay: number, gain: number): void {
  const end = Math.min(out.length, start + Math.floor(rate * decay * 6));
  for (let i = start; i < end; i++) {
    const t = (i - start) / rate;
    out[i] = out[i]! + gain * Math.exp(-t / decay) * Math.sin(2 * Math.PI * hz * t);
  }
}

/**
 * Rope on bamboo: stick-slip. A run of small slips whose spacing drifts, each ringing the same
 * few resonances of the pole.
 */
export function creakSound(rate: number, random: Random): Float32Array<ArrayBuffer> {
  const duration = 0.45 + 0.5 * random();
  const out = new Float32Array(Math.floor(rate * (duration + 0.25)));
  const base = 190 + 160 * random();
  const resonances = [base, base * (2.1 + 0.3 * random()), base * (3.7 + 0.5 * random())];
  let slipsPerSecond = 35 + 45 * random();
  let t = 0;
  while (t < duration) {
    const envelope = Math.sin((Math.PI * (t + 0.02)) / (duration + 0.04));
    const start = Math.floor(t * rate);
    resonances.forEach((hz, i) => {
      ring(out, start, rate, hz * (0.98 + 0.04 * random()), 0.006 / (i + 1), envelope / (i + 1));
    });
    slipsPerSecond *= 0.94 + 0.13 * random();
    t += (0.7 + 0.6 * random()) / slipsPerSecond;
  }
  return normalise(out);
}

/** A hollow bamboo knock. */
export function knockSound(rate: number, random: Random): Float32Array<ArrayBuffer> {
  const out = new Float32Array(Math.floor(rate * 0.4));
  const base = 240 + 90 * random();
  ring(out, 0, rate, base, 0.045, 1);
  ring(out, 0, rate, base * 2.76, 0.018, 0.5);
  ring(out, 0, rate, base * 5.4, 0.007, 0.25);
  for (let i = 0; i < rate * 0.004; i++) out[i] = out[i]! + (random() * 2 - 1) * 0.5 * (1 - i / (rate * 0.004));
  return normalise(out);
}

/** A short run of whistled notes from a far-off hill bird. */
export function birdSound(rate: number, random: Random): Float32Array<ArrayBuffer> {
  const notes = 2 + Math.floor(random() * 4);
  const length = 0.09 + 0.08 * random();
  const gap = 0.05 + 0.09 * random();
  const out = new Float32Array(Math.floor(rate * (notes * (length + gap) + 0.1)));
  const centre = 2200 + 1800 * random();
  let phase = 0;
  for (let n = 0; n < notes; n++) {
    const start = Math.floor(n * (length + gap) * rate);
    const from = centre * (0.85 + 0.3 * random());
    const to = centre * (0.85 + 0.3 * random());
    const samples = Math.floor(length * rate);
    for (let i = 0; i < samples && start + i < out.length; i++) {
      const t = i / samples;
      const hz = from + (to - from) * t + 90 * Math.sin(2 * Math.PI * 28 * (i / rate));
      phase += (2 * Math.PI * hz) / rate;
      out[start + i] = Math.sin(phase) * Math.sin(Math.PI * t) ** 2;
    }
  }
  return normalise(out);
}
