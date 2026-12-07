/** Wires the mix (mix.ts) and the generated samples (synth.ts) into Web Audio. */
import { createRandom } from '../core/random';
import type { Frame, Soundscape } from '../core/types';
import { createCreakDetector, createWindMix, windMix } from './mix';
import { birdSound, creakSound, knockSound, pinkNoise } from './synth';

interface Layer {
  gain: GainNode;
  filter: BiquadFilterNode;
}

interface Graph {
  context: AudioContext;
  master: GainNode;
  pan: StereoPannerNode;
  rush: Layer;
  rumble: Layer;
  flutter: Layer;
  flutterLfo: OscillatorNode;
  rustle: Layer;
  creaks: AudioBuffer[];
  knocks: AudioBuffer[];
  birds: AudioBuffer[];
}

/** The mix's overall level when not muted. */
const MASTER = 0.8;

export function createSoundscape(): Soundscape {
  let graph: Graph | null = null;
  let muted = false;
  const random = createRandom(911);
  const mix = createWindMix();
  const detect = createCreakDetector();
  let nextBird = 8;

  function buffer(context: AudioContext, samples: Float32Array<ArrayBuffer>): AudioBuffer {
    const out = context.createBuffer(1, samples.length, context.sampleRate);
    out.copyToChannel(samples, 0);
    return out;
  }

  function layer(
    context: AudioContext,
    seconds: number,
    type: BiquadFilterType,
    hz: number,
    destination: AudioNode,
  ): Layer {
    const source = context.createBufferSource();
    source.buffer = buffer(context, pinkNoise(Math.floor(context.sampleRate * seconds), random));
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = hz;
    filter.Q.value = 0.5;
    const gain = context.createGain();
    gain.gain.value = 0;
    source.connect(filter).connect(gain).connect(destination);
    source.start(0, random() * seconds * 0.5);
    return { gain, filter };
  }

  function build(): Graph {
    const context = new AudioContext();
    const master = context.createGain();
    master.gain.setValueAtTime(0, context.currentTime);
    // (Fades in over two seconds, unless it was muted before it started.)
    if (!muted) master.gain.linearRampToValueAtTime(MASTER, context.currentTime + 2);
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -10;
    limiter.ratio.value = 8;
    master.connect(limiter).connect(context.destination);

    const pan = context.createStereoPanner();
    pan.connect(master);

    // Loop lengths are unrelated so the combined breeze does not audibly repeat.
    const rush = layer(context, 13.7, 'lowpass', 500, pan);
    const rumble = layer(context, 9.3, 'lowpass', 140, pan);
    const rustle = layer(context, 11.9, 'highpass', 3200, master);

    // Cloth: band-passed noise chopped by a slow oscillator.
    const chop = context.createGain();
    chop.gain.value = 0.5;
    chop.connect(master);
    const flutter = layer(context, 7.1, 'bandpass', 850, chop);
    const flutterLfo = context.createOscillator();
    flutterLfo.frequency.value = 5;
    const flutterDepth = context.createGain();
    flutterDepth.gain.value = 0.5;
    flutterLfo.connect(flutterDepth).connect(chop.gain);
    flutterLfo.start();

    const make = (count: number, generate: typeof creakSound): AudioBuffer[] =>
      Array.from({ length: count }, () => buffer(context, generate(context.sampleRate, random)));

    return {
      context,
      master,
      pan,
      rush,
      rumble,
      flutter,
      flutterLfo,
      rustle,
      creaks: make(5, creakSound),
      knocks: make(3, knockSound),
      birds: make(6, birdSound),
    };
  }

  function play(g: Graph, sounds: AudioBuffer[], gain: number, pan: number, lowpass: number, speed = 1): void {
    const source = g.context.createBufferSource();
    source.buffer = sounds[Math.floor(random() * sounds.length)]!;
    source.playbackRate.value = speed * (0.9 + 0.2 * random());
    const filter = g.context.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = lowpass;
    const level = g.context.createGain();
    level.gain.value = gain;
    const side = g.context.createStereoPanner();
    side.pan.value = pan;
    source.connect(filter).connect(level).connect(side).connect(g.master);
    source.start();
  }

  // Animation frames stop in a hidden tab, which would leave the wind droning at its last level.
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', () => {
      if (!graph) return;
      if (document.hidden) void graph.context.suspend();
      else void graph.context.resume();
    });
  }

  return {
    get state() {
      return graph?.context.state ?? 'off';
    },
    start() {
      if (typeof AudioContext === 'undefined') return;
      graph ??= build();
      if (graph.context.state === 'suspended') void graph.context.resume();
    },
    toggleMute() {
      muted = !muted;
      if (graph) {
        const { gain } = graph.master;
        const now = graph.context.currentTime;
        gain.cancelScheduledValues(now);
        gain.setTargetAtTime(muted ? 0 : MASTER, now, 0.05);
      }
      return muted;
    },
    update(frame: Frame) {
      const event = detect(frame.swing);
      if (!graph || graph.context.state !== 'running') return;
      const g = graph;
      const now = g.context.currentTime;
      // Each level glides to its target (time constants in s).
      windMix(frame.breeze, frame.swing, mix);
      g.rush.gain.gain.setTargetAtTime(0.75 * mix.rush, now, 0.08);
      g.rush.filter.frequency.setTargetAtTime(mix.brightness, now, 0.08);
      g.rumble.gain.gain.setTargetAtTime(0.8 * mix.rumble, now, 0.05);
      g.pan.pan.setTargetAtTime(mix.pan, now, 0.3);
      g.flutter.gain.gain.setTargetAtTime(0.28 * mix.flutter, now, 0.08);
      g.flutterLfo.frequency.setTargetAtTime(mix.flutterRate, now, 0.2);
      g.rustle.gain.gain.setTargetAtTime(0.09 * mix.rustle, now, 0.4);

      if (event) {
        if (event.kind === 'load') {
          play(g, g.creaks, 0.22 * event.strength, random() * 0.6 - 0.3, 2600, 0.8 + 0.3 * event.strength);
        } else {
          play(g, g.knocks, 0.14 * event.strength, random() * 0.8 - 0.4, 1800);
        }
      }
      if (frame.time > nextBird) {
        nextBird = frame.time + 14 + random() * 26;
        play(g, g.birds, 0.015 + 0.035 * random(), random() * 1.8 - 0.9, 3000 + 2500 * random());
      }
    },
  };
}
