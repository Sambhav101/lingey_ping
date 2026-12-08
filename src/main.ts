import * as THREE from 'three/webgpu';
import { DESIGN_ASPECT, VIEWS, clampLook, wrapAngle, type Look } from './app/cameraPose';
import { endJobs, onJobProgress } from './app/jobs';
import { createInput } from './app/input';
import { addressFor, graphicsFor, graphicsLabel, needsRebuild, nextGraphics, pickGraphics, type GraphicsLevel } from './app/graphics';
import { createGraphicsControl, loadGraphicsLevel, saveGraphicsLevel, showGraphicsLevel } from './app/graphicsMenu';
import { element } from './app/dom';
import { createResolutionScaler, fullPixelRatio } from './app/resolution';
import { createRig, createRigUpdater } from './app/rig';
import { SHOTS } from './app/shots';
import { createSoundscape } from './audio';
import { ROPE_LENGTH } from './core/layout';
import type { BuildContext, Frame, Part, ViewName } from './core/types';
import { createStructure } from './structure';
import { createPipeline } from './render';
import { createRider, riderSurfaces } from './rider';
import { createBreeze, updateBreeze } from './sim/breeze';
import { NEUTRAL_LEAN, createSwing } from './sim/swing';
import { createWorld, prefetchWorld } from './world';

interface Stats {
  fps: number;
  frameMs: number;
  frameMsP95: number;
  gpuMs: number | null;
  scale: number;
  width: number;
  height: number;
  drawCalls: number;
  triangles: number;
  backend: string;
  amplitudeDeg: number;
  audio: string;
}

declare global {
  interface Window {
    /** Read by tools/capture.mjs. */
    __lingey: { ready: boolean; error: string | null; buildMs: number; stats?: () => Stats; scene?: THREE.Scene };
  }
}

/** How many seconds of holding Space the instructions at the bottom stay up for. */
const HINT_SECONDS = 8;

const params = new URLSearchParams(location.search);
const shot = SHOTS[params.get('shot') ?? ''];
const autopump = params.has('autopump');
const fixedSize = params.get('res')?.split('x').map(Number);
const touch = window.matchMedia('(pointer: coarse)').matches;
document.body.classList.toggle('touch', touch);
/** The graphics level (DESIGN.md D8): the visitor's last choice, else Auto (Low on a touch screen); ?graphics= or ?quality= chooses. */
let graphics = pickGraphics(location.search, touch, loadGraphicsLevel());
// (Chosen before anything is built, and named on the loading screen at once.)
showGraphicsLevel(graphics.level);
const detail = Number(params.get('detail') ?? graphics.quality.detail);
/** Test the first-person view's field of view: ?fov=62 (vertical degrees; the default stays). */
const testFov = Number(params.get('fov'));
if (testFov >= 30 && testFov <= 110) VIEWS.eyes.fov = testFov;
/** Debug head turn: ?look=yaw,pitch in degrees (over a shot's own). */
const debugLook = params.get('look')?.split(',').map((v) => (Number(v) * Math.PI) / 180);
/** Debug orbit distance for the view from behind: ?zoom=1.5 (times its usual distance). */
const debugZoom = Number(params.get('zoom')) || undefined;
/** Debug close-ups: ?cam=x,y,z,tx,ty,tz in the seat frame (position, then target), optional ,fov. */
const debugCamera = params.get('cam')?.split(',').map(Number);

window.__lingey = { ready: false, error: null, buildMs: 0 };

/** Loading screen: a bar that follows the geometry builds, and a line saying what is happening. */
function showProgress(fraction: number, text?: string): void {
  element('bar').style.transform = `scaleX(${Math.min(Math.max(fraction, 0), 1).toFixed(3)})`;
  if (text) element('status').textContent = text;
}
/** The first 200 characters of what went wrong, for the loading screen. */
function describe(error: unknown): string {
  return String(error instanceof Error ? error.message : error).slice(0, 200);
}
/** WebGPU, or the WebGL 2 fallback three.js drops to without it (checked on a spare canvas). */
function canRender(): boolean {
  if ('gpu' in navigator) return true;
  try {
    return document.createElement('canvas').getContext('webgl2') !== null;
  } catch {
    return false;
  }
}

class Unsupported extends Error {}

/** Covers the page with the loading screen again, saying what went wrong. */
function showFailure(text: string): void {
  const loading = element('loading');
  element('overlay').hidden = false;
  loading.classList.remove('done');
  loading.classList.add('failed');
  element('status').textContent = text;
}

async function start(): Promise<void> {
  const began = performance.now();
  // Phones and tablets cannot run the scene yet: tried 2026-12-08 on an iPhone at Low, it took 153 s
  // to load and drew 3 frames a second. ?graphics= (or ?quality=) still tries, for testing.
  if (touch && !params.has('graphics') && !params.has('quality')) throw new Unsupported("Lingey ping isn't supported on phones and tablets yet. Please open it on a laptop or desktop.");
  if (!canRender()) throw new Unsupported('This browser cannot draw the swing: it needs WebGPU or WebGL 2, and neither is available here. Try a recent Chrome, Edge, Safari or Firefox on a laptop or desktop, with hardware acceleration on.');
  // The slow geometry is built in workers: start all of it now, the world's (longest) first.
  onJobProgress((done, total) => showProgress(0.05 + 0.85 * (done / Math.max(total, 1)), 'Building the land, the trees and the swing…'));
  prefetchWorld(detail);
  void riderSurfaces(detail);
  const canvas = element('view') as HTMLCanvasElement;
  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: false,
    // Far snow range and rope fibres in one view: needs float depth, reversed.
    reversedDepthBuffer: true,
    powerPreference: 'high-performance',
    // ?webgl draws with the WebGL 2 fallback even where WebGPU is there (to see what Firefox or an older phone gets).
    forceWebGL: params.has('webgl'),
    trackTimestamp: params.has('stats') || params.has('perf'),
  });
  await renderer.init();
  const lost = renderer.onDeviceLost.bind(renderer);
  renderer.onDeviceLost = (info) => {
    lost(info);
    showFailure('The graphics device was reset. Reload the page to get back on the swing.');
  };

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(60, DESIGN_ASPECT, 0.05, 60000);
  const rig = createRig(scene);
  const updateRig = createRigUpdater(rig, camera);
  const context: BuildContext = { renderer, rig, camera, detail };
  showProgress(0.05, 'Cutting the bamboo…');
  const world = createWorld(context);
  // The structure is main-thread work, so build it while the world and rider wait on their workers.
  // It goes into a staging scene that is moved into the real one after the world, so the scene's
  // children keep the order they had when the parts were built one after another.
  const staging = new THREE.Scene();
  const structure = createStructure({ ...context, rig: { ...rig, scene: staging } });
  const rider = createRider(context);
  const parts: Part[] = [await world, structure, await rider];
  scene.add(...staging.children);
  endJobs();
  // (For tools/capture and debugging only: it keeps the scene reachable from the page.)
  if (shot || params.has('stats')) window.__lingey.scene = scene;
  const pipeline = createPipeline(context);
  showProgress(0.92, 'Almost ready…');
  // Let the bar paint before the first frame compiles every shader (a few hundred ms, blocking).
  await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
  const sound = createSoundscape();

  const swing = createSwing();
  const breeze = createBreeze();
  let view: ViewName = shot?.view ?? (params.get('view') === 'behind' ? 'behind' : 'eyes');
  // Already swaying gently, as if someone had given a first push.
  swing.place((6 * Math.PI) / 180, 0, NEUTRAL_LEAN);

  // (A phone may go well under half the pixels: it is the touch devices' medium build that has the room.)
  const newScaler = () => createResolutionScaler(1000 / 60, detail < 1 ? 0.3 : 0.5);
  let scaler = newScaler();
  /** The resolution may follow the frame rate (not in review shots, at a fixed size, or with ?noadapt); the level may still hold it. */
  const adapt = !shot && !fixedSize && !params.has('noadapt');
  function resize(): void {
    // (A hidden or collapsed window has no size, and a render target cannot be empty.)
    const width = Math.max(fixedSize?.[0] ?? window.innerWidth, 1);
    const height = Math.max(fixedSize?.[1] ?? window.innerHeight, 1);
    const { maxWidth, maxHeight } = graphics.quality;
    const ratio = fixedSize ? 1 : fullPixelRatio(width, height, window.devicePixelRatio, maxWidth, maxHeight) * scaler.scale;
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, !fixedSize);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  const stats = element('stats');
  stats.hidden = !params.has('stats');
  const hint = element('hint');
  /** The visitor may change the level (not in review shots or measuring runs, which keep theirs). */
  const graphicsChoosable = !shot && !params.has('perf');
  const input = createInput(document.body, {
    onGesture: () => sound.start(),
    onToggleView: () => {
      view = view === 'eyes' ? 'behind' : 'eyes';
    },
    onToggleMute: () => {
      sound.toggleMute();
    },
    onToggleStats: () => {
      stats.hidden = !stats.hidden;
    },
    onCycleGraphics: () => {
      if (graphicsChoosable) chooseGraphics(nextGraphics(graphics.level));
    },
  });
  const graphicsControl = createGraphicsControl(graphics.level, chooseGraphics);
  /** A new level: the resolution changes at once; a new detail means building the world again, so the page reloads. */
  function chooseGraphics(level: GraphicsLevel): void {
    saveGraphicsLevel(level);
    const address = addressFor(location.href, level);
    if (needsRebuild(graphics.level, level)) {
      graphicsControl.say(`Graphics: ${graphicsLabel(level)} (reloading…)`);
      // (A moment to read the notice first.)
      window.setTimeout(() => location.replace(address), 600);
      return;
    }
    if (address !== location.href) history.replaceState(history.state, '', address);
    graphics = graphicsFor(level);
    scaler = newScaler();
    resize();
    graphicsControl.setLevel(level);
    graphicsControl.say(`Graphics: ${graphicsLabel(level)}`);
  }

  // Eased toward where the input points, like a head with some weight.
  const look: Look = {
    yaw: debugLook?.[0] ?? shot?.lookYaw ?? 0,
    pitch: debugLook?.[1] ?? shot?.lookPitch ?? 0,
    zoom: debugZoom ?? 1,
  };
  const wanted: Look = { yaw: 0, pitch: 0, zoom: 1 };

  const frame: Frame = {
    look,
    time: 0,
    dt: 0,
    swing: swing.state,
    pose: swing.pose,
    breeze,
    view,
    camera,
  };
  let time = 0;
  let pumped = 0;

  function tick(dt: number, pumping: boolean): void {
    if (!shot && !debugLook) {
      input.update(dt);
      // Clamp the target itself, so turning back from a limit responds at once.
      clampLook(view, input.look, input.look);
      clampLook(view, input.look, wanted);
      const ease = 1 - Math.exp(-dt / 0.07);
      // The short way round where the view goes all the way round; elsewhere never through
      // behind the head, outside the view's limits.
      if (VIEWS[view].limits.wrap) look.yaw = wrapAngle(look.yaw + wrapAngle(wanted.yaw - look.yaw) * ease);
      else look.yaw += (wanted.yaw - look.yaw) * ease;
      look.pitch += (wanted.pitch - look.pitch) * ease;
      look.zoom += (wanted.zoom - look.zoom) * ease;
    }
    // Forward is -z, so a headwind pushes the rider back.
    if (!shot) swing.advance(dt, pumping, -breeze.wind.z);
    time += dt;
    updateBreeze(time, swing.state, ROPE_LENGTH, breeze);
    frame.time = time;
    frame.dt = dt;
    frame.view = view;
    updateRig(frame);
    if (debugCamera) {
      const [x = 0, y = 1, z = 2, tx = 0, ty = 0.5, tz = 0, fov = 40] = debugCamera;
      rig.swing.updateMatrixWorld();
      camera.position.set(x, y, z);
      // lookAt works in world space, so hand it the seat-frame target converted.
      camera.lookAt(rig.seat.localToWorld(new THREE.Vector3(tx, ty, tz)));
      if (camera.fov !== fov) {
        camera.fov = fov;
        camera.updateProjectionMatrix();
      }
    }
    for (const part of parts) part.update?.(frame);
    sound.update(frame);
  }

  if (shot) {
    swing.place(shot.theta, shot.omega, shot.lean);
    // ?t=seconds renders the same shot at another instant (the wind and everything it moves differ).
    // Let hair, cloth and anything else with memory settle on the frozen pose, from 3 s before or
    // from ?t0= if earlier: a series of instants settled from one t0 is one continuous run, so
    // ripples and phases that accumulate (cloth flutter, drift) travel between them as they do live.
    const at = Number(params.get('t') ?? shot.time);
    time = Math.min(Number(params.get('t0') ?? at - 3), at - 3);
    for (let i = Math.round((at - time) * 60); i > 0; i--) tick(1 / 60, false);
    element('overlay').hidden = true;
  }

  const intervals: number[] = [];
  let previous = performance.now();
  let frames = 0;
  let gpuMs: number | null = null;
  let resolving = false;

  function snapshot(): Stats {
    const sorted = [...intervals].sort((a, b) => a - b);
    const mean = sorted.reduce((sum, v) => sum + v, 0) / Math.max(sorted.length, 1);
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    return {
      fps: mean ? 1000 / mean : 0,
      frameMs: mean,
      frameMsP95: sorted[Math.floor(sorted.length * 0.95)] ?? 0,
      gpuMs,
      scale: scaler.scale,
      width: size.x,
      height: size.y,
      drawCalls: renderer.info.render.drawCalls,
      triangles: renderer.info.render.triangles,
      backend: (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'webgpu' : 'webgl2',
      amplitudeDeg: (swing.state.amplitude * 180) / Math.PI,
      audio: sound.state,
    };
  }
  window.__lingey.stats = snapshot;

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const interval = now - previous;
    previous = now;
    const dt = Math.min(interval / 1000, 0.1);
    const pumping = input.pumping || autopump;
    // A frozen shot redraws the same instant, so temporal effects can converge.
    if (shot) tick(0, false);
    else tick(dt, pumping);
    pipeline.render();

    frames += 1;
    // The loading screen goes once a few frames are up (not after 40: a phone drawing one frame in
    // several seconds would sit behind it for minutes, as the scene crawled).
    if (frames === 6) {
      element('loading').classList.add('done');
      graphicsControl.setAvailable(graphicsChoosable);
    }
    if (frames === 40) {
      window.__lingey.buildMs = performance.now() - began;
      window.__lingey.ready = true;
    }
    intervals.push(interval);
    if (intervals.length > 240) intervals.shift();
    if (adapt && graphics.adapt && frames > 6 && scaler.sample(interval, frames > 90)) resize();

    if (pumping) pumped += dt;
    hint.classList.toggle('gone', pumped > HINT_SECONDS);

    if ((params.has('stats') || params.has('perf')) && !resolving && frames % 10 === 0) {
      resolving = true;
      renderer
        .resolveTimestampsAsync(THREE.TimestampQuery.RENDER)
        .then((ms) => {
          if (typeof ms === 'number' && ms > 0) gpuMs = ms;
        })
        .finally(() => {
          resolving = false;
        });
    }
    if (!stats.hidden && frames % 20 === 0) {
      const s = snapshot();
      stats.textContent =
        `${s.fps.toFixed(0)} fps · ${s.frameMs.toFixed(1)} ms · GPU ${s.gpuMs?.toFixed(1) ?? '?'} ms\n` +
        `${s.width}×${s.height} · scale ${s.scale.toFixed(2)} · ${s.backend}\n` +
        `${s.drawCalls} draws · ${(s.triangles / 1e6).toFixed(2)} M tris · ${s.amplitudeDeg.toFixed(0)}°`;
    }
  });
}

start().catch((error: unknown) => {
  console.error(error);
  window.__lingey.error = String(error instanceof Error ? error.stack : error);
  showFailure(
    error instanceof Unsupported
      ? error.message
      : `Something went wrong while building the swing. Reloading the page may help. (${describe(error)})`,
  );
});
// Anything that escapes (a worker running out of memory, a lost context) is said on the loading screen too.
window.addEventListener('unhandledrejection', (event) => element('loading').classList.contains('done') || showFailure(`Something went wrong: ${describe(event.reason)}`));
