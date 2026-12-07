/**
 * A small pool of build workers. `job()` is memoised by name and argument, so a caller can start
 * builds early (src/world/index.ts starts the ground, grass and trees at once) while the scene
 * code later awaits each result where it needs it.
 * Without workers (tests, very old browsers) jobs run inline on first use.
 */
import * as THREE from 'three/webgpu';
import type { GeometryData, JobName, Jobs } from './jobRunner';
import { areaScale } from './quality';

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
}

const started = new Map<string, Promise<unknown>>();
const listeners: ((done: number, total: number) => void)[] = [];
let done = 0;
let workers: Worker[] | null = null;
let lastId = 0;
const pending = new Map<number, Pending>();
/** Jobs not yet handed out, and workers with nothing to do: an idle worker takes the next job. */
const queue: { id: number; name: JobName; arg: unknown; cost: number }[] = [];
let dispatching = false;
const idle: Worker[] = [];

function dispatch(): void {
  while (idle.length > 0 && queue.length > 0) idle.pop()!.postMessage(queue.shift());
}

/**
 * Rough build time of a job, ms (measured on an 8-core laptop, dev server). Jobs are
 * handed out longest first, so the ones still running at the end are short: started in the order
 * they were asked for, the rider's parts (asked for last, among the longest) finished last and the
 * rider was put together after every worker had gone idle (about 0.4 s of the load).
 */
export function jobCost(name: JobName, arg: unknown): number {
  switch (name) {
    case 'band': {
      const { index, scale } = arg as Jobs['band']['arg'];
      return ([1600, 2000, 3200, 1250][index] ?? 2000) * areaScale(scale);
    }
    case 'part':
      return { hands: 2250, head: 2100, top: 1350, feet: 1300, trousers: 1200, cap: 300 }[(arg as Jobs['part']['arg']).name];
    case 'ground':
      return 2650 * (arg as Jobs['ground']['arg']).scale;
    case 'hairline':
      return 550;
    case 'dupatta':
      return 170;
    case 'noise':
      return 90;
    case 'village':
      return 1650;
    case 'grass':
      return 1450 * areaScale((arg as Jobs['grass']['arg']).scale);
    default:
      return 750;
  }
}

/** Order of the waiting jobs: longest first, and in the order asked for among equals. */
export function byCost<T extends { cost: number; id: number }>(a: T, b: T): number {
  return b.cost - a.cost || a.id - b.id;
}

function pool(): Worker[] {
  if (workers) return workers;
  const count = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  workers = Array.from({ length: count }, () => {
    const worker = new Worker(new URL('./build.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<{ id: number; result?: unknown; error?: string }>) => {
      const { id, result, error } = event.data;
      const p = pending.get(id);
      pending.delete(id);
      if (error !== undefined) p?.reject(new Error(error));
      else p?.resolve(result);
      idle.push(worker);
      dispatch();
    };
    // A worker that cannot load or dies sends no result: fail every waiting job, so the loading
    // screen says so instead of waiting for ever.
    const broke = (): void => {
      for (const p of pending.values()) p.reject(new Error('a build worker failed'));
      pending.clear();
      queue.length = 0;
    };
    worker.onerror = broke;
    worker.onmessageerror = broke;
    idle.push(worker);
    return worker;
  });
  return workers;
}

/** Called with (done, total) each time a job finishes or starts. */
export function onJobProgress(listener: (done: number, total: number) => void): void {
  listeners.push(listener);
}

function report(): void {
  for (const l of listeners) l(done, started.size);
}

export function job<K extends JobName>(name: K, arg: Jobs[K]['arg']): Promise<Jobs[K]['result']> {
  const key = `${name}:${JSON.stringify(arg)}`;
  let promise = started.get(key);
  if (!promise) {
    if (typeof Worker === 'undefined') {
      promise = import('./jobRunner').then((m) => m.runJob(name, arg));
    } else {
      const id = ++lastId;
      pool();
      promise = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
      queue.push({ id, name, arg, cost: jobCost(name, arg) });
      queue.sort(byCost);
      // Handed out once the caller has asked for everything it wants now (the load asks for every
      // job at once), so the longest go first rather than the first asked for.
      if (!dispatching) {
        dispatching = true;
        queueMicrotask(() => {
          dispatching = false;
          dispatch();
        });
      }
    }
    promise = promise.then((result) => {
      done += 1;
      report();
      return result;
    });
    started.set(key, promise);
    report();
  }
  return promise as Promise<Jobs[K]['result']>;
}

/** Stops the workers once everything is built, and lets go of the results (nothing reads them later). */
export function endJobs(): void {
  for (const w of workers ?? []) w.terminate();
  workers = null;
  idle.length = 0;
  queue.length = 0;
  pending.clear();
  started.clear();
  listeners.length = 0;
  done = 0;
}

/** `bounds: false` skips the bounding sphere, for a mesh that cellMeshes splits (each cell has its own). */
export function toGeometry(data: GeometryData, bounds = true): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  for (const [name, { array, itemSize }] of Object.entries(data.attributes)) {
    geometry.setAttribute(name, new THREE.BufferAttribute(array, itemSize));
  }
  if (data.index) geometry.setIndex(new THREE.BufferAttribute(data.index, 1));
  if (bounds) geometry.computeBoundingSphere();
  return geometry;
}
