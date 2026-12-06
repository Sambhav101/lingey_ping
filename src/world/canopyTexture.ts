/**
 * Forest seen from above, as one tileable texture made in code at load: rounded tree crowns of
 * varying size packed edge to edge (a cellular pattern), each with its own tone, dark gaps between
 * them and leaf clusters on top. The land samples it at several scales, so slopes read as tree
 * canopy from a few hundred metres to the far ridges. R crown height, G crown tone, B gap between
 * crowns (0 in the gap), A leaf clusters.
 */
import * as THREE from 'three/webgpu';
import { createRandom } from '../core/random';
import { tileableTexture } from './near/noiseTexture';

/** Crowns across one tile. */
export const CROWNS = 24;

interface Cells {
  n: number;
  px: Float32Array;
  py: Float32Array;
  size: Float32Array;
  tone: Float32Array;
}

function scatter(n: number, seed: number): Cells {
  const random = createRandom(seed);
  const cells: Cells = { n, px: new Float32Array(n * n), py: new Float32Array(n * n), size: new Float32Array(n * n), tone: new Float32Array(n * n) };
  for (let i = 0; i < n * n; i++) {
    cells.px[i] = 0.15 + random() * 0.7;
    cells.py[i] = 0.15 + random() * 0.7;
    cells.size[i] = 0.62 + random() * 0.5;
    cells.tone[i] = random();
  }
  return cells;
}

/** Nearest crown at (x, y) in cells: dome height 0..1, its tone, and the gap measure. */
function crownAt(cells: Cells, x: number, y: number, out: Float32Array): void {
  const { n } = cells;
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  let best = 0;
  let tone = 0;
  let f1 = 9;
  let f2 = 9;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const k = ((((yi + dy) % n) + n) % n) * n + ((((xi + dx) % n) + n) % n);
      const d = Math.hypot(xi + dx + cells.px[k]! - x, yi + dy + cells.py[k]! - y) / cells.size[k]!;
      if (d < f1) {
        f2 = f1;
        f1 = d;
        tone = cells.tone[k]!;
        best = Math.sqrt(Math.max(1 - d * d * 1.5, 0)) * (0.55 + 0.45 * cells.size[k]!);
      } else if (d < f2) f2 = d;
    }
  }
  out[0] = best;
  out[1] = tone;
  out[2] = Math.min((f2 - f1) * 3.2, 1);
}

export function buildCanopyData(size = 512, seed = 733): Uint8Array {
  const crowns = scatter(CROWNS, seed);
  const boughs = scatter(CROWNS * 4, seed + 1);
  const data = new Uint8Array(size * size * 4);
  const a = new Float32Array(3);
  const b = new Float32Array(3);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      crownAt(crowns, (x / size) * CROWNS, (y / size) * CROWNS, a);
      crownAt(boughs, (x / size) * CROWNS * 4, (y / size) * CROWNS * 4, b);
      const k = (y * size + x) * 4;
      // Boughs roughen the dome.
      data[k] = Math.round(Math.min(a[0]! * (0.78 + 0.22 * b[0]!), 1) * 255);
      data[k + 1] = Math.round(a[1]! * 255);
      data[k + 2] = Math.round(a[2]! * 255);
      data[k + 3] = Math.round(b[0]! * 255);
    }
  }
  return data;
}

let canopy: THREE.DataTexture | undefined;

/** The one canopy texture, shared by every material that draws forest. */
export function canopyTexture(): THREE.DataTexture {
  if (canopy) return canopy;
  canopy = tileableTexture(buildCanopyData(), 512);
  return canopy;
}
