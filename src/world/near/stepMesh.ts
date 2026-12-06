/**
 * Cuts a mesh along its step lines, so every tread and every riser has triangles of its own.
 *
 * Out on the spurs a terrace step is 3 to 4 m from lip to lip and the ground mesh's cells are 1.5 to
 * 3 m, often with the contours running askew to them: moved vertex by vertex, the steps came out as
 * saw teeth, and their lighting as a checker. Here each triangle is split where its step count
 * passes a tread's inner or outer edge, and the new vertices are set at those edges' own heights,
 * so the steps are crisp and follow the contours however the mesh lies.
 */

/** Closer to a cut line than this, in steps, counts as on it. */
const ON_LINE = 1e-5;
/** The two lines of a band (its lower one, then its upper) in the order a rising, or a falling, edge meets them. */
const RISING = [true, false] as const;
const FALLING = [false, true] as const;

export interface VertexData {
  array: Float32Array;
  size: number;
}

export interface StepCut {
  /** Per-vertex data; `position` (x, y, z) is required. All of it is interpolated to new vertices. */
  attributes: Record<string, VertexData> & { position: VertexData };
  index: Uint32Array;
  /** Step count at each vertex: continuous, growing downhill. */
  level: ArrayLike<number>;
  /** Fractions of a step at which it is cut, ascending, each in [0, 1). */
  at: readonly number[];
  /** Whether the triangle on these vertices is cut. */
  cuts: (a: number, b: number, c: number) => boolean;
  /**
   * Height of the new vertex a share `s` of the way from vertex `a` to vertex `b`, where the step
   * count is `level`. Not asked on edges shared with an uncut triangle: there the new vertex stays
   * on the straight edge, so no crack opens.
   */
  height: (a: number, b: number, s: number, level: number) => number;
}

export interface StepMesh {
  /** The same names, the first vertices unchanged and the new ones after them. */
  attributes: Record<string, Float32Array>;
  index: Uint32Array;
}

export function cutAlongSteps({ attributes, index, level: given, at, cuts, height }: StepCut): StepMesh {
  const names = Object.keys(attributes);
  const count = attributes.position.array.length / 3;
  // (A vertex lying on a cut line is moved off it by a hair, so every vertex is inside one band.)
  const level = Float64Array.from(given);
  for (let v = 0; v < count; v++) {
    for (const line of [...at, at[0]! + 1]) {
      if (Math.abs(level[v]! - Math.floor(level[v]!) - line) < ON_LINE) level[v] = Math.floor(level[v]!) + line + ON_LINE;
    }
  }
  const cut = new Uint8Array(index.length / 3);
  const onCut = new Uint8Array(count);
  for (let k = 0; k < index.length; k += 3) {
    const a = index[k]!;
    const b = index[k + 1]!;
    const c = index[k + 2]!;
    if (!cuts(a, b, c)) continue;
    cut[k / 3] = 1;
    onCut[a] = onCut[b] = onCut[c] = 1;
  }
  const edgeKey = (a: number, b: number): number => (a < b ? a * count + b : b * count + a);
  /** Edges an uncut triangle also has. */
  const open = new Set<number>();
  for (let k = 0; k < index.length; k += 3) {
    if (cut[k / 3]) continue;
    for (let e = 0; e < 3; e++) {
      const a = index[k + e]!;
      const b = index[k + ((e + 1) % 3)]!;
      if (onCut[a] && onCut[b]) open.add(edgeKey(a, b));
    }
  }

  /** The `line`th cut line's step count. */
  const lineAt = (line: number): number => {
    const step = Math.floor(line / at.length);
    return step + at[line - step * at.length]!;
  };

  const added: Record<string, number[]> = Object.fromEntries(names.map((name) => [name, []]));
  let next = count;
  const made = new Map<number, number>();
  /** The vertex where edge (a, b) crosses the `line`th cut line, as seen from the band above or below it. */
  const crossing = (a: number, b: number, line: number, side: number): number => {
    if (a > b) [a, b] = [b, a];
    const key = edgeKey(a, b) * 16384 + (line + 4096) * 2 + side;
    let v = made.get(key);
    if (v !== undefined) return v;
    v = next++;
    made.set(key, v);
    const value = lineAt(line);
    const s = (value - level[a]!) / (level[b]! - level[a]!);
    for (const name of names) {
      const { array, size } = attributes[name]!;
      for (let c = 0; c < size; c++) added[name]!.push(array[a * size + c]! + (array[b * size + c]! - array[a * size + c]!) * s);
    }
    if (!open.has(edgeKey(a, b))) added.position![added.position!.length - 2] = height(a, b, s, value);
    return v;
  };
  const out: number[] = [];
  const corner = [0, 0, 0];
  const band: number[] = [];
  for (let k = 0; k < index.length; k += 3) {
    corner[0] = index[k]!;
    corner[1] = index[k + 1]!;
    corner[2] = index[k + 2]!;
    if (!cut[k / 3]) {
      out.push(corner[0], corner[1], corner[2]);
      continue;
    }
    const low = Math.min(level[corner[0]]!, level[corner[1]]!, level[corner[2]]!);
    const high = Math.max(level[corner[0]]!, level[corner[1]]!, level[corner[2]]!);
    // The first cut line above `low`; the band under it runs from there down to the one before.
    let first = (Math.floor(low) - 1) * at.length;
    while (lineAt(first) <= low) first++;
    for (let line = first - 1; line < first || lineAt(line) < high; line++) {
      const from = lineAt(line);
      const to = lineAt(line + 1);
      // The part of the triangle between the two lines, its corners in the triangle's own order.
      band.length = 0;
      for (let e = 0; e < 3; e++) {
        const a = corner[e]!;
        const b = corner[(e + 1) % 3]!;
        const here = level[a]!;
        const there = level[b]!;
        if (here > from && here <= to) band.push(a);
        const least = Math.min(here, there);
        const most = Math.max(here, there);
        for (const lower of there > here ? RISING : FALLING) {
          const value = lower ? from : to;
          if (least < value && most > value) band.push(crossing(a, b, lower ? line : line + 1, lower ? 1 : 0));
        }
      }
      for (let i = 2; i < band.length; i++) out.push(band[0]!, band[i - 1]!, band[i]!);
    }
  }

  const result: Record<string, Float32Array> = {};
  for (const name of names) {
    const { array } = attributes[name]!;
    const joined = new Float32Array(array.length + added[name]!.length);
    joined.set(array);
    joined.set(added[name]!, array.length);
    result[name] = joined;
  }
  return { attributes: result, index: Uint32Array.from(out) };
}
