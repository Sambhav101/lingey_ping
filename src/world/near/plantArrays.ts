/**
 * Shared pieces of the pure plant builders (grass, trees): sRGB hex to linear colour, a 3-vector
 * lerp, and the vertex/index accumulator that becomes a PlantArrays. Pure, no three.js.
 */
import type { PlantArrays } from './plants';

export type RGB = [number, number, number];

const toLinear = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);

/** Linear RGB of an sRGB hex colour. */
export function rgb(hex: number): RGB {
  return [toLinear(((hex >> 16) & 255) / 255), toLinear(((hex >> 8) & 255) / 255), toLinear((hex & 255) / 255)];
}

export const lerp3 = (a: readonly number[], b: readonly number[], t: number): RGB => [
  a[0]! + (b[0]! - a[0]!) * t,
  a[1]! + (b[1]! - a[1]!) * t,
  a[2]! + (b[2]! - a[2]!) * t,
];

/** Accumulates plant vertices (position, normal, colour, sway anchor) and triangle indices. */
export class PlantBuilder {
  P: number[] = [];
  N: number[] = [];
  C: number[] = [];
  S: number[] = [];
  I: number[] = [];
  /** `flutter` per vertex (weight 0..1, phase): only for plants whose leaves flap on their own (trees); every vertex then gives one. */
  F: number[] = [];
  /** `carry` per vertex: only for a builder whose every plant stands on something that sways itself. */
  K: number[] = [];
  /**
   * Set while adding plants that stand on a swaying carrier (the leaves on a bamboo pole's free
   * top): (lift along the carrier at the plant's foot in m, the carrier's own phase). See wind.ts.
   */
  carrier: readonly [number, number] | null = null;

  /** Adds a vertex rooted at (rx, rz), `lift` above its root; returns its index. */
  vertex(x: number, y: number, z: number, n: readonly number[], c: readonly number[], rx: number, rz: number, lift: number, phase: number, flutter?: readonly [number, number]): number {
    this.P.push(x, y, z);
    this.N.push(n[0]!, n[1]!, n[2]!);
    this.C.push(c[0]!, c[1]!, c[2]!);
    this.S.push(rx, rz, lift, phase);
    if (flutter) this.F.push(flutter[0], flutter[1]);
    if (this.carrier) this.K.push(this.carrier[0], this.carrier[1]);
    return this.P.length / 3 - 1;
  }

  arrays(): PlantArrays {
    if (this.F.length > 0 && this.F.length / 2 !== this.P.length / 3) throw new Error('PlantBuilder: some vertices have no flutter');
    return {
      position: new Float32Array(this.P),
      normal: new Float32Array(this.N),
      color: new Float32Array(this.C),
      sway: new Float32Array(this.S),
      index: new Uint32Array(this.I),
      ...(this.F.length > 0 ? { flutter: new Float32Array(this.F) } : {}),
      ...(this.K.length > 0 ? { carry: new Float32Array(this.K) } : {}),
    };
  }
}
