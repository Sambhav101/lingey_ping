/**
 * The land as meshes: polar bands centred on the swing, finer near the eye, sampled from
 * `groundHeight`, plus one surface that reads the ground the way a Himalayan mid-hill valley is
 * laid out: dense forest on the steep walls (tree crowns from one canopy texture at three scales,
 * so it has texture at every distance), rock where it is too steep for soil, terraced fields with
 * visible risers on the gentler shoulders, fields on the level valley floor, the river braided
 * over its pale gravel bed, scrub, rock and snow up high. The long shadows the hills throw on each
 * other are worked out per vertex (shade.ts), as is where the river and the farmed ground are.
 */
import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  attribute,
  cameraPosition,
  cameraViewMatrix,
  cameraWorldMatrix,
  color,
  dFdx,
  dFdy,
  dot,
  faceDirection,
  float,
  fract,
  fwidth,
  sin,
  max,
  mix,
  floor,
  hash,
  int,
  mat4,
  min,
  mx_noise_float,
  normalView,
  normalWorldGeometry,
  positionView,
  positionWorld,
  reflect,
  smoothstep,
  step,
  texture,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { Air } from './air';
import { canopyTexture } from './canopyTexture';
import { MAP } from './hills';
import { FORM, polarRelief } from './landform';
import { gridIndex } from '../core/grid';
import { NEAR_RADIUS } from './near/layout';
import { terrainLight } from './shade';
import { sunDirection } from './sky';
import { BRIDGE_AHEAD, BRIDGE_HALF, BRIDGE_X, curvatureDrop, groundHeight, settled, valleyAt, type Valley } from './terrain';
import type { N } from '../render/tsl';

// TSL graphs are typed loosely: @types/three's node generics do not compose through Fn params.

export interface Band {
  name: string;
  /** Inner and outer radius, m. */
  inner: number;
  outer: number;
  /** Half the azimuth range covered, radians (PI = full circle), centred on forward (-z). */
  halfAngle: number;
  angular: number;
  radial: number;
  /** Shader features, off where they cannot be seen (they cost GPU time on every pixel). */
  relief: boolean;
  snow: boolean;
  /** Packs columns toward straight ahead: spacing there is 1 / (focus / sinh(focus)) of the mean. 0 = even. */
  focus?: number;
  /** Packs rings between two radii (m), `gain` + 1 times denser there than elsewhere. */
  dense?: { from: number; to: number; gain: number };
}

/** The near band reaches this far in under the near ground's edge, m. */
const NEAR_OVERLAP = 5;

/** Near band (full ring outside the near ground of src/world/near, receives shadows) to the snow range. Overlaps hide T-junction seams. */
export const BANDS: readonly Band[] = [
  { name: 'land-near', inner: NEAR_RADIUS - NEAR_OVERLAP, outer: 2700, halfAngle: Math.PI, angular: 720, radial: 230, relief: false, snow: false },
  // (Right round: the hills' hamlets stand all round, and where this band stopped at 118 degrees
  // they floated on the sky behind, which read as a snowy hill. Cells out of
  // view are not drawn.)
  { name: 'land-mid', inner: 2550, outer: 12600, halfAngle: Math.PI, angular: 1984, radial: 200, relief: true, snow: false },
  // The snow massif stands in this band (14-21 km): columns packed toward it (about 17 m apart at
  // the main summit) and rings packed onto its faces (about 25 m apart there; the faces look
  // straight back at the eye, so the ring spacing is what sets how fine their relief can be).
  {
    name: 'land-far',
    inner: 12200,
    outer: 24500,
    halfAngle: (88 * Math.PI) / 180,
    angular: 1000,
    radial: 280,
    relief: true,
    snow: true,
    focus: 2.7,
    dense: { from: 12800, to: 19500, gain: 2.2 },
  },
  { name: 'land-range', inner: 21500, outer: 47000, halfAngle: (48 * Math.PI) / 180, angular: 600, radial: 110, relief: true, snow: true },
];

/** Ring radii: fine steps by the swing, growing geometrically outward (denser where `dense` says). */
function ringRadii(band: Band): Float64Array {
  const radii = new Float64Array(band.radial + 1);
  const start = Math.max(band.inner, 1);
  const span = Math.log(band.outer / start);
  if (band.dense) {
    // Ring density per unit log-radius, integrated and inverted numerically.
    const { from, to, gain } = band.dense;
    const steps = 4000;
    const cdf = new Float64Array(steps + 1);
    for (let s = 1; s <= steps; s++) {
      const r = start * Math.exp((span * (s - 0.5)) / steps);
      const inside = Math.min(Math.max((r - from + 500) / 1000, 0), 1) * Math.min(Math.max((to + 500 - r) / 1000, 0), 1);
      cdf[s] = cdf[s - 1]! + 1 + gain * inside;
    }
    let s = 0;
    for (let i = 0; i <= band.radial; i++) {
      const target = (cdf[steps]! * i) / band.radial;
      while (s < steps - 1 && cdf[s + 1]! < target) s++;
      const t = (s + (target - cdf[s]!) / (cdf[s + 1]! - cdf[s]!)) / steps;
      radii[i] = start * Math.exp(span * Math.min(Math.max(t, 0), 1));
    }
    return radii;
  }
  const ratio = span / band.radial;
  for (let i = 0; i <= band.radial; i++) radii[i] = start * Math.exp(ratio * i);
  if (band.inner === 0) radii[0] = 0;
  return radii;
}

export function buildBandGeometry(whole: Band, scale = 1): THREE.BufferGeometry {
  const band: Band = scale === 1 ? whole : { ...whole, angular: Math.round(whole.angular * scale), radial: Math.round(whole.radial * scale) };
  const radii = ringRadii(band);
  const full = band.halfAngle >= Math.PI;
  const columns = full ? band.angular : band.angular + 1;
  const rows = band.radial + 1;
  const positions = new Float32Array(columns * rows * 3);
  const land = new Float32Array(columns * rows * 4);
  const flow = new Float32Array(columns * rows * 4);
  // What `settled` reads of each vertex's valley, kept for the second pass (which waits for the
  // normals): looking the valley up again there was a third of all the lookups at load.
  const kept = new Float32Array(columns * rows * 3);
  const heights = new Float32Array(columns * rows);
  const azimuth = (i: number): number => {
    const u = -1 + (2 * i) / band.angular;
    return band.halfAngle * (band.focus ? Math.sinh(band.focus * u) / Math.sinh(band.focus) : u);
  };
  let k = 0;
  let n = 0;
  let f = 0;
  for (let j = 0; j < rows; j++) {
    const r = radii[j]!;
    const drop = curvatureDrop(r);
    for (let i = 0; i < columns; i++) {
      const az = azimuth(i);
      const x = r * Math.sin(az);
      const z = -r * Math.cos(az);
      const h = groundHeight(x, z);
      heights[j * columns + i] = h;
      let y = h - drop;
      const v = valleyAt(x, z);
      land[n] = Math.min(v.river, 4000);
      // No river where other ground stands over its floor (our own hill's foot, the far ridges).
      land[n + 1] = v.gravel * Math.min(Math.max((40 - (h - v.floor)) / 25, 0), 1);
      land[n + 3] = terrainLight(x, h, z);
      kept[(n / 4) * 3] = v.gravel;
      kept[(n / 4) * 3 + 1] = v.flat;
      kept[(n / 4) * 3 + 2] = v.floor;
      n += 4;
      flow[f++] = Math.min(Math.max(v.cross, -6000), 6000);
      flow[f++] = v.along;
      flow[f++] = v.sure;
      flow[f++] = v.size;
      // Skirt the open edges of partial bands downward so no sky shows through a seam.
      if (!full && (j === rows - 1 || i === 0 || i === columns - 1)) y -= 80;
      positions[k++] = x;
      positions[k++] = y;
      positions[k++] = z;
    }
  }
  // Counter-clockwise seen from above (+y).
  const index = gridIndex(columns, rows, full);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.computeVertexNormals();
  const normal = geometry.getAttribute('normal');
  // The lie of the land at each vertex, on the bands that carry the rivers (out to 12.6 km: beyond is haze).
  const hill = band.snow ? null : bandForm(band, radii, heights, columns, azimuth);
  const valley: Valley = { river: 0, gravel: 0, flat: 0, floor: 0, cross: 0, along: 0, sure: 0, size: 1, north: 0, alongCross: 0, alongNorth: 0 };
  for (let i = 0; i < columns * rows; i++) {
    const x = positions[i * 3]!;
    const z = positions[i * 3 + 2]!;
    // (The river distance is capped in `aLand`, far beyond any floor.)
    valley.river = land[i * 4]!;
    valley.gravel = kept[i * 3]!;
    valley.flat = kept[i * 3 + 1]!;
    valley.floor = kept[i * 3 + 2]!;
    land[i * 4 + 2] = settled(x, z, positions[i * 3 + 1]! + curvatureDrop(Math.hypot(x, z)), normal.getY(i), valley, hill ? 0.5 * (hill[i * 2]! + hill[i * 2 + 1]!) : 0);
  }
  // The snow bands carry no river: their `aFlow` holds the ground normal blurred over about
  // 100-150 m instead (x, z, y), the frame the high faces' flutes are drawn in. The raw mesh normal
  // turns at every triangle edge and would tear the flutes into facets.
  if (band.snow) blurNormals(normal, columns, rows, full, flow);
  // The hills' shadows on the high faces come from a grid about 140 m a cell out there (shade.ts):
  // per vertex its rows showed as square steps along the shadow's edge ("blocky, like enlarged
  // pixels"). Smoothed over about a cell, the edge wanders as a shadow's does.
  if (band.snow) blurChannel(land, 4, 3, columns, rows, full, 5, 2);
  geometry.setAttribute('aLand', new THREE.BufferAttribute(land, 4));
  geometry.setAttribute('aFlow', new THREE.BufferAttribute(flow, 4));
  if (hill) geometry.setAttribute('aHill', new THREE.BufferAttribute(hill, 2));
  // Only what the swing can see is drawn (the normals above were taken from the whole mesh).
  geometry.setIndex(new THREE.BufferAttribute(seenTriangles(index, seenFromSwing(radii, heights, columns, full, azimuth)), 1));
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * The lie of the land at every vertex of a band (see landform.ts), as (ribs and gullies, spurs and
 * hollows), each -1..1. The rings are carried on a little past the band's edges first (not in
 * toward the swing, whose ground is its own mesh), so that two bands agree where they overlap.
 */
function bandForm(band: Band, radii: Float64Array, heights: Float32Array, columns: number, azimuth: (i: number) => number): Float32Array {
  const rows = radii.length;
  const reach = FORM[1].radius * 1.1;
  const before: number[] = [];
  const inward = radii[0]! / radii[1]!;
  if (radii[0]! > 1000) for (let r = radii[0]! * inward; r > radii[0]! - reach && before.length < 48; r *= inward) before.unshift(r);
  const after: number[] = [];
  const outward = radii[rows - 1]! / radii[rows - 2]!;
  for (let r = radii[rows - 1]! * outward; r < radii[rows - 1]! + reach && after.length < 48; r *= outward) after.push(r);
  const all = Float64Array.from([...before, ...radii, ...after]);
  const wide = new Float32Array(all.length * columns);
  wide.set(heights, before.length * columns);
  for (let j = 0; j < all.length; j++) {
    if (j >= before.length && j < before.length + rows) continue;
    const r = all[j]!;
    for (let i = 0; i < columns; i++) {
      const az = azimuth(i);
      wide[j * columns + i] = groundHeight(r * Math.sin(az), -r * Math.cos(az));
    }
  }
  const out = new Float32Array(columns * rows * 2);
  for (const [s, { radius, full }] of FORM.entries()) {
    const relief = polarRelief(wide, all, columns, band.halfAngle >= Math.PI, (2 * band.halfAngle) / band.angular, radius);
    for (let n = 0; n < columns * rows; n++) out[n * 2 + s] = Math.min(Math.max(relief[before.length * columns + n]! / full, -1), 1);
  }
  return out;
}

/** The highest the eye rides (m above the swing ground; the camera behind the rider included), and how far it roams about one place (m): see `seenFromSwing`. */
const EYE_HIGH = 14;
const EYE_ROAMS = 20;
/** Ground nearer than this hides nothing, for this purpose: the brow hides much from the seat at rest and little from the top of the swing, m. */
const HIDES_FROM = 60;

/**
 * 1 for every vertex of a band that the eye might see from anywhere it rides, 0 for those behind
 * nearer ground from all of it: the back of a hill, a valley behind one, the far side of the range
 * (the swing stays within a few metres of one place, so what is hidden stays hidden, and need not
 * be drawn). Each column of a band is a ray from the swing, so the skyline is carried out along
 * it: first over the ground nearer than the band (sampled coarsely and at every fourth column,
 * taking the lower of the two either side: it can only hide less than it does), then ring by ring.
 * A vertex is hidden only if it lies under that skyline by more than the eye's roaming could make
 * up; and each takes its neighbours' flags, so no triangle with a corner in sight is dropped.
 */
function seenFromSwing(radii: Float64Array, heights: Float32Array, columns: number, wrap: boolean, azimuth: (i: number) => number): Uint8Array {
  const rows = radii.length;
  const SKIP = 4;
  const coarse = Math.ceil(columns / SKIP) + 1;
  const startTan = new Float32Array(coarse).fill(-Infinity);
  const startAt = new Float32Array(coarse).fill(HIDES_FROM);
  for (let c = 0; c < coarse; c++) {
    const az = azimuth(Math.min(c * SKIP, columns - 1));
    const sin = Math.sin(az);
    const cos = Math.cos(az);
    for (let r = HIDES_FROM; r < radii[0]!; r *= 1.06) {
      const t = (groundHeight(r * sin, -r * cos) - curvatureDrop(r) - EYE_HIGH) / r;
      if (t > startTan[c]!) {
        startTan[c] = t;
        startAt[c] = r;
      }
    }
  }
  const seen = new Uint8Array(columns * rows);
  for (let i = 0; i < columns; i++) {
    const c = Math.floor(i / SKIP);
    const lower = startTan[c]! <= startTan[c + 1]! ? c : c + 1;
    let skyline = startTan[lower]!;
    let at = startAt[lower]!;
    for (let j = 0; j < rows; j++) {
      const r = radii[j]!;
      const t = (heights[j * columns + i]! - curvatureDrop(r) - EYE_HIGH) / r;
      if (t + EYE_ROAMS / at + 0.002 >= skyline) seen[j * columns + i] = 1;
      if (t > skyline) {
        skyline = t;
        at = r;
      }
    }
  }
  const spread = new Uint8Array(columns * rows);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      let any = 0;
      for (let dj = -1; dj <= 1 && !any; dj++) {
        const jj = Math.min(Math.max(j + dj, 0), rows - 1);
        for (let di = -1; di <= 1 && !any; di++) {
          const ii = wrap ? (i + di + columns) % columns : Math.min(Math.max(i + di, 0), columns - 1);
          any = seen[jj * columns + ii]!;
        }
      }
      spread[j * columns + i] = any;
    }
  }
  return spread;
}

/** The triangles of `index` with a corner flagged in `seen`. */
function seenTriangles(index: Uint32Array, seen: Uint8Array): Uint32Array {
  const out = new Uint32Array(index.length);
  let kept = 0;
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t]!;
    const b = index[t + 1]!;
    const c = index[t + 2]!;
    if (!(seen[a]! | seen[b]! | seen[c]!)) continue;
    out[kept++] = a;
    out[kept++] = b;
    out[kept++] = c;
  }
  return out.slice(0, kept);
}

/** Box-blurs one channel of a grid of `stride`-float records in place, `passes` times, R columns and rows each way. */
function blurChannel(data: Float32Array, stride: number, channel: number, columns: number, rows: number, full: boolean, R: number, passes: number): void {
  const tmp = new Float32Array(columns * rows);
  for (let pass = 0; pass < passes; pass++) {
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        let sum = 0;
        for (let k = -R; k <= R; k++) {
          const c = full ? (i + k + columns) % columns : Math.min(Math.max(i + k, 0), columns - 1);
          sum += data[(j * columns + c) * stride + channel]!;
        }
        tmp[j * columns + i] = sum / (2 * R + 1);
      }
    }
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        let sum = 0;
        for (let k = -R; k <= R; k++) sum += tmp[Math.min(Math.max(j + k, 0), rows - 1) * columns + i]!;
        data[(j * columns + i) * stride + channel] = sum / (2 * R + 1);
      }
    }
  }
}

/**
 * Box-blurs the vertex normals over the band's grid (separable, radius 4 cells: along each ring,
 * wrapping on a full ring, then across the rings) into `out` as (x, z, y, untouched) per vertex.
 */
function blurNormals(normal: THREE.BufferAttribute | THREE.InterleavedBufferAttribute, columns: number, rows: number, full: boolean, out: Float32Array): void {
  const count = columns * rows;
  for (let i = 0; i < count; i++) {
    out[i * 4] = normal.getX(i);
    out[i * 4 + 1] = normal.getZ(i);
    out[i * 4 + 2] = normal.getY(i);
  }
  for (let c = 0; c < 3; c++) blurChannel(out, 4, c, columns, rows, full, 4, 1);
  for (let i = 0; i < count; i++) {
    const t = i * 4;
    const length = Math.hypot(out[t]!, out[t + 1]!, out[t + 2]!) || 1;
    out[t] = out[t]! / length;
    out[t + 1] = out[t + 1]! / length;
    out[t + 2] = out[t + 2]! / length;
  }
}

/**
 * Normal bumped by a height given by its screen-space slopes (`slope` = its dFdx, dFdy, m per
 * pixel): for heights only part of whose slope should count (see bumpNormal).
 */
export const bumpSlopes = Fn(([slope]: [N]) => {
  const sx = dFdx(positionView);
  const sy = dFdy(positionView);
  const r1 = sy.cross(normalView);
  const r2 = normalView.cross(sx);
  const det = sx.dot(r1).mul(faceDirection);
  const grad = det.sign().mul(slope.x.mul(r1).add(slope.y.mul(r2)));
  return det.abs().mul(normalView).sub(grad).normalize();
});

/** Screen-space slopes of a height, for bumpSlopes. */
export const slopesOf = (height: N): N => vec2(dFdx(height), dFdy(height));

/** Normal from a procedural height, by screen derivatives (bumpMap() ignores procedural nodes). */
export const bumpNormal = (height: N): N => bumpSlopes(slopesOf(height));

const turn = (v: N, angle: number): N => {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return vec2(v.x.mul(c).sub(v.y.mul(s)), v.x.mul(s).add(v.y.mul(c)));
};

export interface LandSurface {
  color: N;
  /** Relief finer than the mesh, m. */
  height: N;
  /** Light the surface sends without being lit by the sun's diffuse term: the river's sheen. */
  emit: N;
  /** The two shared noise fetches (1100 m, and 170 m turned), for callers that read them too. */
  T1: N;
  T2: N;
  /** 0..1 where the ground is bare rock (too steep for soil). */
  rock: N;
}

/**
 * What moves on the river, so it looks to be flowing slowly: how
 * fast each pattern runs downstream (m/s), the size of its noise tile along and across the stream
 * (m), and which row of the noise it is read from. The first is the ripple seen close; the other
 * two are the current seen from the hill, at speeds that cross a pixel or three a second there
 * (faster than a real river, which from 3 km would not be seen to move at all).
 */
const CURRENT = [
  { speed: 2.2, along: 160, across: 24, row: 0 },
  { speed: 18, along: 900, across: 200, row: 61 },
  { speed: 27, along: 560, across: 130, row: 137 },
] as const;

/** What `riverSurface` gives where no river can be. */
const NO_RIVER: { mask: N; emit: N; cut: N } = { mask: float(0), emit: vec3(0), cut: float(0) };

/** Height of one terrace step on the far land, m. */
export const TERRACE_STEP = 3.2;
/** Every fourth riser is a bigger bank with its hedge: what the terraces read by when single steps are too fine to see. */
const BANK_STEP = TERRACE_STEP * 4;

/** A field's colour by its own dice: ripening gold, deep green, cut stubble, fallow earth. */
const fieldColor = (roll: N, shade: N): N => {
  // Dashain falls at the rice harvest: most paddies ripe gold or cut to stubble, some still green.
  let c: N = mix(color(0x3c5e24), color(0x9d9039), smoothstep(0.24, 0.28, roll));
  c = mix(c, color(0x8b7e51), smoothstep(0.6, 0.64, roll));
  c = mix(c, color(0x6e5c40), smoothstep(0.92, 0.95, roll));
  // (Lighter and darker from plot to plot.)
  return c.mul(shade.mul(0.3).add(0.85));
};

/** What the sun's absence leaves on a surface: blue sky light only. */
export const SHADOW_TINT = vec3(0.3, 0.38, 0.52);

/**
 * Colour and masks of natural ground at the shaded point. `close` adds the single-crown and field
 * scale detail needed within a few kilometres. Reads the mesh's `aLand` attribute: distance to the
 * river, half-width of its gravel bed, how farmed the ground is, and direct sunlight (0..1).
 * Given `air`, the mesh is one that carries a river: it also has `aFlow` (signed distance across
 * the river, distance along it, how far the side can be trusted, the river's size), which lays the
 * channels, bars and slope streaks along the stream, and `aHill` (the lie of the land: woods in the
 * hollows, open ground and fields on the spurs), and the air's clock moves the water; with
 * `hillMap` (hillProps.ts) it also draws the tracks, yards and paths of the hills' hamlets.
 */
export function landSurface(noise: THREE.Texture, close: boolean, air: Air | null = null, hillMap: THREE.Texture | null = null): LandSurface {
  const flowing = air !== null;
  const canopy = canopyTexture();
  const p = positionWorld;
  const y = p.y;
  const ny = normalWorldGeometry.y;
  const land = attribute('aLand', 'vec4');
  const river = land.x;
  const bed = land.y;
  const farmed = land.z;
  // The lie of the land round the point (-1..1, see landform.ts): x ribs and gullies, y whole spurs and hollows.
  const hill: N = flowing ? attribute('aHill', 'vec2') : vec2(0, 0);
  // Fetched once each and kept: every channel is read several times below.
  const T1 = texture(noise, p.xz.div(1100)).toVar();
  const T2 = texture(noise, turn(p.xz, 0.6).div(170)).toVar();
  // (Bedded rock is read close by only: kilometres off, where rock is a few pixels, the fine noise stands in.)
  const strata: N = close ? texture(noise, vec2(p.x.add(p.z.mul(0.6)).div(120), y.div(16))).toVar() : T2;
  // Tree crowns (about 6 m) and stands of trees (25 m); whole woods (70-140 m) are the shared noise's (a
  // third canopy fetch at 110 m paid for the hills' map instead).
  const stands = texture(canopy, turn(p.xz, 0.9).div(620)).toVar();
  // Single crowns: about 6 m near the swing, 12 m further out (26 m stands alone read as big ovals).
  const crowns = close || flowing ? texture(canopy, p.xz.div(close ? 150 : 300)).toVar() : stands;

  // Rock where soil cannot hold: banded, weathered ochre in places.
  const rockTone = strata.b.mul(0.65).add(T2.a.mul(0.35));
  const rockBase = mix(color(0x8f8577), color(0x5a524a), smoothstep(0.25, 0.75, rockTone));
  const rockColor = mix(rockBase, color(0x9c8862), smoothstep(0.55, 0.8, T2.r).mul(0.3));
  const rock = smoothstep(0.58, 0.44, ny.add(T2.b.sub(0.5).mul(0.2)).add(stands.r.sub(0.5).mul(0.08)));

  // The lie of the land: 0..1 in the gullies and hollows, 0..1 on the ribs, spurs and crests.
  const hollow: N = hill.x.min(0).mul(-0.6).add(hill.y.min(0).mul(-0.5)).min(1).toVar();
  const proud: N = hill.x.max(0).mul(0.5).add(hill.y.max(0).mul(0.6)).min(1).toVar();
  // Dry ground faces the south and the afternoon sun (+z, -x): grass, scrub and fields. Moist
  // ground faces away and keeps its forest.
  const dry: N = normalWorldGeometry.z.mul(0.85).sub(normalWorldGeometry.x.mul(0.4)).toVar();
  const steep: N = smoothstep(0.88, 0.68, ny).toVar();

  // What people have made of the hills, from the map worked out at load (hills.ts): earth tracks,
  // a yard round each house, footpaths.
  let track: N = float(0);
  let yard: N = float(0);
  let path: N = float(0);
  let cleared: N = float(0);
  if (flowing && hillMap) {
    const at = vec2(p.x.sub(MAP.x0).div(MAP.width * MAP.texel), p.z.sub(MAP.z0).div(MAP.height * MAP.texel));
    const made = texture(hillMap, at).toVar();
    // Texels of the map to a pixel. Under about one, a track is drawn at its own width (about
    // 6 m) with a clean edge; smaller than that it is drawn wider and fainter (about the same
    // light in all), so a far track thins out instead of breaking into dots.
    const grain = fwidth(at.x).mul(MAP.width).add(fwidth(at.y).mul(MAP.height)).mul(0.5);
    const far = smoothstep(0.5, 1.5, grain);
    const level = mix(0.9, 0.62, far);
    const soft = fwidth(made.r).mul(0.75).clamp(0.012, 0.12);
    track = smoothstep(level.sub(soft), level.add(soft), made.r).mul(mix(1, 0.55, far)).toVar();
    yard = smoothstep(0.5, 0.8, made.g).toVar();
    // (A path's bell is narrow, 1.2 texels: read between texels its crest dips to 0.84, so it is cut lower than a track.)
    path = smoothstep(0.62, 0.9, made.b).mul(0.5).toVar();
    // Nothing grows over a house, its yard, a track or a path.
    cleared = smoothstep(0.06, 0.3, made.g).max(smoothstep(0.35, 0.75, made.r)).max(path).toVar();
  }

  // Forest: every crown its own green, dark between crowns, a few turned gold or rust.
  const top = crowns.r.mul(0.55).add(stands.r.mul(0.3)).add(T1.b.mul(0.15));
  // Denser, darker woods in the hollows and paler stands on the ribs, at every scale.
  const tone = crowns.g.mul(0.4).add(stands.g.mul(0.2)).add(T1.g.mul(0.4));
  let leaf: N = mix(color(0x18290f), color(0x38521f), smoothstep(0.2, 0.8, tone));
  leaf = mix(leaf, color(0x5c6b29), smoothstep(0.66, 0.9, crowns.g.mul(0.7).add(T2.r.mul(0.3))).mul(0.65));
  // Turned trees stand in a few stands, not sprinkled evenly.
  leaf = mix(leaf, color(0x6a5a30), smoothstep(0.96, 0.99, stands.g).mul(smoothstep(0.55, 0.7, T1.r)).mul(0.45));
  const gaps = crowns.b.mul(0.75).add(stands.b.mul(0.25));
  // (Darker in the gullies, where the woods stand thick and the low sun does not reach in.)
  // Each crown shades the crowns and the ground behind it from the low sun (from the left, 20
  // degrees up): where the canopy a few metres toward the sun stands higher than here, here is in
  // its shadow. (Without it the woods read as a painted speckle, every crown lit alike.) The two
  // fetches are filtered alike, so far off the difference fades to nothing with the crowns.
  let castShade: N = float(0);
  if (close || flowing) {
    const toSun = vec2(sunDirection.x, sunDirection.z).normalize();
    const sunward = texture(canopy, p.xz.add(toSun.mul(close ? 3.5 : 7)).div(close ? 150 : 300)).r;
    castShade = smoothstep(0.04, 0.3, sunward.sub(crowns.r));
  }
  const forestColor = leaf.mul(top.mul(1.0).add(0.28)).mul(mix(0.3, 1, smoothstep(0.05, 0.55, gaps))).mul(T1.b.mul(0.45).add(0.72)).mul(hollow.mul(-0.28).add(1)).mul(castShade.mul(-0.45).add(1));

  // Where the forest stands (so the hills do not look empty; the photos show forest
  // broken by grass, scrub and red earth): in the gullies and hollows, on the moist faces, and in
  // big woods of its own; the spurs, the crests and the dry faces are open. Its edge is made of
  // single crowns, so it is ragged.
  const cover = T1.r.sub(0.5).mul(0.8).add(T1.g.sub(0.5).mul(0.45))
    .add(hollow.mul(0.45)).sub(proud.mul(0.35)).sub(dry.mul(0.36))
    .add(stands.r.sub(0.5).mul(0.2)).add(crowns.r.sub(0.5).mul(0.14)).add(0.25);
  const wood: N = smoothstep(-0.05, 0.05, cover).mul(cleared.mul(0.9).oneMinus()).toVar();

  // Open ground: autumn grass, bushes in clumps over it (the canopy texture's crowns, read as
  // scrub; thicker on the steeper ground), bare red earth.
  const flow: N = flowing ? attribute('aFlow', 'vec4') : vec4(river, 0, 0, 1);
  const across: N = flow.x;
  const downstream: N = flow.y;
  const grass = mix(color(0x4e602a), color(0x837b42), T2.g.mul(0.5).add(T1.g.mul(0.5)));
  const bushes: N = smoothstep(0.42, 0.72, crowns.r.mul(0.65).add(stands.r.mul(0.35))).mul(mix(0.3, 0.9, steep)).toVar();
  const scrub = mix(color(0x2b3a17), color(0x4d5a27), crowns.g).mul(crowns.r.mul(0.5).add(0.6));
  // Bare slips: a few long narrow scars running straight down the steep walls (stretched along the
  // distance from the river, which on the walls is the fall line), ragged by a warp of ~30%.
  const slip = flowing
    ? smoothstep(0.86, 0.91, texture(noise, vec2(downstream.add(T2.r.sub(0.5).mul(90)).div(75), river.add(T2.g.sub(0.5).mul(160)).div(560))).r.mul(0.75).add(T1.a.mul(0.25)))
        .mul(smoothstep(0.8, 0.66, ny))
        .mul(smoothstep(60, 200, river))
    : smoothstep(0.93, 0.98, T2.r.mul(0.55).add(T1.a.mul(0.45)));
  // ...and broken ground on the steep dry faces: banks of red earth between the bushes.
  const scar = smoothstep(0.8, 0.92, T2.r.mul(0.55).add(T1.a.mul(0.45))).mul(steep).mul(smoothstep(-0.1, 0.25, dry));
  const bare: N = slip.max(scar).toVar();
  const openColor = mix(mix(grass, scrub, bushes), mix(color(0x86603f), color(0xa5855c), T2.b), bare.mul(0.8));
  const open: N = wood.mul(bare.mul(0.8).oneMinus()).oneMinus().toVar();

  // Fields. What decides where they are is worked out for every pixel (and every derivative is
  // taken here, in uniform control flow); their crops, banks and hedges only where there are
  // fields (a branch: the forest and the open slopes do not pay for them).
  const perPixel = fwidth(y);
  const level = y.div(TERRACE_STEP);
  const within = fract(level);
  // Steps fade to their mean before they are 3 pixels apart, so they never comb or shimmer.
  const seen: N = smoothstep(0.33, 0.15, perPixel.div(TERRACE_STEP)).toVar();
  // Further off than single steps can be told apart (about 1.5 km on a 3840-wide frame), the
  // fields still read in runs of terraces between the bigger banks (every fourth riser, with its
  // hedge), each run of each holding under its own crop; and further still by holding alone (the
  // canopy texture's cells at 26 m, one tone a cell: its mips fade them to their mean in turn).
  const run = y.div(BANK_STEP);
  const inRun = fract(run);
  const seenRun: N = smoothstep(0.33, 0.15, perPixel.div(BANK_STEP)).toVar();
  // Trees stand in clumps between the fields and along the gullies.
  const clump = smoothstep(0.6, 0.72, stands.r.mul(0.45).add(T2.r.mul(0.35)).add(T1.b.mul(0.2)));
  // Terraces: whole holdings are farmed or not (one cell, one answer), on ground up to about
  // 40 degrees: the steeper it is the narrower the terraces, as on any mid-hill.
  const tilled = smoothstep(0.35, 0.6, farmed.add(stands.g.sub(0.5).mul(0.3)));
  const terraced: N = tilled.mul(smoothstep(0.985, 0.95, ny)).mul(smoothstep(0.7, 0.78, ny)).mul(clump.oneMinus()).toVar();
  // The level valley floor: small fields with hedged bunds. Beside a river they are laid out along
  // it: rows between long bunds that follow the bank, each row cut into plots of its own length.
  const lots: N = (flowing ? vec2(downstream.div(34), across.div(21)).add(T1.rg.mul(1.2)) : turn(p.xz, 0.45).div(vec2(38, 22)).add(T1.rg.mul(2.4))).toVar();
  // (Taken before the rows are slid against each other: the slide jumps from row to row.)
  const lotsSeen: N = smoothstep(0.5, 0.15, fwidth(lots.x).add(fwidth(lots.y))).toVar();
  const onFloor: N = farmed.mul(smoothstep(0.95, 0.985, ny)).mul(clump.mul(0.7).oneMinus()).mul(smoothstep(4, 14, river.sub(bed.mul(1.3)))).toVar();
  // Packed: the fields' colour times their share of the ground (terraces, then the floor's over them), and the terraces' staircase, m.
  const fields = Fn(() => {
    const packed: N = vec4(0).toVar();
    If(terraced.greaterThan(0.004), () => {
      // Steps following the contours, each level its own crop, grassy risers between.
      const riser = smoothstep(0.62, 0.74, within).mul(seen);
      // (`hash` reads its seed as an unsigned integer: a negative one is 0, and every field below
      // the swing's own level would carry the same crop. Hence the offsets here and on the floor.)
      const plot = hash(floor(level).mul(13).add(floor(T2.g.mul(6).add(stands.g.mul(2.5))).mul(5)).add(8000));
      const bank = smoothstep(0.8, 0.9, inRun).mul(seenRun);
      const strip = hash(floor(run).mul(17).add(floor(stands.g.mul(5)).mul(7)).add(12000));
      // One dice a field, from what can be told apart at its distance: the step, the run, the holding.
      const crop = fieldColor(mix(mix(stands.g, strip, seenRun), plot, seen), T2.a);
      // Hedges and lines of trees between one holding and the next (the gaps between the cells).
      const hedge = smoothstep(0.3, 0.1, stands.b).mul(0.5);
      const terraceColor: N = mix(crop, mix(color(0x34451f), color(0x5a5a36), T2.b), max(max(riser.mul(0.85), bank.mul(0.7)), hedge));
      const stairs: N = within.sub(smoothstep(0.62, 0.74, within)).mul(TERRACE_STEP).mul(seen)
        .add(inRun.sub(smoothstep(0.8, 0.9, inRun)).mul(BANK_STEP * 0.25).mul(seenRun).mul(seen.oneMinus()));
      packed.assign(vec4(terraceColor, stairs).mul(terraced));
    });
    If(onFloor.greaterThan(0.004), () => {
      const row: N = floor(lots.y).add(4096);
      const uvField: N = flowing ? vec2(lots.x.mul(hash(row).mul(0.5).add(0.75)).add(hash(row.add(7919)).mul(9)), lots.y) : lots;
      const cell: N = floor(uvField);
      const inCell: N = fract(uvField);
      const toEdge = min(min(inCell.x, inCell.x.oneMinus()).mul(34), min(inCell.y, inCell.y.oneMinus()).mul(21));
      const floorColor: N = mix(fieldColor(hash(cell.x.mul(57).add(cell.y.mul(131)).add(400000)), T2.a), color(0x34451f), smoothstep(1.7, 0.6, toEdge).mul(lotsSeen).mul(0.6));
      packed.assign(vec4(mix(packed.xyz, floorColor, onFloor), packed.w));
    });
    return packed;
  })().toVar() as N;

  let base: N = mix(forestColor, openColor, open).mul(terraced.oneMinus()).mul(onFloor.oneMinus()).add(fields.xyz);
  base = mix(base, rockColor, rock);
  if (flowing && hillMap) {
    // Beaten earth round the houses; paths; tracks of red earth, lost in places under the trees they pass.
    const shown = wood.mul(terraced.max(onFloor).oneMinus()).mul(smoothstep(0.3, 0.7, crowns.r)).mul(0.65).oneMinus();
    base = mix(base, mix(color(0x9a8a68), color(0x857556), T2.b), yard.mul(0.85));
    base = mix(base, color(0xa58a62), path.mul(shown));
    base = mix(base, mix(color(0x9d6239), color(0xb98852), T2.b), track.mul(shown));
  }
  // The lie of the land as light: hollows and gullies see less of the sky, crests more.
  base = base.mul(proud.mul(0.12).sub(hollow.mul(0.2)).add(1));
  // Only the bands that hold the rivers pay for them (the near ground and the far range never show one).
  let river_ = NO_RIVER;
  if (air) {
    const flowingRiver = riverSurface(noise, air, flow, river, bed, land.w, base, T2, crowns);
    base = flowingRiver.color;
    river_ = flowingRiver;
  }
  const forest = float(1).sub(terraced.max(onFloor)).mul(open.oneMinus()).mul(rock.oneMinus()).mul(river_.mask.oneMinus()).mul(track.max(yard).oneMinus());

  // Relief finer than the mesh: crowns standing proud, bushes, the staircase of the terraces, rock beds.
  // Single crowns carry the relief; whole stands only a little, or they light up as big ovals.
  const canopyRelief = crowns.r.mul(close ? 4.5 : 6).add(stands.r.mul(2.5)).add(T1.b.mul(9));
  const scrubRelief = bushes.mul(crowns.r).mul(2).mul(open).mul(terraced.max(onFloor).oneMinus());
  const height = canopyRelief.mul(forest).add(scrubRelief).add(strata.b.mul(2.2).add(T2.a.mul(1.0)).mul(rock)).add(T2.b.mul(0.8)).sub(fields.w);
  return { color: base, height: height.sub(river_.cut), emit: river_.emit, T1, T2, rock };
}

/**
 * The river on its bed, laid out from the mesh's `aFlow`: the signed distance across the stream
 * (`c`), the distance along it (`s`), how far the side can be trusted, and how big the river is.
 * Everything is drawn out along the flow:
 * - a cool grey cobble bed whose banks swell and pinch in long bays, sand lying in lens-shaped
 *   sheets on its high ground, old dry channels as damp swales, grass and scrub on the bars that
 *   have stood longest (the islands of the broad reaches);
 * - one main thread and up to three anabranches that leave it and rejoin it round lens-shaped bars
 *   (each is the main thread's line plus an offset that is zero most of the way), so the river is
 *   braided across a broad bed and gathers into one channel where the bed narrows;
 * - water coloured by its depth: milky over the shallows, grey-turquoise, a dark deep thread
 *   leaning to one bank, pools and shallower riffles in turn down the stream; white water on the
 *   riffles and wherever the river fills a narrow bed;
 * - what the water mirrors: at the low angles it is seen from, mostly the hills up the valley,
 *   the sky only on steeper lines of sight and on broken water;
 * - the bank: a cut of bare earth, grass, a ragged line of riverside trees; a cart track on one
 *   bank of the main river; a footbridge over the side stream with its shadow on the bed.
 * Evaluated only on and beside the bed (a branch: the valley walls never pay for it), so every
 * fetch inside takes its gradients from outside the branch, and each pattern is filtered by the
 * mip it is fetched at (fine ones fade to their mean far off; every hard edge gets its width from
 * the pixel's own footprint). `T2` and `crowns` are the caller's world-space fetches (round
 * clumps: anything drawn in stream coordinates is stretched along the flow, which turned scrub and
 * foam into combs). Both river bands run the same code with the same fades, so the seam where
 * they overlap does not show.
 */
function riverSurface(noise: THREE.Texture, air: Air, flow: N, unsigned: N, bed: N, sunlit: N, under: N, T2: N, crowns: N) {
  const s: N = flow.y;
  const sure: N = flow.z;
  const size: N = flow.w;
  // Distance from the centre line: the signed one's size where the side is sure (it crosses zero
  // cleanly between two vertices), the plain one where the reaches meet and the sign flips (there
  // the signed one, interpolated across a flip, would dip to a false centre line).
  const side: N = flow.x.sign();
  const reach: N = mix(unsigned, flow.x.abs(), sure);
  const c: N = side.mul(reach);
  // How far downstream each moving pattern has been carried, as a share of its own tile (wrapped:
  // exact however long the page stays open). Made here, once, not inside the shader's builder.
  const carried = CURRENT.map((layer) => ({ ...layer, gone: air.drift(layer.speed / layer.along, 0).x as N }));
  // Packed so the branch can live in one Fn: (colour, river mask), (emitted light, cut), unused.
  const packed = Fn(() => {
    // Screen derivatives of the stream coordinates (uniform control flow, before the branch).
    // (Of the distance, which has no jump where the side flips.)
    const dcx: N = side.mul(dFdx(reach)).toVar();
    const dcy: N = side.mul(dFdy(reach)).toVar();
    const dsx = dFdx(s).toVar();
    const dsy = dFdy(s).toVar();
    // Metres per pixel across the stream and along it.
    const fw = dcx.abs().add(dcy.abs()).max(0.05).toVar();
    const fs = dsx.abs().add(dsy.abs()).toVar();
    const p = positionWorld;
    // ...and east to west, for the footbridge (which runs north to south).
    const fx = fwidth(p.x).toVar();

    const surface = vec3(under).toVar();
    const mask = float(0).toVar();
    const emit = vec3(0).toVar();
    const cut = float(0).toVar();

    // Nothing of the river reaches further out than ~1.5 bed widths plus the bank's trees and track.
    If(unsigned.lessThan(bed.mul(1.6).add(50)), () => {
      // Far away the fine patterns are smaller than a pixel: blend them to their mean.
      const far = smoothstep(0.35, 1.6, max(fw, fs.mul(0.5)));
      // A fetch at (s / ks, c / kc) with its gradients carried in from outside the branch.
      const fetch = (u: N, ks: number, v: N, kc: number): N =>
        texture(noise, vec2(u.div(ks), v.div(kc))).grad(vec2(dsx.div(ks), dcx.div(kc)), vec2(dsy.div(ks), dcy.div(kc)));
      const along = (scale: number, row: number): N =>
        texture(noise, vec2(s.div(scale), row)).grad(vec2(dsx.div(scale), 0), vec2(dsy.div(scale), 0)).toVar();
      // The channels' lines, -1..1: one smooth octave along the stream each (random levels a
      // wavelength apart, eased from one to the next; two integer hashes, no texels). (The noise
      // texture's rows are fractal: their fine octaves, scaled up to the width of a broad bed, threw
      // every channel tens of metres from side to side within tens of metres: saw teeth.)
      const line = (wavelength: number, seed: number): N => {
        // (Kept positive: `hash` reads its seed as an unsigned integer.)
        const u = s.div(wavelength).add(4096.5);
        const i = floor(u).add(seed * 8192);
        const f = fract(u);
        return mix(hash(i), hash(i.add(1)), f.mul(f).mul(f.mul(-2).add(3))).mul(2).sub(1);
      };
      // Exactly 0 while the line is near its middle: an anabranch then runs in the main thread.
      const split = (n: N, dead: number): N => n.sign().mul(n.abs().sub(dead).max(0)).mul(1 / (1 - dead));
      // Smooth minimum: where two channels meet, their edges round into each other.
      const join = (a: N, b: N): N => {
        const h = float(8).sub(a.sub(b).abs()).max(0).div(8);
        return min(a, b).sub(h.mul(h).mul(2));
      };
      // Each fetch feeds several quantities from its four channels (4, 8, 16 and 48 cells a tile).
      const slow = along(2600, 0.11);
      const long = along(4000, 0.71);
      const banks = along(2500, 0.23);
      const drift = along(3200, 0.37);

      // Banks: bays about 600 m long on one side and 300 m on the other, ragged by a few metres.
      // (Noise that also varied across the stream, at an amplitude larger than its own size, sawed
      // the banks into teeth.)
      const bays = mix(banks.r.add(banks.g).mul(0.5), mix(banks.r, banks.g, step(0, c)), sure);
      const edge = bed.mul(long.r.mul(0.3).add(0.85)).add(bays.sub(0.5).mul(bed.mul(0.4).add(8))).add(slow.a.sub(0.5).mul(8)).toVar();
      // `unsigned` never dips where the interpolated signed distance flips sign between two vertices.
      const out = max(c.abs(), unsigned).sub(edge).toVar();
      const exists = smoothstep(0.5, 5, bed);
      const soften = fw.mul(1.5).add(fs.mul(0.08)).add(2);
      const gravel = smoothstep(soften, soften.negate(), out).mul(exists).toVar();

      // The main thread: 26-58 m wide on a broad bed, most of the bed where that is narrow; the
      // side stream well under half of that.
      const w1 = min(edge.mul(0.78), drift.g.mul(16).add(13).add(edge.mul(0.05)).mul(mix(0.42, 1, size))).max(1).toVar();
      // What is left of the bed for the channels to wander over (none where the reaches meet).
      const room = edge.sub(w1).sub(3).max(0).mul(sure).toVar();
      const inside = (o: N, w: N): N => {
        const limit = edge.sub(w).sub(2).max(0);
        return o.clamp(limit.negate(), limit);
      };
      const o1 = line(600, 1).mul(room).mul(0.8).toVar();
      // Anabranches: one that leaves the main thread for hundreds of metres, a short one close by,
      // and one that leaves the first in its turn.
      const w2 = w1.mul(banks.b.mul(0.3).add(0.42));
      const o2 = inside(o1.add(split(line(430, 2), 0.15).mul(room)), w2).toVar();
      const w3 = w1.mul(drift.b.mul(0.25).add(0.26));
      const o3 = inside(o1.add(split(line(250, 3), 0.2).mul(room).mul(0.6)), w3);
      const w4 = w1.mul(slow.g.mul(0.25).add(0.28));
      const o4 = inside(o2.add(split(line(340, 4), 0.15).mul(room).mul(0.8)), w4);
      // Distance to the water's edge (< 0 in the water).
      const e1 = c.sub(o1).abs().sub(w1);
      const e2 = c.sub(o2).abs().sub(w2);
      const e3 = c.sub(o3).abs().sub(w3);
      const e4 = c.sub(o4).abs().sub(w4);
      const toWater = join(join(e1, e2), join(e3, e4)).toVar();
      // Edges as wide as the pixel's footprint: across the stream, plus how far a channel moves
      // sideways within the footprint's length (the wider the bed, the more its channels swing).
      const aa = fw.add(fs.mul(room.mul(0.0022).min(0.5))).add(0.3).toVar();
      const water = smoothstep(aa, aa.negate(), toWater).mul(exists).mul(smoothstep(1, -3, out)).toVar();
      // Depth, m: deeper from the edge in, in the pools, and toward one bank of the main thread.
      const pool = smoothstep(0.3, 0.7, slow.b).toVar();
      const lean = c.sub(o1).div(w1).clamp(-1, 1).mul(drift.a.sub(0.5)).mul(1.2).mul(sure).add(1);
      const depth = toWater.negate().max(0).mul(0.11).mul(pool.mul(1.2).add(0.4)).mul(lean).toVar();

      // The bed: cool grey cobbles, mottled, with paler sand in lens-shaped sheets on the high
      // ground between the channels. (One fetch whose tile is wider than any bed, so no patch
      // repeats across it: lenses of about 475 x 130 m, 240 x 66, 120 x 33 and 40 x 11 m in its
      // four channels; and a finer, rounder grain.)
      const patch = fetch(s, 1900, c, 530).toVar();
      const grain = fetch(s, 90, c.add(17.3), 45).toVar();
      const high = toWater.div(edge.mul(0.3).add(8)).clamp(0, 1);
      const lensEdge = mix(0.03, 0.12, far);
      const sand = smoothstep(float(0.64).sub(lensEdge), float(0.64).add(lensEdge), patch.g.mul(0.75).add(high.mul(0.25))).mul(smoothstep(1, 6, toWater));
      let stones: N = mix(color(0x5c5e56), color(0x80817a), smoothstep(0.35, 0.65, patch.b));
      stones = stones.mul(grain.g.sub(0.5).mul(0.24).add(patch.a.sub(0.5).mul(0.14)).add(1));
      let bedColor: N = mix(stones, mix(color(0x928e7c), color(0xa8a38f), patch.r), sand.mul(0.85));
      // Old channels, dry now: winding swales of damp silt.
      const dry = (wavelength: number, seed: number, reach: number): N =>
        c.sub(inside(o1.add(split(line(wavelength, seed), 0.2).mul(room).mul(reach)), float(4))).abs().sub(edge.mul(0.025).add(2.5));
      const swale = smoothstep(aa.add(2), aa.negate(), min(dry(520, 5, 1.2), dry(760, 6, -1.4))).mul(smoothstep(2, 9, toWater));
      bedColor = mix(bedColor, color(0x55544c), swale.mul(0.6));
      // Bars that have stood for years, far from the water on a broad bed: dry grass, then bushes
      // in round clumps (the canopy texture's crowns).
      const stable = smoothstep(0.5, 0.6, patch.r.mul(0.5).add(patch.g.mul(0.3)).add(long.b.mul(0.2)));
      const grown = stable.mul(smoothstep(10, 26, toWater)).mul(smoothstep(45, 90, edge)).toVar();
      const shrub = smoothstep(0.3, 0.62, crowns.r.mul(0.7).add(T2.b.mul(0.3))).toVar();
      bedColor = mix(bedColor, mix(color(0x6f7242), mix(color(0x2d3d1a), color(0x45592a), crowns.g), shrub), grown.mul(0.92)).toVar();
      // Wet, dark cobbles in a band of a few metres at each channel's margin.
      const wet = smoothstep(3.5, 0.3, toWater).mul(grown.oneMinus());
      const gravelColor = bedColor.mul(mix(1, 0.68, wet));

      // The bank: cobbles, a cut of bare earth where the floods bite, grass, then a ragged line of
      // riverside trees before the fields or the woods. Starts under the cobbles' soft edge, so
      // nothing darker shows through between the two.
      const bank = smoothstep(-9, -3, out).mul(smoothstep(42, 26, out)).mul(exists).toVar();
      const scarp = smoothstep(-1, 1.5, out).mul(smoothstep(5.5, 3, out));
      const trees = smoothstep(0.4, 0.55, patch.b.mul(0.4).add(T2.r.mul(0.35)).add(patch.a.mul(0.25)))
        .mul(smoothstep(4, 10, out))
        .mul(smoothstep(40, 28, out))
        .toVar();
      let bankColor: N = mix(mix(color(0x84836e), color(0x66703c), smoothstep(-2, 6, out)), color(0x7a7448), patch.a.mul(0.4));
      bankColor = mix(bankColor, color(0x6b5a40), scarp.mul(0.7));
      bankColor = mix(bankColor, mix(color(0x1e2c13), color(0x3d5421), crowns.r).mul(mix(0.5, 1, smoothstep(0.05, 0.5, crowns.b))), trees);
      // A cart track of pale earth along one bank of the main river, behind the trees. It fades
      // out before it is thinner than a pixel.
      const lane = out.sub(banks.b.sub(0.5).mul(14).add(31)).abs();
      const aaT = fw.mul(0.75).add(fs.mul(0.05)).add(0.25);
      const track = smoothstep(aaT.add(2.1), aaT.negate().add(2.1), lane).mul(smoothstep(4.6, 1.9, aaT)).mul(step(0, c)).mul(sure).mul(smoothstep(0.75, 0.95, size));

      // Water. Seen through: milky over the shallows, grey-turquoise, dark in the deep thread.
      const deep = depth.mul(-1.3).exp().oneMinus();
      const body = mix(mix(color(0x86a89d), color(0x4d8078), smoothstep(0, 0.6, deep)), color(0x244a45), smoothstep(0.45, 1, deep));
      const through = mix(bedColor.mul(0.62), body, depth.mul(-6).exp().oneMinus());
      // Broken water: on the riffles between the pools, and wherever the river fills a narrow bed.
      // Standing waves stay where they are: a still pattern, with a little running through it.
      const [ripple, swell, streak] = carried.map((layer) => fetch(s.sub(layer.gone.mul(layer.along)), layer.along, c.add(layer.row), layer.across)) as [N, N, N];
      // The current as it is seen from the hill, where the ripples are far under a pixel: long
      // patches of ruffled water that mirror pale sky and glassy slicks that mirror the dark hills,
      // carried downstream. Two layers at different speeds, so the pattern changes as it goes
      // instead of sliding along like a decal.
      const run = swell.g.mul(0.6).add(streak.b.mul(0.4)).toVar();
      const glint = smoothstep(0.53, 0.7, run).toVar();
      const slick = smoothstep(0.47, 0.3, run).toVar();
      const energy = smoothstep(64, 40, edge).mul(mix(0.45, 0.65, size)).add(pool.oneMinus().mul(0.3)).clamp(0, 1).toVar();
      const churn = grain.g.mul(0.3).add(grain.b.mul(0.3)).add(ripple.a.mul(0.4));
      // (Far off the pattern is smaller than a pixel and fetches as its mean, under the threshold:
      // its share of white water is put back, so rapids stay pale at any distance.)
      const broken = mix(smoothstep(0.48, 0.7, churn), 0.3, smoothstep(1.5, 5, fw.add(fs.mul(0.3))));
      const foam = energy.mul(broken).mul(smoothstep(0.03, 0.3, depth)).mul(0.7);
      // Mirrored: seen from the hill the water throws back the hills up the valley (dark, hazy);
      // the sky only where the line of sight is steep, or the surface broken.
      const tilt = vec2(ripple.r, ripple.g).sub(0.5).mul(far.oneMinus().mul(0.14)).mul(energy.add(0.5));
      const normal = vec3(tilt.x, 1, tilt.y).normalize();
      const view = cameraPosition.sub(p).normalize();
      const fresnel = float(1).sub(max(dot(normal, view), 0)).pow(5).mul(0.98).add(0.02);
      const r = reflect(view.negate(), normal);
      const rough = energy.mul(0.22);
      const skyShare = smoothstep(float(0.3).sub(rough), rough.mul(0.3).add(0.6), r.y);
      const mirrored = mix(color(0x4a5c55), mix(color(0xa9bccd), color(0x7aa0cf), smoothstep(0.6, 0.95, r.y)), skyShare);
      const reflected = mix(mirrored, color(0xd3e2ea), glint.mul(0.75)).mul(slick.mul(0.55).oneMinus()).mul(1.3);
      const surfaceWater = mix(through.mul(slick.mul(0.3).oneMinus()), color(0xb4d0ce), glint.mul(0.4));
      const waterColor = mix(surfaceWater.mul(fresnel.oneMinus()), color(0xdfe6e2), foam);

      // The footbridge over the side stream: a straight deck from bank to bank, and its shadow lying
      // on the bed east of it (the sun stands in the west), which is what lifts it off the water.
      // Gone before it is thinner than a pixel.
      const span = p.x.sub(BRIDGE_X);
      const aaB = fx.mul(0.75).add(0.15);
      const seen = smoothstep(BRIDGE_HALF + 2, BRIDGE_HALF, p.z.negate().sub(BRIDGE_AHEAD).abs()).mul(smoothstep(3.4, 1.2, aaB));
      const deck = smoothstep(aaB.add(1.3), aaB.negate().add(1.3), span.abs()).mul(seen);
      const shadow = smoothstep(aaB.add(1.6), aaB.negate().add(1.6), span.sub(17).abs()).mul(seen).mul(sunlit);

      emit.assign(reflected.mul(fresnel).mul(foam.oneMinus()).mul(water).mul(deck.oneMinus()));
      // The water lies a little below the cobbles, the thread lowest; trees and bushes stand proud.
      cut.assign(
        water
          .mul(depth.min(1).mul(0.6).add(0.4))
          .mul(far.oneMinus())
          .sub(trees.mul(bank).mul(crowns.r.mul(4).add(1)))
          .sub(grown.mul(shrub).mul(gravel).mul(water.oneMinus()).mul(crowns.r.mul(2))),
      );
      let land: N = mix(under, bankColor, bank.mul(0.92));
      land = mix(land, color(0xa8926c), track.mul(0.85));
      land = mix(land, gravelColor, gravel);
      land = mix(land, waterColor, water);
      land = mix(land.mul(shadow.mul(0.5).oneMinus()), color(0x8f8b80), deck);
      surface.assign(land);
      mask.assign(float(1).sub(gravel.oneMinus().mul(bank.oneMinus())));
    });
    return mat4(vec4(surface, mask), vec4(emit, cut), vec4(0), vec4(0));
  })().toVar() as N;
  const a: N = packed.element(int(0));
  const b: N = packed.element(int(1));
  return { color: a.xyz, mask: a.w, emit: b.xyz, cut: b.w };
}

/** Light from the sky on ground facing straight up, and from the land around on ground facing down. */
export const SKY_LIGHT = vec3(0.19, 0.31, 0.58);
export const GROUND_LIGHT = vec3(0.09, 0.1, 0.055);

/**
 * The far land is matt: the sun on it through a plain diffuse term, the sky's light added by hand
 * (a two-colour hemisphere). No mirror-like term at all, so a low sun ahead never glitters on the
 * bumps of the canopy, and it costs far less per pixel than the full physical model and its
 * environment-map lookups on the largest surface on screen.
 */
export function createLandMaterial({ relief: withRelief, snow: withSnow }: Pick<Band, 'relief' | 'snow'>, noise: THREE.Texture, air: Air, hillMap: THREE.Texture | null = null): THREE.MeshLambertNodeMaterial {
  const material = new THREE.MeshLambertNodeMaterial();
  const p = positionWorld;
  const range = vec2(p.x, p.z).length();
  // (The snow bands carry no river.)
  const surface = landSurface(noise, !withRelief, withSnow ? null : air, hillMap);

  // The far hills (beyond ~11 km, the ridges at the foot of the range) are plain and soft: no
  // terraces, crowns or small relief, just a muted wooded tone with the large patches of the land.
  const plain = smoothstep(7000, 11000, range).toVar();
  const lowRelief = surface.height.mul(withRelief ? max(range.div(2600), 1) : 1).mul(plain.mul(0.75).oneMinus());
  // The high faces: flutes and ribs drawn down the fall line (one evaluation, shared below).
  const faces: Faces | undefined = withSnow ? highFaces(noise) : undefined;
  let bumped: N = bumpNormal(faces ? lowRelief.mul(faces.low).add(faces.height) : lowRelief);
  // Bare rock is lit more as the wall it is than rib by rib: raked by the low sun, the ribs of the
  // mesh drew bright streaks down every bare wall (under snow the same ribs are its flutes).
  if (faces) bumped = (mix(bumped, faces.around.transformDirection(cameraViewMatrix), faces.bare.mul(0.55)) as N).normalize();
  // Kept in variables: each is read by more than one slot, and would otherwise be built twice.
  bumped = bumped.toVar();
  material.normalNode = bumped;
  const upWorld = bumped.transformDirection(cameraWorldMatrix).y.toVar();

  const base = Fn(() => {
    const y = p.y;
    // The same fetches as the surface's T1.g and T2.a: reused, not sampled again.
    const patch = surface.T1.g;
    const fine = surface.T2.a;
    // Above the forest: dull alpine scrub and grass, then bare rock.
    const scrub = mix(color(0x6f6a48), color(0x86785a), patch);
    const treeline = float(1750).add(patch.mul(500));
    let base: N = mix(surface.color, scrub, smoothstep(treeline.sub(200), treeline.add(200), y));
    base = mix(base, mix(color(0x4a5c42), color(0x66644a), patch), plain.mul(0.85));
    if (!faces) {
      // High rock: dark gneiss in bands, paler where weathered.
      const rock = mix(mix(color(0x5e5852), color(0x3c3836), fine), color(0x7a7066), texture(noise, vec2(p.x.add(p.z).div(700), y.div(45))).b.mul(0.45));
      return mix(base, rock, smoothstep(2000, 2500, y));
    }
    // On the massif the forest gives way to scree and rock lower down (no scrub dome under the snow).
    const onMassif = smoothstep(11800, 13000, p.z.negate());
    const massifFoot = mix(1900, 1100, onMassif);
    // Crags in the woods at its foot are the range's own cold stone, not the hills' warm one.
    base = mix(base, mix(color(0x4a5a70), color(0x2c3644), fine), surface.rock.mul(onMassif).mul(smoothstep(350, 700, y)));
    return mix(base, rangeColor(faces, noise, upWorld), smoothstep(massifFoot.sub(400), massifFoot, y));
  })();
  // The hills' own long shadows: the sun reaches only the lit ground; the sky's light reaches all.
  const baseColor: N = base.toVar();
  const sunlit = attribute('aLand', 'vec4').w;
  const skyward = upWorld.mul(0.5).add(0.5);
  let sky: N = mix(GROUND_LIGHT, SKY_LIGHT, skyward);
  if (faces) {
    // Snow and ice give back much of the blue sky: the shadowed faces go clearly blue, not grey.
    sky = sky.mul(mix(1, 1.4, smoothstep(0.55, 0.85, baseColor.b)));
  }
  material.colorNode = baseColor.mul(sunlit);
  material.emissiveNode = baseColor.mul(sky).add(surface.emit);
  return material;
}

interface Faces {
  /** Relief of the flutes and ribs, m (band-limited to what the pixel can hold). */
  height: N;
  /** Ridged value of the two coarse octaves, 0..1 (1 on a rib crest), faded to its mean far away. */
  rib: N;
  /** Weight left for the forest/field relief underneath (1 low down, 0 on the high faces). */
  low: N;
  /** The fall-line coordinates: across (xz, m). */
  q: N;
  /** Height along the tilted rock strata, m (the bedding the ledges follow). */
  bed: N;
  /** 0..1 on the flat of a held ledge of the coarse set: snow lies there even on steep walls. */
  shelf: N;
  /** 0..1 where the rock shows through the snow: patches along the beds, most on the steepest walls. */
  bare: N;
  /** How far the ground faces the sky, over 100-150 m: the blurred normal's y (1 level, 0.5 a 60 degree wall). */
  lie: N;
  /** The ground's normal over 100-150 m, in world space (the blurred normal). */
  around: N;
  /** Kept for the colour: a noise fetch over kilometres (6.4 km a tile), and the two noises laid along the beds (-1..1; 900 x 170 m, 330 x 70 m). */
  large: N;
  band: N;
  bit: N;
}

/** Height (m) at which every fall line is slid to share its noise coordinate. */
const FACE_PIVOT = 3000;
/** Wavelengths of the flute octaves across the slope, m, and how much longer they run down it. */
const FLUTES = [
  { lambda: 340, amp: 42, seed: 0 },
  { lambda: 130, amp: 17, seed: 7.3 },
  { lambda: 52, amp: 7, seed: 13.1 },
  // (A 21 m octave stood here: under a third of a pixel's worth of relief even at 3840 px; its
  // noise evaluation now pays for the couloirs' wander in `faceNoise`.)
] as const;
const STRETCH = 3.5;
/** Bedding of the high faces: periods (m) of the two ledge sets and their weights. */
const LEDGES = [
  { period: 150, phase: 0, weight: 0.45, channel: 'r' },
  { period: 57, phase: 0.37, weight: 0.2, channel: 'g' },
] as const;

/**
 * Flutes, ribs and couloirs of the high faces, drawn down the fall line as Himalayan faces are
 * (as in the author's other game). Each point is slid along its own fall line to a common
 * height, so every point on one fall line shares a noise coordinate across the slope; the noise is
 * stretched along height. Smooth gradient noise (no texels to magnify, no 8-bit steps), each octave
 * faded to its mean before it is 5 pixels wide, so nothing combs, shimmers or speckles at 3840 px.
 * Only evaluated above the forest (a branch: the low hills of the far bands never pay for it).
 */
function highFaces(noise: THREE.Texture): Faces {
  const p = positionWorld;
  // The ground normal blurred over ~100-150 m (x, z, y; see `blurNormals`), leaning a little
  // toward the eye (+z, where the faces in view fall) so the frame turns gently over the ridges.
  const n = attribute('aFlow', 'vec4').xyz;
  const flat = vec2(n.x, n.y.add(0.2));
  const lean = flat.length().max(0.15);
  // Downhill unit vector (the normal leans downhill) and run per unit of rise along the fall line.
  const runPerRise = n.z.div(lean).min(1.6);
  const q = p.xz.add(flat.div(lean).mul(p.y.sub(FACE_PIVOT)).mul(runPerRise)).toVar();
  // Metres per pixel across the slope; derivatives taken outside the branch.
  const footprint = fwidth(q.x).add(fwidth(q.y)).mul(0.7).add(fwidth(p.y).mul(0.3)).toVar();
  // The faces start lower on the massif itself than on the far hills to the sides.
  const start = mix(1450, 1000, smoothstep(11800, 13000, p.z.negate())).toVar();
  const reach = smoothstep(start, start.add(350), p.y).toVar();
  const both = faceNoise(q, footprint, reach, start).toVar();
  // Ledges: the rock is bedded in tilted strata (dipping east, warped over kilometres), and each bed
  // ends in a gentler ledge over a steeper riser, so snow lies in broken bands across the walls.
  // Analytic and smooth (a stair in the bump), each set faded before its riser is 3 pixels tall.
  const tilted = p.y.add(p.x.mul(0.21)).sub(p.z.mul(0.06)).add(sin(p.x.div(1900).add(p.z.div(2700))).mul(70));
  // Uneven bedding: thick and thin beds (the warp stays monotonic, slope under 1).
  // The beds bend into the couloirs and wander: unbent they stack into parallel stripes.
  const folded = texture(noise, vec2(q.x.div(620), p.y.div(900))).a.sub(0.5).mul(190).add(both.y.sub(0.5).mul(210));
  const bed = tilted.add(sin(tilted.div(260)).mul(95)).add(sin(tilted.div(97).add(p.x.div(2300))).mul(22)).add(folded).toVar();
  const bedWidth = fwidth(bed).toVar();
  // Ledges come and go along each bed (broken by the couloirs and by rockfall), not ruled lines.
  const breaks = texture(noise, vec2(q.x.div(1300), bed.div(520))).toVar();
  let ledges: N = float(0);
  let shelf: N = float(0);
  for (const [k, l] of LEDGES.entries()) {
    const f = fract(bed.div(l.period).add(l.phase));
    const held = smoothstep(0.52, 0.8, breaks[l.channel]).mul(smoothstep(0.22, 0.1, bedWidth.div(l.period)));
    ledges = ledges.add(smoothstep(0.25, 0.95, f).sub(f).mul(l.period * 0.22 * l.weight).mul(held));
    if (k === 0) shelf = smoothstep(0.36, 0.16, f).mul(smoothstep(0.52, 0.76, breaks[l.channel])).mul(held);
  }
  // On the steep faces only (gentle slopes would turn into terraces).
  const steep = smoothstep(0.93, 0.72, n.z);
  // Where the rock shows through the snow: in bands drawn out along the beds (about 900 x 170 m,
  // broken up at 330 x 70 m; smooth gradient noise: the noise texture's value noise, cut at a
  // level, came out in square-cornered blocks along its own grid), more of it the steeper the
  // ground, judged over 100-150 m and not from the flutes (most of even the steepest wall keeps
  // its snow: bare, its ribs read as streaks of paint, under snow as flutes) nor from the mesh's
  // own normal (it turns from one triangle to the next); less of it high up, where rime sticks
  // to anything, and none on the ledges.
  const large = texture(noise, p.xz.div(6400)).toVar();
  const band = mx_noise_float(vec2(q.x.div(900).add(large.g.mul(3)), bed.div(170))).toVar();
  const bit = mx_noise_float(vec2(q.x.div(330).add(7.3), bed.div(70))).mul(smoothstep(0.5, 0.25, footprint.div(70))).toVar();
  const lie = n.z;
  const exposed = band.mul(0.36).add(bit.mul(0.12)).add(large.r.mul(0.2)).add(0.4)
    .add(float(0.45).sub(lie).mul(0.35))
    .add(both.y.sub(0.5).mul(0.08))
    .sub(smoothstep(2700, 4300, p.y).mul(0.14))
    .sub(shelf.mul(steep).mul(0.12));
  const bare = smoothstep(0.585, 0.655, exposed).toVar();
  // Bare rock is bedded, not fluted: on it the beds carry the relief (flutes there read as runs of wax).
  const fluted = bare.mul(-0.7).add(1);
  return { height: both.x.mul(fluted).add(ledges.mul(reach).mul(steep)), rib: both.y, low: reach.oneMinus(), q, bed, shelf: shelf.mul(steep), bare, lie, around: vec3(n.x, n.z, n.y), large, band, bit };
}

/** Ridged noise, squared: knife-sharp ribs, rounded couloirs. Mean of r^2 is about 0.5. */
const MEAN = 0.5;

/** The flute octaves' relief (m) and coarse rib value, as vec2; see `highFaces`. */
const faceNoise = Fn(([q, footprint, reach, start]: [N, N, N, N]) => {
  const p = positionWorld;
  const height = float(0).toVar();
  const rib = float(MEAN).toVar();
  If(p.y.greaterThan(start), () => {
    let h: N = float(0);
    let r2: N = float(0);
    // The couloirs wander, branch and join down the face instead of running as parallel streaks.
    const wx = q.x.add(mx_noise_float(vec3(q.x.div(1100), q.y.div(1100), p.y.div(800))).mul(280));
    for (const [k, o] of FLUTES.entries()) {
      const c = vec3(wx.div(o.lambda).add(o.seed), q.y.div(o.lambda).sub(o.seed * 0.7), p.y.div(o.lambda * STRETCH));
      const r = mx_noise_float(c).abs().oneMinus();
      const seen = smoothstep(0.42, 0.2, footprint.div(o.lambda));
      const v = mix(float(MEAN), r.mul(r), seen);
      h = h.add(v.sub(MEAN).mul(o.amp));
      if (k < 2) r2 = r2.add(v.mul(k === 0 ? 0.65 : 0.35));
    }
    height.assign(h.mul(reach));
    rib.assign(mix(float(MEAN), r2, reach));
  });
  return vec2(height, rib);
});

/**
 * Colour of the high range: snow and cool grey-blue rock, nothing else (no brown texture
 * on the middle of the mountain). The low sun is orange, so rock that is
 * to read grey under it has to be blue-grey itself. Snow lies on everything that can hold it and
 * is plastered on much that cannot; the rock shows through in broken bands that follow the tilted
 * beds, most on the steepest walls (judged over 100-150 m of ground, not from the flutes: snow
 * that came and went with every flute wall striped the faces down the fall line, like runs of
 * paint). The flutes still model the snow, and their steep sides are scoured to blue-grey ice.
 * A ragged snow line, lower down the gullies and higher on the sunny faces; glacier ice in the bowls.
 */
function rangeColor(faces: Faces, noise: THREE.Texture, upWorld: N): N {
  const p = positionWorld;
  const y = p.y;
  const ny = normalWorldGeometry.y;
  const { large, band, bit } = faces;
  // Rock: strata across the faces (fading out before they are 3 pixels apart), in thicker beds of
  // paler and darker stone, so the walls read in tilted bands.
  const layers = faces.bed.div(30).add(large.b.mul(5));
  const strata = layers.sin().mul(smoothstep(0.5, 0.2, fwidth(layers).div(6.28)));
  const beds = faces.bed.div(140).add(large.g.mul(4)).sin();
  let rock: N = mix(color(0x222c3a), color(0x4c5e78), smoothstep(0.2, 0.85, large.r.mul(0.45).add(bit.mul(0.14)).add(beds.mul(0.16)).add(0.275)));
  rock = rock.mul(strata.mul(0.08).add(1));
  // Scree fans: paler broken rock spilling out of the couloirs toward the foot (only where the slope
  // can hold scree; the walls stay bare).
  rock = mix(rock, color(0x5a6e8c), faces.rib.oneMinus().mul(smoothstep(2100, 1300, y)).mul(smoothstep(0.62, 0.8, ny)).mul(0.6));
  // Low down the walls stand in the haze and under the cloud: darker.
  rock = rock.mul(mix(0.7, 1, smoothstep(1300, 2400, y)));
  // Snow line: about 1,800 m above the swing (3,850 m a.s.l.), higher on the faces turned to the
  // sun, lower down some gullies (tongues, long along the fall line), ragged along the beds.
  const sunward = vec2(normalWorldGeometry.x, normalWorldGeometry.z).dot(vec2(sunDirection.x, sunDirection.z));
  const tongue = smoothstep(0.5, 0.8, texture(noise, vec2(faces.q.x.div(2400), y.div(3000))).b);
  const line = float(1800).add(large.g.sub(0.5).mul(520)).add(sunward.mul(260)).sub(tongue.mul(380));
  const ragged = y.sub(faces.rib.sub(0.5).mul(180)).sub(band.mul(170));
  const highUp = smoothstep(line.sub(110), line.add(200), ragged);
  const bare = faces.bare;
  // Snow: warm white; grey-blue glacier ice in the gentler bowls, dirtier along the ribs' medial
  // streaks; hard blue-grey ice where it is too steep for snow to build (the flute walls, the walls).
  const bowl = smoothstep(0.72, 0.86, ny).mul(smoothstep(1800, 2200, y)).mul(smoothstep(3800, 3200, y));
  let snow: N = mix(color(0xf4eee4), color(0xb5c4d1), bowl.mul(0.55));
  snow = mix(snow, color(0x9a9da2), bowl.mul(smoothstep(0.62, 0.8, faces.rib)).mul(0.35));
  const scoured = smoothstep(0.52, 0.3, upWorld.mul(0.6).add(faces.lie.mul(0.4)).add(large.a.sub(0.5).mul(0.1)));
  snow = mix(snow, color(0xaebdcc), scoured.mul(0.6));
  // Ledges keep their snow some way below the snow line, so the lower walls are banded too.
  const ledgeSnow = faces.shelf.mul(smoothstep(line.sub(650), line.sub(250), ragged)).mul(smoothstep(0.35, 0.7, faces.rib)).mul(0.6);
  return mix(rock, snow, highUp.mul(bare.oneMinus()).max(ledgeSnow));
}
