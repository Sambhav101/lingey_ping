/**
 * Long dark hair: guide strands simulated on the CPU (hairSim.ts), drawn on the GPU from them in two
 * layers. The mass is made of locks (hairRoots.ts `layoutLocks`): ribbons a centimetre or two
 * across, each holding many strands drawn into it as fine stripes of their own tone and highlight
 * (faded to their mean before they get finer than a few pixels, so nothing combs or shimmers),
 * lying on the scalp at the root and turning toward the viewer where they hang, each cut to its
 * own length and tapering to a soft point. Over them run loose single strands and flyaways
 * (`layoutStrands`), about half a pixel wide at the least. Both follow their guide through a
 * B-spline, wave a little and flutter with the air.
 *
 * The lighting is the hair's own (HairLightingModel), all from the shadowed sun: light across the
 * strands (Kajiya-Kay) wrapped round the mass; two highlights on tilted tangents that follow the
 * strands, a pale narrow one off the surface and a broader warm one that has been through the
 * fibre; and warm light through thin locks and loose ends when the sun is behind them. The sky is
 * reflected along the strands too (each strand reflects a cone of directions, split between sky
 * and ground), so the shaded side keeps its form instead of going black.
 *
 * Guide positions for this frame and the last go to the GPU as two storage buffers, so motion
 * vectors (TRAA) see the true movement. Eyes view: the camera is inside the head, so anything in
 * front of the eyes is hidden except a few side locks that may blow past the cheeks.
 */
import * as THREE from 'three/webgpu';
import { PhysicalLightingModel } from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cameraViewMatrix,
  color,
  cos,
  cross,
  diffuseColor,
  dot,
  float,
  floor,
  fract,
  Fn,
  fwidth,
  hash,
  int,
  max,
  min,
  mix,
  modelWorldMatrix,
  normalize,
  normalView,
  positionPrevious,
  positionViewDirection,
  positionWorld,
  sin,
  smoothstep,
  sqrt,
  storage,
  transformNormalToView,
  uniform,
  uv,
  varyingProperty,
  vec3,
  vec4,
} from 'three/tsl';
import { skyRadiance, sunDirection } from '../world/sky';
import type { BuildContext, Frame } from '../core/types';
import { collidersFromFrames, createColliders } from './anchors';
import {
  createHairShapes,
  createHairSim,
  FACE_SPHERES_LOCAL,
  HAIR_GUIDES,
  hairShapes,
  type HairInput,
} from './hairSim';
import type { BoneFrame } from './skeleton';
import { layoutLocks, layoutStrands } from './hairRoots';
import { GRAVITY } from '../sim/swing';
import type { Sphere } from './anchors';
import type { N } from '../render/tsl';

export const HAIR_NAME = 'rider-hair';
export const HAIR_LOOSE_NAME = 'rider-hair-loose';
const TAU = Math.PI * 2;
/**
 * Strength of the hair's highlights: off the surface (R), through the fibre and back (TRT), light
 * through thin hair from behind (TT), and the sky reflected along the strands. R is about the
 * cuticle's own reflectance (keratin, n = 1.55: 4.6% head on). At round 6's 0.1, seen from above
 * with the sun low, where most strands on the crown and down the back lie square to the half
 * vector, the highlight covered the whole mass and the near-black hair read as silver-blonde.
 * At 0.04 the crown and the near locks still read pale tan from above (round 7; with R off they
 * did not, with TRT off they still did): each lock's strands share one direction, where a real
 * lock's spread the highlight over more angles at a lower peak, so it is kept under the cuticle's.
 */
export const HAIR_SHINE = { r: 0.03, trt: 0.012, tt: 0.05, sky: 0.06 } as const;
/** Sharpness of the surface highlight along the strand (half its peak about 4.5 degrees either side). */
export const HAIR_R_POWER = 220;
/** The sunlit ground in the sky light (world/light.ts), seen in the lower half of a strand's reflection. */
const GROUND = vec3(0.146, 0.126, 0.06);

/** The air and the clock at the head, this frame and the last. */
const hairWind = { air: uniform(0), airPrev: uniform(0), time: uniform(0), timePrev: uniform(0) };
/**
 * How far the free ends drift on the air, metres per m/s of air speed at the tip: a lock's end, a
 * loose strand's (flyaways three times as far), and the air speed beyond which it grows no more.
 */
export const HAIR_DRIFT = { lock: 0.0016, strand: 0.0035, cap: 7 } as const;

/** The hair's per-frame step takes the rider's bone frames, already solved for `frame.pose`. */
export interface Hair {
  update(frame: Frame, frames: readonly BoneFrame[]): void;
}

export interface HairShading {
  /** Strand direction, view space. */
  tangent: N;
  /** Tilt of this strand's highlights along it (per strand, zero mean). */
  shift: N;
  /** How much of the light reaches this hair (deep in the mass, under a neighbouring lock). */
  occlusion: N;
  /** How thin the hair is here, 0..1: light comes through thin hair from behind. */
  thin: N;
  /** Colour of light that has been through the fibre. */
  tint: N;
}

/** Hair lighting for the sun (shadowed): replaces the physical model's surface terms. */
class HairLightingModel extends PhysicalLightingModel {
  constructor(private readonly hair: HairShading) {
    super();
  }

  direct({ lightDirection, lightColor, reflectedLight }: N): void {
    const { tangent: T, shift, occlusion, thin, tint } = this.hair;
    const L: N = lightDirection;
    const V: N = positionViewDirection;
    // Light falls across a strand (Kajiya-Kay), wrapped round the mass so its far side goes dark.
    const tl: N = dot(T, L);
    const across: N = sqrt(float(1).sub(tl.mul(tl)).max(0));
    const wrap: N = dot(normalView, L).add(0.3).div(1.3).clamp(0, 1);
    reflectedLight.directDiffuse.addAssign(lightColor.mul(diffuseColor.rgb).mul(across.mul(wrap).mul(occlusion).mul(1 / Math.PI)));
    // Highlights on tangents tilted by the cuticle (Scheuermann's shifted Kajiya-Kay lobes).
    const H: N = normalize(L.add(V));
    const lobe = (tilt: N, power: number): N => {
      const th: N = dot(normalize(T.add(normalView.mul(tilt))), H);
      return sqrt(float(1).sub(th.mul(th)).max(0)).pow(power);
    };
    const lit: N = wrap.mul(0.85).add(0.15).mul(occlusion);
    // Round the fibre (Marschner's azimuth): the surface highlight comes back toward the light and
    // fades to nothing with the light straight behind the hair, where only light through it is seen.
    const cosPhi: N = dot(normalize(L.sub(T.mul(tl))), normalize(V.sub(T.mul(dot(T, V)))));
    const round: N = sqrt(cosPhi.add(1).mul(0.5).clamp(0, 1));
    const surface: N = lobe(shift.sub(0.08), HAIR_R_POWER).mul(HAIR_SHINE.r).mul(round);
    const through: N = lobe(shift.add(0.12), 30).mul(HAIR_SHINE.trt).mul(round.sqrt());
    const spec: N = vec3(1, 0.96, 0.9).mul(surface).add(tint.mul(through)).mul(lit);
    // Through thin hair toward a light behind it.
    const behind: N = dot(L, V).negate().max(0);
    const glow: N = tint.mul(behind.pow(5)).mul(thin).mul(HAIR_SHINE.tt);
    reflectedLight.directSpecular.addAssign(lightColor.mul(spec.add(glow)));
  }
}

/** A material lit as hair (HairLightingModel); the caller gives its shape and colour. */
export class HairMaterial extends THREE.MeshPhysicalNodeMaterial {
  constructor(private readonly hair: HairShading) {
    super({ metalness: 0, side: THREE.DoubleSide });
  }

  setupLightingModel(): N {
    return new HairLightingModel(this.hair);
  }
}

/**
 * Strips `segments` long and `columns` vertices across (side -1..1, uv.x 0..1), one per item, with
 * the attributes the hair's vertex stage reads.
 */
function strips(
  count: number,
  segments: number,
  columns: number,
  item: (i: number) => { guide: number; offset: ArrayLike<number>; length: number; look: number[]; clump: number[]; r1: number },
): THREE.BufferGeometry {
  const verts = count * (segments + 1) * columns;
  const aStrand = new Float32Array(verts * 4);
  const aRoot = new Float32Array(verts * 4);
  const aLook = new Float32Array(verts * 4);
  const aClump = new Float32Array(verts * 4);
  const uvs = new Float32Array(verts * 2);
  const index = new Uint32Array(count * segments * (columns - 1) * 6);
  for (let s = 0, v = 0, k = 0; s < count; s++) {
    const it = item(s);
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      for (let j = 0; j < columns; j++, v++) {
        const across = j / (columns - 1);
        aStrand.set([it.guide, t, across * 2 - 1, it.r1], v * 4);
        aRoot.set([it.offset[0]!, it.offset[1]!, it.offset[2]!, it.length], v * 4);
        aLook.set(it.look, v * 4);
        aClump.set(it.clump, v * 4);
        uvs.set([across, t], v * 2);
      }
      for (let j = 0; i < segments && j < columns - 1; j++) {
        const a = v - columns + j;
        index.set([a, a + 1, a + columns, a + columns, a + 1, a + columns + 1], k);
        k += 6;
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts * 3), 3));
  geometry.setAttribute('aStrand', new THREE.BufferAttribute(aStrand, 4));
  geometry.setAttribute('aRoot', new THREE.BufferAttribute(aRoot, 4));
  geometry.setAttribute('aLook', new THREE.BufferAttribute(aLook, 4));
  geometry.setAttribute('aClump', new THREE.BufferAttribute(aClump, 4));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return geometry;
}

export function createHair({ rig, renderer, detail }: BuildContext): Hair {
  const q = Math.min(Math.max(detail, 0.4), 1);
  const sim = createHairSim({ guides: HAIR_GUIDES, points: 18 });
  const G = sim.guides, P = sim.points;

  // --- Locks (ribbons): aStrand = (guide, t, side, seed), aRoot = (offset, length),
  // aLook = (layer, 0, keep, random), aClump = (width, twist, 0, 0). ---
  const locks = layoutLocks(sim);
  const lockGeometry = strips(locks.count, Math.round(24 * q) + 8, 3, (k) => ({
    guide: locks.guide[k]!,
    offset: locks.offset.subarray(k * 3, k * 3 + 3),
    length: locks.length[k]!,
    look: [locks.layer[k]!, 0, locks.keep[k]!, locks.random[k * 2 + 1]!],
    clump: [locks.width[k]!, (locks.random[k * 2 + 1]! - 0.5) * 14, 0, 0],
    r1: locks.random[k * 2]!,
  }));
  // --- Loose strands and flyaways: aStrand = (guide, t, side, random), aRoot = (offset, length),
  // aLook = (layer, fly, keep, random), aClump = (lock centre, lock seed). ---
  const loose = layoutStrands(sim, Math.round(2600 * q), undefined, 0.09);
  const looseGeometry = strips(loose.count, Math.round(16 * q) + 6, 2, (s) => ({
    guide: loose.guide[s]!,
    offset: loose.offset.subarray(s * 3, s * 3 + 3),
    length: loose.length[s]!,
    look: [loose.layer[s]!, loose.fly[s]!, loose.keep[s]!, loose.random[s * 2 + 1]!],
    clump: [loose.lock[s * 3]!, loose.lock[s * 3 + 1]!, loose.lock[s * 3 + 2]!, loose.lockSeed[s]!],
    r1: loose.random[s * 2]!,
  }));

  // --- Guide buffers (seat frame, vec4 per particle). ---
  const currentAttr = new THREE.StorageBufferAttribute(new Float32Array(G * P * 4), 4);
  const previousAttr = new THREE.StorageBufferAttribute(new Float32Array(G * P * 4), 4);
  // setPBO: on the WebGL 2 fallback a storage buffer can only be read as a texture (without it the
  // rider is bald there). three then swaps in its own, padded array and a texture for each.
  const curBuf: N = (storage(currentAttr as N, 'vec4', G * P) as N).setPBO(true).toReadOnly();
  const prevBuf: N = (storage(previousAttr as N, 'vec4', G * P) as N).setPBO(true).toReadOnly();

  const u = {
    headX: uniform(new THREE.Vector3(1, 0, 0)),
    headY: uniform(new THREE.Vector3(0, 1, 0)),
    headZ: uniform(new THREE.Vector3(0, 0, 1)),
    headO: uniform(new THREE.Vector3()),
    cam: uniform(new THREE.Vector3()),
    pixel: uniform(0.001),
    eyes: uniform(0),
  };

  const st: N = attribute('aStrand', 'vec4');
  const rt: N = attribute('aRoot', 'vec4');
  const lk: N = attribute('aLook', 'vec4');
  const cl: N = attribute('aClump', 'vec4');
  const vDepth: N = varyingProperty('float', 'vHairDepth');
  const vNormal: N = varyingProperty('vec3', 'vHairNormal');
  const vTangent: N = varyingProperty('vec3', 'vHairTangent');
  const vOut: N = varyingProperty('vec3', 'vHairOut');

  /**
   * Point and derivative of guide `g` at particle coordinate `s`: a cubic B-spline through the
   * particles' neighbourhood, not through the particles themselves, so the small kinks a chain
   * gets where it slides round the head do not show as a zigzag in every strand of its lock.
   */
  const guideAt = (buf: N, g: N, s: N): { p: N; d: N } => {
    const i: N = min(s.floor(), float(P - 2)).toVar();
    const f: N = s.sub(i).toVar();
    const base: N = int(g).mul(P);
    const at = (k: N): N => buf.element(base.add(int(k))).xyz;
    const p1: N = at(i).toVar();
    const p2: N = at(i.add(1)).toVar();
    // Before the root, the root's mirror image across it (p1 - (p2 - p1)): so the curve starts at
    // the root itself. With the root repeated there it started a sixth of the first segment along
    // (some 5 mm), which left a bare band either side of the parting (owner, 2026-12-08).
    const first: N = float(1).sub(min(i, 1));
    const p0: N = at(max(i.sub(1), 0)).add(p1.sub(p2).mul(first)).toVar();
    const p3: N = at(min(i.add(2), P - 1)).toVar();
    const f2: N = f.mul(f);
    const f3: N = f2.mul(f);
    const e: N = float(1).sub(f);
    const point: N = p0.mul(e.mul(e).mul(e)).add(p1.mul(f3.mul(3).sub(f2.mul(6)).add(4))).add(p2.mul(f3.mul(-3).add(f2.mul(3)).add(f.mul(3)).add(1))).add(p3.mul(f3)).div(6);
    const deriv: N = p0.mul(e.mul(e).negate()).add(p1.mul(f2.mul(3).sub(f.mul(4)))).add(p2.mul(f2.mul(-3).add(f.mul(2)).add(1))).add(p3.mul(f2)).mul(0.5);
    return { p: point, d: deriv };
  };

  /** Centre line of a lock or strand about its guide's point `guide`, at one time and air speed. */
  const centreLine = (ribbon: boolean, guide: N, t: N, air: N, T: N, A: N, B: N, out: N, offset: N, lockOffset: N, rank: N): N => {
    const tt: N = st.y;
    const r1: N = st.w;
    const r2: N = lk.w;
    // Per lock randomness, so the strands of a lock move and wave together.
    const lock: N = ribbon ? st.w : cl.w;
    const lock2: N = lock.mul(7.31).add(0.17).fract();
    const fly: N = ribbon ? float(0) : lk.y;
    // Down its length a loose strand draws in toward its lock (some more loosely), most at the
    // tip. Flyaways belong to none.
    const gather: N = smoothstep(0.02, 0.6, tt).mul(tt.mul(0.4).add(0.45)).mul(smoothstep(0.2, 0.5, r1).mul(0.75).add(0.2)).mul(float(1).sub(fly));
    const drawn: N = ribbon ? offset : mix(offset, lockOffset, gather);
    // Hair lies on hair: away from the roots, nothing sinks below its guide toward the head or
    // the back (the guide rides on them), so the locks pile up outward in layers.
    const laid: N = drawn.sub(out.mul(dot(drawn, out).min(0).mul(smoothstep(0.1, 0.45, tt))));
    // Natural wave growing down the length: a lock's slow body wave, a strand's finer one.
    const wavePhase: N = tt.mul(rt.w).mul(TAU / (ribbon ? 0.24 : 0.16)).add(lock.mul(40)).add(r1.mul(1.2));
    // (A lock waves and flutters across the mass, not in depth: locks of one guide waving in
    // depth would cut through one another along level lines.)
    const lateral: N = normalize(cross(T, out));
    const wave: N = ribbon
      ? lateral.mul(sin(wavePhase)).mul(tt.mul(0.0022))
      : A.mul(sin(wavePhase)).add(B.mul(cos(wavePhase.mul(0.7)))).mul(tt.mul(0.0014));
    // Fast flutter that grows with air speed, travelling down the hair (3-11 Hz); whole locks
    // are heavier than loose hairs.
    const hz: N = lock2.mul(6).add(3).add(r2.mul(0.8).mul(fly.mul(4).add(1)));
    const ph: N = t.mul(hz).mul(TAU).sub(tt.mul(9)).add(lock.mul(60)).add(r1.mul(0.9));
    const amp: N = air.mul(ribbon ? 0.0006 : 0.0011).mul(tt.mul(tt)).mul(fly.mul(3).add(1));
    const flutter: N = ribbon
      ? lateral.mul(sin(ph)).add(out.mul(sin(ph.mul(1.37).add(1.3)).mul(0.25).add(0.25))).mul(amp)
      : A.mul(sin(ph)).add(B.mul(sin(ph.mul(1.37).add(1.3)).mul(0.6))).mul(amp);
    // The free ends drift on the air in slow swings of their own (0.4-1.2 Hz), loose hairs and
    // flyaways furthest, off the mass and back, more in faster air (held where the guides
    // already stream).
    const dph: N = t.mul(lock2.mul(0.8).add(0.4)).mul(TAU).add(lock.mul(23)).add(r1.mul(ribbon ? 0 : 6));
    const reach: N = min(air, float(HAIR_DRIFT.cap)).mul(ribbon ? HAIR_DRIFT.lock : HAIR_DRIFT.strand).mul(smoothstep(0.35, 1, tt)).mul(fly.mul(2).add(1));
    const sway: N = ribbon ? lateral.mul(sin(dph)) : A.mul(sin(dph)).add(B.mul(cos(dph.mul(0.83).add(r2.mul(4)))));
    const drift: N = sway.add(out.mul(sin(dph.mul(0.71).add(1.9)).mul(0.5).add(0.5))).mul(reach);
    // Hair from high on the head lies over hair from below it, and each lock keeps its own depth
    // in that stack: the guides do not collide with one another, and camera-facing locks at equal
    // depths would cut through each other along level lines.
    // A little from the roots, enough to clear the cap's front (which stands over the scalp the
    // guides ride: lower, the top of the head showed bare); the
    // rest only past the crown, where lifted from the roots they stood up in a knot.
    const early: N = smoothstep(0.015, 0.07, tt).mul(0.0035);
    const stack: N = out.mul(rank.mul(0.009).add(lk.x.mul(0.005)).add(ribbon ? 0.0004 : 0.0015).mul(smoothstep(0.12, 0.5, tt)).max(early));
    if (ribbon) return guide.add(laid).add(stack).add(wave).add(flutter).add(drift);
    // Flyaways stand off the lock.
    const stray: N = A.mul(r1.sub(0.5)).add(B.mul(r2.sub(0.5))).mul(fly.mul(0.065).mul(tt.pow(1.4)));
    return guide.add(laid).add(stack).add(wave).add(flutter).add(drift).add(stray);
  };

  const positionFor = (ribbon: boolean): N =>
    Fn(() => {
      const tt: N = st.y;
      const s: N = tt.mul(rt.w).mul(P - 1);
      const g = guideAt(curBuf, st.x, s);
      const T: N = normalize(g.d).toVar();
      const A: N = normalize(cross(T, u.headX.add(u.headZ.mul(0.35)))).toVar();
      const B: N = cross(T, A).toVar();
      const o: N = u.headX.mul(rt.x).add(u.headY.mul(rt.y)).add(u.headZ.mul(rt.z));
      const offset: N = o.sub(T.mul(dot(o, T))).toVar();
      const oc: N = u.headX.mul(cl.x).add(u.headY.mul(cl.y)).add(u.headZ.mul(cl.z));
      const lockOffset: N = ribbon ? offset : oc.sub(T.mul(dot(oc, T))).toVar();
      // Outward from the hair mass here: away from the head, across the strand.
      const guide: N = g.p.toVar();
      const from: N = guide.sub(u.headO);
      const out: N = normalize(from.sub(T.mul(dot(from, T))).add(u.headZ.mul(0.004))).toVar();
      // Height of the guide's root on the head: 0 at the nape, 1 at the crown.
      const rank: N = smoothstep(-0.05, 0.12, dot(curBuf.element(int(st.x).mul(P)).xyz.sub(u.headO), u.headY)).toVar();
      const centre: N = centreLine(ribbon, guide, hairWind.time, hairWind.air, T, A, B, out, offset, lockOffset, rank).toVar();
      const before: N = centreLine(ribbon, guideAt(prevBuf, st.x, s).p, hairWind.timePrev, hairWind.airPrev, T, A, B, out, offset, lockOffset, rank);
      // How far out in the mass this hair lies (0 = under the rest, 1 = on top), for its shading.
      (vDepth as N).assign(smoothstep(-0.002, 0.012, dot(centre.sub(guide), out)).mul(0.6).add(lk.x.mul(0.4)));

      const toCam: N = u.cam.sub(centre).toVar();
      const dist: N = toCam.length();
      let side: N;
      let width: N;
      /** 0 on the scalp .. 1 where the hair hangs free of it. */
      const hanging: N = smoothstep(0.08, 0.4, tt);
      if (ribbon) {
        // Over the scalp a lock lies flat along it; where it hangs it turns toward the viewer, so
        // it is never seen edge-on as a line.
        const face: N = hanging.mul(0.78).add(0.12);
        const normal: N = normalize((mix as N)(out, toCam.div(dist), face));
        side = normalize(cross(T, normal).add(A.mul(0.02))).toVar();
        // Spread at the root, gathered where it hangs, tapering to a soft point over the last
        // quarter of its own length; its width wanders a little.
        const root: N = smoothstep(0.0, 0.04, tt).mul(0.45).add(0.55);
        const gathered: N = float(1).sub(smoothstep(0.08, 0.5, tt).mul(0.3));
        const tip: N = float(1).sub(smoothstep(0.72, 1.0, tt)).pow(0.8);
        const wander: N = sin(tt.mul(rt.w).mul(29).add(st.w.mul(50))).mul(0.14).add(1);
        width = max(cl.x.mul(root).mul(gathered).mul(tip).mul(wander), dist.mul(u.pixel).mul(0.6));
      } else {
        // Looking along a strand the cross product vanishes: lean on the lock frame there.
        side = normalize(cross(T, toCam).add(A.mul(dist.mul(0.05)))).toVar();
        // A few hairs together, tapering to the tip, never thinner than about half a pixel.
        width = max(mix(float(0.0005), float(0.0002), tt.pow(1.3)).mul(lk.y.mul(-0.4).add(1)), dist.mul(u.pixel).mul(0.55));
      }
      // Eyes view: hide anything in front of the eyes (bar a few side locks), and close to the lens.
      const ahead: N = dot(centre.sub(u.headO), u.headZ);
      const hideAhead: N = mix(smoothstep(-0.03, 0.02, ahead), float(1), lk.z);
      // (Looking up or round, the lens is inside the hair: nothing within a hand's breadth is drawn.)
      const visible: N = mix(float(1), hideAhead.mul(smoothstep(0.2, 0.3, dist)), u.eyes);
      let across: N = side.mul(width.mul(0.5).mul(st.z).mul(visible));
      // A lock is a round bundle: its middle stands toward the viewer, so where one lock passes
      // behind another the boundary is the nearer one's curved edge, not a level cut.
      // (Only where it hangs: on the scalp that curve stood the locks up off the head.)
      if (ribbon) across = across.add(toCam.div(dist).mul(width.mul(0.35).mul(float(1).sub(st.z.mul(st.z))).mul(hanging).mul(visible)));

      // Lighting normal: round across the lock or strand, bent toward the outside of the mass.
      const outward: N = centre.sub(u.headO);
      const outPerp: N = outward.sub(T.mul(dot(outward, T)));
      const view: N = normalize(toCam.sub(T.mul(dot(toCam, T))).add(outPerp.mul(0.15)));
      const round: N = normalize(view.add(side.mul(st.z.mul(ribbon ? 0.7 : 0.3))));
      const volume: N = normalize(outPerp.add(view.mul(0.2)));
      (vNormal as N).assign(normalize((mix as N)(round, volume, ribbon ? 0.35 : 0.25)));
      (vTangent as N).assign((modelWorldMatrix as N).mul((vec4 as N)(T, 0)).xyz);
      (vOut as N).assign((modelWorldMatrix as N).mul((vec4 as N)(normalize(outPerp.add(view.mul(0.3))), 0)).xyz);
      (positionPrevious as N).assign(before.add(across));
      return centre.add(across);
    })();

  const materialFor = (ribbon: boolean): HairMaterial => {
    const tt: N = st.y;
    const layer: N = vDepth;
    const lock: N = ribbon ? st.w : cl.w;
    let tone: N = float(1);
    let shift: N = st.w.sub(0.5).mul(0.12);
    let under: N = float(1);
    let thin: N = float(1);
    if (ribbon) {
      // The strands of a lock: fine stripes (a few hairs each) of their own tone and highlight,
      // drifting across the lock as they go (twist), grouped into sub-locks. Each set fades to its
      // mean before it gets finer than about three pixels.
      // (Smooth value noise across the lock: hard steps between stripes would show as blocks
      // wherever the stripes drift.)
      const a: N = uv().x;
      const smooth = (k: N, seed: N): N => {
        const f: N = fract(k);
        return mix(hash(floor(k).add(seed)), hash(floor(k).add(seed).add(1)), f.mul(f).mul(float(3).sub(f.mul(2))));
      };
      const k1: N = a.mul(cl.x.mul(1100)).add(sin(tt.mul(7.3).add(lock.mul(31))).mul(1.6)).add(tt.mul(cl.y)).toVar();
      const k2: N = a.mul(cl.x.mul(260)).add(sin(tt.mul(4.1).add(lock.mul(17))).mul(0.5)).toVar();
      const v1: N = smooth(k1, lock.mul(1747));
      const v2: N = smooth(k2, lock.mul(911));
      const fine: N = smoothstep(1.0, 0.45, fwidth(k1));
      const coarse: N = smoothstep(1.0, 0.45, fwidth(k2));
      tone = mix(float(1), v1.mul(0.76).add(0.62), fine).mul(mix(float(1), v2.mul(0.4).add(0.8), coarse));
      shift = v1.sub(0.5).mul(0.2).mul(fine).add(v2.sub(0.5).mul(0.12).mul(coarse)).add(lock.sub(0.5).mul(0.05));
      // Darker where a lock slips under its neighbours; thin (light comes through) only at its
      // edges and its tip.
      const middle: N = sin(a.mul(Math.PI));
      under = middle.pow(0.6).mul(0.3).add(0.7);
      thin = float(1).sub(middle).pow(2).mul(0.6).add(smoothstep(0.7, 1, tt).mul(0.5)).min(1);
    }
    // Near-black brown, varied per lock and per strand, sun-faded toward the tips; darker deep in
    // the mass and at the roots.
    let c: N = color(0x1d1713).mul(lk.w.mul(0.12).add(0.94)).mul(lock.mul(0.14).add(0.93));
    c = mix(c, color(0x35251a), tt.pow(2).mul(0.35).mul(st.w));
    const depth: N = mix(float(0.45), float(1), layer).mul(mix(float(0.6), float(1), smoothstep(0.0, 0.2, tt)));
    const occlusion: N = depth.mul(under);
    const tint: N = vec3(0.52, 0.32, 0.19).mul(lock.mul(0.3).add(0.85));
    const Tw: N = normalize(vTangent);
    const m = new HairMaterial({
      tangent: normalize((cameraViewMatrix as N).mul((vec4 as N)(Tw, 0)).xyz),
      shift,
      occlusion,
      thin,
      tint,
    });
    m.positionNode = positionFor(ribbon);
    m.normalNode = transformNormalToView(vNormal).normalize();
    m.colorNode = c.mul(tone);
    m.roughness = 0.6;
    // Shadows are looked up 2 cm toward the sun: the ribbons face the camera, not the light, so
    // a lock would otherwise shadow itself in blocks the size of a shadow-map texel. The head and
    // body still shade the hair behind them.
    m.receivedShadowPositionNode = positionWorld.add(sunDirection.mul(0.02));
    // The hair's own lobes replace the surface's: no sky mirrored off a grazing ribbon.
    m.specularIntensity = 0;
    // The sky along the strands: a strand mirrors a cone of directions round itself; the part of
    // that cone above the horizon sees the sky, the rest the sunlit ground.
    const Vw: N = normalize(cameraPosition.sub(positionWorld));
    const tv: N = dot(Tw, Vw);
    const axis: N = Tw.mul(tv.negate());
    const spread: N = sqrt(float(1).sub(tv.mul(tv)).max(0)).mul(sqrt(float(1).sub(Tw.y.mul(Tw.y)).max(0)));
    const skyPart: N = axis.y.div(spread.max(0.15)).mul(0.5).add(0.5).clamp(0, 1);
    const upper: N = normalize(vec3(axis.x, axis.y.add(spread.mul(0.7)).max(0.05), axis.z));
    const sky: N = skyRadiance(upper);
    // (A little greyer than the sky itself: the cuticle's reflection is not a mirror.)
    const env: N = mix(GROUND, mix(sky, vec3(dot(sky, vec3(0.3, 0.5, 0.2))), 0.35), skyPart);
    const open: N = dot(normalize(vOut), vec3(0, 1, 0)).mul(0.3).add(0.7).mul(occlusion);
    const catches: N = shift.mul(5).add(1).clamp(0.4, 1.6);
    m.emissiveNode = env.mul(HAIR_SHINE.sky).mul(open).mul(catches);
    return m;
  };

  const lockMaterial = materialFor(true);
  const looseMaterial = materialFor(false);
  const meshes: THREE.Mesh[] = [];
  const add = (geometry: THREE.BufferGeometry, material: HairMaterial, name: string): void => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = name;
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    rig.seat.add(mesh);
    meshes.push(mesh);
  };
  add(lockGeometry, lockMaterial, HAIR_NAME);
  add(looseGeometry, looseMaterial, HAIR_LOOSE_NAME);
  // Perf probe: ?hairdebug=hide | x8.
  const probe = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('hairdebug');
  if (probe === 'hide') for (const mesh of meshes) mesh.visible = false;
  // (x8: the hair drawn eight times over, to time it above the noise; see index.ts.)
  if (probe === 'x8') {
    for (let i = 0; i < 7; i++) {
      add(lockGeometry, lockMaterial, `${HAIR_NAME}-x8`);
      add(looseGeometry, looseMaterial, `${HAIR_LOOSE_NAME}-x8`);
    }
  }

  // --- Per frame. ---
  const colliders = createColliders();
  const capsules = createHairShapes();
  const spheres: Sphere[] = FACE_SPHERES_LOCAL.map(() => ({ c: { x: 0, y: 0, z: 0 }, r: 0 }));
  const input: HairInput = {
    head: colliders.head,
    gravity: { x: 0, y: -GRAVITY, z: 0 },
    omega: 0,
    alpha: 0,
    wind: { x: 0, y: 0, z: 0 },
    time: 0,
    capsules,
    spheres,
    turbulence: 1,
  };
  let started = false;
  let lastTime = 0;
  const camWorld = new THREE.Vector3();
  const size = new THREE.Vector2();

  return {
    update(frame: Frame, frames: readonly BoneFrame[]) {
      const { pose, breeze, swing, camera } = frame;
      collidersFromFrames(frames, colliders);
      hairShapes(pose, frames, colliders, capsules);
      const h = colliders.head;
      for (let i = 0; i < FACE_SPHERES_LOCAL.length; i++) {
        const s = FACE_SPHERES_LOCAL[i]!;
        const o = spheres[i]!;
        o.c.x = h.origin.x + h.x.x * s.c.x + h.y.x * s.c.y + h.z.x * s.c.z;
        o.c.y = h.origin.y + h.x.y * s.c.x + h.y.y * s.c.y + h.z.y * s.c.z;
        o.c.z = h.origin.z + h.x.z * s.c.x + h.y.z * s.c.y + h.z.z * s.c.z;
        o.r = s.r;
      }
      Object.assign(input.gravity, breeze.apparentGravity);
      Object.assign(input.wind, breeze.relative);
      input.omega = swing.omega;
      input.alpha = swing.alpha;
      input.time = frame.time;
      const fresh = !started;
      if (fresh) {
        sim.reset(input);
        started = true;
        lastTime = frame.time;
      }
      // Read from the attributes each frame: the fallback replaces their arrays (see above).
      const current = currentAttr.array as Float32Array;
      const previous = previousAttr.array as Float32Array;
      previous.set(current);
      sim.step(input, frame.dt);
      const pos = sim.position;
      for (let k = 0, o = 0; k < G * P; k++, o += 3) {
        current[k * 4] = pos[o]!;
        current[k * 4 + 1] = pos[o + 1]!;
        current[k * 4 + 2] = pos[o + 2]!;
        current[k * 4 + 3] = 1;
      }
      if (fresh) previous.set(current);
      for (const attribute of [currentAttr, previousAttr]) {
        attribute.needsUpdate = true;
        const copy = (attribute as { pbo?: THREE.DataTexture }).pbo;
        if (copy) copy.needsUpdate = true;
      }

      u.headX.value.set(h.x.x, h.x.y, h.x.z);
      u.headY.value.set(h.y.x, h.y.y, h.y.z);
      u.headZ.value.set(h.z.x, h.z.y, h.z.z);
      u.headO.value.set(h.origin.x, h.origin.y, h.origin.z);
      camera.getWorldPosition(camWorld);
      rig.seat.updateWorldMatrix(true, false);
      u.cam.value.copy(rig.seat.worldToLocal(camWorld));
      renderer.getDrawingBufferSize(size);
      u.pixel.value = (2 * Math.tan(((camera.fov * Math.PI) / 180) / 2)) / Math.max(size.y, 1);
      hairWind.timePrev.value = lastTime;
      hairWind.time.value = frame.time;
      lastTime = frame.time;
      // (On the first frame and on a frozen frame (dt = 0) the last frame's air is this one's.)
      hairWind.airPrev.value = fresh || !(frame.dt > 0) ? breeze.airSpeed : hairWind.air.value;
      hairWind.air.value = breeze.airSpeed;
      u.eyes.value = frame.view === 'eyes' ? 1 : 0;
    },
  };
}
