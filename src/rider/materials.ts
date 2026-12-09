/**
 * Rider materials: skin with warm translucency, creases and nails (hands and feet); the face (eyes, brows, lips,
 * kohl); a block-printed cotton kurta with zari trim; the suruwal; the dupatta;
 * bare feet in chappals; glass bangles; the hair lying on the skull. Detail is procedural from the bind-pose
 * position (positionGeometry), so it sticks to the body as it moves; folds are driven by joint
 * bend uniforms and cloth reacts to the relative wind (seat frame) through positionNode.
 */
import * as THREE from 'three/webgpu';
import {
  abs,
  atan,
  attribute,
  bool,
  cameraPosition,
  cameraViewMatrix,
  faceDirection,
  clamp,
  color,
  cos,
  cross,
  diffuseColor,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  fwidth,
  If,
  length,
  max,
  mix,
  mx_noise_float,
  mx_worley_noise_float,
  normalLocal,
  normalView,
  normalViewGeometry,
  normalWorld,
  normalWorldGeometry,
  sign,
  positionView,
  positionWorld,
  positionGeometry,
  positionLocal,
  positionPrevious,
  sin,
  select,
  smoothstep,
  step,
  uniform,
  uniformArray,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { SUN_DIRECTION } from '../core/sun';
import { bumpNormal, bumpSlopes, slopesOf } from '../world/land';
import { CAP_SET_BACK, capOpening, FACE, KURTA_HEM, NECKLINE, PRINT, SURUWAL_HEM } from './body';
import type { Flare } from './flare';
import { PALM_CREASES, type HandModel, type PalmLines } from './hand';
import { FINGER_SHADOW, type Shade } from './handShadow';
import { DRIFT_WRAP, FLUTTER_RATES, SCARF_HINGE_ALONG } from './clothSim';
import { BILLOW_WAVES, CLOTH_GAIN, DRIFT_WAVES, FLARE_GAIN, FOLD_GAIN, FOLD_WAVES, HAIR_BACK, HAIR_SIDE, LOOP_TOP, OFF_BODY_CORE, OFF_BODY_NORMAL, RIDE_UP, RIPPLE_LIFT, SCARF_GAIN, SLEEVE } from './clothMotion';

export { DRIFT_WAVES };
import { ACC, SOLE_Z, TOE_ROOTS } from './foot';
import { BONE, BONE_COUNT, LEFT, type BoneFrame } from './skeleton';
import { noise3d } from '../render/noiseVolume';
import type { N } from '../render/tsl';

export interface RiderUniforms {
  /** Unit vector to the sun in each hand's bind frame, the left's mirrored onto the right: [right, left]. */
  sunInHand: { array: THREE.Vector4[] };
  /** Joint bend 0..1. */
  elbow: { value: number };
  knee: { value: number };
  lap: { value: number };
  /** Grip effort 0..1 (rises with apparent gravity toward the bottom of the arc). */
  grip: { value: number };
  /**
   * The air and the cloth's slow sway, this frame and the last (motion vectors need both), all
   * advanced in simulation time, so a frozen shot is frozen. wind = relative wind in the seat
   * frame, m/s, with the cloth's lightness in w; flutter = phase of the ripples running to the
   * hems, rad; drift = how far the fine ripples have been carried, m (wrapped at DRIFT_WRAP);
   * sway = the back panel's pendulum and the dupatta's chest loop (x, z angles each, rad); scarf =
   * the dupatta's ends (right x, z; left x, z); flare = the flared sleeve and trouser ends (x, z); puff = how full the air makes the kurta, the
   * suruwal and the dupatta. See clothSim.ts and clothMotion.ts.
   */
  wind: { value: THREE.Vector4 };
  windPrev: { value: THREE.Vector4 };
  flutter: { value: number };
  flutterPrev: { value: number };
  drift: { value: THREE.Vector3 };
  driftPrev: { value: THREE.Vector3 };
  sway: { value: THREE.Vector4 };
  swayPrev: { value: THREE.Vector4 };
  scarf: { value: THREE.Vector4 };
  scarfPrev: { value: THREE.Vector4 };
  flare: { value: THREE.Vector2 };
  flarePrev: { value: THREE.Vector2 };
  puff: { value: THREE.Vector4 };
  puffPrev: { value: THREE.Vector4 };
  /** Each bone's current origin and long axis (seat frame), in pairs: offBody. */
  bones: { array: THREE.Vector4[] };
}

export function createRiderUniforms(): RiderUniforms {
  return {
    elbow: uniform(0.5),
    knee: uniform(0.5),
    lap: uniform(0.5),
    grip: uniform(0.3),
    wind: uniform(new THREE.Vector4(0, 0, 0, 1)),
    windPrev: uniform(new THREE.Vector4(0, 0, 0, 1)),
    flutter: uniform(0),
    flutterPrev: uniform(0),
    drift: uniform(new THREE.Vector3()),
    driftPrev: uniform(new THREE.Vector3()),
    sway: uniform(new THREE.Vector4()),
    swayPrev: uniform(new THREE.Vector4()),
    scarf: uniform(new THREE.Vector4()),
    scarfPrev: uniform(new THREE.Vector4()),
    flare: uniform(new THREE.Vector2()),
    flarePrev: uniform(new THREE.Vector2()),
    puff: uniform(new THREE.Vector4()),
    puffPrev: uniform(new THREE.Vector4()),
    bones: uniformArray(Array.from({ length: BONE_COUNT * 2 }, () => new THREE.Vector4()), 'vec4'),
    sunInHand: uniformArray([new THREE.Vector4(0, 1, 0, 0), new THREE.Vector4(0, 1, 0, 0)], 'vec4'),
  } as unknown as RiderUniforms;
}

const TAU = Math.PI * 2;
/** Two-argument arctangent (the typings only know the one-argument form). */
const atan2: N = atan;
const pg: N = positionGeometry;
const n3 = (scale: number, offset = 0): N => mx_noise_float(pg.mul(scale).add(offset));
/**
 * The same, read from the baked volume (render/noiseVolume.ts): for the noises skin and cloth ask
 * for at every pixel. It tiles every 16 cycles. The cloth's yarn and slub streaks stay computed:
 * their tile would be a few centimetres along a thread and rule the cloth in repeats. (The skin's
 * furrows repeat every 1.8 cm, too fine and too broken for it to show on a lit hand at 4K.)
 */
const baked = (scale: number, offset = 0): N => noise3d(pg.mul(scale).add(offset));

/**
 * Band-limiting for bump detail finer than a few pixels. A pattern whose phase moves more than
 * ~a quarter turn per pixel aliases into moire (the bump normal comes from screen derivatives of
 * the height), so it fades out before it reaches Nyquist and the base roughness carries it.
 */
export const AA_FADE: readonly [number, number] = [0.9, 1.8];
/** sin(phase), faded out where it would alias (phase in radians). */
const aaSin = (phase: N): N => sin(phase).mul(smoothstep(AA_FADE[1], AA_FADE[0], fwidth(phase)));
/** Noise at `scale` cycles per metre, faded out where a cycle spans under ~4 pixels. */
const aaNoise = (scale: number, offset = 0, noise: (p: N) => N = (p) => mx_noise_float(p)): N => {
  const q: N = pg.mul(scale).add(offset);
  return noise(q).mul(smoothstep(AA_FADE[1] / TAU, AA_FADE[0] / TAU, length(fwidth(q))));
};

/**
 * Smooth ridge 0..1 on the zero set of `field`: exp(-(field / width)^2). Replaces 1 - |field|
 * profiles, whose cusp flipped the bump normal across every zero crossing, drawing the field's
 * level sets as hard contour lines (the topographic banding) instead of soft folds.
 */
export const ridge = (field: N, width: number): N => exp(field.div(width).pow(2).negate());

/**
 * Fold depths (m) and periods (m). Bump-only relief must keep gentle slopes: the steepest slope
 * of each term is depth * 2π / period * profile'max, kept under FOLD_MAX_SLOPE.
 */
export const FOLDS = {
  ring: { depth: 0.0022, period: 0.032 },
  lap: { depth: 0.0019, period: 0.026 },
  crease: { depth: 0.0009, scale: 34, width: 0.35 },
} as const;
export const FOLD_MAX_SLOPE = 0.35;

/** Skin tones (sRGB): a warm light-brown complexion. */
const SKIN = { base: 0xa6765a, palm: 0xc09480, shade: 0x7a5040, flush: 0xa8564a, knuckle: 0x7c4a38, lid: 0x8a5a45 } as const;
/**
 * What differs between the skin of the hands and of the feet. The hands: the same complexion a shade
 * deeper (they read pale and pink in full sun), darker over the knuckles as brown skin is; their
 * folds few, narrow and wandering (close straight ones read as stitching); their nails glossy.
 */
const HAND = {
  base: 0x96634a,
  palm: 0xb5826c,
  flush: 0x9a5240,
  zone: 0x7e6446,
  knuckle: 0x7a4c36,
  veins: 0.2,
  // (Darker, with deeper folds, each joint stood out as its own blob.)
  knuckleDark: 0.36,
  fold: { color: 0x56321f, period: 0.0022, sharp: 4, dark: 0.55, depth: -0.0002, reach: 0.0062 },
  /** Depth of the fine net of furrows, m. */
  furrow: -0.00003,
  nail: {
    color: 0xac6a64,
    moonEdge: [0.3, -0.2],
    moon: 0xcfae9e,
    moonShare: 0.22,
    free: 0xd2bcaa,
    freeShare: 0.74,
    plate: 0.9,
    raise: 0.0002,
    bow: 0.00022,
    fold: 0.00026,
    /** The cuticle and side folds a shade darker than the skin. */
    rim: 0.55,
    gloss: 0.37,
  },
  crevice: [0.8, 0.7, 0.66],
  /** Roughness of the back, the palm and the knuckles, and how patchy it is. */
  // (Patchier than this broke the low sun's sheen into rows of beads along each finger.)
  rough: [0.53, 0.65, 0.55],
  patchy: 0.12,
  specular: 0.5,
} as const;
/**
 * The thumb's nail: how square its sides and end are (exponents of the outline), the crescent of its
 * free edge (the outline value it fades in from and is whole at), its colours and its relief, m.
 */
const THUMB_NAIL = {
  side: 2.4,
  tip: 2.4,
  crescent: [0.22, 0.09],
  free: 0xd3b9a6,
  freeShare: 0.46,
  moonShare: 0.36,
  raise: 0.00013,
  bow: 0.00036,
  fold: 0.0003,
  /** How much darker its fold is than a finger's. */
  rim: 1.25,
} as const;
/** The neck's specular intensity (the face's is 0.45): its sides are always seen at a grazing angle. */
export const NECK_SPECULAR = 0.15;
/** The feet a shade lighter (less sun), dusty low down. */
const FOOT = {
  base: 0xa06e54,
  palm: 0xbd8e78,
  flush: 0xa2584a,
  zone: 0x9a8468,
  knuckle: 0x82543e,
  veins: 0.14,
  knuckleDark: 0.45,
  fold: { color: 0x5e3828, period: 0.0015, sharp: 3, dark: 0.55, depth: -0.00022, reach: 0.0055 },
  furrow: -0.000028,
  nail: { color: 0x9c6c5a, moonEdge: [0.08, -0.02], moon: 0xc4a08e, moonShare: 0.35, free: 0xc8ab96, freeShare: 0.5, plate: 0.75, raise: 0.00005, bow: 0.0001, fold: 0.00007, rim: 0.4, gloss: 0.2 },
  crevice: [0.74, 0.6, 0.55],
  rough: [0.6, 0.7, 0.66],
  patchy: 0.12,
  specular: 0.42,
} as const;
/** Unit vector toward the sun, world space. */
const SUN: N = vec3(SUN_DIRECTION.x, SUN_DIRECTION.y, SUN_DIRECTION.z);

const v3 = (p: { x: number; y: number; z: number }): N => vec3(p.x, p.y, p.z);
/** The bind-pose position with the left side folded onto the right. */
const foldedPg = (): N => vec3(abs(pg.x), pg.y, pg.z);
/** From a point of the segment 0..ab to `w`, at right angles to it where it can be; `len2` is ab's squared length. */
const offSegment = (w: N, ab: N, len2: N | number): N => w.sub(ab.mul(clamp(dot(w, ab).div(len2), 0, 1)));
/** The bind-pose position in a bone's own (bind) frame; `mirror` folds the left side onto the right. */
function inFrame(f: BoneFrame, mirror = false): N {
  const p: N = mirror ? foldedPg() : pg;
  const d: N = p.sub(v3(f.o));
  return vec3(dot(d, v3(f.x)), dot(d, v3(f.y)), dot(d, v3(f.z)));
}

/**
 * Light inside the skin, through MeshSSSNodeMaterial's transmission term (so the sun's shadows cut
 * it too): warm light through thin flesh when the sun is behind it (finger edges, ears, nostrils).
 * Where a part knows how thin it is (`thin`, baked: hands and feet) the glow is wider and follows
 * that, and light also bleeds red a little way past the terminator, which is what keeps lit skin
 * from reading as painted clay.
 */
function skinLight(m: THREE.MeshSSSNodeMaterial, thin: N | null = null): void {
  const through: N = color(0.7, 0.22, 0.12);
  m.thicknessColorNode = thin ? through.mul(thin.mul(0.6).add(0.3)) : through;
  m.thicknessDistortionNode = float(0.35);
  const toSun: N = dot(normalWorld, SUN);
  m.thicknessAmbientNode = thin ? smoothstep(-0.45, 0.05, toSun).mul(smoothstep(0.6, 0.05, toSun)).mul(0.025) : float(0.0);
  m.thicknessAttenuationNode = float(0.5);
  m.thicknessPowerNode = float(thin ? 5.0 : 8.0);
  m.thicknessScaleNode = float(thin ? 0.15 : 0.1);
}

/**
 * How much of the sun reaches a point of skin past the other digits and the rope, for the right
 * hand and its mirror image (the sun in each hand's bind frame: u.sunInHand).
 */
function fingerShadow(u: RiderUniforms, shades: readonly Shade[]): N {
  return Fn(() => {
    const p: N = foldedPg().toVar();
    const suns = u.sunInHand as unknown as N;
    const l: N = (select(pg.x.greaterThan(0), suns.element(0), suns.element(1)) as N).xyz.toVar();
    const lit: N = float(1).toVar();
    for (const c of shades) {
      const axis: N = vec3(c.b.x - c.a.x, c.b.y - c.a.y, c.b.z - c.a.z);
      const uu = (c.b.x - c.a.x) ** 2 + (c.b.y - c.a.y) ** 2 + (c.b.z - c.a.z) ** 2;
      // Most capsules are nowhere near a point's ray to the sun: those are passed over, which gives
      // the same answer as working them out (a ball round the capsule, `half` its half length).
      const half = Math.sqrt(uu) / 2;
      const toMiddle: N = vec3((c.a.x + c.b.x) / 2, (c.a.y + c.b.y) / 2, (c.a.z + c.b.z) / 2).sub(p).toVar();
      const ahead: N = dot(l, toMiddle).toVar();
      const reach: N = max(ahead, 0).add(half).mul(FINGER_SHADOW.spread).add(half + c.r + FINGER_SHADOW.edge);
      If(ahead.add(half).greaterThan(FINGER_SHADOW.from).and(dot(toMiddle, toMiddle).sub(ahead.mul(ahead)).lessThan(reach.mul(reach))), () => {
        const w: N = p.sub(v3(c.a));
        const lu: N = dot(l, axis);
        const lw: N = dot(l, w);
        const uw: N = dot(axis, w);
        const along: N = clamp(uw.sub(lu.mul(lw)).div(max(float(uu).sub(lu.mul(lu)), 1e-9)), 0, 1);
        const t: N = max(lu.mul(along).sub(lw), 0);
        const s: N = clamp(uw.add(lu.mul(t)).div(uu), 0, 1);
        const gap: N = length(w.add(l.mul(t)).sub(axis.mul(s))).sub(c.r);
        const past: N = smoothstep(-FINGER_SHADOW.edge, t.mul(FINGER_SHADOW.spread).add(FINGER_SHADOW.edge), gap);
        const other: N = c.digit ? smoothstep(FINGER_SHADOW.own[0], FINGER_SHADOW.own[1], length(offSegment(w, axis, uu)).sub(c.r)) : float(1);
        const counts: N = smoothstep(FINGER_SHADOW.from, FINGER_SHADOW.to, t).mul(other);
        lit.assign(lit.min(past.oneMinus().mul(counts).oneMinus()));
      });
    }
    return lit;
  })();
}

/** 0..1 on the creases of the palm (hand.ts PALM_CREASES), for the right hand and its mirror image. */
function palmCreases(palm: PalmLines, palmar: N): N {
  return Fn(() => {
    const crease: N = float(0).toVar();
    const d: N = foldedPg().sub(v3(palm.origin)).toVar();
    const behind: N = dot(d, v3(palm.dorsal)).toVar();
    // (Only on the palm's own side of the hand; nowhere else is any of it worked out.)
    If(palmar.greaterThan(0.35).and(behind.lessThan(0.002)), () => {
      // (Wavering a little, as a fold of skin does.)
      const wander: N = n3(160, 4.7).mul(0.0007);
      const q: N = vec2(dot(d, v3(palm.along)).add(wander), dot(d, v3(palm.radial)).add(wander));
      let nearest2: N = float(1);
      for (const line of PALM_CREASES) {
        for (let i = 1; i < line.length; i++) {
          const a: N = vec2(line[i - 1]![0], line[i - 1]![1]);
          const ab: N = vec2(line[i]![0] - line[i - 1]![0], line[i]![1] - line[i - 1]![1]);
          const off: N = offSegment(q.sub(a), ab, dot(ab, ab));
          nearest2 = nearest2.min(dot(off, off));
        }
      }
      crease.assign(exp(nearest2.div(0.0009 ** 2).negate()).mul(smoothstep(0.002, -0.006, behind)).mul(smoothstep(0.35, 0.75, palmar)));
    });
    return crease;
  })();
}

/**
 * Skin of the hands and of the feet (inputs: skin.ts, skinAttributes). Matte warm brown, paler and
 * pinker on the palm or sole; darker over the knuckles with fine fold lines across them (drawn,
 * faded before they alias); blood nearer the surface at fingertips and in the creases; faint veins
 * on the back; a net of fine skin furrows; nails drawn per pixel in each nail's own coordinates
 * (plate, pale half-moon, free edge, the fold of skin round it); on the feet, the cords to the toes
 * across the instep; shaded where openness is low and where it presses on the rope, the sole or a
 * strap.
 */
export function createSkinMaterial(u: RiderUniforms, part: HandModel | 'foot', bind: BoneFrame[]): THREE.MeshSSSNodeMaterial {
  /** The hands' model, or null for the feet. */
  const model = part === 'foot' ? null : part;
  const hand = model !== null;
  const tone = hand ? HAND : FOOT;
  // (Wrapped like the face: a soft, warm shadow line is most of what keeps lit skin from clay.)
  const m = new WrappedSkinMaterial({ metalness: 0 });
  const a: N = attribute('aSkin', 'vec4');
  const b: N = attribute('aSkin2', 'vec4');
  const nl: N = attribute('aSkin3', 'vec4');
  const palmar: N = a.x;
  const coord: N = a.y;
  const crease: N = a.z;
  const open: N = smoothstep(0.1, 0.95, a.w);
  const contact: N = b.x;
  const tip: N = b.y;
  const zone: N = b.z;
  const thin: N = b.w;
  const back: N = float(1).sub(palmar);
  // (Skin asks for a dozen noises a pixel: all from the baked volume but the veins'.)
  const mottle: N = baked(110);
  const blotch: N = baked(38, 5.1);
  let c: N = mix(color(tone.base), color(tone.palm), palmar.mul(0.8));
  c = c.mul(mottle.mul(0.05).add(1)).mul(blotch.mul(0.07).add(1));
  // A hand's skin is never one colour: patches redder where blood is near, others browner.
  // (Mostly on the back: on the pale palm the patches read as bruises.)
  if (hand) {
    c = mix(c, color(0x93503f), smoothstep(0.0, 0.6, baked(170, 9.2)).mul(0.2).mul(palmar.mul(-0.55).add(1)));
    c = mix(c, color(0x84603f), smoothstep(0.05, 0.6, baked(75, 2.4)).mul(0.17).mul(palmar.mul(-0.55).add(1)));
  }
  // Veins on the back: long faint cooler lines running toward the knuckles (toes).
  const veinAt: N = hand ? vec3(pg.x.mul(55), pg.y.mul(16), pg.z.mul(55)) : vec3(pg.x.mul(55), pg.y.mul(34), pg.z.mul(15));
  // (On the back of the hand only: across a finger they read as rings round it.)
  const behindKnuckles: N = model ? smoothstep(model.palm.veins[1], model.palm.veins[0], dot(foldedPg().sub(v3(model.palm.origin)), v3(model.palm.along))) : float(1);
  const vein: N = ridge(mx_noise_float(veinAt.add(3.3)), 0.08).mul(back).mul(smoothstep(0.2, 0.0, crease)).mul(smoothstep(0.4, 0.0, tip)).mul(hand ? float(1).sub(zone) : 0.5).mul(behindKnuckles);
  c = mix(c, color(0x5e5048), vein.mul(tone.veins));
  // The hands' wrist a touch more olive; the feet dusty low down.
  const grime: N = mottle.mul(0.5).add(0.5);
  c = mix(c, color(tone.zone), hand ? zone.mul(back).mul(0.35) : zone.mul(grime).mul(0.3));
  // Knuckles: darker skin, blood nearer the surface there, at the tips and down in the creases.
  const knuckle: N = crease.mul(exp(coord.div(0.0088).pow(2).negate()));
  c = mix(c, color(tone.knuckle), knuckle.mul(tone.knuckleDark));
  c = mix(c, color(tone.flush), max(max(knuckle.mul(0.3), tip.mul(0.42)), float(1).sub(open).mul(0.4)));
  // Effort: knuckles blanch a little when the swing pulls hardest.
  // Stretched over the bent joints the skin is paler; more so as the grip tightens.
  if (hand) c = mix(c, color(0xb48c78), knuckle.mul((u.grip as N).mul(0.3).add(0.14)));
  // Skin folds over each joint: a few wavering dark lines, densest on the joint.
  // (Each line comes and goes along its length, or they would rule the finger like a comb.)
  const wavering: N = hand ? coord.add(blotch.mul(0.0008)).add(baked(240, 2.2).mul(0.0009)) : coord.add(blotch.mul(0.0007));
  const fold: N = wavering.mul(TAU / tone.fold.period);
  const broken: N = smoothstep(-0.25, 0.3, noise3d(hand ? pg.mul(190) : pg.mul(330).add(coord.mul(900))));
  const foldLines: N = sin(fold).mul(0.5).add(0.5).pow(tone.fold.sharp).mul(broken).mul(smoothstep(AA_FADE[1], AA_FADE[0], fwidth(fold)));
  const foldMask: N = crease.mul(exp(coord.div(tone.fold.reach).pow(2).negate()));
  c = mix(c, color(tone.fold.color), foldLines.mul(foldMask).mul(tone.fold.dark));
  const palmCrease: N = model ? palmCreases(model.palm, palmar) : float(0);
  if (model) {
    // (Not quite black: some light comes round through the flesh beside the digit that shades it.)
    const lit: N = fingerShadow(u, model.shades).mul(1 - SHADOW_LEAK).add(SHADOW_LEAK);
    m.receivedShadowNode = ((shadow: N): N => shadow.mul(lit)) as unknown as typeof m.receivedShadowNode;
  }
  c = mix(c, color(tone.fold.color), palmCrease.mul(0.4));
  // Nails, in the nail's own (u, v): a finger's rounder at the cuticle, squarer at the free edge.
  const nu: N = nl.x;
  const nv: N = nl.y;
  // The thumb's nail is the one seen large: THUMB_NAIL.
  const thumb: N = nl.w;
  /** A finger's (or toe's) value, or the thumb's own on the thumb; the feet's shader has no thumb in it. */
  const own = (finger: N, thumbs: N): N => (hand ? mix(finger, thumbs, thumb) : finger);
  const either = (finger: number, thumbs: number): N => own(float(finger), float(thumbs));
  const differs = (key: 'moonShare' | 'freeShare' | 'raise' | 'bow' | 'fold'): N => either(tone.nail[key], THUMB_NAIL[key]);
  /** 1 along the middle of the plate, 0 at its sides. */
  const across: N = float(1).sub(nv.mul(nv));
  const outline: N = float(1)
    .sub(abs(nv).pow(either(hand ? 3.2 : 2.6, THUMB_NAIL.side)))
    .sub(abs(nu).pow(mix(float(2.3), either(hand ? 4.5 : 3.1, THUMB_NAIL.tip), step(0, nu))));
  const edge: N = fwidth(outline).max(1e-4);
  const plate: N = smoothstep(edge.negate(), edge, outline).mul(nl.z);
  // (The thumb's plate rises more gently: a sharp step in the bump drew a dotted rim round it.)
  const raised: N = smoothstep(either(-0.14, -0.34), either(0.02, 0.08), outline).mul(nl.z);
  const nailFold: N = smoothstep(either(-0.6, -0.85), -0.05, outline).mul(float(1).sub(plate)).mul(nl.z).mul(smoothstep(0.75, 0.3, nu));
  // The free edge: on a finger a band across the end; on the thumb a thin crescent that follows the
  // end of the plate round, soft where it meets the bed (a straight white bar read as paint).
  const acrossEnd: N = smoothstep(0.0, 0.06, nu.sub(float(0.87).sub(nv.mul(nv).mul(0.1))));
  // (Only round the end: begun further back it ran along the side of the plate as a straight line.)
  const crescent: N = smoothstep(THUMB_NAIL.crescent[0], THUMB_NAIL.crescent[1], outline).mul(smoothstep(0.62, 0.88, nu));
  const freeEdge: N = own(acrossEnd, crescent).mul(plate);
  const moonAt: N = vec2(nu.add(either(1.5, 1.28)), nv.mul(either(0.8, 0.85))).length().sub(either(0.8, 0.76));
  const halfMoon: N = smoothstep(either(tone.nail.moonEdge[0], 0.16), either(tone.nail.moonEdge[1], -0.14), moonAt).mul(plate);
  // (The thumb's fold the deeper: without it the plate sat on the skin like a sticker.)
  c = mix(c, color(tone.fold.color), nailFold.mul(tone.nail.rim).mul(either(1, THUMB_NAIL.rim)));
  let bed: N = mix(color(tone.nail.color), color(tone.nail.moon), halfMoon.mul(differs('moonShare')));
  bed = mix(bed, own(color(tone.nail.free), color(THUMB_NAIL.free)), freeEdge.mul(differs('freeShare')));
  // The thumb's bed is bowed: darker down its sides, with the blood's pink gathering toward the tip.
  if (hand) {
    const bowed: N = mix(float(0.84), float(1.07), across.max(0));
    const blush: N = mix(vec3(1, 1, 1), vec3(1.07, 0.95, 0.94), smoothstep(-0.2, 0.7, nu).mul(float(1).sub(freeEdge)));
    bed = bed.mul(mix(vec3(1, 1, 1), blush.mul(bowed), thumb));
  }
  c = mix(c, bed.mul(mottle.mul(0.04).add(1)), plate.mul(tone.nail.plate));
  // Creases and contact: less light gets in, and what does comes back redder.
  // (Kept light: deep red-brown crevices drew the fingers as separate sausages.)
  c = c.mul(mix(vec3(...tone.crevice), vec3(1, 1, 1), open));
  c = c.mul(float(1).sub(contact.mul(0.4)));
  m.colorNode = c;
  // A hand in shade is still warm: light comes back off the ground and through the flesh itself.
  // (Too little to show on sunlit skin; without it a shaded hand turned the grey-blue of the sky.)
  if (hand) m.emissiveNode = c.mul(vec3(...SHADE_WARMTH));
  m.aoNode = open.mul(0.5).add(0.5).mul(float(1).sub(contact.mul(0.55)));
  // Relief: a net of fine furrows (two families of lines), a little grain, the fold lines, veins
  // barely raised; the nail plate proud of its fold, bowed across, finely ridged along.
  const lines = (offset: number): N => {
    const q: N = pg.mul(900).add(offset);
    return ridge(noise3d(q), 0.3).mul(smoothstep(0.3, 0.14, length(fwidth(q))));
  };
  const furrow: N = lines(0).add(lines(7.7)).mul(float(1).sub(plate));
  const wrinkles: N = foldLines.mul(foldMask).mul(tone.fold.depth).add(palmCrease.mul(-0.0003));
  // On the instep, the cords to the toes: low ridges fanning from the front of the ankle.
  let cords: N = float(0);
  if (!hand) {
    const fl: N = inFrame(bind[BONE.foot]!, true);
    for (const [tx, ty] of TOE_ROOTS) {
      const s: N = fl.y.sub(0.035).div(ty - 0.035);
      const at: N = mix(float(tx * 0.22 - 0.003), float(tx), s);
      cords = cords.add(exp(fl.x.sub(at).div(0.0026).pow(2).negate()).mul(smoothstep(0.15, 0.4, s)).mul(smoothstep(1.02, 0.85, s)));
    }
    cords = cords.mul(back).mul(smoothstep(SOLE_Z + 0.018, SOLE_Z + 0.03, fl.z));
  }
  // (A fingernail's plate is not in the mesh (hand.ts): all its standing and bow is here.)
  const nailRelief: N = raised
    .mul(differs('raise'))
    .add(plate.mul(across).mul(differs('bow')))
    .add(aaSin(nv.mul(40)).mul(plate).mul(0.000004))
    .add(nailFold.mul(differs('fold')));
  m.normalNode = bumpNormal(furrow.mul(tone.furrow).add(aaNoise(650, 3.1, noise3d).mul(0.00002)).add(vein.mul(0.00007)).add(cords.mul(0.0003)).add(wrinkles).add(nailRelief));
  // Matte, drier over the knuckles; nails glossier, a toenail less so.
  m.roughnessNode = mix(mix(float(tone.rough[0]), float(tone.rough[1]), palmar), float(tone.rough[2]), knuckle)
    .mul(baked(260, 1.7).mul(tone.patchy).add(1))
    .add(furrow.mul(0.06))
    .sub(plate.mul(tone.nail.gloss))
    .clamp(0.22, 0.92);
  m.specularIntensity = tone.specular;
  skinLight(m, thin);
  return m;
}

/** What the hands give back in shade, as a share of their own colour. */
const SHADE_WARMTH = [0.05, 0.018, 0.009] as const;
/** The share of the sun a point keeps in another digit's shadow. */
const SHADOW_LEAK = 0.14;
const SKIN_WRAP = [0.09, 0.03, 0.015] as const;
/**
 * The face's, much wider: the low sun is to one side of it, and a narrow terminator ran down the
 * middle, over the nose and lips, each small rise a hard-edged patch (a bump on one
 * side, a bad-looking spot between mouth and nose).
 */
const FACE_WRAP = [0.4, 0.31, 0.26] as const;
/**
 * What the face and neck give back in shade, as a share of their own colour (as the hands do,
 * SHADE_WARMTH): without it the side of the nose away from the sun was a dark blue-edged blot
 * (it made the face look bad).
 */
const FACE_SHADE = [0.075, 0.034, 0.02] as const;
/**
 * Skin whose shadow line is soft and warm: light entering the skin leaves it a little way round
 * the terminator, red furthest (the look of light scattered under the skin, which keeps a lit
 * face from reading as plastic or clay). A wrapped diffuse term per light, after that light's
 * shadow, on top of the SSS material's own translucency (which only shows against the light).
 */
class WrappedSkinMaterial extends THREE.MeshSSSNodeMaterial {
  constructor(parameters?: THREE.MeshSSSNodeMaterialParameters, private readonly wrap: readonly [number, number, number] = SKIN_WRAP) {
    super(parameters);
  }

  override setupLightingModel(): ReturnType<THREE.MeshSSSNodeMaterial['setupLightingModel']> {
    const model = super.setupLightingModel();
    const direct = model.direct.bind(model);
    model.direct = (input, builder) => {
      direct(input, builder);
      const l = input as unknown as { lightDirection: N; lightColor: N; reflectedLight: { directDiffuse: N } };
      const nl: N = normalView.dot(l.lightDirection);
      const w: N = vec3(...this.wrap);
      const wrapped: N = nl.add(w).div(w.add(1)).clamp(0, 1).sub(nl.clamp(0, 1));
      l.reflectedLight.directDiffuse.addAssign(wrapped.mul(l.lightColor).mul((diffuseColor as N).rgb).mul(1 / Math.PI));
    };
    return model;
  }
}

/** The rider's left-right axis in the world (the seat's own x), set each frame by the rider. */
export const RIDER_SIDE = uniform(new THREE.Vector3(1, 0, 0));
/** The lean toward the sun's side that both eyes are lit with (as a share of the normal). */
const EYE_LEAN = 0.3;
/**
 * The two eyes are lit as mirror images of each other. The low sun stands to one side, so it lit one eye's inner corner and the other's outer
 * one, and shapes that are exact mirror images looked different. Round the eyes `much` of the
 * normal's (view space) left-right lean is replaced by the same small lean toward the sun on both:
 * what is left, up, down and forward, is theirs alike.
 */
const evenSides = (normal: N, much: N | number): N => {
  const side: N = cameraViewMatrix.mul(vec4(RIDER_SIDE, 0)).xyz.normalize();
  const lean: N = sign(dot(SUN, RIDER_SIDE)).mul(EYE_LEAN);
  return normal.sub(side.mul(normal.dot(side).sub(lean).mul(much))).normalize();
};

/**
 * The face. Everything finer than the mesh is drawn from the position in the head's own frame
 * (body.ts FACE): skin varied at several scales, flushed at cheeks, nose, ears and chin, darker round
 * the eyes; kohl hugging the lid margins, the lid crease, the caruncle; brows of hair strokes that
 * rise at the inner end, run along the arch and fall at the tail; a hairline of fine hairs over a
 * wavering edge; lips coloured from their own volumes (cupid's bow, a pale roll above the upper,
 * darker toward the line of the mouth); dark nostrils and the crease round the wings.
 * Strokes and lines fade to their mean where they would be thinner than a pixel.
 */
export function createFaceMaterial(head: BoneFrame): THREE.MeshSSSNodeMaterial {
  const m = new WrappedSkinMaterial({ metalness: 0 }, FACE_WRAP);
  const hl: N = inFrame(head, true);
  const ax: N = hl.x;
  const front: N = smoothstep(-0.045, -0.07, hl.z);
  const mottle: N = n3(110);
  const blotch: N = n3(38, 5.1);
  const broad: N = n3(9, 8.3);
  const blob = (x: number, y: number, z: number, r: number): N => exp(hl.sub(vec3(x, y, z)).length().div(r).pow(2).negate());
  const E = FACE.eye;
  const Ld = FACE.lids;

  // Skin.
  let c: N = color(SKIN.base).mul(mottle.mul(0.03).add(1)).mul(blotch.mul(0.05).add(1)).mul(broad.mul(0.04).add(1));
  c = mix(c, color(0x9c7a58), smoothstep(0.19, 0.25, hl.y).mul(0.22).mul(broad.mul(0.3).add(0.7)));
  c = c.mul(aaNoise(520, 6.6).mul(0.035).add(1));
  // (The cheeks' flush over the cheekbones, clear of the nose: lower and nearer it, in the nose's
  // shadow it read as a red blotch beside the nostril.)
  const flush: N = blob(FACE.cheek.x + 0.006, FACE.cheek.y - 0.002, FACE.cheek.z + 0.006, 0.02)
    .mul(0.5)
    .add(blob(0, FACE.tip.y, FACE.tip.z + 0.002, 0.012).mul(0.3))
    .add(blob(0.079, 0.19, 0.01, 0.028).mul(0.75))
    .add(blob(0, FACE.chin.y, FACE.chin.z + 0.003, 0.014).mul(0.25));
  // (No small flush on the nose's wings: with their crease and the nostrils it read as red blotches.)
  c = mix(c, color(SKIN.flush), flush.min(1).mul(0.4));
  // The neck the hands' tone, and matte (NECK_SPECULAR): lighter and glossier it caught the sky
  // at a grazing angle and read as a pale grey stalk.
  const neck: N = smoothstep(0.1, 0.07, hl.y);
  c = mix(c, color(HAND.base), neck);
  const under: N = blob(E.x - 0.006, E.y - 0.0105, E.z - 0.009, 0.009).add(blob(E.x - 0.016, E.y + 0.001, E.z - 0.004, 0.006)).min(1);
  c = mix(c, color(0x6c4a40), under.mul(0.12));
  // A little darker round the mouth, as brown skin often is.
  c = mix(c, color(0x7a5444), blob(0, FACE.mouth.y, FACE.mouth.z + 0.002, 0.022).mul(0.16));

  // Lids, in the tilted almond of the opening (rho = 1 on the margin).
  const ct = Math.cos(Ld.tilt), st = Math.sin(Ld.tilt);
  const ex: N = hl.x.sub(E.x), ey: N = hl.y.sub(E.y - Ld.drop);
  const lu: N = ex.mul(ct).add(ey.mul(st));
  const lv: N = ey.mul(ct).sub(ex.mul(st));
  const rho: N = vec2(lu.div(Ld.hw), lv.div(Ld.hh)).length();
  const eyeFront: N = smoothstep(-0.075, -0.085, hl.z);
  const upperSide: N = smoothstep(-0.2, 0.25, lv.div(Ld.hh));
  const outer: N = smoothstep(0, Ld.hw, lu);
  const kohlUp: N = smoothstep(mix(float(1.3), float(1.55), outer), float(1.02), rho).mul(upperSide);
  const kohlLo: N = smoothstep(1.2, 1.0, rho).mul(float(1).sub(upperSide)).mul(0.7);
  // (The dark of the upper margin goes down with the lid: left behind it drew the eye's outline round a shut lid.)
  const kohl: N = max(kohlUp.mul(EYES_SHUT.mul(0.8).oneMinus()), kohlLo).mul(eyeFront);
  const crease: N = exp(rho.sub(1.75).div(0.12).pow(2).negate()).mul(upperSide).mul(eyeFront).mul(smoothstep(1.0, 0.6, abs(lu.div(Ld.hw))));
  c = mix(c, color(SKIN.shade), crease.mul(0.22));
  c = mix(c, color(0xb06a62), blob(E.x - Ld.hw * 0.93, E.y - Ld.drop, E.z - 0.007, 0.0022).mul(0.75));
  c = mix(c, color(0x120b09), kohl.mul(0.92));

  // Brows: three families of strokes (inner end rising, the arch, the tail falling).
  // (Placed from the eye, so they move with it.)
  const u: N = ax.sub(E.x - 0.0166).div(0.0452);
  const browC: N = float(FACE.browY - 0.0012).add(sin(u.clamp(0, 1).pow(1.2).mul(Math.PI)).mul(0.0048));
  const browH: N = mix(float(0.0056), float(0.002), smoothstep(0.1, 1, u));
  const inBrow: N = smoothstep(1.0, 0.5, abs(hl.y.sub(browC)).div(browH).add(n3(260, 4.2).mul(0.15))).mul(smoothstep(-0.04, 0.1, u)).mul(smoothstep(1.06, 0.9, u)).mul(front);
  const family = (theta: number, seed: number): N => {
    const cs = Math.cos(theta), sn = Math.sin(theta);
    const qa: N = hl.y.mul(cs).sub(ax.mul(sn)).mul(2600);
    const ql: N = ax.mul(cs).add(hl.y.mul(sn)).mul(260);
    const a: N = smoothstep(0.1, 0.5, mx_noise_float(vec3(qa, ql, seed)));
    const b: N = smoothstep(0.15, 0.55, mx_noise_float(vec3(qa.mul(0.83).add(3.3), ql.mul(1.2), seed + 4.4)));
    return mix(float(0.42), max(a, b), smoothstep(0.6, 0.3, fwidth(qa)));
  };
  const hairs: N = mix(mix(family(0.3, 7.1), family(1.2, 3.7), smoothstep(0.32, 0.12, u)), family(-0.28, 5.3), smoothstep(0.55, 0.8, u));
  const brow: N = inBrow.mul(hairs.mul(0.6).add(0.4));
  c = mix(c, color(0x160f0b), brow.mul(0.93));

  // The scalp under the hair: skin showing less and less through the roots, streaked the way they
  // are combed, with the parting; the hairs standing out of it are hairline.ts's. (A
  // scalloped dark band with a patch of mirrored dots read as a wig's rim.) Not
  // folded to one side: a mirrored pattern showed at the middle.
  const Lh = FACE.hairline;
  const hu: N = inFrame(head);
  const hairE: N = vec3(hu.x.div(Lh.rx), hu.y.sub(Lh.y).div(Lh.ry), hu.z.sub(Lh.z).div(Lh.rz)).length();
  const rim: N = hairE.add(n3(45, 1.3).mul(0.026)).add(n3(140, 2.9).mul(0.016)).add(n3(420, 5.1).mul(0.008));
  // (Fine across the way the hair lies, long along it: up and back over the forehead, back at the
  // temples.)
  const front0: N = vec3(hu.x.mul(1500), hu.y.add(hu.z).mul(150), 0.0);
  const side0: N = vec3(hu.y.mul(1500), hu.z.mul(150), 3.0);
  const q0: N = mix(front0, side0, smoothstep(0.046, 0.062, ax));
  const streak: N = mix(float(0), mx_noise_float(q0), smoothstep(0.9, 0.4, length(fwidth(q0))));
  const grown: N = smoothstep(0.93, 1.1, rim);
  // (Faint, wandering a little, its edges broken: bright and ruled it read as a seam.)
  const partLine: N = exp(hu.x.add(n3(170, 6.2).mul(0.0007)).div(0.0007).pow(2).negate()).mul(smoothstep(0.262, 0.285, hu.y));
  const hairline: N = grown
    .pow(1.4)
    .add(streak.mul(0.55).mul(grown.mul(float(1).sub(grown)).mul(3).add(grown.mul(0.2))))
    .clamp(0, 1)
    .mul(smoothstep(0.17, 0.2, hl.y))
    .mul(float(1).sub(partLine.mul(0.24)));
  c = mix(c, color(0x17100c), hairline.mul(0.96));

  // Lips: the red of each lip inside its outline seen from the front (a bowed upper border with
  // two peaks and a dip, fullest in the middle, thinning to the corners), darker toward the line
  // of the mouth; a pale roll along the upper border; the corners shaded.
  const M = FACE.mouth;
  const along: N = ax.div(M.cornerX).clamp(0, 1);
  // The line between the lips, rising to the corners (body.ts mouthRise).
  const line: N = along.pow(2).mul(M.lift).add(M.y);
  const bow: N = exp(ax.sub(0.0052).div(0.0032).pow(2).negate()).mul(0.0009).sub(exp(ax.div(0.0022).pow(2).negate()).mul(0.0006));
  const upTop: N = line.add(float(M.upper).mul(float(1).sub(along.pow(2.2)).max(0).pow(0.55))).add(bow);
  const loBot: N = line.sub(float(M.lower).mul(float(1).sub(along.pow(2.4)).max(0).pow(0.6)));
  const lipFront: N = smoothstep(-0.086, -0.096, hl.z);
  const edgeW: N = fwidth(hl.y).max(0.00025);
  const upper: N = smoothstep(upTop.add(edgeW), upTop.sub(edgeW), hl.y).mul(step(line, hl.y));
  const lower: N = smoothstep(loBot.sub(edgeW), loBot.add(edgeW), hl.y).mul(step(hl.y, line));
  const lip: N = max(upper, lower).mul(lipFront).mul(smoothstep(M.cornerX + 0.0008, M.cornerX - 0.0015, ax));
  const roll: N = exp(hl.y.sub(upTop.add(0.0007)).div(0.0007).pow(2).negate()).mul(lipFront).mul(smoothstep(M.cornerX, M.cornerX * 0.6, ax));
  c = mix(c, c.mul(1.1), roll.mul(0.18));
  const lipTone: N = mix(color(0x984a46), color(0xb05e56), lower).mul(mottle.mul(0.06).add(1));
  const toLine: N = exp(hl.y.sub(line).div(0.0024).pow(2).negate());
  c = mix(c, mix(lipTone, color(0x6a302c), toLine.mul(0.45)), lip.mul(0.86));
  // The fuller middle of the lower lip, paler where it rounds out into the light.
  const pout: N = exp(vec2(ax.div(0.0085), hl.y.sub(M.y - 0.0052).div(0.0026)).length().pow(2).negate()).mul(lip);
  c = mix(c, color(0xc47a70), pout.mul(0.4));
  // The line itself, fine in the middle and deepening into the lifted corners.
  const mouthLine: N = exp(hl.y.sub(line).div(along.mul(0.00025).add(0.00045)).pow(2).negate()).mul(smoothstep(M.cornerX + 0.0012, M.cornerX - 0.002, ax)).mul(lipFront);
  c = mix(c, color(0x35171a), mouthLine.mul(0.72));
  c = mix(c, color(SKIN.shade), blob(M.cornerX + 0.0012, M.y + M.lift + 0.0004, -0.094, 0.0026).mul(0.18));

  // Nose: dark nostrils, the crease round each wing; the bowl of the ear.
  const Nn = FACE.nostril;
  const nostril: N = blob(Nn.x, Nn.y, Nn.z, 0.0027);
  c = mix(c, color(0x2c1713), nostril.mul(0.85));
  const alaQ: N = vec3(ax.sub(FACE.ala.x).div(0.0066), hl.y.sub(FACE.ala.y).div(0.0068), hl.z.sub(FACE.ala.z).div(0.0088)).length();
  c = mix(c, color(SKIN.shade), exp(alaQ.sub(1.12).div(0.12).pow(2).negate()).mul(smoothstep(0.009, 0.014, ax)).mul(smoothstep(FACE.ala.y - 0.004, FACE.ala.y + 0.001, hl.y)).mul(front).mul(0.18));
  c = mix(c, color(0x6e3a30), blob(0.0806, 0.1855, 0.0075, 0.006).mul(0.35));


  // Oilier forehead and nose; moist lips; matte hair.
  const tzone: N = blob(0, 0.235, -0.1, 0.035).add(blob(0, FACE.tip.y + 0.012, FACE.tip.z + 0.008, 0.02)).min(1);
  let rough: N = mix(float(0.62), float(0.48), tzone).add(mottle.mul(0.04)).add(aaNoise(1100, 3.3).mul(0.06));
  rough = mix(rough, mix(float(0.46), float(0.36), lower), lip);
  rough = mix(rough, float(0.62), max(brow, hairline));
  rough = mix(rough, float(0.74), neck);
  m.roughnessNode = rough;
  // (Under the hair no shine of skin, nor light through it: the scalp read orange against the light.)
  m.specularIntensityNode = mix(float(0.45), float(NECK_SPECULAR), neck).mul(hairline.mul(0.75).oneMinus());
  // Relief finer than the mesh: the philtrum's two columns, the fold from the nose's wing toward
  // the corner of the mouth, the roll along the upper lip's border, pores (pits about half a
  // millimetre apart, faded where one would be under a few pixels), fine noise.
  const philtrum: N = exp(ax.sub(0.0047).div(0.0017).pow(2).negate())
    .mul(smoothstep(FACE.nostril.y - 0.0005, FACE.nostril.y - 0.0035, hl.y))
    .mul(smoothstep(M.y + M.upper, M.y + M.upper + 0.002, hl.y))
    .mul(front);
  const nlA = { x: FACE.ala.x + 0.0058, y: FACE.ala.y - 0.001 }, nlB = { x: M.cornerX + 0.0055, y: M.y - 0.005 };
  const nlL = Math.hypot(nlB.x - nlA.x, nlB.y - nlA.y);
  const nlU = { x: (nlB.x - nlA.x) / nlL, y: (nlB.y - nlA.y) / nlL };
  const nlT: N = ax.sub(nlA.x).mul(nlU.x).add(hl.y.sub(nlA.y).mul(nlU.y)).div(nlL).clamp(0, 1);
  const nlD: N = vec2(ax.sub(nlT.mul(nlL * nlU.x).add(nlA.x)), hl.y.sub(nlT.mul(nlL * nlU.y).add(nlA.y))).length();
  const nasolabial: N = exp(nlD.div(0.0024).pow(2).negate()).mul(smoothstep(0, 0.2, nlT)).mul(smoothstep(1, 0.7, nlT)).mul(front);
  c = mix(c, color(SKIN.shade), nasolabial.mul(0.04));
  m.colorNode = c;
  m.emissiveNode = c.mul(vec3(...FACE_SHADE));
  const pq: N = pg.mul(1800);
  const pore: N = smoothstep(0.3, 0.06, mx_worley_noise_float(pq)).mul(smoothstep(0.45, 0.22, length(fwidth(pq)))).mul(float(1).sub(lip));
  m.roughnessNode = (m.roughnessNode as N).add(pore.mul(0.08));
  const pores: N = aaNoise(1500).mul(0.00003).add(aaNoise(420, 2.0).mul(0.00004)).mul(float(1).sub(lip)).sub(pore.mul(0.00003));
  const lipLines: N = aaSin(hl.x.mul(TAU / 0.0011).add(blotch.mul(9)).add(hl.y.mul(400))).mul(aaNoise(900, 1.1).mul(0.5).add(0.5)).mul(0.000004).mul(lip);
  // (Each eye and its lids, fading out over the socket: ending sharply it drew an oval round the
  // shaded eye.)
  const socket: N = smoothstep(1.5, 0.45, vec2(ax.sub(E.x).div(0.0185), hl.y.sub(E.y).div(0.012)).length()).mul(eyeFront);
  m.normalNode = evenSides(bumpNormal(pores.add(lipLines).add(brow.mul(0.00006)).sub(crease.mul(0.0002)).add(philtrum.mul(0.00004)).sub(nasolabial.mul(0.0001)).add(roll.mul(0.00004))), socket.mul(0.92));
  skinLight(m);
  // Light through the ears; none through the nostrils' shadow.
  m.thicknessColorNode = (m.thicknessColorNode as N).mul(blob(0.08, 0.19, 0.015, 0.025).mul(1.5).add(1)).mul(float(1).sub(nostril)).mul(float(1).sub(hairline));
  // The eye camera sits inside the head: wherever the surface bulges back across a ray from the
  // eye (brows, lids, ears, jaw over the throat) its outer side faced the lens and was drawn as
  // dark and skin-coloured shards hanging in the sky. In the eyes view the head is not drawn
  // within a forearm's length of the lens; its shadow (the light's camera is far) still falls.
  m.maskNode = FACE_IN_EYES.lessThan(0.5).or(positionWorld.distance(cameraPosition).greaterThan(0.4));
  m.maskShadowNode = bool(true);
  return m;
}

/** 1 while the camera is the rider's own eyes (set each frame by the rider): the face hides from it. */
export const FACE_IN_EYES = uniform(0);

/** The air and the cloth's slow sway at one instant: this frame's, or the last one's for motion vectors. */
interface Air {
  wind: N;
  flutter: N;
  drift: N;
  sway: N;
  scarf: N;
  flare: N;
  puff: N;
}
const airOf = (u: RiderUniforms, previous: boolean): Air =>
  previous
    ? { wind: u.windPrev as N, flutter: u.flutterPrev as N, drift: u.driftPrev as N, sway: u.swayPrev as N, scarf: u.scarfPrev as N, flare: u.flarePrev as N, puff: u.puffPrev as N }
    : { wind: u.wind as N, flutter: u.flutter as N, drift: u.drift as N, sway: u.sway as N, scarf: u.scarf as N, flare: u.flare as N, puff: u.puff as N };

/**
 * The air's direction (unit) and which way the cloth faces it, 0 windward .. 1 lee: in the vertex
 * stage from the skinned normal, per pixel from `n` (clothNormal).
 */
function windSide(air: Air, n: N = normalLocal): { dir: N; facing: N; lee: N } {
  const w: N = air.wind.xyz;
  const dir: N = w.div(w.length().max(0.05));
  const facing: N = dot(n, dir);
  return { dir, facing, lee: smoothstep(-0.35, 0.45, facing) };
}

/**
 * The skinned normal interpolated per pixel, for the moving cloth's normal. Its height above the
 * still cloth is evaluated again per pixel from it: a height interpolated from the vertices has a
 * slope that is constant over each triangle and jumps at its edges, which the bump drew as flat
 * facets (the folds of air are centimetres high). Factors that vary only with the cloth's
 * per-vertex rig (how loose it is there) are held constant in the slope: their slope also jumps
 * at every edge where the rig changes, and they change slowly, so the moving folds keep their light.
 */
const clothNormal = (away: N): N => (varying(away) as N).normalize();

/**
 * The way loose cloth stands off the body, unit (vertex stage): away from the bones under it, the
 * skin weights' blend of each bone's outward direction from its current axis. Not the cloth's own
 * normal, which swings by tens of degrees across every fold of its drape: displaced centimetres
 * along that, each fold's valley turned inside out (jagged dark streaks along the folds of the lap
 * and sleeves). Smooth over the folds and the seams between bones (the weights are smoothed).
 * clothMotion.ts offBody is the same on the CPU.
 */
function offBody(u: RiderUniforms): N {
  const si: N = attribute('skinIndex', 'uvec4');
  const sw: N = attribute('skinWeight', 'vec4');
  const bones = u.bones as unknown as N;
  // (Over the thighs, up: the lap panel lies over both, and about each thigh's own axis its two
  // halves parted down the middle between them.)
  // (Near the axis, where the outward direction spins round, it turns to the axis: OFF_BODY_CORE.)
  const away = (i: N): N => {
    const d: N = positionLocal.sub(bones.element(i.mul(2)).xyz);
    const y: N = bones.element(i.mul(2).add(1)).xyz;
    const r: N = d.sub(y.mul(dot(d, y)));
    const l: N = r.length();
    const core: N = float(1).sub(l.div(OFF_BODY_CORE)).max(0).mul(dot(normalLocal, y));
    const out: N = r.div(l.max(OFF_BODY_CORE)).add(y.mul(core));
    return select(i.equal(BONE.thigh).or(i.equal(BONE.thigh + LEFT)), out.add(vec3(0, 2, 0)).normalize(), out);
  };
  const sum: N = away(si.x).mul(sw.x).add(away(si.y).mul(sw.y)).add(away(si.z).mul(sw.z)).add(away(si.w).mul(sw.w)).add(normalLocal.mul(OFF_BODY_NORMAL));
  return sum.normalize();
}

/**
 * Ripples running along cloth toward its free edge, -1..1: two trains of unequal length and
 * speed (`along`, `across` in metres), their fronts bent by `warp`, so they merge and part like
 * cloth instead of marching like a flag's (FLUTTER_RATES keep both whole where the phase wraps).
 */
function hemWaves(along: N, across: N, air: Air, warp: N): N {
  const a: N = along.mul(TAU / 0.21).add(across.mul(11)).sub(air.flutter).add(warp);
  const b: N = along.mul(TAU / 0.118).sub(across.mul(17)).sub(air.flutter.mul(FLUTTER_RATES.second)).add(warp.mul(1.6));
  return sin(a).mul(0.62).add(sin(b).mul(0.38));
}

/** The ripples carried over fitted cloth with the air (DRIFT_WAVES), -1..1. */
function skinWaves(air: Air, warp: N): N {
  const q: N = pg.sub(air.drift).mul(TAU / DRIFT_WRAP);
  const [k1, k2, k3] = DRIFT_WAVES;
  // They come in patches a hand's breadth across that drift along too: the air is never even.
  const patch: N = sin(dot(q, vec3(k3[0], k3[1], k3[2])).add(warp.mul(0.7))).mul(0.45).add(0.55);
  return sin(dot(q, vec3(k1[0], k1[1], k1[2])).add(warp)).mul(0.6).add(sin(dot(q, vec3(k2[0], k2[1], k2[2])).add(warp.mul(1.5))).mul(0.4)).mul(patch);
}

/** A length `lever` (m) turned about its hinge by the sway angles (x, z): out and up (clothSim.ts, swayOffset). */
const swung = (angles: N, lever: N): N => vec3(sin(angles.x), float(1).sub(cos(angles.x).mul(cos(angles.y))), sin(angles.y)).mul(lever);
/** A direction turned as swung turns the hanging cloth: back by angles.y, then out to the side by angles.x (clothMotion.ts turnedWith). */
const turnedWith = (v: N, angles: N): N => {
  const cx: N = cos(angles.x), sx: N = sin(angles.x), cz: N = cos(angles.y), sz: N = sin(angles.y);
  const y: N = v.y.mul(cz).add(v.z.mul(sz));
  return vec3(v.x.mul(cx).sub(y.mul(sx)), v.x.mul(sx).add(y.mul(cx)), v.z.mul(cz).sub(v.y.mul(sz)));
};

/** aSeam = (seam, swing, lift, held): see clothWind. `SEAM` is 1 on plain cloth, 0 along the garment's seams. */
const seamAttr: N = attribute('aSeam', 'vec4');
const SEAM: N = seamAttr.x;

/**
 * Kurta and suruwal in moving air (clothMotion.ts clothOffset is the same on the CPU). Per vertex
 * (aSeam): `swing` = how far (m) a point of the hanging back panel is from its hinge, bent in, so it
 * follows the panel's pendulum; `lift` = how loose the cloth is there and how freely it can leave
 * the body; `held` = metres along the cloth from where it is held (0 on fitted cloth). The air
 * fills loose cloth on the lee side in slow bulges carried with it, and presses it a little on the
 * windward side; the cloth slides along the body with it; ripples are carried over fitted cloth and
 * run out to the hems. All of it rises and falls with the gusts (`puff`, a spring per fabric:
 * clothSim.ts stepPuff) and with the cloth's lightness. `relief` is the still cloth's own bump.
 *
 * The same displacement is applied to last frame's position with last frame's air (TRAA), and
 * its height is evaluated again per pixel for the normal, so the folds are lit as they move.
 */
function clothWind(m: THREE.NodeMaterial, u: RiderUniforms, relief: N, legs: boolean): void {
  const panel: N = smoothstep(0.0, 0.004, seamAttr.y);
  const hemness: N = smoothstep(0.0, 0.06, seamAttr.w);
  const lift: N = seamAttr.z;
  const body: N = lift.min(1).mul(float(1).sub(panel));
  const warp: N = n3(7, 3.3).mul(2.2);
  const [b1, b2] = BILLOW_WAVES;
  // (clothMotion.ts sleeveness.)
  const sleeve: N = legs ? float(0) : smoothstep(SLEEVE.out[0], SLEEVE.out[1], abs(pg.x)).mul(smoothstep(SLEEVE.up[0], SLEEVE.up[1], pg.y));
  // (Legs have no sleeve: a mix() of three literals is emitted as WGSL abstract floats, which Firefox rejects, so they get the plain 1.)
  const billow: N = legs ? float(1) : mix(float(1), float(SLEEVE.fill), sleeve);
  // (Cloth over the body rises off it more than it sinks into it, least on the windward side,
  // where the air holds it against the body: the troughs are shallow.)
  const ripple = (air: Air, wp: N, lee: N): N => {
    const r: N = mix(skinWaves(air, wp).mul(0.75), hemWaves(seamAttr.w, pg.x, air, wp).add(0.75).mul(0.8).max(-0.05), hemness);
    return r.max(0).add(r.min(0).mul(mix(float(0.25), float(0.5), lee)));
  };
  // (On a sleeve, little of a fast swing's extra fill: w, clothMotion.ts sleeveFill.)
  const puffOf = (air: Air): N => (legs ? air.puff.y : mix(air.puff.x, air.puff.w, sleeve));
  /** The slow bulges of air carried over the cloth, 0..1. */
  const bulgeOf = (air: Air, wp: N): N => {
    const q: N = pg.sub(air.drift).mul(TAU / DRIFT_WRAP);
    return sin(dot(q, vec3(b1[0], b1[1], b1[2])).add(wp.mul(0.6)).add(air.flutter.mul(FLUTTER_RATES.travel)))
      .mul(0.32)
      .add(sin(dot(q, vec3(b2[0], b2[1], b2[2])).add(wp).sub(air.flutter.mul(FLUTTER_RATES.twist))).mul(0.18))
      .add(0.5);
  };
  /** How far the cloth stands off the body per unit of looseness and puff, m: filled on the lee side, pressed on the windward. */
  const fillOf = (air: Air, side: { facing: N; lee: N }, bulge: N): N =>
    air.wind.w.mul(mix(float(0.25), float(1), side.lee)).mul(bulge).mul(CLOTH_GAIN.billow).mul(billow).sub(max(side.facing.negate(), 0).mul(CLOTH_GAIN.pressed));
  /** The ripples' amplitude, m (wrinkles: on loose cloth they stop growing at RIPPLE_LIFT; not at the hems). */
  const ampOf = (air: Air, lee: N): N => {
    const puff: N = puffOf(air);
    return mix(lift.min(RIPPLE_LIFT), lift, hemness)
      .mul(air.wind.w)
      .mul(mix(puff.mul(CLOTH_GAIN.ripple[1]).add(CLOTH_GAIN.ripple[0]), puff.mul(CLOTH_GAIN.hem[1]).add(CLOTH_GAIN.hem[0]), hemness))
      .add(0.001)
      .mul(mix(float(0.55), float(1), lee));
  };
  /**
   * The slack's folds (clothMotion.ts slackFolds): (height, -FOLD_GAIN.trough..1; quadrature, -1..1,
   * for the glide along the body).
   */
  const foldsOf = (air: Air, wp: N): N => {
    const q: N = pg.sub(air.drift).mul(TAU / DRIFT_WRAP);
    const [f1, f2] = FOLD_WAVES;
    const a1: N = dot(q, vec3(f1[0], f1[1], f1[2])).add(wp.mul(0.8)).add(air.flutter.mul(FLUTTER_RATES.travel));
    const a2: N = dot(q, vec3(f2[0], f2[1], f2[2])).add(wp.mul(1.3)).sub(air.flutter.mul(FLUTTER_RATES.travel));
    const h: N = sin(a1).mul(0.6).add(sin(a2).mul(0.4));
    return vec2(h.max(0).add(h.min(0).mul(FOLD_GAIN.trough)), cos(a1).mul(0.6).add(cos(a2).mul(0.4)));
  };
  /** The folds' height, m: on the body's loose cloth (the hems have their own waves), flattened on the windward side. */
  const foldAmpOf = (air: Air, lee: N): N =>
    body.mul(float(1).sub(hemness)).mul(air.wind.w).mul(puffOf(air).mul(FOLD_GAIN.height[1]).add(FOLD_GAIN.height[0])).mul(mix(float(FOLD_GAIN.windward), float(1), lee)).mul(legs ? float(1) : mix(float(1), float(SLEEVE.fold), sleeve));
  const away: N = offBody(u);
  /** (steady part off the body, ripple amplitude, lee), the folds' height now and the slide along the body, m. Vertex stage. */
  const gains = (air: Air): { g: N; fold: N; slide: N } => {
    const side = windSide(air, away);
    const puff: N = puffOf(air);
    const bulge: N = bulgeOf(air, warp);
    const amp: N = foldAmpOf(air, side.lee);
    const f: N = foldsOf(air, warp);
    // (The cloth slides along with the air, most where it is filling, and glides with each passing fold.)
    const slide: N = side.dir
      .sub(away.mul(side.facing))
      .mul(body.mul(puff).mul(air.wind.w).mul(CLOTH_GAIN.slide).mul(bulge.mul(1.2).add(0.4)).add(amp.mul(FOLD_GAIN.glide).mul(f.y)));
    return { g: vec3(body.mul(puff).mul(fillOf(air, side, bulge)), ampOf(air, side.lee), side.lee), fold: amp.mul(f.x), slide };
  };
  const swing = (air: Air): N => swung(air.sway.xy, seamAttr.y);
  const along: N = mix(away, vec3(0, 0, 1), panel);
  const offset = (air: Air, { g, fold, slide }: { g: N; fold: N; slide: N }): N =>
    along.mul(g.x.add(g.y.mul(ripple(air, warp, g.z))).add(fold)).add(slide).add(swing(air));
  // (This frame's gains built once, for the position and the shadow.)
  const now = airOf(u, false);
  const gNow = gains(now);
  const before = airOf(u, true);
  m.positionNode = Fn(() => {
    positionPrevious.addAssign(offset(before, gains(before)));
    return positionLocal.add(offset(now, gNow));
  })();
  // The shadow pass needs no last-frame position.
  m.castShadowPositionNode = positionLocal.add(offset(now, gNow));
  // The normal: the same heights per pixel (clothNormal). (The slow warp of the wave fronts stays
  // per vertex: one noise less per pixel, and its slope barely jumps.)
  const n: N = clothNormal(away);
  const side = windSide(now, n);
  const wp: N = varying(warp);
  const slope: N = slopesOf(relief)
    .add(slopesOf(dot(swing(now), n)))
    .add(slopesOf(fillOf(now, side, bulgeOf(now, wp))).mul(body.mul(puffOf(now))))
    .add(slopesOf(ripple(now, wp, side.lee)).mul(ampOf(now, side.lee)))
    .add(slopesOf(foldsOf(now, wp).x).mul(foldAmpOf(now, side.lee)));
  m.normalNode = bumpSlopes(slope);
}

/**
 * The flared ends of the sleeves and trouser legs, which hang free (flare.ts; clothMotion.ts
 * flareOffset is the same on the CPU): the air across the limb carries the hem off downwind in
 * passing gusts, flaps run down to it, and it swings with the free ends' pendulum; the windward
 * side lies against the limb. Per vertex (aSeam): (1, how far down 0..1, gap to what is under it m,
 * angle round the limb).
 */
function flareWind(m: THREE.NodeMaterial, u: RiderUniforms, relief: N, motion: number): void {
  const t: N = seamAttr.y;
  const gap: N = seamAttr.z;
  const angle: N = seamAttr.w;
  const bones = u.bones as unknown as N;
  const bone: N = (attribute('skinIndex', 'uvec4') as N).x;
  // Out from the limb as it lies now (vertex stage).
  const axis: N = bones.element(bone.mul(2).add(1)).xyz;
  const d: N = positionLocal.sub(bones.element(bone.mul(2)).xyz);
  const radial: N = d.sub(axis.mul(dot(d, axis))).normalize();
  const flapOf = (air: Air, at: N, round: N): N =>
    air.wind.xyz.length().mul(FLARE_GAIN.flap[1]).add(FLARE_GAIN.flap[0]).min(FLARE_GAIN.flapMost)
      .mul(at.mul(at))
      .mul(sin(air.flutter.sub(at.mul(9)).add(round.mul(3))).mul(0.65).add(sin(air.flutter.mul(FLUTTER_RATES.second).sub(at.mul(13)).sub(round.mul(5))).mul(0.35)));
  const offset = (air: Air): N => {
    const w: N = air.wind.xyz;
    const speed: N = w.length();
    const across: N = w.sub(axis.mul(dot(w, axis)));
    const across1: N = across.length();
    const trail: N = speed.mul(FLARE_GAIN.trail).min(FLARE_GAIN.most).mul(across1.div(speed.max(0.05)).min(1)).mul(t.pow(1.5)).div(across1.max(0.3));
    const gust: N = sin(air.flutter.mul(FLUTTER_RATES.travel).add(angle).sub(t.mul(3))).mul(FLARE_GAIN.gust).add(1);
    const free: N = swung(air.flare, t.mul(FLARE_GAIN.lever)).add(across.mul(trail.mul(gust))).add(radial.mul(flapOf(air, t, angle))).mul(motion);
    return free.add(radial.mul(gap.negate().sub(dot(free, radial)).max(0)));
  };
  const now = airOf(u, false);
  const before = airOf(u, true);
  m.positionNode = Fn(() => {
    positionPrevious.addAssign(offset(before));
    return positionLocal.add(offset(now));
  })();
  m.castShadowPositionNode = positionLocal.add(offset(now));
  // (The flaps' own slope per pixel, over the still sheet's normal.)
  // (The angle itself jumps from a whole turn to nothing across one column: its cosine and sine
  // go to the pixels, and it is found again there.)
  const round: N = atan(varying(sin(angle)), varying(cos(angle)));
  m.normalNode = bumpSlopes(slopesOf(relief).add(slopesOf(flapOf(now, varying(t), round).mul(motion))));
  m.side = THREE.DoubleSide;
}

/** Uneven yarn: fine streaks, `across` × `along` cycles per metre in the cloth's own coordinates, faded before they alias. */
function yarn(uvc: N, across: number, along: number, seed: number): N {
  const q: N = vec2(uvc.x.mul(across), uvc.y.mul(along));
  return mx_noise_float(vec3(q, seed)).mul(smoothstep(1.2, 0.5, length(fwidth(q))));
}

/**
 * A sewn seam `dist` metres away (`along` it in metres): the line where the cloth turns under,
 * and a row of stitches either side of it, each stitch 3.2 mm, gone before they alias.
 */
function sewnSeam(dist: N, along: N, mask: N): { line: N; stitch: N } {
  const line: N = exp(dist.div(0.0016).pow(2).negate()).mul(mask);
  const ph: N = along.div(0.0032);
  const dash: N = smoothstep(0.3, 0.1, abs(fract(ph).sub(0.5))).mul(smoothstep(0.5, 0.2, fwidth(ph)));
  return { line, stitch: exp(abs(dist).sub(0.0032).div(0.0007).pow(2).negate()).mul(mask).mul(dash) };
}

/**
 * Folds: rings across the limb at the inside of a bent joint (aCloth.y, scaled by `bendA`) and
 * horizontal bunching at the belly or lap (aCloth.z, by `bendB`), plus fine all-over wrinkles.
 */
function folds(bendA: N, bendB: N, scale: number): N {
  const a: N = attribute('aCloth', 'vec4');
  const seam: N = SEAM;
  const axis: N = attribute('aAxis', 'vec4').xyz;
  const along: N = dot(pg, axis);
  const warp: N = baked(11).mul(3);
  // Smooth (0.5 + 0.5 cos)^2 profile: soft rounded ridges, no cusp.
  const soft = (phase: N): N => cos(phase).mul(0.5).add(0.5).pow(2).sub(0.375);
  const ringFold: N = soft(along.mul(TAU / FOLDS.ring.period).add(warp)).mul(a.y).mul(bendA.mul(0.7).add(0.3)).mul(FOLDS.ring.depth * scale);
  const lapFold: N = soft(pg.y.mul(TAU / FOLDS.lap.period).add(warp.mul(1.3))).mul(a.z).mul(bendB.mul(0.7).add(0.3)).mul(FOLDS.lap.depth * scale);
  // Loose creases everywhere the cloth is not stretched tight: long soft ridges running mostly
  // round the limb, deeper where the cloth is looser (aCloth.w).
  const q: N = pg.sub(axis.mul(along.mul(0.72)));
  const field: N = noise3d(q.mul(FOLDS.crease.scale).add(axis.mul(along.mul(9))));
  const crease: N = ridge(field, FOLDS.crease.width).mul(a.w.mul(0.7).add(0.3)).mul(FOLDS.crease.depth * scale);
  // (Static drape is baked into the geometry: see index.ts.)
  return ringFold.add(crease).mul(seam).add(lapFold);
}

/**
 * Cylinder coordinates (metres round, metres along) about the bone a cloth vertex belongs to:
 * aAxis is the bone's direction and aOrg its origin with a nominal radius in w. The seam (where
 * the angle wraps) runs down the inside of each sleeve, under each thigh and down one side.
 */
function clothUv(): N {
  const axis: N = attribute('aAxis', 'vec4').xyz;
  const org: N = attribute('aOrg', 'vec4');
  const d: N = pg.sub(org.xyz);
  const along: N = dot(d, axis);
  const radial: N = d.sub(axis.mul(along));
  const flat: N = step(0.8, abs(axis.z));
  const side: N = mix(float(1), pg.x.sign(), step(org.w, PRINT.mirroredBelow)).mul(mix(axis.y.sign(), float(1), flat));
  const e1: N = (mix(cross(axis, vec3(0, 0, 1)), cross(vec3(1, 0, 0), axis), flat) as N).normalize().mul(side);
  const e2: N = cross(axis, e1);
  return vec2(atan2(dot(radial, e2) as N, dot(radial, e1) as N).mul(org.w), along);
}

/** Shade in the valleys of the baked drape (aAxis.w, m): up to 35 % darker 6 mm down. */
const drapeShade = (): N => float(1).sub(clamp(attribute('aAxis', 'vec4').w.negate().div(0.006), 0, 1).mul(0.35));

/** Plain weave: two sets of threads, band-limited. */
function weave(pitch: number, depth: number): N {
  const axis: N = attribute('aAxis', 'vec4').xyz;
  const across: N = cross(axis, mix(vec3(0, 0, 1), vec3(1, 0, 0), step(0.8, abs(axis.z)))).normalize();
  return aaSin(dot(pg, across).mul(TAU / pitch)).add(aaSin(dot(pg, axis).mul(TAU / pitch))).mul(depth).mul(SEAM);
}

/**
 * Zari border: gold thread woven in rows of small chevrons (6 mm repeat along the border `t`,
 * 4 mm rows across it, `across` in metres), the ground cloth showing darker between them. The
 * figure fades to its mean as it nears the pixel size, so it never turns to straw or moire.
 */
function zari(t: N, across: N, base: N): N {
  const ph: N = t.div(0.006);
  const zig: N = abs(fract(ph).sub(0.5)).mul(0.006);
  const row: N = across.add(zig).div(0.004);
  const lineW: N = fwidth(row).add(fwidth(ph).mul(0.5));
  const thread: N = smoothstep(0.22, 0.08, abs(fract(row).sub(0.5)).sub(0.25).abs());
  const detail: N = smoothstep(0.6, 0.25, lineW);
  const figure: N = mix(float(0.62), thread, detail);
  const gold: N = mix(color(0xa47a2a), color(0xd3ae58), figure);
  return mix(base.mul(0.6), gold, mix(float(0.75), figure.mul(0.55).add(0.45), detail));
}

/** The outfit's dyes (sRGB): change them here and every part, its seams and sandals follow. */
interface Outfit {
  kurta: number;
  /** The flowers block-printed on the kurta. */
  print: number;
  suruwal: number;
  dupatta: number;
  /** The kurta's own colour, run as a thread inside the dupatta's border and round the sandals. */
  border: number;
}
/** Rani pink with emerald and gold (brighter than the crimson and turmeric used before). */
const OUTFIT: Outfit = { kurta: 0xde1260, print: 0xffd35a, suruwal: 0x0b9768, dupatta: 0x10a875, border: 0xde1260 };
/** A dye shaded (toward black) or faded (toward white) by `t`. */
const shade = (dye: number, t: number): N => color(new THREE.Color(dye).multiplyScalar(1 - t));
const faded = (dye: number, t: number): THREE.Color => new THREE.Color(dye).lerp(new THREE.Color(0xffffff), t);
const fade = (dye: number, t: number): N => color(faded(dye, t));

/** The kurta: dyed cotton, block-printed with small flowers, zari at neck, cuffs and hems. */
export function createTopMaterial(u: RiderUniforms, bind: BoneFrame[], flare?: Flare): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const a: N = attribute('aCloth', 'vec4');
  const rib: N = a.x;
  const uvc: N = clothUv();
  // Dye a little uneven, faded where the cloth is most handled and sunned; the handloom's uneven
  // yarns show as fine streaks along warp and weft.
  const dye: N = baked(5);
  const streak: N = yarn(uvc, 46, 800, 0.7).add(yarn(uvc, 800, 46, 3.1));
  const base: N = color(OUTFIT.kurta).mul(dye.mul(0.09).add(1)).mul(streak.mul(0.07).add(1));
  // Block print: a staggered grid of four-petalled flowers 3 cm apart, each block set down a
  // little off its mark, a little turned and with its own load of ink; a dot between each four.
  const g: N = uvc.div(0.03);
  const row: N = floor(g.y);
  const gx: N = g.x.add(row.mod(2).mul(0.5));
  const id: N = row.mul(12.9898).add(floor(gx).mul(78.233));
  const rnd: N = fract(sin(id).mul(43758.5453));
  const rnd2: N = fract(sin(id.add(1.7)).mul(24634.6345));
  const off: N = vec2(fract(gx), fract(g.y)).sub(0.5).add(vec2(rnd.sub(0.5), rnd2.sub(0.5)).mul(0.1));
  const ang: N = rnd2.sub(0.5).mul(0.6);
  const cell: N = vec2(off.x.mul(cos(ang)).sub(off.y.mul(sin(ang))), off.x.mul(sin(ang)).add(off.y.mul(cos(ang))));
  const r: N = cell.length();
  // Two blocks, not one tiled motif: every third row is printed with a larger six-petalled flower,
  // and each small flower's block was cut a little bigger or smaller than its neighbours.
  const bigRow: N = step(2.5, row.mod(3));
  const petal: N = cos(atan2(cell.y, cell.x).mul(mix(float(4), float(6), bigRow))).mul(0.5).add(0.5);
  const px: N = fwidth(g.y).max(0.004);
  const edge: N = float(0.15).add(petal.mul(0.11)).mul(mix(rnd2.mul(0.24).add(0.84), float(1.3), bigRow));
  const flower: N = smoothstep(edge.add(px), edge.sub(px), r).mul(smoothstep(float(0.04).sub(px), float(0.04).add(px), r));
  const speck: N = smoothstep(float(0.05).add(px), float(0.05).sub(px), vec2(fract(gx.add(0.5)), fract(g.y.add(0.5))).sub(0.5).length());
  // (The ink took unevenly: each block's own load, and patchy within it.)
  const ink: N = rnd.mul(0.35).add(0.65).mul(baked(170, 2.3).mul(0.2).add(0.9));
  const print: N = flower.mul(ink).add(speck.mul(0.55)).min(1).mul(smoothstep(0.45, 0.15, px)).mul(smoothstep(0.5, 1, SEAM));
  // Sewn seams of the body: down each side and along the top of each shoulder.
  const sl: N = inFrame(bind[1]!);
  const torso: N = step(PRINT.torsoFrom, attribute('aOrg', 'vec4').w);
  const side: N = smoothstep(0.1, 0.125, abs(sl.x)).mul(step(sl.y, 0.34)).mul(torso);
  const shoulder: N = smoothstep(0.068, 0.076, abs(sl.x)).mul(step(0.43, sl.y)).mul(torso);
  const sideSeam = sewnSeam(sl.z.sub(0.008), sl.y, side);
  const shoulderSeam = sewnSeam(sl.z.sub(0.012), sl.x, shoulder);
  const sewn: N = max(sideSeam.line, shoulderSeam.line);
  const stitches: N = max(sideSeam.stitch, shoulderSeam.stitch);
  // Trim: cuffs (tagged), the front hem above the knees, the back hem, the neckline.
  const tl: N = inFrame(bind[6]!, true);
  const hem: N = smoothstep(KURTA_HEM - 0.022, KURTA_HEM - 0.019, tl.y);
  const backHem: N = smoothstep(-0.102, -0.106, pg.y).mul(step(0.15, pg.z));
  const { round: ring, scoop: dip } = NECKLINE;
  const round: N = vec2(sl.x, sl.z.sub(ring.z)).length().sub(ring.r);
  const scoop: N = vec3(sl.x.div(dip.rx), sl.y.sub(dip.y).div(dip.ry), sl.z.sub(dip.z).div(dip.rz)).length().sub(1).mul(0.055);
  const neck: N = smoothstep(0.021, 0.017, round.min(scoop)).mul(step(0.36, sl.y));
  const trim: N = max(max(smoothstep(0.3, 0.7, rib), hem), max(backHem, neck));
  const trimT: N = uvc.x.mul(float(1).sub(max(backHem, neck))).add(pg.x.mul(max(backHem, neck)));
  // Across the border: along the arm at the cuffs, up the thigh at the hem, out from the neck.
  const cuffs: N = smoothstep(0.3, 0.7, rib);
  const across: N = mix(mix(mix(pg.y, tl.y, hem), round.min(scoop), neck), uvc.y, cuffs);
  let c: N = mix(base, color(OUTFIT.print), print.mul(0.82));
  c = mix(c, shade(OUTFIT.kurta, 0.7), sewn.mul(0.45));
  c = mix(c, fade(OUTFIT.kurta, 0.2), stitches.mul(0.5));
  c = mix(c, zari(trimT, across, base), trim);
  // A darker corded piping where the border meets the ground cloth.
  const piping: N = trim.mul(float(1).sub(trim)).mul(4).min(1);
  c = mix(c, shade(OUTFIT.kurta, 0.7), piping.mul(0.7));
  m.colorNode = c;
  m.aoNode = drapeShade();
  m.roughnessNode = mix(float(0.84), float(0.5), trim);
  m.metalnessNode = trim.mul(0.35);
  // Cotton sheen, cheaply: a soft lift toward grazing angles instead of the physical sheen lobe.
  m.emissiveNode = shade(OUTFIT.kurta, 0.88).mul(float(1).sub(dot(normalView, positionView.normalize().negate()).abs()).pow(3)).mul(0.6);
  const thread: N = weave(0.0011, 0.000006)
    .add(print.mul(0.00003))
    .add(trim.mul(aaSin(across.mul(TAU / 0.004))).mul(0.00006))
    .add(piping.mul(0.00012))
    .add(streak.mul(0.00002))
    .sub(sewn.mul(0.0003));
  const relief: N = folds(u.elbow as N, u.lap as N, 1).mul(float(1).sub(rib.mul(0.6))).add(thread);
  if (flare) flareWind(m, u, relief, flare.motion);
  else clothWind(m, u, relief, false);
  return m;
}

/**
 * The suruwal: dyed handloom cotton (OUTFIT) with a tone-on-tone woven dot (a dobby butti about
 * 9 mm apart), slubby yarn streaks across the leg, a stitched side seam, a soft sheen; its flared
 * ends carry a woven border. Geometry carries the knee's folds (index.ts).
 */
export function createTrouserMaterial(u: RiderUniforms, bind: BoneFrame[], flare?: Flare): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, sheen: 0.4, sheenRoughness: 0.55, sheenColor: faded(OUTFIT.suruwal, 0.15) });
  const a: N = attribute('aCloth', 'vec4');
  const band: N = smoothstep(0.3, 0.7, a.x);
  const nl: N = inFrame(bind[7]!, true);
  const tl: N = inFrame(bind[6]!, true);
  const uvc: N = clothUv();
  const blot: N = baked(6);
  let c: N = color(OUTFIT.suruwal).mul(blot.mul(0.07).add(1));
  c = mix(c, fade(OUTFIT.suruwal, 0.08), a.y.mul(0.3).mul(blot.mul(0.5).add(0.5)));
  // Slub: thicker, paler lengths of yarn running round the leg (the weft), faded with distance.
  const sq: N = vec2(uvc.x.mul(30), uvc.y.mul(420));
  const slub: N = mx_noise_float(vec3(sq, 0.7)).mul(smoothstep(1.2, 0.5, length(fwidth(sq))));
  // And the warp's own unevenness along the leg, with the hand-washed cotton's soft mottle.
  const warpYarn: N = yarn(uvc, 520, 26, 5.3);
  c = c.mul(slub.mul(0.14).add(1)).mul(warpYarn.mul(0.08).add(1)).mul(baked(55, 8.1).mul(0.05).add(1));
  // Woven butti: small raised dots in a staggered grid, a touch paler and glossier.
  const g: N = uvc.div(0.009);
  const rowI: N = floor(g.y);
  const cell: N = vec2(fract(g.x.add(rowI.mod(2).mul(0.5))), fract(g.y)).sub(0.5);
  const px: N = fwidth(g.y).max(0.002);
  // (Faded where the cylinder mapping stretches, round the knee's end.)
  const fg: N = fwidth(g);
  const stretch: N = max(fg.x.div(fg.y.max(1e-6)), fg.y.div(fg.x.max(1e-6)));
  const dotM: N = smoothstep(float(0.17).add(px), float(0.17).sub(px), cell.length()).mul(smoothstep(0.35, 0.12, px)).mul(smoothstep(4.0, 2.4, stretch)).mul(SEAM);
  c = mix(c, fade(OUTFIT.suruwal, 0.16), dotM.mul(0.45));
  // Side seam down the outside of the thigh and the shin, with its stitching.
  const seamLine = (f: N, len: number): N => exp(f.z.div(0.0016).pow(2).negate()).mul(smoothstep(0.03, 0.05, f.x)).mul(step(0, f.y)).mul(step(f.y, len));
  const sideLine: N = max(seamLine(tl, 0.44), seamLine(nl, SURUWAL_HEM));
  const stitchPh: N = max(tl.y, nl.y).div(0.0032);
  const stitch: N = smoothstep(0.3, 0.1, abs(fract(stitchPh).sub(0.5))).mul(smoothstep(0.5, 0.2, fwidth(stitchPh)));
  // (The side seam only: one down the front of each leg read as a split in it.)
  c = mix(c, shade(OUTFIT.suruwal, 0.55), sideLine.mul(0.45));
  c = mix(c, fade(OUTFIT.suruwal, 0.35), sideLine.mul(stitch).mul(0.5));
  // Dust toward the hems.
  const dust: N = smoothstep(0.25, -0.15, pg.y).mul(blot.mul(-0.5).add(0.5));
  c = mix(c, color(0x8a7450), dust.mul(0.25));
  c = mix(c, zari(atan2(nl.z, nl.x).mul(0.04), nl.y, color(OUTFIT.suruwal)), band);
  m.colorNode = c;
  m.aoNode = drapeShade();
  m.roughnessNode = mix(mix(float(0.86), float(0.7), dotM), float(0.55), band);
  const relief: N = dotM.mul(0.00007).sub(sideLine.mul(0.00035)).add(slub.mul(0.00006)).add(warpYarn.mul(0.00003));
  const bumps: N = folds(u.knee as N, u.lap as N, 0.7).mul(float(1).sub(band)).add(weave(0.0012, 0.00001)).add(relief);
  if (flare) flareWind(m, u, bumps, flare.motion);
  else clothWind(m, u, bumps, true);
  return m;
}

/**
 * The dupatta: light cotton voile with small gold butti and a zari border, gathered in long folds.
 * aRibbon = (across 0..1, how deep in a hollow between creases 0..1, how free of the body 0..1),
 * aRibbonM as dupatta.ts says. The free ends hang along the
 * seat's own down (the apparent gravity of a swing is along its ropes) and trail in the air the
 * rider moves through.
 */
export function createDupattaMaterial(u: RiderUniforms): THREE.MeshSSSNodeMaterial {
  // (The sheen is the voile's soft bloom at grazing angles: without it the folds read as plastic.)
  const m = new THREE.MeshSSSNodeMaterial({ metalness: 0, side: THREE.DoubleSide, sheen: 0.6, sheenRoughness: 0.45, sheenColor: faded(OUTFIT.dupatta, 0.3) });
  const r: N = attribute('aRibbon', 'vec3');
  const q: N = attribute('aRibbonM', 'vec3');
  const blot: N = baked(7, 2.0);
  // A calm, even ground: dyed a touch unevenly, the weave a faint lighter cast along its length.
  let c: N = color(OUTFIT.dupatta).mul(blot.mul(0.05).add(1));
  // Woven butti in the field: small gold dots, 28 mm apart, staggered, as on the kurta's print.
  const g: N = q.xy.div(0.028);
  const rowI: N = floor(g.y);
  const cell: N = vec2(fract(g.x.add(rowI.mod(2).mul(0.5))), fract(g.y)).sub(0.5);
  const px: N = length(fwidth(g)).max(0.002);
  const butti: N = smoothstep(float(0.11).add(px), float(0.11).sub(px), cell.length()).mul(smoothstep(0.3, 0.1, px));
  c = mix(c, color(OUTFIT.print), butti.mul(0.6));
  // A little darker down in the hollows between its creases.
  const hollow: N = r.y;
  c = c.mul(float(1).sub(hollow.mul(0.26)));
  // Border: a 9 mm zari band, the kurta's trim, and a thread of its pink just inside it.
  const edge: N = q.z;
  const ew: N = fwidth(edge).max(0.0002);
  const border: N = smoothstep(float(0.009).add(ew), float(0.009).sub(ew), edge);
  const line: N = smoothstep(float(0.0009).add(ew), float(0.0009).sub(ew), abs(edge.sub(0.0118))).mul(smoothstep(0.004, 0.0015, ew));
  c = mix(c, zari(q.y, edge, color(OUTFIT.dupatta)), border);
  c = mix(c, color(OUTFIT.border), line.mul(0.8));
  m.colorNode = c;
  m.aoNode = float(1).sub(hollow.mul(0.55));
  m.roughnessNode = mix(float(0.86), float(0.5), border);
  m.metalnessNode = border.mul(0.35);
  // Thin voile: the low sun shows through it (warm, the cloth's own colour) when it is behind.
  m.thicknessColorNode = c.mul(0.55);
  m.thicknessDistortionNode = float(0.15);
  m.thicknessAmbientNode = float(0.0);
  m.thicknessAttenuationNode = float(0.6);
  m.thicknessPowerNode = float(2.0);
  m.thicknessScaleNode = float(0.4);
  // Soft long creases from the gathering, wide and shallow (in metres, band-limited), and the
  // threads of the weave as a faded texture.
  // Along the cloth, running straight on from one half into the other (clothMotion.ts scarfOffset).
  const run: N = q.y.mul(step(0, pg.x).mul(2).sub(1));
  const cq: N = vec3(q.x.mul(45), run.mul(6), blot);
  const crinkle: N = noise3d(cq).mul(smoothstep(1.0, 0.35, length(fwidth(cq))));
  const voile: N = aaSin(q.x.mul(TAU / 0.0009)).add(aaSin(q.y.mul(TAU / 0.0009))).mul(0.000003);
  // In the air (clothMotion.ts scarfOffset is the same on the CPU). Each end swings as a pendulum
  // (clothSim.ts) from just past the top of the shoulder (SCARF_HINGE_ALONG), off the back and out behind her,
  // bending in over its first few centimetres; ripples run down it to the tip, larger at the edges, and it twists about its own
  // length as they pass. Where it lies on the body it is only loosely held: it lifts off in slow
  // bulges that travel along it and more at its edges, which flutter (most on the lee side, never
  // into the body, and not through the hair down the back), and slides on it with the air; the
  // loop across the chest swings from the shoulders, sideways and, with the wind behind it,
  // forward off the chest. Same height per pixel for the normal (see clothWind).
  const warp: N = n3(6, 1.3).mul(2.0);
  const nearEdge: N = smoothstep(0.035, 0.0, q.z);
  const free: N = r.z;
  const upper: N = float(1).sub(free);
  // (clothMotion.ts underHair.)
  const hairFree: N = float(1).sub(smoothstep(HAIR_BACK[0], HAIR_BACK[1], pg.z).mul(smoothstep(HAIR_SIDE[1], HAIR_SIDE[0], abs(pg.x))).mul(smoothstep(0.3, 0.36, pg.y)));
  const loopLever: N = max(float(LOOP_TOP).sub(pg.y), 0).mul(smoothstep(0.27, 0.18, q.y));
  /** The free ends' ripple amplitude where it flies (`fly`, 0..1), m. */
  const endsAmp = (air: Air, fly: N): N => fly.mul(air.puff.z.mul(SCARF_GAIN.end[1]).add(SCARF_GAIN.end[0])).mul(air.wind.w);
  /** The free ends' ripples and twist (times endsAmp, m). */
  const endsWave = (air: Air, wp: N): N => {
    const twist: N = r.x.sub(0.5).mul(2).mul(sin(q.y.mul(TAU / 0.33).sub(air.flutter.mul(FLUTTER_RATES.twist)).add(1.3)));
    return hemWaves(q.y.div(SCARF_GAIN.long), q.x, air, wp).mul(nearEdge.mul(0.6).add(1)).add(twist.mul(SCARF_GAIN.twist));
  };
  const fillOf = (air: Air): N => upper.mul(air.puff.z).mul(air.wind.w);
  /**
   * Where it lies on the body, per unit of fill: how far it lifts off (`off`), how far it slides
   * along the body (`slide`), and, per unit of fill squared, how far sliding over the body's curves
   * makes it ride up over them, never into them (`ride`), m.
   */
  const lies = (air: Air, side: { facing: N; lee: N }, wp: N): { off: N; slide: N; ride: N } => {
    const bulge: N = sin(run.mul(TAU / 0.26).sub(air.flutter.mul(FLUTTER_RATES.travel)).add(wp)).mul(0.45).add(0.55);
    const edge: N = nearEdge.mul(hemWaves(run, q.x, air, wp).mul(0.35).add(0.65));
    const slide: N = bulge.mul(1.2).add(0.4).mul(SCARF_GAIN.slide);
    return {
      off: hairFree.mul(mix(float(0.35), float(1), side.lee)).mul(bulge.mul(SCARF_GAIN.lift).add(edge.mul(SCARF_GAIN.edge))),
      slide,
      ride: slide.mul(slide).mul(float(1).sub(side.facing.mul(side.facing))).div(RIDE_UP),
    };
  };
  /** Off the body (never into it) and along it, m. Vertex stage. */
  const held = (air: Air): { lifted: N; slide: N } => {
    const side = windSide(air);
    const fill: N = fillOf(air);
    const l = lies(air, side, warp);
    return { lifted: fill.mul(l.off).add(fill.mul(fill).mul(l.ride)), slide: side.dir.sub(normalLocal.mul(side.facing)).mul(fill.mul(l.slide)) };
  };
  const endAngles = (air: Air): N => mix(air.scarf.zw, air.scarf.xy, step(0, pg.x));
  const swing = (air: Air): N => {
    const drop: N = max(q.y.sub(SCARF_HINGE_ALONG), 0);
    return swung(endAngles(air), drop.mul(drop).div(drop.add(0.05))).add(swung(air.sway.zw, loopLever));
  };
  // (What lies on the body is never swung into it.)
  const carried = (air: Air): N => {
    const s: N = swing(air);
    return s.add(normalLocal.mul(max(dot(s, normalLocal).negate(), 0).mul(upper)));
  };
  // It flutters as a free end where it hangs free and wherever the swing has carried it off the back,
  // its ripples turned with it (on an end streaming level they rise and fall, not run along it).
  const flying = (c: N): N => max(free, smoothstep(SCARF_GAIN.fly[0], SCARF_GAIN.fly[1], dot(c, normalLocal)));
  const sway = (air: Air, h: { lifted: N; slide: N }, c: N = carried(air), fly: N = flying(c)): N => {
    const waves: N = turnedWith(normalLocal, endAngles(air).mul(fly)).mul(endsAmp(air, fly).mul(endsWave(air, warp)));
    return c.add(h.slide).add(normalLocal.mul(h.lifted)).add(waves);
  };
  const now = airOf(u, false);
  const hNow = held(now);
  const cNow: N = carried(now);
  const flyNow: N = flying(cNow);
  const swayNow: N = sway(now, hNow, cNow, flyNow);
  const before = airOf(u, true);
  m.positionNode = Fn(() => {
    positionPrevious.addAssign(sway(before, held(before)));
    return positionLocal.add(swayNow);
  })();
  m.castShadowPositionNode = positionLocal.add(swayNow);
  // The normal: the same heights per pixel (clothNormal).
  const n: N = clothNormal(normalLocal);
  const wp: N = varying(warp);
  const l = lies(now, windSide(now, n), wp);
  const fill: N = fillOf(now);
  const swungOut: N = dot(swing(now), n);
  const slope: N = slopesOf(crinkle.mul(0.0004).add(voile).add(butti.mul(0.00002)).add(border.mul(0.00008)))
    .add(slopesOf(max(swungOut, swungOut.mul(free))))
    .add(slopesOf(l.off).mul(fill))
    .add(slopesOf(l.ride).mul(fill.mul(fill)))
    .add(slopesOf(endsWave(now, wp)).mul(endsAmp(now, varying(flyNow))));
  m.normalNode = bumpSlopes(slope);
  return m;
}

/**
 * ?riderdebug=ids: each garment part one flat colour, the motion kept, so a render shows on screen
 * how far each moves (tools: measure.mjs). Kurta: torso magenta, sleeves red, lap and back panel
 * yellow; suruwal green; dupatta blue where it lies on the body, cyan where it hangs free.
 */
export function garmentIds(kind: 'top' | 'trousers' | 'dupatta'): N {
  if (kind === 'trousers') return vec4(0, 1, 0, 1);
  if (kind === 'dupatta') return vec4(mix(vec3(0, 0, 1), vec3(0, 1, 1), step(0.4, attribute('aRibbon', 'vec3').z)), 1);
  const r: N = attribute('aOrg', 'vec4').w;
  const skirt: N = max(step(0.06, r).mul(step(r, 0.1)), step(0.001, seamAttr.y));
  return vec4(mix(mix(vec3(1, 0, 1), vec3(1, 0, 0), step(r, (PRINT.arm + PRINT.shin) / 2)), vec3(1, 1, 0), skirt), 1);
}

/**
 * What the feet wear (foot.ts, buildFootwear), one mesh. aAcc = (what, ...): the chappal's sole (a
 * tan leather footbed stitched round its rim over a welt dyed to match the kurta and a dark rubber tread), its
 * padded velvet strap with gilt piping and a brass boss over the toe post, and the silver anklet.
 */
export function createFootwearMaterial(bind: BoneFrame[]): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial();
  const a: N = attribute('aAcc', 'vec4');
  const isStrap: N = step(ACC.strap - 0.5, a.x).mul(step(a.x, ACC.strap + 0.5));
  const isMetal: N = step(ACC.chain - 0.5, a.x);
  const fl: N = inFrame(bind[BONE.foot]!, true);
  const grime: N = n3(60).mul(0.5).add(0.5);
  const grain: N = n3(900, 2.2);
  // Sole: the footbed on top, then down the wall the footbed's cut edge, the welt, the tread.
  const depth: N = float(SOLE_Z).sub(fl.z);
  const footbed: N = smoothstep(0.0014, 0.0005, depth);
  const stitchAt: N = atan2(a.w, a.z).mul(140);
  const stitch: N = exp(a.y.sub(0.0032).div(0.0005).pow(2).negate()).mul(smoothstep(-0.1, 0.4, sin(stitchAt))).mul(smoothstep(1.6, 0.8, fwidth(stitchAt))).mul(footbed);
  const leather: N = mix(color(0x8a5c38), color(0x6a4326), grime.mul(0.6)).mul(grain.mul(0.07).add(1));
  const wall: N = mix(mix(color(0x60401f), shade(OUTFIT.kurta, 0.2), smoothstep(0.0032, 0.0036, depth)), color(0x2a221d), smoothstep(0.005, 0.0054, depth));
  let sole: N = mix(wall, mix(leather, color(0xd8c39a), stitch.mul(0.8)), footbed);
  // Dust of the track low on the sole.
  sole = mix(sole, color(0x9a8468), smoothstep(0.004, 0.012, depth).mul(grime).mul(0.45));
  // Strap: velvet to match the kurta, a gilt cord along each edge, a row of stitches inside it.
  const across: N = abs(a.y);
  const piping: N = smoothstep(0.76, 0.82, across);
  const boss: N = a.w.mul(isStrap);
  const sewn: N = a.z.div(0.0026);
  const thread: N = exp(across.sub(0.62).div(0.05).pow(2).negate()).mul(smoothstep(0.3, 0.1, abs(fract(sewn).sub(0.5)))).mul(smoothstep(0.6, 0.25, fwidth(sewn)));
  let strap: N = shade(OUTFIT.kurta, 0.35).mul(grime.mul(0.3).add(0.85));
  strap = mix(strap, color(0xb98a3a), thread.mul(0.6));
  const gilt: N = max(piping, boss);
  strap = mix(strap, color(0xc9a24e), gilt.mul(0.9));
  // Anklet: silver links.
  const link: N = aaSin(a.z.mul(TAU / 0.0026));
  const silver: N = color(0xcfcdc6).mul(link.mul(0.12).add(0.9));
  m.colorNode = mix(mix(sole, strap, isStrap), silver, isMetal);
  m.roughnessNode = mix(mix(mix(float(0.92), float(0.7), footbed), mix(float(0.85), float(0.42), gilt), isStrap), link.mul(0.1).add(0.38), isMetal);
  m.metalnessNode = mix(gilt.mul(isStrap).mul(0.7), float(0.95), isMetal);
  // Velvet's soft lift toward grazing angles.
  const graze: N = float(1).sub(dot(normalView, positionView.normalize().negate()).abs()).pow(3);
  m.emissiveNode = shade(OUTFIT.kurta, 0.85).mul(graze).mul(isStrap).mul(float(1).sub(gilt)).mul(0.7);
  // Relief: leather grain, the stitches sunk in it, the cord standing proud, tread grooves.
  const tread: N = aaSin(fl.y.add(abs(fract(fl.x.div(0.012)).sub(0.5)).mul(0.012)).mul(TAU / 0.006)).mul(smoothstep(0.007, 0.009, depth)).mul(0.0003);
  const soleRelief: N = aaNoise(900, 2.2).mul(0.00003).mul(footbed).sub(stitch.mul(0.00012)).add(tread);
  const strapRelief: N = aaNoise(1800).mul(0.00002).add(piping.mul(0.0002)).sub(thread.mul(0.00008));
  m.normalNode = bumpNormal(mix(soleRelief, strapRelief, isStrap).mul(float(1).sub(isMetal)));
  return m;
}

/**
 * The eye, looking along -z (faceParts.ts eyeGeometry): a wet clear coat over everything; a warm
 * brown iris of radial fibres with a paler collarette, crypts and a dark limbal ring; a small
 * daylight pupil; a warm white going pinker toward the corners with a few fine vessels; the upper
 * lid's shade over the top. And the catchlights, which are what make an eye look alive: a small
 * bright one on the cornea up and to one side of the line of sight, and a faint one low on the
 * other side, placed from the viewer (as a film lights an eye), since the low sun from behind the
 * rider's shoulder leaves her face to the sky.
 */
export function createEyeMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.32, clearcoat: 0.5, clearcoatRoughness: 0.06 });
  const d: N = vec2(pg.x, pg.y.add(0.0003)).length();
  const dir: N = vec2(pg.x, pg.y).div(d.max(1e-5));
  const fibres: N = mx_noise_float(vec3(dir.mul(34), d.mul(180))).mul(0.5).add(0.5);
  const crypts: N = mx_noise_float(vec3(dir.mul(9), d.mul(900).add(6.1)));
  let iris: N = mix(color(0x1c0d06), color(0x3c2111), smoothstep(0.0022, 0.0038, d));
  iris = mix(iris, color(0x55301a), exp(d.sub(0.0034).div(0.0006).pow(2).negate()).mul(0.7));
  iris = iris.mul(fibres.mul(0.6).add(0.7)).mul(crypts.mul(0.14).add(1));
  iris = mix(iris, color(0x100804), smoothstep(0.0048, 0.0059, d));
  let e: N = mix(color(0xa89285), color(0x846354), smoothstep(0.0072, 0.0112, d));
  const vessels: N = ridge(mx_noise_float(vec3(dir.mul(5), d.mul(420).add(9.3))), 0.06).mul(smoothstep(0.0075, 0.011, d));
  e = mix(e, color(0xa8605a), vessels.mul(0.35));
  e = mix(e, iris, smoothstep(0.0062, 0.0058, d));
  e = mix(e, color(0x030202), smoothstep(0.0021, 0.0018, d));
  const lidShade: N = mix(float(1), float(0.5), smoothstep(-0.0005, 0.0045, pg.y));
  e = e.mul(lidShade);
  m.colorNode = e;
  m.normalNode = evenSides(normalViewGeometry as unknown as N, 0.92);
  const toEye: N = cameraPosition.sub(positionWorld).normalize();
  const side: N = cross(vec3(0, 1, 0), toEye).normalize();
  // A light seen in a ball sits where its surface faces half way between the light and the eye.
  const glint = (lift: number, across: number, size: number): N =>
    smoothstep(Math.cos(size * 1.6), Math.cos(size * 0.7), dot(normalWorldGeometry as unknown as N, toEye.add(toEye.add(vec3(0, lift, 0)).add(side.mul(across)).normalize()).normalize()));
  const onCornea: N = smoothstep(0.0066, 0.0055, d);
  // (One soft glint: two hard white dots in a bright amber iris read as a stare out of a horror film.)
  const catchlight: N = glint(0.62, 0.34, 0.055).mul(0.75).mul(onCornea);
  // A little of the light the face throws back, so a shaded eye is not a black hole; more in the
  // iris, which glows brown where light enters the cornea from the side.
  m.emissiveNode = e.mul(mix(float(0.065), float(0.11), onCornea)).add(vec3(0.85, 0.9, 1.0).mul(catchlight).mul(lidShade.add(0.3)));
  return m;
}

/** The blinking lid's skin and the dark of its lash line (faceParts.ts lidGeometry). */
export const LID_TONES = { skin: SKIN.lid, lash: 0x160e0a } as const;
/** How far the lids are shut (0..1), for what is drawn on the still skin round them. */
export const EYES_SHUT = uniform(0);

/** The blinking lid: the face's own matte skin, coloured per vertex. */
export function createLidMaterial(): THREE.MeshSSSNodeMaterial {
  const m = new WrappedSkinMaterial({ metalness: 0, roughness: 0.55, vertexColors: true, side: THREE.DoubleSide }, FACE_WRAP);
  skinLight(m);
  // (The lid's skin as the face's round it.)
  m.emissiveNode = (attribute('color', 'vec3') as unknown as N).mul(vec3(...FACE_SHADE));
  m.normalNode = evenSides((normalViewGeometry as unknown as N).mul(faceDirection as unknown as N), 0.92);
  return m;
}

/** Lashes: near-black, matte, both sides drawn. */
export function createLashMaterial(): THREE.MeshBasicNodeMaterial {
  // (Unlit: lit, the flat ribbons mirrored the blue sky and read as a grey comb.)
  return new THREE.MeshBasicNodeMaterial({ color: 0x0d0907, side: THREE.DoubleSide });
}

/** Gold jewellery: warm, polished, with fine wear in the roughness. */
export function createGoldMaterial(): THREE.MeshStandardNodeMaterial {
  const m = new THREE.MeshStandardNodeMaterial({ color: 0xd8a650, metalness: 1, roughness: 0.3 });
  m.roughnessNode = float(0.24).add(aaNoise(1600, 2.2).abs().mul(0.18));
  return m;
}

/**
 * Bangles: glass (a dark coloured body, a sharp clear highlight) and gilt metal (worn, with fine
 * scratches in its roughness). Colour per vertex; aMetal marks the metal ones.
 */
export function createBangleMaterial(): THREE.MeshPhysicalNodeMaterial {
  const m = new THREE.MeshPhysicalNodeMaterial({ vertexColors: true, ior: 1.5, clearcoat: 0.6, clearcoatRoughness: 0.05 });
  const metal: N = attribute('aMetal', 'float');
  const scratch: N = aaNoise(900, 4.4).abs();
  m.metalnessNode = metal.mul(0.85);
  m.roughnessNode = mix(float(0.07), float(0.28), metal).add(scratch.mul(0.18));
  m.clearcoatNode = float(1).sub(metal).mul(0.8);
  return m;
}

/**
 * Hair lying close on the skull, under the loose strands and showing between their roots: the
 * same dark brown and the same low sheen as the strands' shaded depths (brighter or glossier, it
 * read as a helmet with a grey band at the forehead), fine strands swept back from the centre
 * parting, where a thin line of scalp shows.
 */
export function createHairCapMaterial(head: BoneFrame): THREE.MeshPhysicalNodeMaterial {
  // (Both sides: from below, a ray under its front edge left through its back as through nothing.)
  const m = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, side: THREE.DoubleSide });
  const hl: N = inFrame(head);
  const fine: N = vec3(pg.x.mul(1400), pg.y.mul(40), pg.z.mul(140));
  const strands: N = mx_noise_float(fine).mul(smoothstep(AA_FADE[1] / TAU, AA_FADE[0] / TAU, length(fwidth(fine))));
  const locks: N = mx_noise_float(vec3(pg.x.mul(160), pg.y.mul(9), pg.z.mul(22)));
  const hair: N = color(0x2b1e17).mul(0.5).mul(strands.mul(0.25).add(1)).mul(locks.mul(0.2).add(1));
  // The parting: on top, from the hairline back to the crown, its edges broken by the roots.
  const parting: N = exp(hl.x.add(locks.mul(0.0005)).add(strands.mul(0.0006)).div(0.001).pow(2).negate()).mul(smoothstep(0.27, 0.3, hl.y)).mul(smoothstep(0.065, 0.03, hl.z));
  m.colorNode = mix(hair, color(0x70493a), parting.mul(0.45));
  m.roughnessNode = clamp(float(0.85).add(strands.mul(0.1)), 0, 1);
  // Kept low, as on the strands: the sky's grazing reflection turns near-black hair grey.
  m.specularIntensity = 0.12;
  m.emissiveNode = hair.mul(vec3(0.5, 0.62, 0.85)).mul(0.1);
  m.normalNode = bumpNormal(strands.mul(0.00006).add(locks.mul(0.0006)));
  // Its edge about the face thins out strand by strand into the painted scalp, never a line.
  const L = FACE.hairline;
  const R = capOpening(CAP_SET_BACK);
  const edge: N = vec3(hl.x.div(R.x), hl.y.sub(L.y).div(R.y), hl.z.sub(L.z).div(R.z)).length();
  // (Wide over the temples, where it meets the skin further out than over the forehead. Not on
  // top: there it is the head's outline, and thinned away it let the sky through under the locks.)
  const faded: N = smoothstep(1.01, 1.22, edge.add(strands.mul(0.05)).add(locks.mul(0.02)));
  m.opacityNode = max(faded, smoothstep(0.272, 0.29, hl.y));
  m.alphaHash = true;
  return m;
}
