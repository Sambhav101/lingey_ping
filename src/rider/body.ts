/**
 * Distance-primitive models of the clothed body in the bind pose: the kurta, the suruwal, the
 * head, neck and collarbones, and the hair lying close on the skull. (The feet are in foot.ts and
 * the dupatta in dupatta.ts; only where that leaves the shoulder is here.) Each is modelled in its
 * bones' own frames, so the numbers read as anatomy (x = right, y along the bone). Pure; no
 * three.js.
 */
import { BODY } from '../sim/pose';
import { createHeadField, HEAD_FIELD_BOUNDS } from './headField';
import { box, ellipsoid, fieldPrim, roundCone, type P3, type Prim, type PrimOptions, type Shape } from './sdf';
import { BONE, WRIST_LOCAL, toSeat, type BoneFrame, SHOULDER_RISE } from './skeleton';

type F = BoneFrame;
/** A point, the axes, an ellipsoid and a round cone given in a bone's own frame (also used by foot.ts). */
export const at = (f: F, x: number, y: number, z: number): P3 => toSeat(f, x, y, z, { x: 0, y: 0, z: 0 });
export const axes = (f: F): [P3, P3, P3] => [{ ...f.x }, { ...f.y }, { ...f.z }];
export const ell = (f: F, c: [number, number, number], r: [number, number, number], o: PrimOptions): Prim =>
  ellipsoid(at(f, ...c), axes(f), { x: r[0], y: r[1], z: r[2] }, o);
export const cone = (fa: F, a: [number, number, number], fb: F, b: [number, number, number], r1: number, r2: number, o: PrimOptions): Prim =>
  roundCone(at(fa, ...a), at(fb, ...b), r1, r2, o);
const cut = (f: F, c: [number, number, number], h: [number, number, number], k: number, bone: number): Prim =>
  box(at(f, ...c), axes(f), { x: h[0], y: h[1], z: h[2] }, 0.004, { bone, subtract: true, k });

/** Bind length from elbow to wrist. */
export function forearmLength(frames: BoneFrame[]): number {
  const w = toSeat(frames[BONE.hand]!, WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z, { x: 0, y: 0, z: 0 });
  const e = frames[BONE.forearm]!.o;
  return Math.hypot(w.x - e.x, w.y - e.y, w.z - e.z);
}

/**
 * Nominal radii for the cloth print's cylinder coordinates (vertex attribute aOrg.w, m), which the
 * cloth material also reads the part from: below `mirroredBelow` the wrap is mirrored left to right
 * (arms, shins), and from `torsoFrom` up it is the body (its sewn seams). tests/rider.test.ts.
 */
export const PRINT = { arm: 0.038, shin: 0.048, thigh: 0.072, torso: 0.115, mirroredBelow: 0.06, torsoFrom: 0.1 } as const;

/** Where the sleeve under its flared end stops, m along the forearm from the elbow (the wrist is at 0.255). */
export const SLEEVE_END = 0.165;
/** Where the kurta's lap panel ends along the thigh (the knee is at 0.43), m. */
export const KURTA_HEM = 0.335;
/** Where the suruwal ends along the shin (the ankle is at 0.42), m. */
export const SURUWAL_HEM = 0.402;
/** Where the close leg under its flared end stops, m: high inside it, over the bare shin (foot.ts). */
export const SURUWAL_INNER = 0.34;

/**
 * The kurta's neck opening, spine frame, m (the shape's two cuts and the trim drawn round them):
 * a round hole `r` about the neck's axis at `z`, and a shallow scoop in front that dips almost to
 * the notch of the breastbone and no lower (the bare chest below the notch read as more neck, and
 * the neck as too long).
 */
export const NECKLINE = {
  round: { z: -0.002, r: 0.049 },
  scoop: { y: 0.493 + SHOULDER_RISE, z: -0.072, rx: 0.036, ry: 0.04, rz: 0.058 },
} as const;

/**
 * The kurta: a long cotton tunic, fitted sleeves with a trimmed cuff, a round neck scooped a
 * little at the front. Seated, its front panel lies over the lap to above the knees and its back
 * panel hangs behind the plank; the gap between them at each hip is the side slit.
 */
export function topShape(fr: BoneFrame[]): Shape {
  const S = fr[BONE.spine]!;
  const U = fr[BONE.upperArm]!;
  const A = fr[BONE.forearm]!;
  const P = fr[BONE.pelvis]!;
  const T = fr[BONE.thigh]!;
  const s = { bone: BONE.spine, blend: 0.09, k: 0.05 };
  const p = { bone: BONE.pelvis, blend: 0.1, k: 0.05 };
  const t = { bone: BONE.thigh, blend: 0.08, k: 0.045 };
  const prims: Prim[] = [
    // (Waist and stomach slim from front to back: the stomach needed to be a little thinner.)
    ell(S, [0, 0.05, 0.016], [0.144, 0.06, 0.106], { ...s, blend: 0.12 }),
    ell(S, [0, 0.13, 0.012], [0.13, 0.1, 0.093], { ...s, blend: 0.12 }),
    ell(S, [0, 0.235, -0.002], [0.128, 0.1, 0.092], s),
    ell(S, [0, 0.335, 0.002], [0.14, 0.12, 0.108], s),
    ell(S, [0.058, 0.352, -0.058], [0.074, 0.074, 0.062], { ...s, k: 0.04 }),
    // The upper back: one broad curve over both shoulder blades, a shallow groove down the spine.
    // (Two rounder blades set 6.4 cm off the midline left a valley between them, 1.7 cm deep
    // below the neck: from behind they read as a second bust. Owner, 2026-12-08.)
    ell(S, [0.04, 0.39, 0.03], [0.1, 0.09, 0.07], { ...s, k: 0.06 }),
    cone(S, [0, 0.45 + SHOULDER_RISE, 0.014], S, [BODY.shoulderHalfWidth - 0.024, 0.442 + SHOULDER_RISE, 0.006], 0.05, 0.035, { ...s, k: 0.03 }),
    shoulderSlope(S, SHOULDER_SLOPE.ease, { ...s, k: 0.025 }),
    // Over the skin of the upper chest and the collarbones, up to the neck opening.
    ...chest(S, SHOULDER_SLOPE.ease, { ...s, k: 0.022 }),
    // Sleeves: deltoid, upper arm, elbow, forearm, trimmed cuff. One even taper from shoulder to
    // cuff: shapes of nearly one size joined with a wide blend swell by up to a quarter of the
    // blend each, which stood a ball on each shoulder and a knob at each elbow.
    // (The upper arm ends short of the joint: run past it, its round end stood out below the bent
    // elbow as a knob.)
    cone(U, [0, 0.02, 0], U, [0, 0.258, 0], 0.0365, 0.0322, { bone: BONE.upperArm, blend: 0.08, k: 0.012 }),
    cone(A, [0, 0.006, 0], A, [0, 0.006, 0], 0.0265, 0.0265, { bone: BONE.forearm, blend: 0.09, k: 0.016 }),
    // The forearm's sleeve ends open above the bare wrist, under the loose flared end that hangs
    // over it (flare.ts). (A fitted cuff held it to the arm, tied to the body; the loose end is
    // free to sway with the wind.)
    cone(A, [0, 0.022, 0], A, [0, SLEEVE_END, 0], 0.032, 0.0325, { bone: BONE.forearm, blend: 0.07, k: 0.016 }),
    // Skirt of the kurta over the hips.
    ell(P, [0, 0.0, 0.012], [0.154, 0.102, 0.12], p),
    ell(P, [0.062, -0.03, 0.035], [0.091, 0.094, 0.106], p),
    ell(P, [0, 0.05, -0.028], [0.124, 0.078, 0.068], p),
    // Front panel: over each thigh and sagging a little across the lap between them.
    cone(T, [0, 0.0, -0.005], T, [0, KURTA_HEM, 0.0], 0.083, 0.064, t),
    ell(T, [0.002, 0.2, 0.018], [0.067, 0.17, 0.061], t),
    // (Across to the other thigh as far as the hem: stopped short, the hem pinched in the middle.)
    ell(T, [-0.09, 0.215, 0.044], [0.095, 0.2, 0.027], { ...t, k: 0.03 }),
    // Back panel: down off the seat behind the plank.
    box(at(P, 0, -0.1, 0.122), axes(P), { x: 0.133, y: 0.14, z: 0.011 }, 0.009, { bone: BONE.pelvis, blend: 0.1, k: 0.03 }),
    // Sat on the plank (the back panel, behind it, is left alone).
    box(at(P, 0, -0.196, -0.31), axes(P), { x: 0.45, y: 0.1, z: 0.4 }, 0.004, { bone: BONE.pelvis, subtract: true, k: 0.012 }),
    // Ahead of the plank the front panel lies on top of the thighs only; its hem.
    cut(T, [-0.02, 0.33, -0.1], [0.2, 0.185, 0.08], 0.012, BONE.thigh),
    cut(T, [0, KURTA_HEM + 0.15, 0], [0.3, 0.15, 0.3], 0.005, BONE.thigh),
    // Neck: a round opening, scooped at the front; cuff ends.
    cone(S, [0, 0.41, NECKLINE.round.z - 0.002], S, [0, 0.7, NECKLINE.round.z + 0.016], NECKLINE.round.r, NECKLINE.round.r, { bone: BONE.spine, subtract: true, k: 0.01 }),
    ell(S, [0, NECKLINE.scoop.y, NECKLINE.scoop.z], [NECKLINE.scoop.rx, NECKLINE.scoop.ry, NECKLINE.scoop.rz], { bone: BONE.spine, subtract: true, k: 0.012 }),
    cut(A, [0, SLEEVE_END + 0.068, 0], [0.08, 0.068, 0.08], 0.004, BONE.forearm),
  ];
  return { prims, groupK: [0], mirror: true };
}

/** Suruwal: loose cotton trousers, full at the thigh, close down the calf under their flared ends (flare.ts). */
export function trouserShape(fr: BoneFrame[]): Shape {
  const P = fr[BONE.pelvis]!;
  const T = fr[BONE.thigh]!;
  const N = fr[BONE.shin]!;
  const p = { bone: BONE.pelvis, blend: 0.1, k: 0.05 };
  const t = { bone: BONE.thigh, blend: 0.08, k: 0.04 };
  const n = { bone: BONE.shin, blend: 0.06, k: 0.03 };
  const prims: Prim[] = [
    ell(P, [0, 0.0, 0.012], [0.146, 0.094, 0.112], p),
    ell(P, [0.062, -0.03, 0.035], [0.085, 0.087, 0.1], p),
    ell(P, [0, 0.05, -0.027], [0.118, 0.072, 0.062], p),
    cone(T, [0, 0.0, -0.005], T, [0, 0.37, 0.0], 0.077, 0.055, t),
    ell(T, [0.002, 0.2, 0.016], [0.062, 0.17, 0.056], t),
    cone(N, [0, -0.01, 0.0], N, [0, -0.01, 0.0], 0.042, 0.042, { ...n, blend: 0.07, k: 0.024 }),
    ell(N, [0, 0.0, 0.02], [0.034, 0.042, 0.025], { ...n, blend: 0.06, k: 0.024 }),
    cone(N, [0, 0.0, 0.0], N, [0, 0.24, 0.004], 0.048, 0.041, { ...n, k: 0.016 }),
    ell(N, [0.002, 0.12, -0.017], [0.047, 0.11, 0.045], n),
    cone(N, [0, 0.24, 0.004], N, [0, SURUWAL_INNER, 0.0035], 0.041, 0.0388, n),
    // Sat on the plank: flatten the seat on its top face.
    cut(P, [0, -0.2, 0], [0.45, 0.1, 0.45], 0.014, BONE.pelvis),
    // Hem.
    cut(N, [0, SURUWAL_INNER + 0.07, 0], [0.11, 0.07, 0.11], 0.003, BONE.shin),
  ];
  return { prims, groupK: [0], mirror: true };
}

/**
 * Landmarks of the face in the head frame (x right, y up from the neck joint, z back; the face looks
 * along -z), shared by the shape, the face material and the eye, lash and jewellery meshes.
 * `lids`: the opening between the lids, an almond (half width, half height) tilted up toward the
 * temple and set a little below the eye's centre. `mouth`: the line between the lips (stomion),
 * its corners, the height of the red of the upper and of the lower lip at the middle. Proportions
 * (tests/face.test.ts): eyes 52 mm apart, openings 28 mm, nose 32 mm across the wings, mouth 47 mm.
 */
export const FACE = {
  eye: { x: 0.026, y: 0.2028, z: -0.0832, r: 0.012 },
  // (The lower margin a little up, as it is in a face at ease and half smiling.)
  // (Nearly level: the outer corners lifted more read as a glare.)
  lids: { hw: 0.0142, hh: 0.0043, tilt: 0.03, drop: 0.001 },
  browY: 0.2205,
  hairline: { y: 0.16, z: -0.1, rx: 0.082, ry: 0.105, rz: 0.075 },
  /** `lift`: how far the corners are drawn up from the middle of the line (a closed, gentle smile). */
  mouth: { y: 0.1423, z: -0.1015, cornerX: 0.0235, upper: 0.0067, lower: 0.0087, lift: 0.0033 },
  tip: { y: 0.1725, z: -0.1208 },
  nostril: { x: 0.0062, y: 0.1628, z: -0.1096 },
  ala: { x: 0.0114, y: 0.1662, z: -0.1046 },
  chin: { y: 0.113, z: -0.1 },
  cheek: { x: 0.045, y: 0.18, z: -0.085 },
  /** Where the ear stud sits on the outside of the right lobe. */
  stud: { x: 0.0816, y: 0.1628, z: 0.0088 },
  /** The phuli, on the outside of the left wing of the nose. */
  phuli: { x: -0.0156, y: 0.1682, z: -0.1056 },
} as const;

/** How far the line between the lips has risen `x` m from the middle, m. */
export const mouthRise = (x: number): number => FACE.mouth.lift * Math.min(Math.abs(x) / FACE.mouth.cornerX, 1) ** 2;

/** The head frame's axes turned about its x axis by `tilt` (the front, -z, looks down for tilt > 0). */
function tiltAxes(H: F, tilt: number): [P3, P3, P3] {
  const c = Math.cos(tilt), s = Math.sin(tilt);
  const y = { x: H.y.x * c - H.z.x * s, y: H.y.y * c - H.z.y * s, z: H.y.z * c - H.z.z * s };
  const z = { x: H.z.x * c + H.y.x * s, y: H.z.y * c + H.y.y * s, z: H.z.z * c + H.y.z * s };
  return [{ ...H.x }, y, z];
}

/**
 * Head, face, ears, neck, and the collarbones and upper chest that show in the kurta's neck. The
 * head's mass is one lofted field with the proportions of a young woman's head (headField.ts):
 * a soft oval, full cheeks over high cheekbones, a jaw narrowing to a small rounded chin, its
 * floor a plane that the throat meets in a fillet. On it: the lids round the eyeball (a fuller
 * upper fold, the roll under the lower lid); the nose (a low bridge, one rounded tip,
 * the columella, the base and the wings; the nostrils are painted); the lips as tilted volumes, fuller in
 * the middle and thinning to pressed-in corners, the upper looking down, the lower rolled out;
 * a formed ear (rim, antihelix, bowl, tragus, lobe); the neck with its two long muscles.
 */
export function headShape(fr: BoneFrame[]): Shape {
  const S = fr[BONE.spine]!;
  const H = fr[BONE.head]!;
  const h = { bone: BONE.head, blend: 0.06, k: 0.02 };
  const sp = { bone: BONE.spine, blend: 0.07, k: 0.03 };
  const ear = { ...h, group: 4, k: 0.0022 };
  const E = FACE.eye;
  const L = FACE.lids;
  const sub = (c: [number, number, number], r: [number, number, number], k: number): Prim =>
    ell(H, c, r, { bone: BONE.head, subtract: true, k });
  const tilted = (c: [number, number, number], r: [number, number, number], tilt: number, o: PrimOptions): Prim =>
    ellipsoid(at(H, ...c), tiltAxes(H, tilt), { x: r[0], y: r[1], z: r[2] }, o);
  const B = HEAD_FIELD_BOUNDS;
  const prims: Prim[] = [
    // The head's mass (cheeks, jaw, chin, brow, forehead), then the cranium behind it.
    fieldPrim(at(H, 0, 0, 0), axes(H), createHeadField(), { c: at(H, B.x, B.y, B.z), r: B.r }, h),
    ell(H, [0, 0.224, 0.012], [0.0735, 0.093, 0.095], { ...h, k: 0.012 }),
    // Upper chest, the slope of the shoulders, collarbones.
    ...chest(S, 0, sp),
    cone(S, [0, 0.462 + SHOULDER_RISE, 0.014], S, [0.086, 0.455 + SHOULDER_RISE, 0.01], 0.029, 0.027, sp),
    shoulderSlope(S, 0, { ...sp, k: 0.022 }),
    // Neck: a young woman's, about 7.5 cm across (10 cm read thick, 8 still wide), met by the jaw's
    // floor in a soft fillet; the long
    // muscle from behind the ear to the top of the breastbone (the V of the neck), soft, not a
    // cord. (Round 6 added a windpipe ridge and a notch cut above the breastbone: on the thinner
    // neck they read as an Adam's apple and a dark hole in the throat.)
    cone(S, [0, 0.4, -0.0144], S, [0, 0.505, -0.0098], 0.039, 0.033, sp),
    // (Its foot set forward under the kurta's collar: round about the head's joint, it stood
    // 0.4-2 cm out through the back of the kurta, more the further she lay back, and showed
    // as a bulb of skin over the collar once the hair lifted off the nape. Owner, 2026-12-08.)
    cone(H, [0, -0.005, -0.015], H, [0, 0.1, 0.01], 0.038, 0.033, { ...h, blend: 0.07, k: 0.018 }),
    cone(H, [0.047, 0.155, 0.022], S, [0.014, 0.445 + SHOULDER_RISE, -0.046], 0.007, 0.0056, { ...h, blend: 0.08, k: 0.018 }),
    // The throat's foot, filled where the neck meets the chest: with the head carried forward the
    // corner there showed as a dent (tests/face.test.ts).
    ell(S, [0, 0.45 + SHOULDER_RISE, -0.038], [0.02, 0.034, 0.012], { ...sp, k: 0.02 }),
    // Nose: narrow at the nasion and widening steadily downward (the bridge, and under it the sides'
    // slopes), one rounded tip, the columella, the base under the tip, the wings (a small blend, so
    // a groove parts them from the cheek). (All on the midline but the wings: the field is mirrored,
    // and two domes beside the midline left a crease down the tip; a fat ellipsoid half way up
    // made the nose widest there.)
    // (A triangle from the front: it starts below the eyes as a narrow ridge fading out of the
    // face, and widens evenly to the wings; starting between the eyes it was too wide there.)
    cone(H, [0, 0.196, -0.0955], H, [0, 0.1762, -0.1116], 0.0024, 0.006, { ...h, k: 0.006 }),
    cone(H, [0, 0.19, -0.0935], H, [0, 0.176, -0.104], 0.0024, 0.0094, { ...h, k: 0.006 }),
    ell(H, [0, 0.1732, -0.1141], [0.0082, 0.0062, 0.0068], { ...h, k: 0.006 }),
    ell(H, [0, 0.1648, -0.111], [0.003, 0.0027, 0.0064], { ...h, k: 0.004 }),
    ell(H, [0, 0.1676, -0.1092], [0.0122, 0.0052, 0.0098], { ...h, k: 0.005 }),
    ell(H, [FACE.ala.x, FACE.ala.y, FACE.ala.z], [0.0037, 0.005, 0.0062], { ...h, k: 0.009 }),
    // The lids: a shell 2.2 mm over the eyeball, the fuller fold of the upper lid, the soft roll
    // under the lower; the opening between them is carved below, and the eyeball itself is a
    // separate sphere (faceParts.ts).
    ell(H, [E.x, E.y, E.z], [E.r + 0.0022, E.r + 0.0022, E.r + 0.0022], { ...h, k: 0.006 }),
    ell(H, [E.x + 0.0008, E.y + 0.0062, E.z - 0.0004], [0.017, 0.006, 0.014], { ...h, k: 0.005 }),
    ell(H, [E.x + 0.0006, E.y - 0.0066, E.z - 0.001], [0.0145, 0.0034, 0.0125], { ...h, k: 0.0065 }),
    // Lips, each its own group (the line of the mouth is the crease between them): the upper
    // looking down, fuller at the tubercle; the lower rolled out, fuller; both thinning
    // to the corners.
    // (Shallower and set back about 2 mm since round 6, when they stood out as puffy tubes.)
    // (The upper set back again: it stood out over the lower.)
    tilted([0, 0.1461, -0.1027], [0.0096, 0.0033, 0.0052], 0.27, { ...h, group: 2, k: 0.0025 }),
    tilted([0.0108, 0.1454 + mouthRise(0.0108), -0.0996], [0.0098, 0.0028, 0.0045], 0.3, { ...h, group: 2, k: 0.0025 }),
    tilted([0, 0.1367, -0.101], [0.0126, 0.0042, 0.0053], -0.3, { ...h, group: 3, k: 0.003 }),
    tilted([0.0138, 0.1389 + mouthRise(0.0138), -0.0978], [0.0079, 0.0027, 0.0039], -0.2, { ...h, group: 3, k: 0.0035 }),
    // Ear: a thin plate, the rim rolled over its edge from the bowl round the top and down the
    // back into the lobe, the Y of the antihelix inside it, the tragus in front of the bowl.
    ellipsoid(at(H, 0.0748, 0.19, 0.011), earAxes(H), { x: 0.0042, y: 0.0255, z: 0.0145 }, ear),
    ...earRim(H, [
      [0.0765, 0.1975, 0.0005],
      [0.0762, 0.2075, -0.0015],
      [0.0775, 0.2135, 0.0075],
      [0.0802, 0.2105, 0.0195],
      [0.0822, 0.1975, 0.0245],
      [0.0824, 0.1825, 0.0238],
      [0.081, 0.1705, 0.0195],
      [0.0788, 0.1645, 0.0135],
    ], 0.0023, ear),
    cone(H, [0.0796, 0.1735, 0.0172], H, [0.0798, 0.1925, 0.0182], 0.0017, 0.0019, ear),
    cone(H, [0.0798, 0.1925, 0.0182], H, [0.0786, 0.2045, 0.0135], 0.0017, 0.0014, ear),
    cone(H, [0.0798, 0.1925, 0.0182], H, [0.0778, 0.2005, 0.0065], 0.0015, 0.0012, ear),
    ell(H, [0.0772, 0.1825, -0.0035], [0.0022, 0.0042, 0.003], ear),
    ell(H, [0.0772, 0.164, 0.0095], [0.0042, 0.0068, 0.0072], { ...ear, k: 0.004 }),
    // The bowl of the ear. (No nostrils cut: the cuts opened a ragged pocket under the nose whose
    // inner floor caught the sun as pale lumps; they are painted, materials.ts.)
    sub([0.0806, 0.1855, 0.0075], [0.0042, 0.0085, 0.0066], 0.0018),
    // The eye's opening: an almond, a little higher at the outer corner.
    ellipsoid(at(H, E.x, E.y - L.drop, E.z - 0.012), eyeAxes(H), { x: L.hw, y: L.hh, z: 0.0125 }, { bone: BONE.head, subtract: true, k: 0.0015 }),
  ];
  return { prims, groupK: [0, 0.0012, 0.009, 0.0045, 0.005], mirror: true };
}

/** A rolled rim through the points (head frame), as round cones of radius r. */
function earRim(H: F, pts: [number, number, number][], r: number, o: PrimOptions): Prim[] {
  const out: Prim[] = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    const t = i / (pts.length - 2);
    // Thinner as it starts in the bowl, fullest over the top and back, softening into the lobe.
    const ra = r * (0.75 + 0.25 * Math.sin(Math.PI * Math.min(t * 1.4, 1)));
    out.push(cone(H, pts[i]!, H, pts[i + 1]!, ra, ra, o));
  }
  return out;
}

/** The eye opening tilts up a few degrees toward the temple. */
function eyeAxes(H: F): [P3, P3, P3] {
  const c = Math.cos(FACE.lids.tilt), s = Math.sin(FACE.lids.tilt);
  const x = { x: H.x.x * c + H.y.x * s, y: H.x.y * c + H.y.y * s, z: H.x.z * c + H.y.z * s };
  const y = { x: -H.x.x * s + H.y.x * c, y: -H.x.y * s + H.y.y * c, z: -H.x.z * s + H.y.z * c };
  return [x, y, { ...H.z }];
}

/** The ear leans back and out a little from the side of the head. */
function earAxes(H: F): [P3, P3, P3] {
  const c = Math.cos(0.3), s = Math.sin(0.3);
  const x = { x: H.x.x * c + H.z.x * s, y: H.x.y * c + H.z.y * s, z: H.x.z * c + H.z.z * s };
  const z = { x: -H.x.x * s + H.z.x * c, y: -H.x.y * s + H.z.y * c, z: -H.x.z * s + H.z.z * c };
  return [x, { ...H.y }, z];
}

/** The cap's opening about the face: the face's hairline ellipsoid (FACE.hairline) grown by these, m. */
const CAP_CUT = { x: 0.004, y: 0.009, z: 0.004 } as const;
/**
 * How much further the drawn cap's opening is grown than the one the locks are rooted on: drawn to
 * the hairline it ended in a hard dark arch, a helmet's rim. In front of it
 * the scalp is painted and fine hairs grow out of the skin (hairline.ts).
 */
export const CAP_SET_BACK = { x: 0.006, y: 0.007, z: 0.006 } as const;
const NO_SET_BACK = { x: 0, y: 0, z: 0 } as const;
type SetBack = Readonly<{ x: number; y: number; z: number }>;
/** The radii of the cap's opening about FACE.hairline's centre, m. */
export const capOpening = (back: SetBack): { x: number; y: number; z: number } => ({
  x: FACE.hairline.rx + CAP_CUT.x + back.x,
  y: FACE.hairline.ry + CAP_CUT.y + back.y,
  z: FACE.hairline.rz + CAP_CUT.z + back.z,
});

/**
 * Hair lying close on the skull under the loose strands: swept back from a centre parting, down
 * in front of the ears at the temples, gathered low on the nape. `back`: CAP_SET_BACK for the
 * cap that is drawn.
 */
export function hairCapShape(fr: BoneFrame[], back: SetBack = NO_SET_BACK): Shape {
  const H = fr[BONE.head]!;
  const h = { bone: BONE.head, blend: 0.05, k: 0.03 };
  const L = FACE.hairline;
  const prims: Prim[] = [
    ell(H, [0, 0.227, 0.017], [0.0795, 0.1, 0.1], h),
    // (Over the forehead only about 2 mm thick, so its edge is not a step: round 6's 5.5 mm read
    // as a cap pulled over the head.)
    ell(H, [0, 0.25, -0.0565], [0.063, 0.051, 0.0445], h),
    ell(H, [0, 0.16, 0.06], [0.073, 0.09, 0.064], h),
    ell(H, [0, 0.08, 0.075], [0.05, 0.07, 0.035], { ...h, k: 0.04 }),
    // The face stays clear: an arched hairline, lower at the temples; the neck. (The parting is
    // painted on, materials.ts: cut as a groove it showed from the front as a notch or a block.)
    // (Set back from the face's own hairline: the band between is drawn as hair thinning onto the
    // skin, so the cap's edge is not the hairline.)
    ellipsoid(at(H, 0, L.y, L.z), axes(H), capOpening(back), { bone: BONE.head, subtract: true, k: 0.02 }),
    cut(H, [0, -0.02, 0.0], [0.12, 0.08, 0.15], 0.03, BONE.head),
  ];
  return { prims, groupK: [0], mirror: true };
}

/**
 * The slope of the shoulder, from the side of the neck down to the arm (spine frame, m): without it
 * the neck stood straight out of a flat chest, the arms started low and apart, and the dupatta hung
 * in the air over each shoulder, the body not connected. The skin's and, over it, the kurta's (`ease` thicker).
 */
export const SHOULDER_SLOPE = { neck: { x: 0.027, y: 0.505, z: 0.017, r: 0.012 }, arm: { x: 0.138, y: 0.484, z: 0.01, r: 0.019 }, ease: 0.004 } as const;
const shoulderSlope = (S: F, ease: number, o: PrimOptions): Prim => {
  const { neck: n, arm: a } = SHOULDER_SLOPE;
  return cone(S, [n.x, n.y, n.z], S, [a.x, a.y, a.z], n.r + ease, a.r + ease, o);
};

/**
 * The upper chest and the collarbones (spine frame): the skin's, and `ease` thicker the kurta's
 * over it. (The collarbones taper outward: 9 mm thick at the shoulder end, each stood out of the
 * neck opening as a bony knob.)
 */
const chest = (S: F, ease: number, o: PrimOptions): Prim[] => [
  ell(S, [0, 0.4, -0.028], [0.09 + ease, 0.075 + ease, 0.056 + ease], o),
  cone(S, [0.014, STERNAL_NOTCH.y - 0.004, STERNAL_NOTCH.z - 0.002], S, [0.068, 0.456 + SHOULDER_RISE, -0.03], 0.0078 + ease, 0.0045 + ease, { ...o, k: 0.018 }),
];

/** The notch between the inner ends of the collarbones, in the spine frame (y, z), m. */
export const STERNAL_NOTCH = { y: 0.445 + SHOULDER_RISE, z: -0.06 } as const;

/** Where the dupatta leaves the shoulder blade to hang down the back, in the spine frame. */
export const DUPATTA_END = { x: 0.098, y: 0.385, z: 0.119 } as const;
