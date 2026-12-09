/**
 * The seated rider: one seamless signed-distance body (surface nets) per material, skinned to
 * bones solved from src/sim/pose.ts every frame. Hands are modelled closed on the rope with the
 * rope carved out, so they hold it with contact (tests/rider.test.ts checks it numerically). The
 * bare feet stand in chappals and wear an anklet (foot.ts), one rigid mesh for both feet.
 *
 * In the eyes view the camera sits inside the head; the head is a closed mesh drawn front faces
 * only, so from inside it draws nothing and still casts its shadow.
 *
 * The hair (src/rider/hair.ts) takes its head anchor and collision shapes from
 * src/rider/anchors.ts. Under the loose strands, the scalp cap (HAIR_CAP_NAME) is the hair lying
 * close on the skull; it is hidden in the eyes view, where the camera sits inside the head.
 */
import * as THREE from 'three/webgpu';
import type { BuildContext, Part } from '../core/types';
import type { Vec3 } from '../sim/pose';
import { bindInverses } from './anchors';
import { FLARES, flareMesh, sleeveEase, sleevePlain } from './flare';
import type { DupattaHalf } from './dupatta';
import { fillNoise } from '../render/noiseVolume';
import { buildHand } from './hand';
import { createHairlineMaterial, hairlineGeometry } from './hairline';
import type { HairlineLayout } from './hairlineRoots';
import { eyeGeometry, jewelleryGeometry, lashGeometry, lidGeometry, LID_CLOSE, LID_REST } from './faceParts';
import { aimAt, eyeYaw, gazeAt, type Aim, type Gaze } from './gaze';
import { buildFoot, buildFootwear, SOLE_Z, STRAP } from './foot';
import { createHair } from './hair';
import { job } from '../app/jobs';
import { displaceAlongNormals, TAG_COUNT, withMirror, type PartMesh } from './build';
import { skinAttributes, TAG } from './skin';
import { noise3 } from '../core/random';
import { kneeDrape } from './drape';
import { dot, norm, sub, toLine } from './vec';
import { GRAVITY } from '../sim/swing';
import { smoothstep } from '../core/math';
import { PANEL_HINGE, thinBackPanel } from './clothSim';
import { createClothAir, createClothMemory, SLEEVE_LIFT, stepCloth, torsoLift, underHair, sleeveFill } from './clothMotion';
import { ROPE_RADIUS, ropeCentre } from '../core/rope';
import { SUN_DIRECTION } from '../core/sun';
import {
  createBangleMaterial,
  createDupattaMaterial,
  createEyeMaterial,
  createLidMaterial,
  LID_TONES,
  EYES_SHUT,
  createFaceMaterial,
  FACE_IN_EYES,
  createFootwearMaterial,
  createGoldMaterial,
  createLashMaterial,
  createHairCapMaterial,
  RIDER_SIDE,
  createRiderUniforms,
  createSkinMaterial,
  createTopMaterial,
  createTrouserMaterial,
  garmentIds,
} from './materials';
import { FACE, forearmLength, KURTA_HEM, PRINT, topShape } from './body';
import { createEvaluator } from './sdf';
import { createRandom } from '../core/random';
import { BONE, BONE_COUNT, LEFT, WRIST_LOCAL, bindFrames, createFrames, frameMatrix, solveBones, toSeat, type BoneFrame } from './skeleton';

export const HAIR_CAP_NAME = 'rider-hair-cap';
/** Width (in noise units) of the soft baked drape ridges. */
const DRAPE_RIDGE_WIDTH = 0.4;

/** Angle between the directions a0 - a1 and b0 - b1 (per frame, so it allocates nothing). */
function angle(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3): number {
  const ax = a0.x - a1.x, ay = a0.y - a1.y, az = a0.z - a1.z;
  const bx = b0.x - b1.x, by = b0.y - b1.y, bz = b0.z - b1.z;
  const la = Math.hypot(ax, ay, az) || 1;
  const lb = Math.hypot(bx, by, bz) || 1;
  const d = (ax / la) * (bx / lb) + (ay / la) * (by / lb) + (az / la) * (bz / lb);
  return Math.acos(Math.min(Math.max(d, -1), 1));
}

function geometryOf(part: PartMesh, extra: Record<string, [Float32Array, number]>): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(part.positions, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(part.normals, 3));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(part.skinIndex, 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(part.skinWeight, 4));
  for (const [name, [data, size]] of Object.entries(extra)) g.setAttribute(name, new THREE.BufferAttribute(data, size));
  g.setIndex(new THREE.BufferAttribute(part.indices, 1));
  return g;
}

const tag = (part: PartMesh, v: number, t: number): number => part.tags[v * TAG_COUNT + t]!;
const vertex = (part: PartMesh, v: number): Vec3 => ({ x: part.positions[v * 3]!, y: part.positions[v * 3 + 1]!, z: part.positions[v * 3 + 2]! });
const mirrorX = (p: Vec3, side: number): Vec3 => ({ x: p.x * side, y: p.y, z: p.z });

/** A joint where cloth folds: centre, inside-of-bend direction (right side), reach. */
interface Fold {
  p: Vec3;
  inner: Vec3;
  radius: number;
}

function foldMask(f: Fold, p: Vec3): number {
  const side = p.x < 0 ? -1 : 1;
  const c = mirrorX(f.p, side);
  const d = sub(p, c);
  const dist = Math.hypot(d.x, d.y, d.z);
  const inner = mirrorX(f.inner, side);
  return Math.exp(-((dist / f.radius) ** 2)) * (0.3 + 0.7 * Math.max(0, dot(norm(d), inner)));
}

/** What the wind may do with a point of cloth: (swing lever m, lift 0..~1.3, metres from where it is held). */
type WindRig = (p: Vec3, bone: number, loose: number) => readonly [number, number, number];

/**
 * aCloth = (rib, fold A, fold B, looseness), aAxis = the bind direction of the main bone and
 * aSeam = (seam, then the wind rig: swing, lift, held).
 */
function clothAttributes(part: PartMesh, bind: BoneFrame[], foldA: Fold, foldB: Fold, loose: (p: Vec3, bone: number) => number, rig: WindRig): Record<string, [Float32Array, number]> {
  const n = part.positions.length / 3;
  const cloth = new Float32Array(n * 4);
  const wind = new Float32Array(n * 4);
  // aAxis.w is filled with the baked drape height later (drape, below): WebGPU allows only 8
  // vertex buffers, and the cloth already uses all of them.
  const axis = new Float32Array(n * 4);
  for (let v = 0; v < n; v++) {
    const p = vertex(part, v);
    const bone = part.skinIndex[v * 4]!;
    const rib = tag(part, v, TAG.rib);
    cloth[v * 4] = rib;
    cloth[v * 4 + 1] = foldMask(foldA, p);
    cloth[v * 4 + 2] = foldMask(foldB, p);
    const looseness = loose(p, bone) * (1 - 0.8 * rib);
    cloth[v * 4 + 3] = looseness;
    wind.set(rig(p, bone, looseness), v * 4 + 1);
    const y = bind[bone]!.y;
    axis[v * 4] = y.x;
    axis[v * 4 + 1] = y.y;
    axis[v * 4 + 2] = y.z;
  }
  // aSeam: 0 on every triangle whose corners follow different bones (aAxis jumps there, so
  // anything drawn along the bone would tear across it in the mesh's own zigzag), 1 elsewhere,
  // eased over the next row or two of vertices: those bands read as the garment's seams.
  const seam = new Float32Array(n).fill(1);
  const main = (v: number): number => part.skinIndex[v * 4]!;
  for (let t = 0; t < part.indices.length; t += 3) {
    const a = part.indices[t]!, b = part.indices[t + 1]!, c = part.indices[t + 2]!;
    if (main(a) !== main(b) || main(b) !== main(c)) seam[a] = seam[b] = seam[c] = 0;
  }
  for (let pass = 0; pass < 2; pass++) {
    const next = seam.slice();
    for (let t = 0; t < part.indices.length; t += 3) {
      const a = part.indices[t]!, b = part.indices[t + 1]!, c = part.indices[t + 2]!;
      const low = Math.min(seam[a]!, seam[b]!, seam[c]!) + 0.5;
      for (const v of [a, b, c]) next[v] = Math.min(next[v]!, low);
    }
    seam.set(next);
  }
  for (let v = 0; v < n; v++) wind[v * 4] = seam[v]!;
  // The lift eased over a few rings of vertices: it changes from part to part (sleeve to body, under
  // the dupatta), and a step in it would draw a crease across the cloth as it moves.
  for (let pass = 0; pass < 4; pass++) {
    const sum = new Float32Array(n), count = new Float32Array(n);
    for (let t = 0; t < part.indices.length; t += 3) {
      const a = part.indices[t]!, b = part.indices[t + 1]!, c = part.indices[t + 2]!;
      const la = wind[a * 4 + 2]!, lb = wind[b * 4 + 2]!, lc = wind[c * 4 + 2]!;
      sum[a] = sum[a]! + lb + lc;
      sum[b] = sum[b]! + la + lc;
      sum[c] = sum[c]! + la + lb;
      count[a] = count[a]! + 2;
      count[b] = count[b]! + 2;
      count[c] = count[c]! + 2;
    }
    for (let v = 0; v < n; v++) if (count[v]! > 0) wind[v * 4 + 2] = 0.5 * wind[v * 4 + 2]! + (0.5 * sum[v]!) / count[v]!;
  }
  return { aCloth: [cloth, 4], aAxis: [axis, 4], aSeam: [wind, 4] };
}

/** aOrg = the main bone's bind origin and a nominal radius, for the print's cylinder coordinates. */
function clothOrigins(part: PartMesh, bind: BoneFrame[]): [Float32Array, number] {
  const n = part.positions.length / 3;
  const org = new Float32Array(n * 4);
  const radius = (bone: number): number => {
    const b = bone > BONE.foot ? bone - LEFT : bone;
    return b === BONE.upperArm || b === BONE.forearm ? PRINT.arm : b === BONE.thigh ? PRINT.thigh : b === BONE.shin ? PRINT.shin : PRINT.torso;
  };
  for (let v = 0; v < n; v++) {
    const bone = part.skinIndex[v * 4]!;
    const o = bone === BONE.pelvis ? bind[BONE.spine]!.o : bind[bone]!.o;
    org.set([o.x, o.y, o.z, radius(bone)], v * 4);
  }
  return [org, 4];
}

/**
 * Bangles on one forearm bone, in the bone's own frame (y along the arm): glass (deep red, bottle
 * green) and gilt metal, each its own size and tilt, D-shaped in section (flat against the arm,
 * round outside), stacked touching, every one dropped toward `down` (the bone-frame direction of
 * the seat's down) until it rests on the top of the arm (`rest(y)` = how far the cuff or the bare
 * wrist stands above the bone's axis there), so they hang on the wrist rather than float round it.
 */
function bangleGeometry(length: number, seed: number, down: Vec3, rest: (y: number) => number): THREE.BufferGeometry {
  const random = createRandom(seed);
  const colours = [0x7e1a22, 0x8a6a2c, 0x7e1a22, 0x1f5236, 0x8a6a2c, 0x7e1a22, 0x1f5236];
  const metal = [0, 1, 0, 0, 1, 0, 0];
  const rings = colours.length, seg = 48, tube = 10;
  const position: number[] = [], normal: number[] = [], colour: number[] = [], kind: number[] = [], index: number[] = [];
  const col = new THREE.Color();
  // Sideways part of `down` (across the arm): where the rings drop to.
  const dl = Math.hypot(down.x, down.z) || 1;
  const dx = down.x / dl, dz = down.z / dl;
  let y = length - 0.006;
  for (let i = 0; i < rings; i++) {
    const r = metal[i] ? 0.0016 : 0.0019 + random() * 0.0003;
    const R = 0.0335 * (1 + (random() - 0.5) * 0.06);
    // It hangs: its low side slid a little way down the arm (toward the elbow), plus its own lean.
    const tilt = ((7 + random() * 5) * Math.PI) / 180;
    const lean = ((random() - 0.5) * 6 * Math.PI) / 180;
    const tiltX = -dx * tilt - dz * lean, tiltZ = -dz * tilt + dx * lean;
    // And it rests: dropped until the inside of its top touches the top of the arm there.
    const inner = 1 / Math.hypot(dx / R, dz / (R * 0.86)) - r * 0.35;
    const drop = Math.max(inner - rest(y), 0.0004);
    const ox = dx * drop, oz = dz * drop;
    col.setHex(colours[i]!);
    const base = position.length / 3;
    for (let a = 0; a <= seg; a++) {
      const th = (a / seg) * Math.PI * 2;
      const cx = Math.cos(th), cz = Math.sin(th);
      for (let b = 0; b <= tube; b++) {
        const ph = (b / tube) * Math.PI * 2;
        // D section: the inner half flattened against the arm.
        const out = Math.cos(ph);
        const radial = out >= 0 ? out : out * 0.35;
        const nRad = out >= 0 ? out : -1;
        const nUp = out >= 0 ? Math.sin(ph) : 0;
        const nl = Math.hypot(nRad, nUp) || 1;
        const px = cx * (R + radial * r), pz = cz * (R + radial * r);
        position.push(px + ox, y + Math.sin(ph) * r * 1.15 + px * tiltX + pz * tiltZ, pz * 0.86 + oz);
        normal.push((cx * nRad) / nl, nUp / nl, (cz * nRad) / nl);
        colour.push(col.r, col.g, col.b);
        kind.push(metal[i]!);
      }
    }
    for (let a = 0; a < seg; a++) {
      for (let b = 0; b < tube; b++) {
        const v = base + a * (tube + 1) + b;
        index.push(v, v + 1, v + tube + 1, v + 1, v + tube + 2, v + tube + 1);
      }
    }
    y -= 2 * r * 1.15 + 0.0003 + random() * 0.0008;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(colour, 3));
  g.setAttribute('aMetal', new THREE.Float32BufferAttribute(kind, 1));
  g.setIndex(index);
  return g;
}

/**
 * The rider's surfaces, meshed in build workers, all at once (see app/jobs.ts). Memoised, so
 * main.ts can start them before the world and createRider() picks up the same results.
 */
export function riderSurfaces(detail: number): Promise<[PartMesh, PartMesh, PartMesh, PartMesh, PartMesh, PartMesh, HairlineLayout, readonly [DupattaHalf, DupattaHalf], Uint16Array]> {
  const q = Math.min(Math.max(detail, 0.5), 1);
  return Promise.all([
    job('part', { name: 'hands', h: 0.0012 / q, mirror: true, smoothing: 2 }),
    job('part', { name: 'head', h: 0.002 / q, mirror: false, smoothing: 2 }),
    job('part', { name: 'top', h: 0.006 / q, mirror: false, smoothing: 8 }),
    job('part', { name: 'trousers', h: 0.0042 / q, mirror: false, smoothing: 6 }),
    job('part', { name: 'feet', h: 0.0022 / q, mirror: true, smoothing: 2 }),
    job('part', { name: 'cap', h: 0.004 / q, mirror: false, smoothing: 3 }),
    job('hairline', null),
    job('dupatta', null),
    job('noise', null),
  ]);
}

export async function createRider(context: BuildContext): Promise<Part> {
  const { rig, detail } = context;
  const { pose: bindPose, frames: bind } = bindFrames();
  const r = bindPose.right;
  const at = (f: BoneFrame, x: number, y: number, z: number): Vec3 => toSeat(f, x, y, z, { x: 0, y: 0, z: 0 });

  // --- Skin: both hands (right modelled, left mirrored) and the head with the neck. ---
  const hand = buildHand(bind[BONE.hand]!, bind[BONE.forearm]!.o);
  const foot = buildFoot(bind);
  const [hands, head, top, trousers, feet, cap, hairlineLayout, halves, noise] = await riderSurfaces(detail);
  fillNoise(noise);

  const handFrame = bind[BONE.hand]!;
  // The skin's per-vertex masks (skin.ts): what is palm, what is pressed on something, a zone.
  const wristP = at(handFrame, WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z);
  const ropeAt = { x: 0, y: 0, z: 0 };
  const handAttr = skinAttributes(hands, hand, {
    // Palm side = facing the rope's axis (in the hand frame's plane across the rope).
    // Beyond the fingers' wrap, on the hand's own body, palm skin is what faces away from its back
    // (+x of the hand frame): the ball of the thumb seen from the rider's eye is palm, not back.
    palmar(p, n) {
      const d = sub(p, handFrame.o);
      const rx = dot(d, handFrame.x), rz = dot(d, handFrame.z);
      const r = Math.hypot(rx, rz) || 1;
      const finger = Math.min(Math.max((-(rx * dot(n, handFrame.x) + rz * dot(n, handFrame.z)) / r) * 1.6 + 0.2, 0), 1);
      const body = Math.min(Math.max((r - 0.03) / 0.015, 0), 1);
      const palm = Math.min(Math.max(-dot(n, handFrame.x) * 1.5 + 0.3, 0), 1);
      return finger + (Math.max(finger, palm) - finger) * body;
    },
    // Contact falls off over ~4 mm from the rope's surface (the bind pose is the grip pose, so it
    // holds while the hands are on the ropes).
    contact(p) {
      ropeCentre(1, p.y, ropeAt);
      return Math.exp(-Math.max(Math.hypot(p.x - ropeAt.x, p.z - ropeAt.z) - ROPE_RADIUS, 0) / 0.0035);
    },
    zone: (p) => Math.exp(-((Math.hypot(p.x - wristP.x, p.y - wristP.y, p.z - wristP.z) / 0.03) ** 2)),
  });
  const footFrame = bind[BONE.foot]!;
  const wear = buildFootwear(bind, foot.shape);
  const footAttr = skinAttributes(feet, foot, {
    // Sole side: low on the foot and not facing up.
    palmar(p, n) {
      const z = dot(sub(p, footFrame.o), footFrame.z);
      return Math.min(Math.max((SOLE_Z + 0.016 - z) / 0.012, 0), 1) * Math.min(Math.max(1 - dot(n, footFrame.z) * 1.2, 0), 1);
    },
    // Standing on the footbed; under and beside the straps; under the anklet.
    contact(p, n) {
      const z = dot(sub(p, footFrame.o), footFrame.z);
      const bed = Math.exp(-Math.max(z - SOLE_Z, 0) / 0.0035) * Math.min(Math.max(0.7 - dot(n, footFrame.z), 0), 1);
      // (The straps cross the forefoot only, the anklet the ankle only: most vertices skip both.)
      const y = dot(sub(p, footFrame.o), footFrame.y);
      let strap = 0;
      if (y > 0.04) for (const line of wear.straps) strap = Math.max(strap, 1 - (toLine(p, line) - STRAP.halfWidth) / 0.0035);
      const chain = y < 0.06 && z > -0.03 && z < 0.03 ? 0.6 * (1 - (toLine(p, wear.anklet) - 0.001) / 0.002) : 0;
      return Math.min(Math.max(bed, strap * 0.9, chain, 0), 1);
    },
    // Dust of the track, low on the foot.
    zone: (p) => Math.min(Math.max((SOLE_Z + 0.03 - dot(sub(p, footFrame.o), footFrame.z)) / 0.026, 0), 1),
  });

  // --- Cloth. ---

  const wristBind = at(bind[BONE.hand]!, WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z);
  const elbowFold: Fold = {
    p: r.elbow,
    inner: norm({ x: norm(sub(r.shoulder, r.elbow)).x + norm(sub(wristBind, r.elbow)).x, y: norm(sub(r.shoulder, r.elbow)).y + norm(sub(wristBind, r.elbow)).y, z: norm(sub(r.shoulder, r.elbow)).z + norm(sub(wristBind, r.elbow)).z }),
    radius: 0.075,
  };
  const belly: Fold = { p: at(bind[BONE.spine]!, 0, 0.17, -0.11), inner: { x: 0, y: 0, z: -1 }, radius: 0.1 };
  const kneeIn = norm({ x: 0, y: norm(sub(r.hip, r.knee)).y + norm(sub(r.ankle, r.knee)).y, z: norm(sub(r.hip, r.knee)).z + norm(sub(r.ankle, r.knee)).z });
  const knee: Fold = { p: r.knee, inner: kneeIn, radius: 0.1 };
  const lap: Fold = { p: at(bind[BONE.thigh]!, 0, 0.07, 0.07), inner: { x: 0, y: 1, z: 0 }, radius: 0.09 };
  const spineBind = bind[BONE.spine]!;
  const thighBind = bind[BONE.thigh]!;
  const backPanel = thinBackPanel(top.positions);
  // Where the dupatta lies on the kurta, and where the hair lies down the back, the kurta under them
  // is held still: billowing there it would come up through them. (The dupatta's centre line where
  // it lies on the body, with its half width.)
  const strip: number[] = [];
  for (const half of halves) {
    for (let v = 0; v < half.ribbon.length / 3; v++) {
      if (half.ribbon[v * 3] !== 0.5 || half.ribbon[v * 3 + 2]! > 0.4) continue;
      strip.push(half.positions[v * 3]!, half.positions[v * 3 + 1]!, half.positions[v * 3 + 2]!, half.metric[v * 3 + 2]!);
    }
  }
  const covered = (p: Vec3): number => {
    let c = underHair(p);
    for (let i = 0; i < strip.length; i += 4) {
      const d = Math.hypot(p.x - strip[i]!, p.y - strip[i + 1]!, p.z - strip[i + 2]!) - strip[i + 3]!;
      if (d < 0.02) c = Math.max(c, 1 - smoothstep(-0.005, 0.02, d));
    }
    return c;
  };
  const forearmBind = bind[BONE.forearm]!;
  /** How far down its forearm a point of either sleeve is, m. */
  const alongForearm = (p: Vec3): number => dot(sub(mirrorX(p, p.x < 0 ? -1 : 1), forearmBind.o), forearmBind.y);
  const panelLength = PANEL_HINGE - backPanel.hem;
  const topRig: WindRig = (p, bone, loose) => {
    // Back panel: hinged where it leaves the seat, bending in from there, free at its hem.
    if (p.z > backPanel.front && p.y < PANEL_HINGE) {
      const d = Math.min((PANEL_HINGE - p.y) / panelLength, 1);
      return [d ** 1.5 * panelLength, 0.3 + d, 0.02 + d * panelLength];
    }
    const b = bone > BONE.foot ? bone - LEFT : bone;
    if (b === BONE.thigh) {
      // Lap panel: it lies on the thighs; its hem above the knees and its edges at the side
      // slits lift, and ripples run out to them.
      const d = sub(mirrorX(p, p.x < 0 ? -1 : 1), thighBind.o);
      const tx = dot(d, thighBind.x), ty = dot(d, thighBind.y), tz = dot(d, thighBind.z);
      const edge = smoothstep(0, 0.05, -tz) * smoothstep(0.02, 0.06, tx);
      const free = Math.max(smoothstep(0.14, KURTA_HEM, ty), 0.8 * edge);
      return [0, 0.2 + free + 0.25 * (1 - smoothstep(0, 0.14, ty)), Math.max(ty - 0.12, 0) + 0.6 * edge * Math.max(-tz, 0)];
    }
    // Over the body it billows, folds and ripples where it has its ease (clothMotion.ts torsoLift).
    if (b === BONE.spine || b === BONE.pelvis) return [0, torsoLift(p, loose) * (1 - 0.85 * covered(p)), 0];
    // Sleeves: loose up the arm, still under the flared end (billowing there it would come through).
    if (b === BONE.forearm) return [0, SLEEVE_LIFT * loose * sleeveEase(alongForearm(p)), 0];
    // (Where the dupatta lies over the shoulder, held like the body under it.)
    return [0, SLEEVE_LIFT * loose * (p.y > 0.38 ? 1 - 0.85 * covered(p) : 1), 0];
  };
  const topAttr = clothAttributes(
    top,
    bind,
    elbowFold,
    belly,
    (p, bone) => {
      // The back panel hangs free behind the plank; the front panel lies on the lap.
      if (p.z > backPanel.front && p.y < 0.06) return Math.min(Math.max((0.06 - p.y) / 0.1, 0), 1) * 2.2;
      if (bone === BONE.thigh || bone === BONE.thigh + LEFT) return 0.75;
      if (bone === BONE.spine || bone === BONE.pelvis) {
        const ly = dot(sub(p, spineBind.o), spineBind.y);
        return 0.35 + 0.65 * (1 - Math.min(Math.max((ly - 0.12) / 0.25, 0), 1));
      }
      return 0.6;
    },
    topRig,
  );
  const shinBind = bind[BONE.shin]!;
  const { fold: kneeCloth, taut: kneeCap } = kneeDrape(r, kneeIn);
  const trouserAttr = clothAttributes(
    trousers,
    bind,
    knee,
    lap,
    (p, bone) => {
      if (bone === BONE.shin || bone === BONE.shin + LEFT) {
        const q2 = mirrorX(p, p.x < 0 ? -1 : 1);
        const ly = dot(sub(q2, shinBind.o), shinBind.y);
        return 0.5 - 0.35 * Math.min(Math.max((ly - 0.15) / 0.2, 0), 1);
      }
      return 0.4;
    },
    // The suruwal only ripples and billows where it is loose; over the knee it is pulled tight, and
    // under the kurta's lap panel it is held (billowing there it would come up through the panel).
    (p, bone, loose) => {
      // (Gently on the shin: stronger ripples there, caught still, read as rings round the leg.)
      // (And still under the flared end.)
      if (bone === BONE.shin || bone === BONE.shin + LEFT) {
        const under = smoothstep(FLARES.leg.from + 0.01, FLARES.leg.from - 0.04, dot(sub(mirrorX(p, p.x < 0 ? -1 : 1), shinBind.o), shinBind.y));
        return [0, 0.75 * loose * (1 - kneeCap(p.x, p.y, p.z)) * under, 0];
      }
      const ty = dot(sub(mirrorX(p, p.x < 0 ? -1 : 1), thighBind.o), thighBind.y);
      return [0, 0.7 * (1 - kneeCap(p.x, p.y, p.z)) * (0.2 + 0.8 * smoothstep(KURTA_HEM - 0.03, KURTA_HEM + 0.01, ty)), 0];
    },
  );
  // Static drape: soft folds running along each limb (noise stretched along the bone), plus
  // finer creasing; looser cloth (aCloth.w) folds deeper.
  const drape = (
    part: PartMesh,
    attr: Record<string, [Float32Array, number]>,
    depth: number,
    seed: number,
    extra?: (x: number, y: number, z: number, v: number) => number,
    taut?: (x: number, y: number, z: number, v: number) => number,
    scale = 26,
    fineDepth = 0.0006,
  ): void => {
    const axis = attr.aAxis![0];
    const cloth = attr.aCloth![0];
    displaceAlongNormals(part, (v, x, y, z) => {
      const ax = axis[v * 4]!, ay = axis[v * 4 + 1]!, az = axis[v * 4 + 2]!;
      const along = x * ax + y * ay + z * az;
      const qx = (x - ax * along * 0.85) * scale, qy = (y - ay * along * 0.85) * scale, qz = (z - az * along * 0.85) * scale;
      // Smooth ridge on the noise's zero set (a 1 - |n| cusp left a hard-edged groove on the mesh).
      const ridge = Math.exp(-((noise3(qx + seed, qy, qz) / DRAPE_RIDGE_WIDTH) ** 2));
      const fine = noise3(x * 70 + seed, y * 70, z * 70);
      const rib = cloth[v * 4]!;
      const slack = 1 - (taut?.(x, y, z, v) ?? 0);
      const h = (ridge * depth * (0.45 + 0.55 * Math.min(cloth[v * 4 + 3]!, 1)) * slack + fine * fineDepth * slack + (extra?.(x, y, z, v) ?? 0)) * (1 - rib * 0.85);
      // aAxis.w: the baked height, so the materials can shade the valleys between folds.
      axis[v * 4 + 3] = h;
      return h;
    });
  };
  topAttr.aOrg = clothOrigins(top, bind);
  trouserAttr.aOrg = clothOrigins(trousers, bind);
  // (Toward its flared end the sleeve's folds give way to a plain tube.)
  const onForearm = (v: number): boolean => top.skinIndex[v * 4] === BONE.forearm || top.skinIndex[v * 4] === BONE.forearm + LEFT;
  drape(
    top,
    topAttr,
    0.0048,
    3.7,
    (x, y, z, v) => (onForearm(v) ? sleevePlain(alongForearm({ x, y, z })) : 0),
    (x, y, z, v) => (onForearm(v) ? 1 - sleeveEase(alongForearm({ x, y, z })) : 0),
  );
  // The suruwal: its knee folds over the same soft drape. (No rings gathered above the ankle:
  // they read as grooves cut round the leg.)
  drape(
    trousers,
    trouserAttr,
    // (Soft folds along the leg, so the suruwal stays cloth and not a tight tube.)
    0.0034,
    11.2,
    (x, y, z) => kneeCloth(x, y, z) * (1 - 0.55 * kneeCap(x, y, z)),
    (x, y, z) => kneeCap(x, y, z) * 0.4,
    // Cotton (a 4 mm mesh): broader ridges and almost no fine crumple, which drew crushed paper.
    15,
    0.00015,
  );
  // What the feet wear: the right side's mesh and its mirror, each rigid on its foot bone.
  const wearMesh = withMirror(wear.mesh);
  const wearCount = wear.mesh.positions.length / 3;
  const wearAcc = new Float32Array(wearCount * 8);
  wearAcc.set(wear.acc);
  wearAcc.set(wear.acc, wearCount * 4);
  const wearSkin = new Uint16Array(wearCount * 8);
  const wearWeight = new Float32Array(wearCount * 8);
  for (let v = 0; v < wearCount * 2; v++) {
    wearSkin[v * 4] = v < wearCount ? BONE.foot : BONE.foot + LEFT;
    wearWeight[v * 4] = 1;
  }
  const footwear: PartMesh = { ...wearMesh, skinIndex: wearSkin, skinWeight: wearWeight, tags: new Float32Array(0), rightCount: wearCount, bake: null };

  // --- Scene graph: bones and skinned meshes under the seat. ---
  const uniforms = createRiderUniforms();
  const root = new THREE.Group();
  root.name = 'rider';
  rig.seat.add(root);
  const bones = Array.from({ length: BONE_COUNT }, () => {
    const b = new THREE.Bone();
    b.matrixAutoUpdate = false;
    root.add(b);
    return b;
  });
  const inverse = bindInverses(bind);
  const inverses = bones.map((_, i) => new THREE.Matrix4().fromArray(inverse, i * 16));
  const identity = new THREE.Matrix4();
  // One skeleton for every skinned mesh: three.js then updates its bone matrices once a frame.
  const skeleton = new THREE.Skeleton(bones, inverses);
  const add = (geometry: THREE.BufferGeometry, material: THREE.Material, name: string): THREE.SkinnedMesh => {
    const mesh = new THREE.SkinnedMesh(geometry, material);
    mesh.name = name;
    mesh.bind(skeleton, identity);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    root.add(mesh);
    return mesh;
  };
  const skinExtra = (attr: ReturnType<typeof skinAttributes>): Record<string, [Float32Array, number]> => ({ aSkin: [attr.aSkin, 4], aSkin2: [attr.aSkin2, 4], aSkin3: [attr.aSkin3, 4] });
  add(geometryOf(hands, skinExtra(handAttr)), createSkinMaterial(uniforms, hand, bind), 'rider-hands');
  add(geometryOf(head, {}), createFaceMaterial(bind[BONE.head]!), 'rider-head');
  add(geometryOf(top, topAttr), createTopMaterial(uniforms, bind), 'rider-top');
  add(geometryOf(trousers, trouserAttr), createTrouserMaterial(uniforms, bind), 'rider-trousers');
  // The loose flared ends of the sleeves and legs, which the wind moves freely.
  for (const [name, flare, material] of [
    ['rider-sleeve-flare', FLARES.sleeve, createTopMaterial(uniforms, bind, FLARES.sleeve)],
    ['rider-leg-flare', FLARES.leg, createTrouserMaterial(uniforms, bind, FLARES.leg)],
  ] as const) {
    const sheet = flareMesh(bind, flare);
    add(geometryOf(sheet.part, sheet.attributes), material, name);
  }
  add(geometryOf(feet, skinExtra(footAttr)), createSkinMaterial(uniforms, 'foot', bind), 'rider-feet');
  add(geometryOf(footwear, { aAcc: [wearAcc, 4] }), createFootwearMaterial(bind), 'rider-footwear');
  const hairCap = add(geometryOf(cap, {}), createHairCapMaterial(bind[BONE.head]!), HAIR_CAP_NAME);
  // (Its edge cast a hard arch of shadow on the forehead; the head under it shades all it would.)
  hairCap.castShadow = false;
  const dupatta = createDupattaMaterial(uniforms);
  for (const half of halves) add(geometryOf(half, { aRibbon: [half.ribbon, 3], aRibbonM: [half.metric, 3] }), dupatta, 'rider-dupatta');
  // Dashain: glass bangles on both wrists.
  const bangles = createBangleMaterial();
  const sleeve = createEvaluator(topShape(bind));
  const wristSkin = createEvaluator(hand.shape);
  for (const b of [BONE.forearm, BONE.forearm + LEFT]) {
    const f = bind[b]!;
    const down = { x: -f.x.y, y: -f.y.y, z: -f.z.y };
    const dl = Math.hypot(down.x, down.z) || 1;
    const rest = (y: number): number => {
      for (let s = 0.06; s > 0; s -= 0.0005) {
        const p = toSeat(f, (-down.x / dl) * s, y, (-down.z / dl) * s, scratch);
        if (Math.min(sleeve.evaluate(p.x, p.y, p.z), wristSkin.evaluate(Math.abs(p.x), p.y, p.z)) < 0) return s;
      }
      return 0;
    };
    const mesh = new THREE.Mesh(bangleGeometry(forearmLength(bind), b * 7 + 3, down, rest), bangles);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    bones[b]!.add(mesh);
  }
  const eyes = new THREE.Group();
  const eyeball = eyeGeometry();
  const eyeMaterial = createEyeMaterial();
  const balls = [1, -1].map((side) => {
    const eye = new THREE.Mesh(eyeball, eyeMaterial);
    eye.position.set(side * FACE.eye.x, FACE.eye.y, FACE.eye.z);
    eye.receiveShadow = true;
    eyes.add(eye);
    return { side, eye };
  });
  // Lashes and gold (ear studs with jhumka bells, the phuli): seen only from outside, like the eyes.
  const lashMaterial = createLashMaterial();
  const lashShapes = lashGeometry(29);
  const lashes = new THREE.Mesh(lashShapes.lower, lashMaterial);
  lashes.receiveShadow = true;
  // The upper lids and their lashes turn together on the line through both eyes' centres.
  const lids = new THREE.Group();
  lids.position.set(0, FACE.eye.y, FACE.eye.z);
  const lidSkin = new THREE.Mesh(lidGeometry(new THREE.Color(LID_TONES.skin), new THREE.Color(LID_TONES.lash)), createLidMaterial());
  lidSkin.receiveShadow = true;
  const upperLashes = new THREE.Mesh(lashShapes.upper.translate(0, -FACE.eye.y, -FACE.eye.z), lashMaterial);
  upperLashes.receiveShadow = true;
  lids.add(lidSkin, upperLashes);
  eyes.add(lids);
  const gold = new THREE.Mesh(jewelleryGeometry(), createGoldMaterial());
  gold.castShadow = true;
  gold.receiveShadow = true;
  // The fine hairs of the hairline: on the head, and like the eyes not drawn from inside it.
  const hairline = new THREE.Mesh(hairlineGeometry(hairlineLayout), createHairlineMaterial());
  hairline.name = 'rider-hairline';
  hairline.receiveShadow = true;
  hairline.frustumCulled = false;
  eyes.add(lashes, gold, hairline);
  bones[BONE.head]!.add(eyes);

  // Perf probe: ?riderdebug=hide | noshadow | plain | x8.
  const probe = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('riderdebug');
  if (probe === 'hide') root.visible = false;
  root.traverse((o) => {
    if (!(o instanceof THREE.SkinnedMesh)) return;
    if (probe === 'noshadow') o.castShadow = false;
    if (probe === 'plain') o.material = new THREE.MeshStandardNodeMaterial({ color: 0x884433 });
    // ?riderdebug=ids: the garments in flat colours by part, still moving (materials.ts garmentIds).
    const kind = ({ 'rider-top': 'top', 'rider-trousers': 'trousers', 'rider-dupatta': 'dupatta' } as const)[o.name as 'rider-top'];
    if (probe === 'ids' && kind) (o.material as THREE.NodeMaterial).outputNode = garmentIds(kind);
  });
  // ?riderdebug=x8 draws each of the rider's skinned meshes eight times over (the same pixels):
  // what they cost, amplified above the noise of a busy machine. (With ?hairdebug=x8 for the hair.)
  if (probe === 'x8') {
    for (const o of [...root.children]) {
      if (!(o instanceof THREE.SkinnedMesh) || o.name === HAIR_CAP_NAME) continue;
      for (let i = 0; i < 7; i++) add(o.geometry, o.material as THREE.Material, o.name);
    }
  }

  const frames = createFrames();
  const matrix = new Float32Array(16);
  const hair = createHair(context);
  const clothMemory = createClothMemory();
  const air = createClothAir();
  const gaze: Gaze = { blink: 0, yaw: 0, pitch: 0 };
  const aim: Aim = { yaw: 0, pitch: 0 };
  const viewer = new THREE.Vector3();
  const seatTurn = new THREE.Quaternion();
  const skinning = new THREE.Matrix4();
  const toBind = new THREE.Matrix3();
  const sun = new THREE.Vector3();
  /** The hands' bones, right and left. */
  const HANDS = [BONE.hand, BONE.hand + LEFT] as const;
  return {
    update(frame) {
      const { pose, breeze } = frame;
      // Solved once here and handed to the hair, which needs the same frames.
      solveBones(pose, frames);
      hair.update(frame, frames);
      // The eye sits inside the head: neither the eyes nor the hair cap is drawn from there.
      const outside = frame.view !== 'eyes';
      eyes.visible = outside;
      hairCap.visible = outside;
      FACE_IN_EYES.value = outside ? 0 : 1;
      for (let i = 0; i < BONE_COUNT; i++) {
        const f = frames[i]!;
        uniforms.bones.array[i * 2]!.set(f.o.x, f.o.y, f.o.z, 0);
        uniforms.bones.array[i * 2 + 1]!.set(f.y.x, f.y.y, f.y.z, 0);
        frameMatrix(frames[i]!, matrix);
        bones[i]!.matrix.fromArray(matrix);
        bones[i]!.matrixWorldNeedsUpdate = true;
      }
      // The sun as each hand sees it, for the shadows its fingers throw: the seat tilts with the
      // swing, and each hand turns on its rope.
      rig.seat.getWorldQuaternion(seatTurn);
      RIDER_SIDE.value.set(1, 0, 0).applyQuaternion(seatTurn);
      seatTurn.invert();
      for (let side = 0; side < HANDS.length; side++) {
        const bone = HANDS[side]!;
        toBind.setFromMatrix4(skinning.multiplyMatrices(bones[bone]!.matrix, inverses[bone]!)).transpose();
        sun.set(SUN_DIRECTION.x, SUN_DIRECTION.y, SUN_DIRECTION.z).applyQuaternion(seatTurn).applyMatrix3(toBind).normalize();
        uniforms.sunInHand.array[side]!.set(side === 0 ? sun.x : -sun.x, sun.y, sun.z, 0);
      }
      if (outside) {
        // The eyes: they blink, look about, and meet the eye of someone looking at her face.
        // (Both calls bring their object's world matrix up to date themselves.)
        eyes.worldToLocal(frame.camera.getWorldPosition(viewer));
        gazeAt(frame.time, aimAt(viewer.x, viewer.y - FACE.eye.y, viewer.z - FACE.eye.z, aim), gaze);
        for (const { side, eye } of balls) eye.rotation.set(gaze.pitch, eyeYaw(side, gaze), 0, 'YXZ');
        // (The upper lid also follows the eyes down.)
        const shut = LID_REST + (1 - LID_REST) * gaze.blink;
        lids.rotation.x = -LID_CLOSE * shut + Math.min(gaze.pitch, 0) * 0.7 * (1 - gaze.blink);
        EYES_SHUT.value = gaze.blink;
      }
      const R = pose.right;
      const wrist = toSeat(frames[BONE.hand]!, WRIST_LOCAL.x, WRIST_LOCAL.y, WRIST_LOCAL.z, scratch);
      uniforms.elbow.value = Math.min(Math.max((Math.PI - angle(R.shoulder, R.elbow, wrist, R.elbow) - 0.4) / 1.6, 0), 1);
      uniforms.knee.value = Math.min(Math.max((Math.PI - angle(R.hip, R.knee, R.ankle, R.knee) - 0.3) / 1.7, 0), 1);
      uniforms.lap.value = Math.min(Math.max((2.25 - angle(pose.neck, pose.pelvis, R.knee, R.hip)) / 0.9, 0), 1);
      const weight = breeze.apparentGravity;
      uniforms.grip.value = Math.min(Math.max((Math.hypot(weight.y, weight.z) / GRAVITY - 0.6) / 2, 0), 1);
      // Cloth in the air (clothMotion.ts stepCloth, materials.ts clothWind). Last frame's values are kept for
      // the motion vectors; with dt = 0 (a frozen shot) nothing moves and the two are equal.
      uniforms.windPrev.value.copy(uniforms.wind.value);
      uniforms.flutterPrev.value = uniforms.flutter.value;
      uniforms.driftPrev.value.copy(uniforms.drift.value);
      uniforms.swayPrev.value.copy(uniforms.sway.value);
      uniforms.scarfPrev.value.copy(uniforms.scarf.value);
      uniforms.flarePrev.value.copy(uniforms.flare.value);
      uniforms.puffPrev.value.copy(uniforms.puff.value);
      stepCloth(clothMemory, air, breeze, frame.time, frame.dt);
      uniforms.wind.value.set(air.wind.x, air.wind.y, air.wind.z, air.light);
      uniforms.flutter.value = air.flutter;
      uniforms.drift.value.set(air.drift.x, air.drift.y, air.drift.z);
      uniforms.sway.value.fromArray(air.sway);
      uniforms.scarf.value.fromArray(air.scarf);
      uniforms.flare.value.fromArray(air.flare);
      uniforms.puff.value.set(air.puff[0], air.puff[1], air.puff[2], sleeveFill(air.puff[0]));
    },
  };
}
const scratch: Vec3 = { x: 0, y: 0, z: 0 };
