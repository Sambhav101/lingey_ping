import { describe, expect, it } from 'vitest';
import { FACE, STERNAL_NOTCH, headShape, mouthRise } from '../src/rider/body';
import { buildPart } from '../src/rider/build';
import { eyeGeometry, lashGeometry, lidGeometry, LID, LID_CLOSE, LID_REST } from '../src/rider/faceParts';
import * as THREE from 'three/webgpu';
import { createEvaluator } from '../src/rider/sdf';
import { createHeadField } from '../src/rider/headField';
import { BONE, bindFrames, createFrames, solveBones, toSeat } from '../src/rider/skeleton';
import { NEUTRAL_LEAN, createPose, poseFromLean } from '../src/sim/pose';

declare const process: { env: Record<string, string | undefined> };

const E = FACE.eye;
/**
 * Largest second difference (2 mm steps) of the front of the cheeks beside the mouth, above the
 * jawline, m (about 0.2 mm now; 0.84 with round 6's band).
 */
const CHEEK_BEND = 0.0004;

describe('face', () => {
  const { frames } = bindFrames();
  const head = createEvaluator(headShape(frames));
  /** The head's distance field at a point given in the head frame (x right, y up, z back). */
  const sdf = (x: number, y: number, z: number): number => {
    const p = toSeat(frames[BONE.head]!, x, y, z, { x: 0, y: 0, z: 0 });
    return head.evaluate(p.x, p.y, p.z);
  };

  /** Half width of the head at (y, z): the largest |x| inside it, scanning in from the side. */
  const halfWidth = (y: number, z: number): number => {
    for (let x = 0.12; x > 0; x -= 0.0002) if (sdf(x, y, z) < 0) return x;
    return 0;
  };
  /** The height of the notch of the breastbone in the head frame, m. */
  const notchInHead = (): number => {
    const n = toSeat(frames[BONE.spine]!, 0, STERNAL_NOTCH.y, STERNAL_NOTCH.z, { x: 0, y: 0, z: 0 });
    const H = frames[BONE.head]!;
    return (n.x - H.o.x) * H.y.x + (n.y - H.o.y) * H.y.y + (n.z - H.o.z) * H.y.z;
  };
  /** The front of the head at (x, y): the most forward z inside it. */
  const front = (x: number, y: number): number => {
    for (let z = -0.16; z < 0.06; z += 0.0002) if (sdf(x, y, z) < 0) return z;
    return Number.NaN;
  };
  /** The point of the midline profile in [y0, y1] standing furthest forward (deepest with `deep`). */
  const extreme = (y0: number, y1: number, deep: boolean): { y: number; z: number } => {
    let best = { y: y0, z: deep ? -Infinity : Infinity };
    for (let y = y0; y <= y1; y += 0.0002) {
      const z = front(0, y);
      if (deep ? z > best.z : z < best.z) best = { y, z };
    }
    return best;
  };

  it('keeps the proportions of a young woman\'s face (round 6: a long heavy jaw and a beaked chin read as a mannequin)', () => {
    const glabella = extreme(0.214, 0.235, false);
    const nasion = extreme(0.2, glabella.y, true);
    const tip = extreme(0.15, 0.2, false);
    const sn = extreme(0.148, tip.y - 0.004, true);
    const sto = extreme(FACE.mouth.y - 0.006, FACE.mouth.y + 0.004, true);
    const ls = extreme(sto.y, sn.y, false);
    const li = extreme(0.124, sto.y, false);
    const pog = extreme(0.095, 0.117, false);
    // Menton: the lowest point of the chin.
    let me = 1;
    for (let z = -0.1; z <= -0.07; z += 0.001) {
      for (let y = 0.06; y < 0.12; y += 0.0002) {
        if (sdf(0, y, z) < 0) {
          me = Math.min(me, y);
          break;
        }
      }
    }
    let zy = 0;
    for (let y = 0.17; y <= 0.205; y += 0.0025) zy = Math.max(zy, 2 * halfWidth(y, -0.03));
    let go = 0;
    for (let y = 0.12; y <= 0.135; y += 0.0025) go = Math.max(go, 2 * halfWidth(y, -0.008));
    const al = 2 * halfWidth(FACE.ala.y, FACE.ala.z);
    const faceHeight = nasion.y - me;
    const middle = glabella.y - sn.y;
    const lower = sn.y - me;
    const upper = FACE.hairline.y + FACE.hairline.ry - glabella.y;
    const fissure = 2 * FACE.lids.hw * Math.cos(FACE.lids.tilt);
    const intercanthal = 2 * (FACE.eye.x - FACE.lids.hw);
    // Nasolabial angle: between the columella (subnasale to tip) and the upper lip (to labrale superius).
    const a = { y: tip.y - sn.y, z: tip.z - sn.z }, b = { y: ls.y - sn.y, z: ls.z - sn.z };
    const nasolabial = (Math.acos((a.y * b.y + a.z * b.z) / (Math.hypot(a.y, a.z) * Math.hypot(b.y, b.z))) * 180) / Math.PI;
    // The lips against the line from the nose tip to the chin (positive = behind it).
    const behindE = (p: { y: number; z: number }): number => p.z - (tip.z + ((pog.z - tip.z) * (tip.y - p.y)) / (tip.y - pog.y));
    const chinWide = 2 * halfWidth(me + 0.006, pog.z + 0.008);
    // Halfway up the neck, between the notch of the breastbone and the chin (a fixed height in
    // the head frame climbed to under the jaw as the head came down).
    const neck = 2 * halfWidth((notchInHead() + me) / 2, 0.006);
    if (process.env.FACE_REPORT) {
      console.log(JSON.stringify({ glabella, nasion, tip, sn, ls, sto, li, pog, me, zy, go, al, faceHeight, middle, lower, upper, nasolabial, eLs: behindE(ls), eLi: behindE(li), chinWide, neck }, (_, v) => (typeof v === 'number' ? +v.toFixed(4) : v)));
    }
    // Widths: cheekbones ~125-132 mm, the jaw's angles ~92-100, the jaw about three quarters of the cheeks.
    expect(zy).toBeGreaterThan(0.122);
    expect(zy).toBeLessThan(0.136);
    expect(go).toBeGreaterThan(0.088);
    expect(go).toBeLessThan(0.104);
    expect(go / zy).toBeGreaterThan(0.68);
    expect(go / zy).toBeLessThan(0.8);
    // Heights: nasion to menton 100-121 mm; the middle third up to a fifth longer than the lower;
    // the face 0.77-0.95 as high as it is wide (an oval, not long).
    // (A shorter chin than the textbook thirds, since the distance between mouth and chin read as
    // too big: the floor was 106 mm and the thirds within 0.12.)
    expect(faceHeight).toBeGreaterThan(0.1);
    expect(faceHeight).toBeLessThan(0.121);
    expect(middle / lower).toBeGreaterThan(0.88);
    expect(middle / lower).toBeLessThan(1.22);
    expect(lower).toBeLessThan(0.07);
    expect(upper).toBeGreaterThan(0.038);
    expect(faceHeight / zy).toBeGreaterThan(0.77);
    expect(faceHeight / zy).toBeLessThan(0.95);
    // The upper lip about a third of the lower face; the nasion behind the glabella.
    expect((sn.y - sto.y) / lower).toBeGreaterThan(0.26);
    expect((sn.y - sto.y) / lower).toBeLessThan(0.44);
    expect(nasion.z - glabella.z).toBeGreaterThan(0.001);
    // Eyes about an eye's width apart; nose ~32-38 mm across; mouth ~1.3-1.6 noses.
    // (Down to 0.8 of one, from 0.95: the eyes read as too far apart.)
    expect(intercanthal / fissure).toBeGreaterThan(0.8);
    expect(intercanthal / fissure).toBeLessThan(1.25);
    expect(fissure / zy).toBeGreaterThan(0.2);
    expect(fissure / zy).toBeLessThan(0.25);
    expect(al).toBeGreaterThan(0.031);
    expect(al).toBeLessThan(0.039);
    expect((2 * FACE.mouth.cornerX) / al).toBeGreaterThan(1.25);
    expect((2 * FACE.mouth.cornerX) / al).toBeLessThan(1.6);
    // Profile: the nose 14-20 mm proud of the subnasale; a nasolabial angle of 90-115 degrees;
    // the lips just behind the line from the nose to the chin; the chin no further forward than
    // the lower lip, and broad and round underneath (not a beak from below).
    expect(sn.z - tip.z).toBeGreaterThan(0.014);
    expect(sn.z - tip.z).toBeLessThan(0.02);
    expect(nasolabial).toBeGreaterThan(90);
    expect(nasolabial).toBeLessThan(115);
    expect(behindE(ls)).toBeGreaterThan(0.001);
    expect(behindE(ls)).toBeLessThan(0.008);
    expect(behindE(li)).toBeGreaterThan(-0.001);
    expect(behindE(li)).toBeLessThan(0.006);
    expect(pog.z).toBeGreaterThan(li.z - 0.001);
    expect(chinWide).toBeGreaterThan(0.024);
    // The neck about 7-8.5 cm across (it read as too long and thick at 9.6 cm, and still too long
    // and wide at 8.2).
    expect(neck).toBeGreaterThan(0.07);
    expect(neck).toBeLessThan(0.085);
  });

  /** `front`, refined to a few micrometres (its scan steps 0.2 mm). */
  const frontFine = (x: number, y: number): number => {
    const z = front(x, y);
    let lo = z - 0.0002, hi = z;
    for (let i = 0; i < 12; i++) {
      const m = (lo + hi) / 2;
      if (sdf(x, y, m) < 0) hi = m;
      else lo = m;
    }
    return hi;
  };

  it('draws the lower edge of the face as one curve from the chin to the jaw (a dip in it hung the chin on the face as a cup)', () => {
    // The lowest point at each x as the close-up sees it: a little from above, so farther points
    // stand higher (TILT per metre of depth).
    const TILT = 0.15;
    const STEP = 0.006;
    // The head's main mass alone: the neck behind it would count as part of the line.
    const mass = createHeadField();
    const edge: number[] = [];
    for (let i = 0; i <= 7; i++) {
      let low = Infinity;
      for (let z = -0.115; z <= -0.02; z += 0.002) {
        for (let y = 0.088; y < 0.18 && y + TILT * z < low; y += 0.0002) {
          if (mass(i * STEP, y, z) < 0) {
            low = y + TILT * z;
            break;
          }
        }
      }
      edge.push(low);
    }
    const slopes = edge.slice(1).map((v, i) => (v - edge[i]!) / STEP);
    if (process.env.FACE_REPORT) console.log(JSON.stringify({ jawSlopes: slopes.map((v) => +v.toFixed(2)) }));
    // It only steepens (to within the measure's own grain), and never as steeply as a corner.
    for (let i = 1; i < slopes.length; i++) expect(slopes[i]!).toBeGreaterThan(slopes[i - 1]! - 0.1);
    expect(Math.max(...slopes)).toBeLessThan(1.1);
  });

  it('keeps the cheeks smooth beside the mouth (round 6: the lips\' profile ran across them as a band)', () => {
    const h = 0.002;
    for (const x of [0.03, 0.034, 0.038]) {
      const zs: number[] = [];
      for (let y = 0.134; y <= 0.17 + 1e-9; y += h / 2) zs.push(frontFine(x, y));
      let worst = 0, at = 0;
      for (let i = 2; i + 2 < zs.length; i++) {
        const b = Math.abs(zs[i + 2]! - 2 * zs[i]! + zs[i - 2]!);
        if (b > worst) [worst, at] = [b, 0.134 + (i * h) / 2];
      }
      if (process.env.FACE_REPORT) console.log(JSON.stringify({ cheekBend: { x, worst: +worst.toFixed(6), at: +at.toFixed(4) } }));
      expect(worst).toBeLessThan(CHEEK_BEND);
    }
  });

  // (9-12.5 cm until the neck read as too long.)
  it('sets the chin 6.5-9 cm over the top of the breastbone, the throat without pits (round 6: a 14 cm stalk with a hole)', () => {
    let me = 1;
    for (let y = 0.06; y < 0.12; y += 0.0002) {
      if (sdf(0, y, -0.088) < 0) {
        me = y;
        break;
      }
    }
    const chin = toSeat(frames[BONE.head]!, 0, me, -0.088, { x: 0, y: 0, z: 0 });
    const notch = toSeat(frames[BONE.spine]!, 0, STERNAL_NOTCH.y, STERNAL_NOTCH.z, { x: 0, y: 0, z: 0 });
    const neck = Math.hypot(chin.x - notch.x, chin.y - notch.y, chin.z - notch.z);
    if (process.env.FACE_REPORT) console.log(JSON.stringify({ chinToNotch: +neck.toFixed(4) }));
    expect(neck).toBeGreaterThan(0.065);
    expect(neck).toBeLessThan(0.09);
    // Up the front of the throat (head frame), from just over the notch to under the chin: nowhere
    // more than 1.5 mm behind the line between the points 8 mm above and below.
    const notchY = notchInHead();
    let pit = 0;
    for (let y = notchY + 0.012; y <= me - 0.025; y += 0.002) {
      const z = frontFine(0, y), za = frontFine(0, y + 0.008), zb = frontFine(0, y - 0.008);
      pit = Math.max(pit, z - (za + zb) / 2);
    }
    if (process.env.FACE_REPORT) console.log(JSON.stringify({ notchY: +notchY.toFixed(4), pit: +pit.toFixed(5) }));
    expect(pit).toBeLessThan(0.0015);
  });

  it('carries the head nearly level at rest (tipped back it showed under the nose and stretched the neck)', () => {
    const H = solveBones(poseFromLean(NEUTRAL_LEAN, createPose()), createFrames())[BONE.head]!;
    // + is the head leaning back, degrees.
    const pitch = (Math.atan2(H.y.z, H.y.y) * 180) / Math.PI;
    expect(pitch).toBeLessThan(0);
    expect(pitch).toBeGreaterThan(-8);
  });

  it('opens the lids on the cornea and lays the upper lid over the top of the iris', () => {
    // The cornea's apex, in front of the eye's centre, is in the open (the opening is carved).
    expect(sdf(E.x, E.y, E.z - E.r - 0.0012)).toBeGreaterThan(0);
    // On the eyeball 5.5 mm above the centre (the top of the iris), the upper lid covers it.
    const up = 0.0055;
    expect(sdf(E.x, E.y + up, E.z - Math.sqrt(E.r * E.r - up * up))).toBeLessThan(0);
    // Below the lower margin the lid covers the eyeball too.
    const down = 0.0072;
    expect(sdf(E.x, E.y - down, E.z - Math.sqrt(E.r * E.r - down * down))).toBeLessThan(0);
  });

  it('meshes the nose with every face turned outward (a wall thinner than the mesh showed as pale holes)', () => {
    // As src/rider/index.ts meshes it.
    const part = buildPart(headShape(frames), 0.002, false, 2);
    const n = toSeat(frames[BONE.head]!, FACE.nostril.x, FACE.nostril.y, FACE.nostril.z, { x: 0, y: 0, z: 0 });
    const P = part.positions;
    const I = part.indices;
    const e = 0.0003;
    let checked = 0;
    let flipped = 0;
    for (let t = 0; t < I.length; t += 3) {
      const a = I[t]! * 3, b = I[t + 1]! * 3, c = I[t + 2]! * 3;
      const cx = (P[a]! + P[b]! + P[c]!) / 3, cy = (P[a + 1]! + P[b + 1]! + P[c + 1]!) / 3, cz = (P[a + 2]! + P[b + 2]! + P[c + 2]!) / 3;
      // Both nostrils (the head is meshed whole).
      if (Math.min(Math.hypot(cx - n.x, cy - n.y, cz - n.z), Math.hypot(cx + n.x, cy - n.y, cz - n.z)) > 0.015) continue;
      const ux = P[b]! - P[a]!, uy = P[b + 1]! - P[a + 1]!, uz = P[b + 2]! - P[a + 2]!;
      const vx = P[c]! - P[a]!, vy = P[c + 1]! - P[a + 1]!, vz = P[c + 2]! - P[a + 2]!;
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const gx = head.evaluate(cx + e, cy, cz) - head.evaluate(cx - e, cy, cz);
      const gy = head.evaluate(cx, cy + e, cz) - head.evaluate(cx, cy - e, cz);
      const gz = head.evaluate(cx, cy, cz + e) - head.evaluate(cx, cy, cz - e);
      checked++;
      if (nx * gx + ny * gy + nz * gz < 0) flipped++;
    }
    expect(checked).toBeGreaterThan(100);
    expect(flipped).toBe(0);
  });

  it('rests the upper lid a little down over the iris, but over no pupil', () => {
    const p = lidGeometry(new THREE.Color(0xffffff), new THREE.Color(0)).attributes.position!;
    const turn = -LID_CLOSE * LID_REST;
    let edge = Infinity;
    for (let i = 0; i < p.count; i++) if (Math.abs(p.getX(i) - E.x) < 0.001) edge = Math.min(edge, p.getY(i) * Math.cos(turn) - p.getZ(i) * Math.sin(turn));
    if (process.env.FACE_REPORT) console.log(JSON.stringify({ restingLid: +edge.toFixed(5) }));
    // The pupil's radius (materials.ts) and the top of the iris, from the eye's centre.
    expect(edge).toBeGreaterThan(0.0019);
    expect(edge).toBeLessThan(0.0055);
  });

  it('keeps the blinking lid hidden while open, and shuts the eye with it clear of the cornea', () => {
    const g = lidGeometry(new THREE.Color(0xffffff), new THREE.Color(0));
    const p = g.attributes.position!;
    // The cornea's apex is 13.2 mm from the eye's centre; the lid turns further out than that.
    expect(LID.radius).toBeGreaterThan(E.r + 0.0012);
    // Open: every point of it is inside the head, behind the still lid.
    let shown = 0;
    for (let i = 0; i < p.count; i++) if (sdf(p.getX(i), E.y + p.getY(i), E.z + p.getZ(i)) > 0.0001) shown++;
    expect(shown / p.count).toBeLessThan(0.02);
    // Shut: along the middle of the right eye it reaches from over the upper margin to under the lower.
    const c = Math.cos(-LID_CLOSE), s = Math.sin(-LID_CLOSE);
    let top = -Infinity, bottom = Infinity;
    for (let i = 0; i < p.count; i++) {
      if (Math.abs(p.getX(i) - E.x) > 0.001) continue;
      const y = p.getY(i) * c - p.getZ(i) * s;
      top = Math.max(top, y);
      bottom = Math.min(bottom, y);
    }
    expect(bottom).toBeLessThan(-FACE.lids.drop - FACE.lids.hh);
    expect(top).toBeGreaterThan(-FACE.lids.drop + FACE.lids.hh);
  });

  it('draws the corners of the mouth up from the middle of its line: a gentle smile, not a straight or fallen mouth', () => {
    // The crease between the lips: the deepest point of the profile between them, at the middle and toward a corner.
    const crease = (x: number): number => {
      let best = { y: 0, z: -Infinity };
      const rise = mouthRise(x);
      for (let y = FACE.mouth.y + rise - 0.003; y <= FACE.mouth.y + rise + 0.003; y += 0.0001) {
        const z = front(x, y);
        if (z > best.z) best = { y, z };
      }
      return best.y;
    };
    expect(crease(0.016) - crease(0)).toBeGreaterThan(0.0008);
    expect(FACE.mouth.lift).toBeGreaterThan(0.002);
    expect(FACE.mouth.lift).toBeLessThan(0.0045);
  });

  it('stands the cornea about 1.2 mm proud of the eyeball, meeting it without a step', () => {
    const g = eyeGeometry();
    const p = g.attributes.position!;
    let front = 0;
    let least = Infinity;
    for (let i = 0; i < p.count; i++) {
      const r = Math.hypot(p.getX(i), p.getY(i), p.getZ(i));
      least = Math.min(least, r);
      front = Math.max(front, -p.getZ(i));
    }
    expect(least).toBeGreaterThan(E.r - 1e-6);
    expect(front - E.r).toBeGreaterThan(0.001);
    expect(front - E.r).toBeLessThan(0.0014);
  });

  it('roots each lash on the lid margin just outside the eyeball and sends it forward, upper ones up', () => {
    const { upper, lower } = lashGeometry(29);
    const perLash = 12;
    // Each lid's lashes for both eyes: 76 upper ones rise, the 20 lower ones fall.
    for (const [g, many, up] of [[upper, 76, true], [lower, 20, false]] as const) {
      const p = g.attributes.position!;
      expect(p.count).toBe(many * 2 * perLash);
      for (let l = 0; l < many; l++) {
        const root = l * perLash;
        const tip = root + perLash - 2;
        const d = Math.hypot(p.getX(root) - E.x, p.getY(root) - E.y, p.getZ(root) - E.z);
        expect(d).toBeGreaterThan(E.r);
        expect(d).toBeLessThan(E.r + 0.004);
        expect(p.getZ(tip)).toBeLessThan(p.getZ(root));
        expect(p.getY(tip) > p.getY(root)).toBe(up);
      }
    }
  });
});
