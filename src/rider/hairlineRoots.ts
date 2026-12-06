/**
 * Where the hairline's fine hairs grow and the way each lies (drawn by hairline.ts): short ones
 * that leave the skin where the scalp begins and sweep up and back into the locks, so the forehead
 * meets hair and not the edge of a cap. Short enough to stand
 * still on the head: laid out once, in the head frame of body.ts (x right, y up, z back). Pure; no
 * three.js.
 */
import { clamp } from '../core/math';
import { createRandom } from '../core/random';
import { CAP_SET_BACK, FACE, hairCapShape, headShape } from './body';
import { PARTING } from './hairRoots';
import { createEvaluator, probeField } from './sdf';
import { BONE, bindFrames, toSeat } from './skeleton';

/** `count` hairs of `points` points each. */
export const HAIRLINE = { count: 2600, points: 9 } as const;
/**
 * Where they root, as a share of the face's hairline ellipsoid (1 = on it): sparse short ones from
 * `first`, the full growth from `full` to `last`, under which the cap begins.
 */
export const HAIRLINE_BAND = { first: 0.9, full: 1.0, last: 1.15 } as const;

export interface HairlineLayout {
  count: number;
  points: number;
  /** count x points x 3, head frame. */
  position: Float32Array;
  /** The skin's outward direction at each root, 3 per hair. */
  normal: Float32Array;
  /** One random number per hair. */
  random: Float32Array;
}

/** The face's hairline ellipsoid at a head-frame point: below 1 on the face, above it in the hair. */
export function hairlineAt(x: number, y: number, z: number): number {
  const L = FACE.hairline;
  return Math.hypot(x / L.rx, (y - L.y) / L.ry, (z - L.z) / L.rz);
}

/** Where the roots' rays start: inside the skull, head frame. */
const CENTRE = { x: 0, y: 0.215, z: 0 } as const;

export function layoutHairline(count: number = HAIRLINE.count, seed = 733): HairlineLayout {
  const bind = bindFrames().frames;
  const H = bind[BONE.head]!;
  const skin = createEvaluator(headShape(bind));
  const cap = createEvaluator(hairCapShape(bind, CAP_SET_BACK));
  const p = { x: 0, y: 0, z: 0 };
  const onSkin = (x: number, y: number, z: number): number => {
    toSeat(H, x, y, z, p);
    return skin.evaluate(p.x, p.y, p.z);
  };
  /** Distance to whichever is outermost, the skin or the cap: the hairs ride over both. */
  const surface = (x: number, y: number, z: number): number => {
    toSeat(H, x, y, z, p);
    return Math.min(skin.evaluate(p.x, p.y, p.z), cap.evaluate(p.x, p.y, p.z));
  };
  const n = { x: 0, y: 0, z: 0 };
  const E = 0.0004;
  /** Distance and outward direction there (into `n`). */
  const probe = (x: number, y: number, z: number): number => probeField(surface, x, y, z, E, n);

  const random = createRandom(seed);
  const P = HAIRLINE.points;
  const position = new Float32Array(count * P * 3);
  const normal = new Float32Array(count * 3);
  const rand = new Float32Array(count);
  /** 0 at `a` rising evenly to 1 at `b`. */
  const ramp = (a: number, b: number, v: number): number => clamp((v - a) / (b - a), 0, 1);
  const B = HAIRLINE_BAND;

  for (let s = 0, tries = 0; s < count; tries++) {
    // (Were FACE.hairline moved so that nothing could root, say so rather than loop for ever.)
    if (tries > count * 400) throw new Error('hairline: no room for its roots');
    // A ray from inside the skull toward the front or the temples.
    const uz = random() * 1.4 - 1, a = random() * Math.PI * 2, r = Math.sqrt(1 - uz * uz);
    const ux = Math.cos(a) * r, uy = Math.sin(a) * r;
    if (uy < -0.3) continue;
    // (A rough look first, as if the head were a ball: most rays are nowhere near the hairline.)
    const guess = hairlineAt(CENTRE.x + ux * 0.085, CENTRE.y + uy * 0.085, CENTRE.z + uz * 0.1);
    if (guess < 0.7 || guess > 1.45) continue;
    let inside = 0.04, outside = 0.14;
    for (let i = 0; i < 11; i++) {
      const m = (inside + outside) / 2;
      if (onSkin(CENTRE.x + ux * m, CENTRE.y + uy * m, CENTRE.z + uz * m) < 0) inside = m;
      else outside = m;
    }
    let x = CENTRE.x + ux * outside, y = CENTRE.y + uy * outside, z = CENTRE.z + uz * outside;
    // (The edge wanders, and the hairs come in tufts with thinner places between: an even arch of
    // even growth read as a rim, then as a band of bristles.)
    const e = hairlineAt(x, y, z) + 0.032 * Math.sin(x * 230 + 1.7) * Math.sin(y * 310) + 0.022 * Math.sin(x * 611 + z * 420) + 0.012 * Math.sin(x * 1500 + y * 700);
    const tuft = 0.5 + 0.5 * Math.sin(x * 900 + 2.2 * Math.sin(y * 380)) * Math.sin(y * 640 + z * 520 + 1.1);
    // Forehead and temples, above the ears; never in the parting.
    if (y < 0.19 + 0.012 * ramp(0.05, 0.062, Math.abs(x)) || z > 0.0) continue;
    if (Math.abs(x) < PARTING * 1.3 && y > 0.25) continue;
    const density = e < B.first || e > B.last ? 0 : e < B.full + 0.05 ? (0.12 + 0.55 * ramp(B.first, B.full + 0.05, e)) * (0.35 + 0.65 * tuft) : 0.65 + 0.35 * tuft;
    if (random() >= density) continue;

    const side = x < 0 ? -1 : 1;
    const baby = e < B.full;
    const r1 = random(), r2 = random();
    // (Most short, some long ones sweeping on back into the locks.)
    const length = baby ? 0.004 + 0.01 * r1 : r1 < 0.8 ? 0.01 + 0.03 * r1 : 0.036 + 0.13 * (r1 - 0.8);
    const step = length / (P - 1);
    const curlX = random() - 0.5, curlY = random() - 0.5;
    /** The way hair is combed at (x, y): up and back from the parting, swept back at the temples. */
    let dx = 0, dy = 0, dz = 0;
    const comb = (cx: number, cy: number): void => {
      const lift = ramp(0.2, 0.255, cy);
      const middle = 1 - ramp(0.012, 0.05, Math.abs(cx));
      const wx = side * (0.05 + lift * (0.4 + 0.15 * middle));
      const wy = -0.2 + lift * (0.65 + 0.35 * middle);
      const wz = 1.0 - lift * (0.2 + 0.25 * middle);
      // Along the scalp: what of it points off the surface taken out.
      const off = wx * n.x + wy * n.y + wz * n.z;
      const tx = wx - off * n.x, ty = wy - off * n.y, tz = wz - off * n.z;
      const l = Math.hypot(tx, ty, tz) || 1;
      dx = tx / l;
      dy = ty / l;
      dz = tz / l;
    };
    probe(x, y, z);
    normal.set([n.x, n.y, n.z], s * 3);
    comb(x, y);
    let tx = dx + curlX * (baby ? 1.1 : 0.45), ty = dy + curlY * (baby ? 1.1 : 0.45), tz = dz;
    position.set([x, y, z], s * P * 3);
    for (let i = 1; i < P; i++) {
      // (A temple hair reaching the ear stops short of it.)
      if (Math.abs(x) > 0.067 && z > -0.014 && y < 0.222) {
        position.set([x, y, z], (s * P + i) * 3);
        continue;
      }
      const l = Math.hypot(tx, ty, tz) || 1;
      x += (tx / l) * step;
      y += (ty / l) * step;
      z += (tz / l) * step;
      // Back to its height over the scalp: from the skin at the root to a millimetre or two.
      const t = i / (P - 1);
      const over = 0.0001 + t ** 1.3 * (0.0002 + (baby ? 0.0006 : 0.0016) * r2);
      // (The fields are not true distances everywhere: damped steps, and a last one out of
      // anything the hair still stands inside.)
      for (let k = 0; k < 6; k++) {
        const d = probe(x, y, z) - over;
        if (Math.abs(d) < 0.00015) break;
        const step = d < 0 ? d : d * 0.7;
        x -= n.x * step;
        y -= n.y * step;
        z -= n.z * step;
      }
      position.set([x, y, z], (s * P + i) * 3);
      comb(x, y);
      tx = (tx / l) * 0.5 + dx * 0.5 + curlX * (baby ? 0.22 : 0.08);
      ty = (ty / l) * 0.5 + dy * 0.5 + curlY * (baby ? 0.22 : 0.08);
      tz = (tz / l) * 0.45 + dz * 0.55;
    }
    rand[s] = random();
    s++;
  }
  return { count, points: P, position, normal, random: rand };
}
