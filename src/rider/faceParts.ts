/**
 * The parts of the face that are not skin: the eyeball with the cornea standing proud of it, the
 * lashes, and gold jewellery (ear studs with small jhumka bells, and a phuli, the stud many Nepali
 * women wear in the left wing of the nose). All in the head frame of body.ts (x right, y up, z
 * back; the face looks along -z), parented to the head bone. Hidden in the eyes view with the eyes.
 */
import * as THREE from 'three/webgpu';
import { clamp } from '../core/math';
import { createRandom } from '../core/random';
import { gridIndex } from '../core/grid';
import { FACE } from './body';

/** Cornea radius and how far off the eye's axis it meets the white (the limbus), m. */
const CORNEA = { r: 0.0078, limbus: 0.006 } as const;

/**
 * The eyeball, looking along -z: a 12 mm sphere whose front cap (within the limbus) is replaced by
 * the cornea's tighter sphere, about 1.2 mm proud: it is what carries the catchlight.
 */
export function eyeGeometry(): THREE.BufferGeometry {
  const r = FACE.eye.r;
  const g = new THREE.SphereGeometry(r, 48, 32);
  const zl = Math.sqrt(r * r - CORNEA.limbus * CORNEA.limbus);
  const zc = zl - Math.sqrt(CORNEA.r * CORNEA.r - CORNEA.limbus * CORNEA.limbus);
  const pos = g.attributes.position as THREE.BufferAttribute;
  const nor = g.attributes.normal as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const l = Math.hypot(pos.getX(i), pos.getY(i), pos.getZ(i));
    const dx = pos.getX(i) / l, dy = pos.getY(i) / l, dz = pos.getZ(i) / l;
    if (-dz < zl / r) continue;
    // Along the same ray from the eye's centre out to the cornea (centre (0, 0, -zc)).
    const dc = -dz * zc;
    const t = dc + Math.sqrt(dc * dc - zc * zc + CORNEA.r * CORNEA.r);
    const px = dx * t, py = dy * t, pz = dz * t;
    pos.setXYZ(i, px, py, pz);
    const nz = pz + zc;
    const nl = Math.hypot(px, py, nz);
    nor.setXYZ(i, px / nl, py / nl, nz / nl);
  }
  return g;
}

interface Arrays {
  pos: number[];
  nor: number[];
  idx: number[];
}

/** Appends a mesh's triangles (any three.js geometry), moved by (x, y, z). */
function append(out: Arrays, g: THREE.BufferGeometry, x: number, y: number, z: number): void {
  const base = out.pos.length / 3;
  const p = g.attributes.position!;
  const n = g.attributes.normal!;
  for (let i = 0; i < p.count; i++) {
    out.pos.push(p.getX(i) + x, p.getY(i) + y, p.getZ(i) + z);
    out.nor.push(n.getX(i), n.getY(i), n.getZ(i));
  }
  const index = g.index;
  const count = index ? index.count : p.count;
  for (let i = 0; i < count; i++) out.idx.push(base + (index ? index.getX(i) : i));
  g.dispose();
}

/** The arrays and their mirror image in x (winding flipped), as one geometry. */
function withMirror(a: Arrays, mirror: boolean): THREE.BufferGeometry {
  const n = a.pos.length / 3;
  const pos = new Float32Array(mirror ? n * 6 : n * 3);
  const nor = new Float32Array(pos.length);
  pos.set(a.pos);
  nor.set(a.nor);
  const idx: number[] = [...a.idx];
  if (mirror) {
    for (let i = 0; i < n; i++) {
      pos[(n + i) * 3] = -a.pos[i * 3]!;
      pos[(n + i) * 3 + 1] = a.pos[i * 3 + 1]!;
      pos[(n + i) * 3 + 2] = a.pos[i * 3 + 2]!;
      nor[(n + i) * 3] = -a.nor[i * 3]!;
      nor[(n + i) * 3 + 1] = a.nor[i * 3 + 1]!;
      nor[(n + i) * 3 + 2] = a.nor[i * 3 + 2]!;
    }
    for (let t = 0; t < a.idx.length; t += 3) idx.push(n + a.idx[t]!, n + a.idx[t + 2]!, n + a.idx[t + 1]!);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  g.setIndex(idx);
  return g;
}

/** How far outside the eyeball both lids' lash lines sit, m. */
const LASH_SHELL = 0.0021;

/** The lid that blinks: its radius about the eye's centre (over the cornea, under the still lid) and how far it reaches up, rad. */
export const LID = { radius: FACE.eye.r + 0.00172, reach: 0.82, rest: 0.0006 } as const;

/** Height of the opening's upper (sgn 1) or lower (-1) margin, above the eye's centre, `dx` m toward the temple. */
function margin(dx: number, sgn: 1 | -1): number {
  const L = FACE.lids;
  const ct = Math.cos(L.tilt);
  // Along the tilted almond: its own coordinate there, then up its half height.
  const along = Math.min(Math.abs(dx / ct) / L.hw, 1);
  const half = L.hh * Math.sqrt(1 - along * along);
  return -L.drop + dx * Math.tan(L.tilt) + (sgn * half) / ct;
}

/** How far the upper lid rests down, as a share of a blink: wide open, the whole iris stared. */
export const LID_REST = 0.13;
/** The angle a blink turns the lid and its lashes through: from just over the upper margin to just under the lower. */
export const LID_CLOSE = Math.asin((margin(0, 1) + LID.rest) / LID.radius) - Math.asin((margin(0, -1) - 0.0005) / LID.radius);

/**
 * The moving upper lids of both eyes, about the point (0, eye height, eye depth) they turn on: at
 * rest tucked just above the opening, inside the head's own lid; turned down by LID_CLOSE about x
 * they shut the eye. Coloured per vertex: `skin`, with `lash` along its lower edge.
 */
export function lidGeometry(skin: THREE.Color, lash: THREE.Color): THREE.BufferGeometry {
  const across = 20, up = 10;
  const R = LID.radius;
  // One eye (the one at -x), then its mirror image.
  const one: Arrays = { pos: [], nor: [], idx: Array.from(gridIndex(across + 1, up + 1, false)) };
  const col: number[] = [];
  for (let j = 0; j <= up; j++) {
    for (let i = 0; i <= across; i++) {
      const dx = ((i / across) * 2 - 1) * Math.min(FACE.lids.hw * 1.08, R * 0.97);
      const ring = Math.sqrt(R * R - dx * dx);
      const low = Math.asin(clamp((margin(dx, 1) + LID.rest) / ring, -1, 1));
      // (Rows packed toward the edge, where the dark lash line is: the first two, some 0.4 mm.)
      const angle = low + LID.reach * (j / up) ** 1.55;
      const y = ring * Math.sin(angle), z = -ring * Math.cos(angle);
      one.pos.push(-(FACE.eye.x + dx), y, z);
      one.nor.push(-dx / R, y / R, z / R);
      const c = j <= 1 ? lash : skin;
      col.push(c.r, c.g, c.b);
    }
  }
  const g = withMirror(one, true);
  g.setAttribute('color', new THREE.Float32BufferAttribute([...col, ...col], 3));
  return g;
}

/**
 * Lashes of both eyes: tapered ribbons from the lid margins (the almond FACE.lids, on a shell just
 * outside the eyeball), longest at the middle and outer part of the upper lid, curling up and back,
 * fanning toward the temple at the outer corner; short sparse ones on the lower lid. Each ribbon's
 * width lies along the lid, so it faces forward. The two lids' are apart: the upper ones blink.
 */
export function lashGeometry(seed: number): { upper: THREE.BufferGeometry; lower: THREE.BufferGeometry } {
  const random = createRandom(seed);
  const E = FACE.eye, L = FACE.lids;
  const ct = Math.cos(L.tilt), st = Math.sin(L.tilt);
  const upperLashes: Arrays = { pos: [], nor: [], idx: [] };
  const lowerLashes: Arrays = { pos: [], nor: [], idx: [] };
  const SEG = 5;
  const lid = (upper: boolean, count: number): void => {
    const sgn = upper ? 1 : -1;
    const out = upper ? upperLashes : lowerLashes;
    for (let i = 0; i < count; i++) {
      const t = (i + 0.15 + 0.7 * random()) / count;
      const phi = Math.PI * (1 - t);
      const lx = L.hw * 0.95 * Math.cos(phi), ly = sgn * (L.hh * Math.sin(phi) + 0.00035);
      const x = E.x + lx * ct - ly * st;
      const y = E.y - L.drop + lx * st + ly * ct;
      const shell = E.r + LASH_SHELL;
      const z = E.z - Math.sqrt(Math.max(shell * shell - (x - E.x) ** 2 - (y - E.y) ** 2, 4e-6));
      let ox = x - E.x, oy = y - E.y, oz = z - E.z;
      const ol = Math.hypot(ox, oy, oz);
      ox /= ol; oy /= ol; oz /= ol;
      // (Each a little its own way: all at one angle they stood as a stuck-on comb.)
      let dx = ox * 0.3 + 0.42 * t * t + 0.16 * (random() - 0.5), dy = oy * 0.3 + sgn * 0.1 + 0.14 * (random() - 0.5), dz = oz * 0.3 - 0.85;
      const dl = Math.hypot(dx, dy, dz);
      dx /= dl; dy /= dl; dz /= dl;
      const len = upper
        ? (0.0036 + 0.0032 * Math.sin(Math.PI * Math.pow(t, 0.75))) * (0.6 + 0.75 * random())
        : (0.0027 + 0.0025 * Math.sin(Math.PI * t)) * (0.7 + 0.5 * random());
      const curl = (upper ? 0.55 : 0.25) * len;
      // Width along the lid, made square to the lash.
      let wx = ct, wy = st, wz = 0;
      const wd = wx * dx + wy * dy + wz * dz;
      wx -= wd * dx; wy -= wd * dy; wz -= wd * dz;
      const wl = Math.hypot(wx, wy, wz);
      wx /= wl; wy /= wl; wz /= wl;
      const nx = dy * wz - dz * wy, ny = dz * wx - dx * wz, nz = dx * wy - dy * wx;
      const base = out.pos.length / 3;
      for (let s = 0; s <= SEG; s++) {
        const f = s / SEG;
        const half = (upper ? 0.00021 : 0.00014) * (1 - f) + 0.00002;
        const px = x + dx * len * f;
        const py = y + dy * len * f + sgn * curl * f * f;
        const pz = z + dz * len * f + curl * 0.4 * f * f;
        out.pos.push(px - wx * half, py - wy * half, pz - wz * half, px + wx * half, py + wy * half, pz + wz * half);
        out.nor.push(nx, ny, nz, nx, ny, nz);
        if (s < SEG) {
          const a = base + s * 2;
          out.idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
      }
    }
  };
  lid(true, 76);
  lid(false, 20);
  return { upper: withMirror(upperLashes, true), lower: withMirror(lowerLashes, true) };
}

/**
 * Gold: a domed stud on each lobe with a small jhumka bell hanging from it (a ring, a dome, the
 * bell with a rolled rim and a fringe of beads), and a phuli on the left wing of the nose.
 */
export function jewelleryGeometry(): THREE.BufferGeometry {
  const ears: Arrays = { pos: [], nor: [], idx: [] };
  const S = FACE.stud;
  const stud = new THREE.SphereGeometry(0.0021, 14, 10);
  stud.scale(0.55, 1, 1);
  append(ears, stud, S.x, S.y, S.z);
  const hang = { x: S.x - 0.0004, y: S.y - 0.0036, z: S.z };
  const ring = new THREE.TorusGeometry(0.0012, 0.00032, 6, 14);
  ring.rotateY(Math.PI / 2);
  append(ears, ring, hang.x, hang.y + 0.0014, hang.z);
  append(ears, new THREE.SphereGeometry(0.0017, 14, 8, 0, Math.PI * 2, 0, Math.PI / 2), hang.x, hang.y - 0.0004, hang.z);
  const bell = new THREE.LatheGeometry(
    [
      [0.0002, 0], [0.0011, -0.0006], [0.0016, -0.0016], [0.002, -0.0028], [0.0028, -0.0042],
      [0.0036, -0.0056], [0.0042, -0.0068], [0.0045, -0.0076], [0.0043, -0.0081], [0.0037, -0.0081], [0.0035, -0.0076],
    ].map(([r, y]) => new THREE.Vector2(r, y)),
    28,
  );
  append(ears, bell, hang.x, hang.y - 0.0004, hang.z);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    append(ears, new THREE.SphereGeometry(0.0006, 8, 6), hang.x + Math.cos(a) * 0.0041, hang.y - 0.0094, hang.z + Math.sin(a) * 0.0041);
  }
  const both = withMirror(ears, true);
  // The phuli, on the left wing only.
  const nose: Arrays = { pos: [], nor: [], idx: [] };
  const phuli = new THREE.SphereGeometry(0.0014, 12, 8);
  phuli.scale(0.7, 1, 0.7);
  append(nose, phuli, FACE.phuli.x, FACE.phuli.y, FACE.phuli.z);
  const n = withMirror(nose, false);
  const out: Arrays = { pos: [], nor: [], idx: [] };
  append(out, both, 0, 0, 0);
  append(out, n, 0, 0, 0);
  return withMirror(out, false);
}
