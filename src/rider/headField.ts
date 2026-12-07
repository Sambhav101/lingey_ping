/**
 * The head's main mass as one smooth field instead of a heap of blended ellipsoids (round 6: the
 * heap read as a mannequin however it was tuned: a wide long jaw, corners under the cheekbones, a
 * beak of a chin). Horizontal sections are stacked up the head (a loft): each is a superellipse in
 * front of its widest point and an ellipse behind it. Their width, depth, widest point and
 * squareness follow standard adult female proportions (knots below, monotone cubic between them,
 * so nothing overshoots), which tests/face.test.ts measures back off the mesh. Broad soft bumps and
 * hollows (cheekbones, the young cheek's fat, the muzzle round the teeth, the chin, the brow, the
 * temples) are offsets of the distance, and the floor of the jaw is a plane
 * from the chin up to the jaw's angles, which the neck then meets in a soft fillet.
 * Head frame: x right, y up from the neck joint, z back (the face looks along -z). Pure.
 */

type Knot = readonly [number, number];

/** Monotone piecewise-cubic interpolation (Fritsch-Carlson) through knots sorted by x; flat beyond. */
export function pchip(knots: readonly Knot[]): (x: number) => number {
  const n = knots.length;
  const xs = knots.map((k) => k[0]);
  const ys = knots.map((k) => k[1]);
  const sec: number[] = [];
  for (let i = 0; i < n - 1; i++) sec.push((ys[i + 1]! - ys[i]!) / (xs[i + 1]! - xs[i]!));
  const d = new Float64Array(n);
  d[0] = sec[0]!;
  d[n - 1] = sec[n - 2]!;
  for (let i = 1; i < n - 1; i++) {
    const a = sec[i - 1]!, b = sec[i]!;
    if (a * b <= 0) continue;
    const h0 = xs[i]! - xs[i - 1]!, h1 = xs[i + 1]! - xs[i]!;
    const w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
    d[i] = (w1 + w2) / (w1 / a + w2 / b);
  }
  return (x) => {
    if (x <= xs[0]!) return ys[0]!;
    if (x >= xs[n - 1]!) return ys[n - 1]!;
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (xs[m]! <= x) lo = m;
      else hi = m;
    }
    const h = xs[lo + 1]! - xs[lo]!;
    const t = (x - xs[lo]!) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[lo]! + (t3 - 2 * t2 + t) * h * d[lo]! + (3 * t2 - 2 * t3) * ys[lo + 1]! + (t3 - t2) * h * d[lo + 1]!;
  };
}

/**
 * The midline profile of the mass under the nose and lips (z of its front, by height y): the
 * forehead, the glabella, the nasion, the maxilla under the nose, the mouth, the chin, its
 * underside. The nose and the lips are laid on it (body.ts headShape). Below the nose it stays
 * smooth: the front of every section follows it most of the way out to the sides, so round 6's
 * lip-sized knots here (the upper lip's skin forward, the groove under the lower lip back) ran
 * across both cheeks as horizontal bands. Those midline features are BUMPS now, narrow in x.
 */
const PROFILE: readonly Knot[] = [
  [0.08, -0.07], [0.088, -0.084], [0.096, -0.0965], [0.106, -0.1015], [0.119, -0.1003], [0.13, -0.1012],
  [0.139, -0.1022], [0.148, -0.1032], [0.157, -0.103], [0.17, -0.1], [0.185, -0.095],
  [0.2, -0.098], [0.209, -0.097], [0.216, -0.0995], [0.222, -0.1008], [0.235, -0.1006], [0.25, -0.0985], [0.27, -0.0925],
];

/**
 * Sections by height: [y, half width, z of the widest point, z of the back, squareness of the
 * front]. Widths (full): about 131 mm over the cheekbones, 107 at the mouth, 92 at the jaw's
 * angles, rounding into a chin about 3 cm wide; the front flatter across the brow and cheeks (exponent 2.5-2.9)
 * and rounder at the jaw (2.2-2.4), a soft oval.
 */
const SECTIONS: readonly (readonly [number, number, number, number, number])[] = [
  [0.08, 0.018, -0.045, 0.03, 2.3],
  // (Below the jaw's angle the widths grow evenly, so the lower edge seen from the front is one
  // curve from the chin to the jaw. With a step in them it was flat for 5 cm, then dipped in, and
  // the chin read as a cup hung on the face. tests/face.test.ts measures it.)
  [0.095, 0.024, -0.0359, 0.035, 2.21],
  [0.103, 0.0296, -0.035, 0.038, 2.27],
  [0.11, 0.0343, -0.0366, 0.04, 2.33],
  [0.117, 0.0393, -0.035, 0.04, 2.4],
  [0.122, 0.0431, -0.0323, 0.04, 2.38],
  [0.128, 0.0467, -0.0293, 0.04, 2.3],
  // (From the jaw's angle up to the cheekbones the width follows one smooth curve: round 6 turned
  // sharply at 0.15, a crease across the lower cheeks with the hollow of a gaunt face under it.)
  [0.135, 0.0503, -0.025, 0.04, 2.24],
  [0.15, 0.0572, -0.0205, 0.04, 2.28],
  [0.165, 0.0603, -0.016, 0.045, 2.38],
  [0.18, 0.0621, -0.015, 0.05, 2.45],
  [0.195, 0.0625, -0.012, 0.055, 2.68],
  [0.21, 0.0615, -0.01, 0.06, 2.9],
  [0.225, 0.0608, -0.008, 0.06, 2.9],
  [0.24, 0.0605, -0.005, 0.06, 2.8],
  [0.255, 0.0605, -0.002, 0.06, 2.7],
  [0.27, 0.06, 0, 0.06, 2.6],
];

const column = (i: number): ((y: number) => number) => pchip(SECTIONS.map((s) => [s[0], s[i]!] as const));
const F = pchip(PROFILE);
const W = column(1);
const ZC = column(2);
const B = column(3);
const NX = column(4);

/**
 * Below LOWER_FROM the knots above are read squeezed in height by LOWER_SQUEEZE (eased in over
 * LOWER_EASE): the chin and the jaw's floor sit higher, for a shorter, younger lower face.
 */
const LOWER_FROM = 0.132;
const LOWER_SQUEEZE = 0.6;
const LOWER_EASE = 0.03;
function knotY(y: number): number {
  const t = LOWER_FROM - y;
  if (t <= 0) return y;
  const r = t < LOWER_EASE ? (t * t) / (2 * LOWER_EASE) : t - LOWER_EASE / 2;
  return y - (1 / LOWER_SQUEEZE - 1) * r;
}

/** Above DOME_FROM the sections shrink on a quarter ellipse, closing at DOME_TOP inside the cranium. */
const DOME_FROM = 0.255;
const DOME_TOP = 0.305;

/** The floor of the jaw: a plane through the menton and both angles of the jaw. */
export const JAW = {
  menton: { y: 0.0925, z: -0.086 },
  gonion: { x: 0.0485, y: 0.129, z: -0.005 },
  /** Smooth-max radius of the jawline, m. (At 11 mm it showed from below as a hard fold.) */
  k: 0.016,
} as const;
const jawLen = Math.hypot(JAW.gonion.y - JAW.menton.y, JAW.gonion.z - JAW.menton.z);
const JAW_NY = -(JAW.gonion.z - JAW.menton.z) / jawLen;
const JAW_NZ = (JAW.gonion.y - JAW.menton.y) / jawLen;

/**
 * Soft bumps (+) and hollows (-) on the mass: centre (x >= 0; mirrored), radii, height (m).
 * Heights stay a small fraction of their radii, so the field keeps a distance's slope.
 */
const BUMPS: readonly (readonly [number, number, number, number, number, number, number])[] = [
  // Cheekbone and the cheek's fat over it: high, broad, no corner.
  [0.045, 0.184, -0.07, 0.018, 0.016, 0.02, 0.0032],
  // The young cheek's fullness lower down.
  [0.04, 0.158, -0.068, 0.016, 0.018, 0.018, 0.002],
  // The muzzle: the arch of the teeth under the lips, round between the cheeks.
  [0, 0.1424, -0.092, 0.026, 0.02, 0.016, 0.0025],
  // The chin's mound and the groove above it. (Both gentle: deeper, the chin read as a pad stuck
  // on under the lip.)
  [0, 0.104, -0.094, 0.014, 0.01, 0.01, 0.0012],
  [0, 0.119, -0.1, 0.01, 0.0055, 0.006, -0.001],
  // A low brow ridge; the hollow of the temple.
  [0.028, 0.2225, -0.094, 0.017, 0.0075, 0.012, 0.0006],
  [0.058, 0.226, -0.045, 0.011, 0.018, 0.016, -0.0018],
];

interface Section { w: number; zc: number; df: number; db: number; n: number }

/**
 * The knots sampled every 0.1 mm into a table once (width, widest point, front, back, squareness),
 * so a section costs a lookup and a blend, not five spline searches: the mesher asks for millions.
 */
const TABLE_Y0 = 0.07;
const TABLE_STEP = 0.0001;
const TABLE_N = Math.ceil((DOME_TOP - TABLE_Y0) / TABLE_STEP) + 2;
const TABLE = new Float64Array(TABLE_N * 5);
for (let i = 0; i < TABLE_N; i++) {
  const y = TABLE_Y0 + i * TABLE_STEP;
  TABLE.set([W(y), ZC(y), F(y), B(y), NX(y)], i * 5);
}

function sectionAt(y: number, out: Section): Section {
  const t = (Math.min(Math.max(y, TABLE_Y0), DOME_TOP) - TABLE_Y0) / TABLE_STEP;
  const i = Math.min(Math.floor(t), TABLE_N - 2) * 5;
  const f = t - i / 5;
  const g = 1 - f;
  const w = TABLE[i]! * g + TABLE[i + 5]! * f;
  const zc = TABLE[i + 1]! * g + TABLE[i + 6]! * f;
  const front = TABLE[i + 2]! * g + TABLE[i + 7]! * f;
  const back = TABLE[i + 3]! * g + TABLE[i + 8]! * f;
  const u = (y - DOME_FROM) / (DOME_TOP - DOME_FROM);
  const s = u <= 0 ? 1 : u >= 1 ? 0 : Math.sqrt(1 - u * u);
  out.w = w * s;
  out.zc = zc;
  out.df = (zc - front) * s;
  out.db = (back - zc) * s;
  out.n = TABLE[i + 4]! * g + TABLE[i + 9]! * f;
  return out;
}

/**
 * The section's radius ratio at (x, z): 1 on its outline, and its gradient in x and z (into g).
 */
function ratio(x: number, z: number, S: Section, g: Float64Array): number {
  const u = Math.abs(x) / S.w;
  if (z >= S.zc) {
    const v = (z - S.zc) / S.db;
    const r = Math.hypot(u, v) || 1e-9;
    g[0] = u / (r * S.w);
    g[2] = v / (r * S.db);
    return r;
  }
  const v = (S.zc - z) / S.df;
  const un = u > 0 ? Math.exp(S.n * Math.log(u)) : 0;
  const vn = v > 0 ? Math.exp(S.n * Math.log(v)) : 0;
  const sum = un + vn;
  if (sum <= 0) {
    g[0] = 0;
    g[2] = -1 / S.df;
    return 0;
  }
  const r = Math.exp(Math.log(sum) / S.n);
  const k = r / sum;
  g[0] = u > 0 ? (un / u) * k / S.w : 0;
  g[2] = v > 0 ? -(vn / v) * k / S.df : 0;
  return r;
}

/** A field over the head frame, its distance cache reused between calls (single-threaded). */
export function createHeadField(): (x: number, y: number, z: number) => number {
  const s0: Section = { w: 0, zc: 0, df: 0, db: 0, n: 2 };
  const s1: Section = { w: 0, zc: 0, df: 0, db: 0, n: 2 };
  let y0 = Number.NaN, y1 = Number.NaN;
  const g = new Float64Array(3);
  const g1 = new Float64Array(3);
  const DY = 0.0004;
  return (x, y0r, z) => {
    const ax = Math.abs(x);
    const y = knotY(y0r);
    // The jaw's floor (positive below it).
    const jaw = (y - JAW.menton.y) * JAW_NY + (z - JAW.menton.z) * JAW_NZ;
    let d: number;
    if (y >= DOME_TOP - 1e-4) d = y - DOME_TOP + 0.01;
    else {
      if (y0r !== y0) {
        sectionAt(y, s0);
        y0 = y0r;
      }
      if (y0r + DY !== y1) {
        sectionAt(Math.min(knotY(y0r + DY), DOME_TOP - 2e-4), s1);
        y1 = y0r + DY;
      }
      if (s0.w < 1e-4 || s1.w < 1e-4) d = 0.01;
      else {
        const r = ratio(ax, z, s0, g);
        const gy = (ratio(ax, z, s1, g1) - r) / DY;
        const gl = Math.hypot(g[0]!, gy, g[2]!) || 1e-9;
        d = (r - 1) / gl;
      }
    }
    for (const b of BUMPS) {
      const qy = (y - b[1]) / b[4];
      if (qy * qy > 12) continue;
      const qx = (ax - b[0]) / b[3], qz = (z - b[2]) / b[5];
      const q = qx * qx + qy * qy + qz * qz;
      if (q < 12) d -= b[6] * Math.exp(-q);
    }
    // The floor is not flat: the soft tissue between the jaw's two sides hangs a little below
    // the bone's line on its way back to the throat (a flat floor read as a shelf from below).
    const fx = ax / 0.024, fz = (z + 0.058) / 0.022;
    const floor = jaw - 0.004 * Math.exp(-fx * fx - fz * fz);
    // smax(d, floor, k): the jawline.
    const k = JAW.k;
    const h = Math.max(k - Math.abs(d - floor), 0) / k;
    return Math.max(d, floor) + h * h * k * 0.25;
  };
}

/** Where the field's bounding sphere sits (head frame) and its radius, m. */
export const HEAD_FIELD_BOUNDS = { x: 0, y: 0.19, z: -0.035, r: 0.135 } as const;
