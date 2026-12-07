/**
 * What gives the slope its scale, nearest first: rocks bedded in the brow, shrubs, and boulders on
 * the slope under it (about 10 m), tree crowns seen from above (50 m), trees among the terraces of the
 * bench, round the houses and on the hill behind (200 m), bamboo behind the houses. (The houses and
 * trees of the hills across the valley are hillProps.ts; the forest itself is drawn by the land's
 * surface.) All instanced; where each stands is worked out by the village's build job
 * (villageBuild.ts `placeRocks`, `placeCrowns`), from fixed seeds on the shared height function.
 */
import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, color, float, mix, normalView, normalWorld, normalWorldGeometry, positionGeometry, positionWorld, smoothstep, texture, uv, vec2, vec3 } from 'three/tsl';

import { sunDirection } from '../sky';
import { createRandom, noise3 } from '../../core/random';
import { bumpNormal } from '../land';
import { CROWN_STRIDE, ROCK_STRIDE, type Rock } from './villageBuild';
import { rockGeometry } from './pebbles';
import type { N } from '../../render/tsl';

const m = new THREE.Matrix4();
const q = new THREE.Quaternion();
const e = new THREE.Euler();
const s = new THREE.Vector3();
const t = new THREE.Vector3();
const c = new THREE.Color();

/** `data`: ROCK_STRIDE floats a rock (villageBuild.ts `placeRocks`). */
function createRocks(noise: THREE.Texture, data: Float32Array): THREE.InstancedMesh[] {
  const rocks: Rock[] = [];
  for (let i = 0; i < data.length; i += ROCK_STRIDE) rocks.push({ x: data[i]!, y: data[i + 1]!, z: data[i + 2]!, size: data[i + 3]! });
  const random = createRandom(77);
  const material = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.92, metalness: 0, specularIntensity: 0.3 });
  const p = positionWorld;
  const grain = texture(noise, vec2(p.x.add(p.z.mul(0.7)).mul(0.6), p.y.mul(1.1)));
  const blotch = texture(noise, vec2(p.x.mul(0.13).add(p.y.mul(0.2)), p.z.mul(0.13)));
  // Weathered grey gneiss: paler beds and dark seams, pale crusts of lichen, a little moss only
  // in the hollows of what faces the sky, and soil and old grass banked up against its foot.
  const beds = texture(noise, vec2(p.x.mul(0.31).add(p.z.mul(0.23)), p.y.mul(2.6).add(p.x.mul(0.4))));
  let stone: N = mix(color(0x5c574f), color(0x9a9284), smoothstep(0.3, 0.7, grain.b.mul(0.5).add(beds.g.mul(0.5)))).mul(grain.a.mul(0.3).add(0.8));
  stone = mix(stone, color(0x38332d), smoothstep(0.26, 0.16, beds.a).mul(0.7));
  stone = mix(stone, color(0xb9b7a0), smoothstep(0.6, 0.72, blotch.b).mul(smoothstep(0.35, 0.6, grain.r)).mul(0.6));
  stone = mix(stone, color(0x9a8a52), smoothstep(0.7, 0.8, blotch.g).mul(0.3));
  const mossy: N = smoothstep(0.6, 0.95, normalWorldGeometry.y.add(blotch.r.sub(0.5).mul(0.8)));
  stone = mix(stone, mix(color(0x3a4a20), color(0x5c6430), grain.g), mossy.mul(0.55));
  const foot: N = smoothstep(-0.02, -0.26, positionGeometry.y.add(grain.g.sub(0.5).mul(0.16)));
  material.colorNode = mix(stone, mix(color(0x5e5038), color(0x6f6a3a), blotch.r), foot.mul(0.8));
  material.normalNode = bumpNormal(grain.b.mul(0.02).add(grain.a.mul(0.008)).add(smoothstep(0.26, 0.16, beds.a).mul(-0.02)));
  const meshes: THREE.InstancedMesh[] = [];
  const variants = 5;
  for (let k = 0; k < variants; k++) {
    const mine = rocks.filter((_, i) => i % variants === k);
    const mesh = new THREE.InstancedMesh(rockGeometry(500 + k, 2), material, mine.length);
    mine.forEach((rock, i) => {
      e.set((random() - 0.5) * 0.7, random() * 6.283, (random() - 0.5) * 0.7);
      s.set(rock.size * (0.7 + random() * 0.5), rock.size * (0.6 + random() * 0.45), rock.size * (0.7 + random() * 0.5));
      t.set(rock.x, rock.y, rock.z);
      mesh.setMatrixAt(i, m.compose(t, q.setFromEuler(e), s));
      mesh.setColorAt(i, c.setScalar(0.8 + random() * 0.35));
    });
    mesh.name = `rocks-${k}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    meshes.push(mesh);
  }
  return meshes;
}

/**
 * Sprays of leaves for the foliage cards, drawn once in code: about fifty pointed leaves fanned
 * out from the middle of the card. Alpha is the cut-out; red is the leaf's own brightness (darker
 * midrib and base), green a per-leaf tone.
 */
function leafSprayTexture(): THREE.DataTexture {
  const size = 512;
  const data = new Uint8Array(size * size * 4);
  const random = createRandom(4211);
  // Twigs: each a short run of leaves either side of a stem, so the leaves sit in sprays.
  for (let twig = 0; twig < 64; twig++) {
    const a = random() * Math.PI * 2;
    const d = Math.sqrt(random()) * 0.36;
    let x = 0.5 + Math.cos(a) * d;
    let y = 0.5 + Math.sin(a) * d;
    const heading = a + (random() - 0.5) * 2.2;
    const tone = random();
    for (let k = 0; k < 7; k++) {
      x += Math.cos(heading) * 0.017;
      y += Math.sin(heading) * 0.017;
      const dir = heading + (k % 2 === 0 ? 1 : -1) * (0.7 + random() * 0.5);
      const len = 0.026 + random() * 0.016;
      const wid = len * (0.34 + random() * 0.14);
      const dx = Math.cos(dir);
      const dy = Math.sin(dir);
      const cx = x + dx * len;
      const cy = y + dy * len;
      const t = Math.min(Math.max(tone + (random() - 0.5) * 0.5, 0), 1);
      const x0 = Math.max(Math.floor((cx - len) * size), 0), x1 = Math.min(Math.ceil((cx + len) * size), size - 1);
      const y0 = Math.max(Math.floor((cy - len) * size), 0), y1 = Math.min(Math.ceil((cy + len) * size), size - 1);
      for (let py = y0; py <= y1; py++) {
        for (let px = x0; px <= x1; px++) {
          const ux = (px + 0.5) / size - cx;
          const uy = (py + 0.5) / size - cy;
          const al = (ux * dx + uy * dy) / len;
          if (al < -1 || al > 1) continue;
          const ac = Math.abs(-ux * dy + uy * dx) / wid;
          // A pointed leaf: widest a third of the way along, drawn out to a tip.
          const w = (1 - al * al) * (0.75 + 0.25 * al) + 1e-4;
          const inside = Math.min(Math.max((1 - ac / w) * 3, 0), 1);
          const o = (py * size + px) * 4;
          if (inside * 255 <= data[o + 3]!) continue;
          data[o] = Math.round((0.6 + 0.4 * t) * (0.7 + 0.3 * Math.min(ac / w / 0.25, 1)) * (0.8 + 0.2 * (al * 0.5 + 0.5)) * 255);
          data[o + 1] = Math.round(t * 255);
          data[o + 3] = Math.round(inside * 255);
        }
      }
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/**
 * A shrub or broadleaf crown (unit radius, base at y = 0): `cards` sprays of leaves on billowing
 * lobes, from deep inside the crown (shaded dark) to its outside, and a short trunk if `withTrunk`.
 * Few enough sprays that a ray through the crown crosses three or four (every one is drawn whether
 * or not another hides it), so the outline is leaves and sky shows between them. No solid core: one
 * showed as a dark lump wherever the sprays were thin. Card normals follow the crown's volume, so it
 * shades as one rounded mass. `tall` draws the crown up without stretching its leaves.
 * colour attribute: x = shade (negative on the trunk), y = 1 where solid (the trunk), z = per-spray tone.
 */
function crownGeometry(seed: number, cards: number, cardSize: number, withTrunk: boolean, tall: number, inner = false): THREE.BufferGeometry {
  const random = createRandom(seed);
  const lobes: [number, number, number, number][] = [];
  for (let i = 0; i < 7; i++) {
    const a = random() * Math.PI * 2;
    const y = -0.15 + random() * 1.0;
    const r = Math.sqrt(Math.max(1 - y * y, 0.05));
    lobes.push([Math.cos(a) * r, y, Math.sin(a) * r, 0.2 + random() * 0.22]);
  }
  const reachAt = (x: number, y: number, z: number): number => {
    let reach = 0.66 + 0.1 * noise3(x * 2.3 + seed, y * 2.3, z * 2.3);
    for (const [lx, ly, lz, size] of lobes) {
      const d = x * lx + y * ly + z * lz;
      if (d > 0.45) reach += size * ((d - 0.45) / 0.55) ** 1.5;
    }
    return reach;
  };
  const place = (x: number, y: number, z: number, f: number, out: THREE.Vector3): THREE.Vector3 => {
    const reach = reachAt(x, y, z) * f;
    const yy = y < -0.25 ? -0.25 + (y + 0.25) * 0.3 : y;
    // `tall` draws the crown up without stretching its leaves (the instance is then scaled evenly).
    return out.set(x * reach, ((yy * reach + 0.42) / 1.3) * tall, z * reach);
  };
  const P: number[] = [];
  const N: number[] = [];
  const C: number[] = [];
  const U: number[] = [];
  const I: number[] = [];
  const v = new THREE.Vector3();
  const p0 = new THREE.Vector3();
  // Trunk.
  const trunk = new THREE.CylinderGeometry(0.045, 0.07, 0.5 * tall, 5, 1, true).translate(0, 0.1 * tall, 0);
  const tp = trunk.getAttribute('position');
  const tn = trunk.getAttribute('normal');
  const ti = trunk.getIndex()!;
  const base1 = P.length / 3;
  for (let i = 0; i < tp.count; i++) {
    P.push(tp.getX(i), tp.getY(i), tp.getZ(i));
    N.push(tn.getX(i), tn.getY(i), tn.getZ(i));
    C.push(-1, 1, 0);
    U.push(0.5, 0.5);
  }
  if (withTrunk) for (let i = 0; i < ti.count; i++) I.push(base1 + ti.getX(i));
  trunk.dispose();
  // Leaf sprays.
  const n = new THREE.Vector3();
  const t1 = new THREE.Vector3();
  const t2 = new THREE.Vector3();
  const soft = new THREE.Vector3();
  for (let k = 0; k < cards; k++) {
    do v.set(random() * 2 - 1, random() * 2 - 1, random() * 2 - 1);
    while (v.lengthSq() > 1 || v.lengthSq() < 0.05 || v.y / v.length() < -0.45);
    v.normalize();
    // (`inner`: a hand-built tree's own leaves make its outline, so its sprays stay inside, as the dark fill
    // between them. At the outside they stood out as pale, cooler-toned patches, some past the real canopy.)
    const depth = inner ? 0.3 + 0.32 * Math.sqrt(random()) : 0.55 + 0.55 * Math.sqrt(random());
    place(v.x, v.y, v.z, depth, p0);
    // Sprays face every way (a spray seen edge-on is a thin stroke: the outline would be all strokes
    // if they all faced outward).
    n.set(v.x * 0.3 + (random() - 0.5) * 2, v.y * 0.3 + (random() - 0.5) * 2 + 0.15, v.z * 0.3 + (random() - 0.5) * 2).normalize();
    t1.set(random() - 0.5, random() - 0.5, random() - 0.5).cross(n).normalize();
    t2.crossVectors(n, t1);
    const half = cardSize * (0.75 + 0.5 * random());
    soft.copy(v).multiplyScalar(0.8).addScaledVector(n, 0.2).normalize();
    // Darker inside the crown and underneath; brightest on the outer, upper sprays.
    const shade = (0.42 + 0.58 * Math.min(Math.max((depth - 0.55) / 0.55, 0), 1)) * (0.62 + 0.38 * Math.min(Math.max(v.y * 0.9 + 0.55, 0), 1));
    const b = P.length / 3;
    for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
      P.push(p0.x + (t1.x * su + t2.x * sv) * half, p0.y + (t1.y * su + t2.y * sv) * half, p0.z + (t1.z * su + t2.z * sv) * half);
      N.push(soft.x, soft.y, soft.z);
      C.push(shade, 0, random());
      U.push(su * 0.5 + 0.5, sv * 0.5 + 0.5);
    }
    I.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(N), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(C), 3));
  g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(U), 2));
  g.setIndex(I);
  return g;
}

/**
 * A bamboo clump seen from 50 m and more (unit height): culms arching out from one foot, sprays of
 * leaves along their upper halves. The colour attribute is crownGeometry's; a culm's z = 1 marks it
 * as cane (pale green), not bark.
 */
function bambooGeometry(seed: number): THREE.BufferGeometry {
  const random = createRandom(seed);
  const P: number[] = [];
  const N: number[] = [];
  const C: number[] = [];
  const U: number[] = [];
  const I: number[] = [];
  for (let k = 0; k < 15; k++) {
    const a = random() * Math.PI * 2;
    const reach = 0.1 + random() * 0.26;
    const length = 0.72 + random() * 0.28;
    const foot = 0.035 * random();
    const at = (t: number): [number, number, number] => [Math.cos(a) * (foot + reach * t ** 2.4), length * t * (1 - 0.12 * t * t), Math.sin(a) * (foot + reach * t ** 2.4)];
    // The culm: a tapering three-sided tube.
    const segments = 5;
    const base = P.length / 3;
    for (let i = 0; i <= segments; i++) {
      const [x, y, z] = at(i / segments);
      const r = 0.0065 * (1 - (0.75 * i) / segments);
      for (let side = 0; side < 3; side++) {
        const b = a + (side / 3) * Math.PI * 2;
        P.push(x + Math.cos(b) * r, y, z + Math.sin(b) * r);
        N.push(Math.cos(b), 0, Math.sin(b));
        C.push(-1, 1, 1);
        U.push(0.5, 0.5);
      }
    }
    for (let i = 0; i < segments; i++) {
      for (let side = 0; side < 3; side++) {
        const p = base + i * 3 + side;
        const q = base + i * 3 + ((side + 1) % 3);
        I.push(p, q, p + 3, q, q + 3, p + 3);
      }
    }
    // Leaf sprays up its top half, hanging a little out from the culm.
    for (let j = 0; j < 5; j++) {
      const t = 0.42 + 0.58 * ((j + random()) / 5);
      const [x, y, z] = at(t);
      const half = 0.05 + random() * 0.035;
      const n = [Math.cos(a) * 0.5 + (random() - 0.5) * 1.6, 0.35 + (random() - 0.5), Math.sin(a) * 0.5 + (random() - 0.5) * 1.6];
      const nl = Math.hypot(n[0]!, n[1]!, n[2]!);
      const t1 = [n[2]! / nl, 0, -n[0]! / nl];
      const l1 = Math.hypot(t1[0]!, t1[2]!) || 1;
      const t2 = [(n[1]! / nl) * (t1[2]! / l1), ((n[2]! / nl) * t1[0]! - (n[0]! / nl) * t1[2]!) / l1, (-n[1]! / nl) * (t1[0]! / l1)];
      const shade = 0.5 + 0.5 * t;
      const b = P.length / 3;
      const cx = x + Math.cos(a) * half * 0.7 + (random() - 0.5) * 0.03;
      const cz = z + Math.sin(a) * half * 0.7 + (random() - 0.5) * 0.03;
      for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
        P.push(cx + ((t1[0]! / l1) * su + t2[0]! * sv) * half, y + t2[1]! * sv * half, cz + ((t1[2]! / l1) * su + t2[2]! * sv) * half);
        N.push(Math.cos(a) * 0.6, 0.8, Math.sin(a) * 0.6);
        C.push(shade, 0, random());
        U.push(su * 0.5 + 0.5, sv * 0.5 + 0.5);
      }
      I.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(N), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(C), 3));
  g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(U), 2));
  g.setIndex(I);
  return g;
}

/** Late-autumn greens: deep and mid greens, yellow-green in the sun, a few turned gold or rust. */
const CROWN_TONES = [0x284419, 0x34521f, 0x446124, 0x556d28, 0x69792c];

/**
 * The far shrubs and crowns (most of them) are drawn in this many sectors round the swing, so those
 * behind the eye are not. Few: every instanced mesh has its shaders built for it alone at load
 * (about 25 ms each), so thirty meshes cost most of a second.
 */
const SECTORS = 4;
/** Beyond these distances from the swing a shrub, and a tree's crown, are drawn in fewer pieces, m. */
const SHRUB_FAR = 55;
const CROWN_FAR = 150;

/** `data`: CROWN_STRIDE floats a crown (villageBuild.ts). */
function createCrowns(data: Float32Array): THREE.InstancedMesh[] {
  // No fog: the crowns stand within a few hundred metres, where the haze is a per cent or two, and
  // the fog's march along the view ray would run for every overlapping spray.
  const material = new THREE.MeshLambertNodeMaterial({ side: THREE.DoubleSide, fog: false });
  const spray = texture(leafSprayTexture(), uv());
  const info = attribute('color', 'vec3');
  const isBark = info.x.lessThan(0);
  const solid = info.y.greaterThan(0.5);
  // Each leaf its own brightness and a little of its own hue; whole sprays differ too.
  const leaf = mix(vec3(0.8, 0.86, 0.8), vec3(1.12, 1.06, 0.76), spray.g.mul(0.6).add(info.z.mul(0.4))).mul(spray.r.mul(0.7).add(0.42));
  const leafColor = leaf.mul(info.x.max(0));
  const bark = mix(color(0x4a4034), color(0x8d9060), info.z);
  material.colorNode = mix(leafColor, bark, isBark.toFloat());
  // The same volume normal on both faces of a card.
  material.normalNode = normalView;
  // Sunlight through the leaves when the sun is behind the crown.
  const sunward = positionWorld.sub(cameraPosition).normalize().dot(sunDirection);
  const through = sunward.max(0).pow(3);
  // Looking toward the sun a crown is all but a silhouette; looking with it behind, its shade is
  // full of light. (Without that, trunks were black bars and the shaded leaves nearly black, paper
  // cut-outs.)
  const against = smoothstep(-0.1, 0.55, sunward);
  // Plus the sky's light on every leaf (this cheap material takes none from the sky itself), so
  // the shaded side of a crown is dark green, not black.
  // (Half as much again even against the sun: with less they read as flat dark paper cut-outs.)
  const skyFill = mix(color(0x16220d), color(0x223012), spray.g).mul(vec3(0.75, 0.9, 1.15)).mul(leafColor.mul(0.7).add(0.2)).mul(mix(float(3.4), float(1.5), against));
  // Leaves pass light on to the leaves behind them: the side of a crown turned from the sun is lit
  // softly through it, most near the sunlit side (a wrapped term on the crown's volume normal).
  const wrap = normalWorld.dot(sunDirection).mul(0.5).add(0.5).pow(2);
  const scattered = leafColor.mul(vec3(1, 0.86, 0.66)).mul(wrap.mul(mix(float(0.24), float(0.16), against))).mul(spray.r.mul(0.5).add(0.5));
  // The bark too takes the sky's light and what the ground throws back (warm), or trunks are black bars.
  const barkLight = bark.mul(vec3(1, 0.9, 0.78)).mul(mix(float(0.6), float(0.12), against));
  material.emissiveNode = color(0x566f1e).mul(through.mul(0.16)).mul(spray.r).mul(info.x.max(0)).mul(solid.toFloat().oneMinus()).add(mix(skyFill.add(scattered), barkLight, isBark.toFloat()));
  material.maskNode = solid.or(spray.a.greaterThan(0.38));
  const meshes: THREE.InstancedMesh[] = [];
  const random = createRandom(59);
  // Shrubs (few big sprays), ordinary crowns, the big trees near the swing (many small sprays, so
  // their leaves stay leaf-sized when seen close) and bamboo; shrubs beyond SHRUB_FAR m of the swing
  // and crowns beyond CROWN_FAR are drawn with fewer, larger sprays (a crown there is a few tens of
  // pixels across). Two shapes of each near kind; the far ones are drawn sector by sector.
  const TALL = [1, 1.5, 2.2, 1, 1, 1.5];
  const CARDS = [32, 58, 96, 0, 15, 26];
  const CARD_SIZE = [0.46, 0.33, 0.26, 0, 0.62, 0.47];
  const groups = new Map<number, number[]>();
  const seen = [0, 0, 0];
  for (let i = 0; i < data.length / CROWN_STRIDE; i++) {
    const at = i * CROWN_STRIDE;
    const kind = data[at + 6]!;
    const range = Math.hypot(data[at]!, data[at + 2]!);
    const shape = kind >= 2 ? kind : data[at + 3]! < 1.3 ? (range > SHRUB_FAR ? 4 : 0) : range > CROWN_FAR ? 5 : 1;
    const sector = shape < 4 ? 0 : Math.min(SECTORS - 1, Math.floor(((Math.atan2(data[at]!, -data[at + 2]!) + Math.PI) / (2 * Math.PI)) * SECTORS));
    const key = (shape * 2 + (shape < 3 ? seen[shape]!++ % 2 : 0)) * SECTORS + sector;
    const list = groups.get(key) ?? [];
    list.push(i);
    groups.set(key, list);
  }
  const geometries = new Map<number, THREE.BufferGeometry>();
  for (const [key, mine] of [...groups].sort((a, b) => a[0] - b[0])) {
    const k = Math.floor(key / SECTORS);
    const shape = k >> 1;
    let geometry = geometries.get(k);
    if (!geometry) {
      geometry = shape === 3 ? bambooGeometry(900 + k) : crownGeometry(700 + k * 13, CARDS[shape]!, CARD_SIZE[shape]!, shape !== 2, TALL[shape]!, shape === 2);
      geometries.set(k, geometry);
    }
    const mesh = new THREE.InstancedMesh(geometry, material, mine.length);
    mine.forEach((n, i) => {
      const at = n * CROWN_STRIDE;
      const radius = data[at + 3]!;
      const height = data[at + 4]!;
      const tone = data[at + 5]!;
      e.set((random() - 0.5) * 0.2, random() * 6.283, (random() - 0.5) * 0.2);
      if (shape === 3) {
        s.setScalar(height * (0.9 + random() * 0.2));
        t.set(data[at]!, data[at + 1]!, data[at + 2]!);
        c.setHex(0x7c8a44);
      } else {
        s.set(radius * (0.9 + random() * 0.3), (height * 0.82) / TALL[shape]!, radius * (0.9 + random() * 0.3));
        t.set(data[at]!, data[at + 1]! + height * 0.1, data[at + 2]!);
        if (tone > 0.965) c.setHex(random() < 0.5 ? 0x7d6426 : 0x6e4a22);
        // (Dry bracken and dead grass heads among the shrubs.)
        else if ((shape === 0 || shape === 4) && tone < 0.13) c.setHex(random() < 0.5 ? 0x86793f : 0x76663a);
        else {
          const f = tone * (CROWN_TONES.length - 1);
          c.setHex(CROWN_TONES[Math.floor(f)]!).lerp(new THREE.Color(CROWN_TONES[Math.min(Math.floor(f) + 1, CROWN_TONES.length - 1)]!), f % 1);
        }
      }
      mesh.setMatrixAt(i, m.compose(t, q.setFromEuler(e), s));
      // Each crown a little lighter or darker than its neighbours.
      c.multiplyScalar(0.8 + random() * 0.4);
      mesh.setColorAt(i, c);
    });
    mesh.name = `crowns-${key}`;
    // Drawn after the ground and everything else solid: most of the slope's shrubs stand behind the
    // brow, and leaves hidden by ground already drawn cost nothing (drawn first, every one was shaded).
    mesh.renderOrder = 2;
    mesh.computeBoundingSphere();
    meshes.push(mesh);
  }
  return meshes;
}

export function createProps(noise: THREE.Texture, rocks: Float32Array, crowns: Float32Array): THREE.Object3D[] {
  return [...createRocks(noise, rocks), ...createCrowns(crowns)];
}
