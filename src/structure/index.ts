/**
 * The linge ping itself: four fresh-cut green bamboo poles in two crossed pairs, their leafy tops
 * left on (crown.ts), with the crossbar in their upper V (static, rig.scene), lashings with shaggy straw tufts, two hand-twisted three-strand
 * grass ropes and the worn plank (rig.seat, so they swing). ART.md section 3.
 */
import * as THREE from 'three/webgpu';
import { CROSSBAR_HALF, PIVOT_HEIGHT, POLE_FOOT_X, POLE_FOOT_Y, POLE_FOOT_Z } from '../core/layout';
import { createRandom, noise3, type Random } from '../core/random';
import { ROPE_RADIUS } from '../core/rope';
import { createTube } from '../core/tube';
import type { BuildContext, Part } from '../core/types';
import { SEAT } from '../sim/pose';
import { createNoiseTexture } from '../world/near/noiseTexture';
import { PlantBuilder } from '../world/near/plantArrays';
import { createPlantMesh } from '../world/near/plants';
import { createWind } from '../world/near/wind';
import { CROWN_STIFFNESS, CULM_STIFFNESS, freeLift, growCrown, poleSway, type PoleSway } from './crown';
import { rockGeometry } from '../world/near/pebbles';
import {
  createBambooMaterial,
  createLogEndMaterial,
  createLogMaterial,
  createCordMaterial,
  createFuzzMaterial,
  createFootingMaterial,
  createPlankMaterial,
  createRopeMaterial,
  createSwayMaterial,
} from './materials';
import {
  BAR_OVERHANG,
  BAR_RADIUS,
  type Culm,
  type Cylinder,
  culmStations,
  lashingLoop,
  nearestNode,
  nodeSwelling,
  planFrame,
} from './plan';
import {
  STRAND_RADIUS,
  lineFrame,
  ropeControlPoints,
  sampleRopeLine,
  strandPoint,
  type RopeLine,
} from './ropePlan';
import { mergeGeometries } from '../core/geometry';
import { Strips, roundedBox } from './strips';

const CORD = 0.0075;

/**
 * Tube along a culm, rings dense at the nodes; attributes aNode and aSway for the material. A pole
 * (`sway` given) is green and its free top sways about its lashing; the crossbar (null) is seasoned
 * and stands still.
 */
function culmGeometry(culm: Culm, sides: number, seed: number, sway: PoleSway | null): THREE.BufferGeometry {
  const stations = culmStations(culm);
  const last = stations.length - 1;
  const sAt = (t: number): number => {
    const x = Math.min(Math.max(t * last, 0), last);
    const i = Math.min(Math.floor(x), last - 1);
    return stations[i]! + (stations[i + 1]! - stations[i]!) * (x - i);
  };
  const ovality = seed * 1.7;
  const tube = createTube(
    {
      segments: last,
      sides,
      caps: true,
      radius: (t, angle) => {
        const s = sAt(t);
        return culm.radiusAt(s) * nodeSwelling(nearestNode(culm.nodes, s)) * (1 + 0.02 * Math.cos(2 * angle + ovality));
      },
    },
    (t, out) => {
      culm.pointAt(sAt(t), out);
    },
  );
  const g = tube.geometry;
  const count = g.getAttribute('position').count;
  const node = new Float32Array(count * 4);
  const anchor = new Float32Array(count * 4);
  const random = createRandom(seed);
  const internode = culm.nodes.map(() => random());
  internode.push(random());
  for (let v = 0; v < count; v++) {
    const i = tube.station(v);
    const s = stations[i]!;
    const d = nearestNode(culm.nodes, s);
    let below = 0;
    while (below < culm.nodes.length && culm.nodes[below]! <= s) below++;
    node[v * 4] = Math.exp(-(d * d) / (2 * 0.006 * 0.006));
    node[v * 4 + 1] = internode[below]!;
    node[v * 4 + 2] = culm.tone + (sway ? 0 : 2);
    if (sway) anchor.set([sway.x, sway.z, freeLift(culm, s), sway.phase], v * 4);
    // The pale waxy band just below each node.
    node[v * 4 + 3] = Math.exp(-((d + 0.018) * (d + 0.018)) / (2 * 0.009 * 0.009));
  }
  g.setAttribute('aNode', new THREE.BufferAttribute(node, 4));
  g.setAttribute('aSway', new THREE.BufferAttribute(anchor, 4));
  return g;
}

/** The crossbar log: straight, a little uneven, as thick as the lashings expect. */
function logGeometry(): THREE.BufferGeometry {
  const half = CROSSBAR_HALF + BAR_OVERHANG;
  return createTube(
    {
      segments: 48,
      sides: 40,
      radius: (t, angle) => BAR_RADIUS * (1 + 0.025 * noise3(t * 9, Math.cos(angle) * 1.3, Math.sin(angle) * 1.3)),
    },
    (t, out) => {
      out.set(-half + 2 * half * t, PIVOT_HEIGHT, 0);
    },
  ).geometry;
}

/** A tube through a list of points (linear between them), radius r. */
function polylineTube(points: THREE.Vector3[], r: number, sides: number): THREE.BufferGeometry {
  const last = points.length - 1;
  return createTube({ segments: last, sides, radius: () => r, caps: true }, (t, out) => {
    const x = Math.min(Math.max(t * last, 0), last);
    const i = Math.min(Math.floor(x), last - 1);
    out.lerpVectors(points[i]!, points[i + 1]!, x - i);
  }).geometry;
}

interface Joint {
  centre: THREE.Vector3;
  /** Points on the lashing surface, for tucking straw into. */
  surface: THREE.Vector3[];
  /** The bar's centre at the crossing and the frapping just below it: the straw is packed in between. */
  top: THREE.Vector3;
  bottom: THREE.Vector3;
}

/** Many-turn lashing at one crossing: coils on the bar each side, frapping round the poles, diagonals. */
function lashJoint(
  bar: Cylinder,
  a: Cylinder,
  b: Cylinder,
  crossing: THREE.Vector3,
  random: Random,
): { geometry: THREE.BufferGeometry[]; joint: Joint } {
  const geometry: THREE.BufferGeometry[] = [];
  const surface: THREE.Vector3[] = [];
  const perLoop = 40;
  const coil = (normal: THREE.Vector3, origin: THREE.Vector3, turns: number, cyls: Cylinder[], pitch: number): void => {
    const pts: THREE.Vector3[] = [];
    const n = normal.clone().normalize();
    const total = Math.round(turns * perLoop);
    const seedOf = random() * 50;
    for (let j = 0; j <= total; j++) {
      const u = j / perLoop;
      // Hand-laid: turns ride up on each other and gap, never an even spring.
      const o = origin.clone().addScaledVector(n, pitch * (u + 0.55 * noise3(u * 1.9, seedOf, 3.3)));
      const loop = lashingLoop(cyls, o, n, CORD * (1 + 0.15 * (random() - 0.5)), perLoop);
      const p = loop[j % perLoop]!;
      pts.push(p);
      if (j % 5 === 0) surface.push(p);
    }
    geometry.push(polylineTube(pts, CORD * (0.92 + 0.16 * random()), 6));
  };
  const barCentre = new THREE.Vector3(crossing.x, bar.point.y, 0);
  const x = new THREE.Vector3(1, 0, 0);
  // Coils on the bar either side of the poles.
  for (const sign of [-1, 1]) {
    const start = barCentre.clone().addScaledVector(x, sign * 0.085);
    coil(x.clone().multiplyScalar(sign), start, 5.5 + random() * 2, [bar], CORD * 2.05);
  }
  // Frapping turns binding the two poles together just below the bar.
  const up = a.axis.clone().add(b.axis).normalize();
  coil(up, crossing.clone().addScaledVector(up, -0.16), 6 + random() * 2, [a, b], CORD * 2.1);
  // Diagonals: bar with each pole, crossing over the joint.
  for (const [pole, sign] of [
    [a, 1],
    [b, -1],
  ] as const) {
    const n = x.clone().multiplyScalar(sign).add(pole.axis.clone().multiplyScalar(0.8)).normalize();
    const mid = barCentre.clone().lerp(pole.point, 0.5);
    coil(n, mid.addScaledVector(n, -CORD * 4), 3.5 + random(), [bar, pole], CORD * 2.1);
  }
  // Loose ends: each lashing is finished with a knot and a tail left hanging.
  for (let k = 0; k < 3; k++) {
    const anchor = surface[Math.floor(random() * surface.length)]!;
    const out = anchor.clone().sub(barCentre).setY(0).normalize();
    const knot: THREE.Vector3[] = [];
    for (let j = 0; j <= 28; j++) {
      const t = j / 28;
      knot.push(anchor.clone().add(new THREE.Vector3(Math.cos(t * 9) * 0.011, Math.sin(t * 13) * 0.009 - t * 0.012, Math.sin(t * 9) * 0.011)).addScaledVector(out, 0.006));
    }
    const len = 0.14 + random() * 0.22;
    const swing = (random() - 0.5) * 0.12;
    const tail: THREE.Vector3[] = [];
    for (let j = 0; j <= 10; j++) {
      const t = j / 10;
      tail.push(knot[knot.length - 1]!.clone().add(new THREE.Vector3(swing * t * t, -len * t, swing * 0.6 * t)).addScaledVector(out, 0.03 * Math.sin(t * 2.4)));
    }
    geometry.push(polylineTube(knot, CORD * 0.95, 6), polylineTube(tail, CORD * (0.8 + 0.2 * random()), 6));
    surface.push(tail[tail.length - 1]!);
  }
  return { geometry, joint: { centre: barCentre.clone().lerp(crossing, 0.5), surface, top: barCentre.clone(), bottom: crossing.clone().addScaledVector(up, -0.16) } };
}

const STRAW = [0xb8a26c, 0xa8925e, 0xc9b887, 0x958564, 0x7d6f50, 0xbfae7c, 0xd0c294, 0x6f6450, 0x8a7c62, 0xa3935f].map((c) => new THREE.Color(c));

/** Colour of the string a bunch of straw is tied with. */
const BINDING = new THREE.Color(0x8a7650);

/**
 * The cushion at one crossing: full bunches of straw packed one after another into the fork of
 * the poles from where the log sits down to the frapping below it, so that no bare gap is left
 * and the log never rests on the bare bamboo. Each bunch lies along the poles, bulges at its
 * middle, frays at its ends and is tied round its waist.
 */
function strawTufts(strips: Strips, joint: Joint, random: Random): void {
  const span = joint.bottom.clone().sub(joint.top);
  const length = span.length();
  const dir = span.clone().divideScalar(length || 1);
  const e1 = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 0, 1));
  if (e1.lengthSq() < 1e-4) e1.set(1, 0, 0);
  e1.normalize();
  const e2 = new THREE.Vector3().crossVectors(dir, e1).normalize();
  const bunches = Math.max(3, Math.ceil(length / 0.09));
  const colour = new THREE.Color();
  const p = new THREE.Vector3();
  for (let k = 0; k < bunches; k++) {
    const centre = joint.top.clone().addScaledVector(dir, length * ((k + 0.5) / bunches));
    const half = Math.max(0.09, (length / bunches) * 0.85);
    const radius = 0.068 + 0.016 * random();
    const phase = random();
    // The tie round its waist.
    const ring: THREE.Vector3[] = [];
    const widths: number[] = [];
    for (let j = 0; j <= 28; j++) {
      const angle = (j / 14) * Math.PI * 2;
      ring.push(centre.clone().addScaledVector(dir, 0.012 * (j / 28)).addScaledVector(e1, Math.cos(angle) * radius * 0.82).addScaledVector(e2, Math.sin(angle) * radius * 0.82));
      widths.push(0.0075);
    }
    strips.add(ring, widths, dir, BINDING, 0.5, [centre.x, centre.z, phase]);
    for (let i = 0; i < 340; i++) {
      const r = radius * Math.sqrt(random());
      const angle = random() * Math.PI * 2;
      const reach = half * (0.5 + 0.5 * random()) * (random() < 0.07 ? 1.3 : 1);
      const x0 = (random() - 0.5) * 0.04;
      const pts: THREE.Vector3[] = [];
      const w: number[] = [];
      const seg = 6;
      for (let j = 0; j <= seg; j++) {
        const u = (j / seg) * 2 - 1;
        // Gathered at the waist, spread out toward the ends.
        const spread = 0.6 + 0.55 * Math.abs(u) ** 2;
        p.copy(centre).addScaledVector(dir, x0 + u * reach).addScaledVector(e1, Math.cos(angle) * r * spread).addScaledVector(e2, Math.sin(angle) * r * spread);
        pts.push(p.clone());
        w.push(0.0095 * (1 - 0.45 * Math.abs(u)) * (0.6 + 0.8 * random()));
      }
      // Darker deep inside, paler toward the ends.
      colour.copy(STRAW[Math.floor(random() * STRAW.length)]!).multiplyScalar((0.36 + 0.3 * random()) * (0.75 + 0.25 * Math.min(1, reach / half)));
      strips.add(pts, w, new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5), colour, 0.5, [centre.x, centre.z, phase + random() * 0.15]);
    }
  }
}

/**
 * Culm sheaths: the papery tan husk that still clasps the internode above some nodes of a culm cut
 * young. Each is three overlapping panels round the culm (so it wraps it, and does not stand off
 * like a tag), broad at the node and running up to a point that has begun to peel away.
 */
function nodeSheaths(strips: Strips, culm: Culm, random: Random): void {
  const p = new THREE.Vector3();
  const tmp = new THREE.Color();
  const around = new THREE.Vector3();
  for (const s of culm.nodes) {
    // (None by the lashing or on the free top: that sways, and its nodes carry the branches.)
    if (s > culm.crossingAt - 0.5 || random() > 0.3) continue;
    const a = random() * Math.PI * 2;
    const len = 0.1 + random() * 0.16;
    const peel = random() ** 2;
    const tone = 0.7 + 0.3 * random();
    const husk = random() < 0.6 ? 0x9a8458 : 0x7a694c;
    for (const k of [-1, 0, 1]) {
      const side = new THREE.Vector3(Math.cos(a + k * 0.55), 0, Math.sin(a + k * 0.55));
      side.addScaledVector(culm.axis, -side.dot(culm.axis)).normalize();
      // (Wound so that the face turned out from the culm is the ribbon's front: its light is the culm's.)
      around.crossVectors(culm.axis, side);
      // The middle panel runs up to the point; the two beside it stop short: a long triangle.
      const reach = len * (k === 0 ? 1 : 0.55 + 0.2 * random());
      const pts: THREE.Vector3[] = [];
      const widths: number[] = [];
      for (let j = 0; j <= 4; j++) {
        const u = j / 4;
        const at = s + 0.004 + u * reach;
        culm.pointAt(at, p);
        const r = culm.radiusAt(at);
        pts.push(p.clone().addScaledVector(side, r * 1.03 + 0.001 + peel * 0.035 * u * u * (k === 0 ? 1 : 0.5)));
        widths.push(r * 0.74 * (1 - 0.9 * u ** 1.4));
      }
      tmp.setHex(husk).multiplyScalar(tone * (1 - 0.08 * Math.abs(k)));
      strips.add(pts, widths, around, tmp, 0.35, null, 0, side);
    }
  }
}

/** The faded red-orange string tied at one lashing (ART.md allows one). */
function redString(strips: Strips, joint: Joint, random: Random): void {
  const anchor = joint.surface[Math.floor(joint.surface.length * 0.3)]!;
  const colour = new THREE.Color(0xa8432c);
  for (let i = 0; i < 3; i++) {
    const pts: THREE.Vector3[] = [];
    const len = 0.22 + random() * 0.12;
    const dx = (random() - 0.5) * 0.06;
    const dz = (random() - 0.5) * 0.06;
    for (let j = 0; j <= 8; j++) {
      const u = j / 8;
      pts.push(anchor.clone().add(new THREE.Vector3(dx * u, -len * u, dz * u)));
    }
    strips.add(pts, pts.map(() => 0.0025), new THREE.Vector3(1, 0, 0.3), colour.clone().multiplyScalar(0.8 + 0.3 * random()), 0.8, [anchor.x, anchor.z, 0.2 + i * 0.05]);
  }
}

/** Three strands for one rope, with aRope (outward-facing) for crevice darkening. */
function ropeStrands(line: RopeLine, seed: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const segments = Math.ceil(line.length / 0.0045);
  const sides = 8;
  const centre = new THREE.Vector3();
  const nn = new THREE.Vector3();
  const bb = new THREE.Vector3();
  for (let k = 0; k < 3; k++) {
    const tube = createTube(
      {
        segments,
        sides,
        caps: true,
        // Hand-twisted: each strand swells and thins along its length, with small lumps.
        radius: (t) => STRAND_RADIUS * (1 + 0.16 * noise3(t * line.length * 5, k * 3.1, seed) + 0.07 * noise3(t * line.length * 23, k, seed) + 0.05 * noise3(t * line.length * 70, k, seed)),
      },
      (t, out) => {
        strandPoint(line, k, t * line.length, seed, out);
      },
    );
    const g = tube.geometry;
    const pos = g.getAttribute('position');
    const nor = g.getAttribute('normal');
    const out = new Float32Array(pos.count * 2);
    const tone = 0.5 + 0.5 * noise3(k * 5.3, seed);
    const radial = new THREE.Vector3();
    for (let v = 0; v < pos.count; v++) {
      const i = tube.station(v);
      lineFrame(line, (i / segments) * line.length, centre, nn, bb);
      radial.set(pos.getX(v), pos.getY(v), pos.getZ(v)).sub(centre);
      const tan = new THREE.Vector3().crossVectors(nn, bb);
      radial.addScaledVector(tan, -radial.dot(tan)).normalize();
      out[v * 2 + 1] = tone;
      out[v * 2] = radial.x * nor.getX(v) + radial.y * nor.getY(v) + radial.z * nor.getZ(v);
    }
    g.setAttribute('aRope', new THREE.BufferAttribute(out, 2));
    parts.push(g);
  }
  return mergeGeometries(parts)!;
}

/** Loose fibres standing out of the rope, 5-30 mm. */
function ropeFuzz(strips: Strips, line: RopeLine, random: Random): void {
  const p = new THREE.Vector3();
  const n = new THREE.Vector3();
  const b = new THREE.Vector3();
  const colours = [0xa08a5c, 0x8c7850, 0xb39d6e, 0x7a6846, 0xc2b088].map((c) => new THREE.Color(c));
  const tmp = new THREE.Color();
  const count = Math.floor(line.length * 420);
  for (let i = 0; i < count; i++) {
    // Denser on the lower rope, where it is seen close.
    const s = Math.pow(random(), 1.6) * line.length;
    lineFrame(line, s, p, n, b);
    const t = new THREE.Vector3().crossVectors(n, b);
    // Hands wear the fuzz off where they grip.
    const gripDist = Math.hypot(Math.abs(p.x) - SEAT.gripX, p.y - SEAT.gripY, p.z - SEAT.gripZ);
    if (gripDist < 0.1 && random() < 0.85) continue;
    const a = random() * Math.PI * 2;
    const radial = n.clone().multiplyScalar(Math.cos(a)).addScaledVector(b, Math.sin(a));
    const root = p.clone().addScaledVector(radial, ROPE_RADIUS * 0.85);
    const lean = random() < 0.5 ? 1 : -1;
    // Most fibres leave the rope at a low angle, laid along the twist, and stand out only a few mm.
    const dir = radial
      .clone()
      .multiplyScalar(0.3 + random() * 0.5)
      .addScaledVector(t, lean * (0.5 + random() * 0.8))
      .add(new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(0.5))
      .normalize();
    // (Up to 23 mm, straight-ish, they crossed the view as long wires on the rope beside the eye.)
    const len = 0.002 + Math.pow(random(), 3) * 0.009;
    // Curl: each fibre hooks round as it leaves the rope (a loop of about its own length), some back onto it.
    const curl = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5)
      .multiplyScalar(3.2)
      .addScaledVector(radial, -1.2 * random());
    const kink = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(1.6);
    const pts: THREE.Vector3[] = [];
    for (let j = 0; j <= 4; j++) {
      const u = j / 4;
      pts.push(root.clone().addScaledVector(dir, u * len).addScaledVector(curl, u * u * len).addScaledVector(kink, Math.sin(u * Math.PI) * len * 0.5));
    }
    tmp.copy(colours[Math.floor(random() * colours.length)]!).multiplyScalar(0.8 + 0.35 * random());
    strips.add(
      pts,
      [0.00042, 0.00036, 0.0003, 0.00022, 0.00012],
      new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5),
      tmp,
      0,
      null,
      0,
      radial.clone().add(dir).normalize(),
    );
  }
}

/**
 * A pole's footing: the spoil of its pit heaped back round it and trodden down, with stones
 * hammered in as wedges. Built round the nominal ground level `y` and carried well below it, so
 * it beds into whatever the ground does there. Vertex colours; aKind = 0 soil, 1 stone.
 */
function footing(x: number, y: number, z: number, lean: THREE.Vector3, random: Random): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sides = 28;
  const profile: [number, number][] = [[0.05, 0.15], [0.1, 0.13], [0.17, 0.085], [0.27, 0.035], [0.4, -0.02], [0.5, -0.14], [0.6, -0.55]];
  const position: number[] = [], colour: number[] = [], kind: number[] = [], index: number[] = [];
  const seed = random() * 40;
  const soil = new THREE.Color();
  profile.forEach(([r, h], ring) => {
    for (let k = 0; k <= sides; k++) {
      const a = (k / sides) * Math.PI * 2;
      const wob = 1 + 0.42 * noise3(Math.cos(a) * 1.4 + seed, Math.sin(a) * 1.4, ring * 0.35) + 0.14 * noise3(Math.cos(a) * 5 + seed, Math.sin(a) * 5, ring);
      const rr = r * (ring === 0 ? 1 : wob);
      // Lumpy, not a turned dish: heaped higher on one side, trodden down on another, crumbs of clod.
      const hh = h * (ring < 4 ? 0.75 + 0.8 * noise3(Math.cos(a) * 2 + seed, Math.sin(a) * 2, 7.7) : 1) + (ring > 0 && ring < 4 ? 0.025 * noise3(Math.cos(a) * 7 + seed, Math.sin(a) * 7, ring * 2.3) : 0);
      // The heap follows the pole's lean up its side.
      position.push(x + Math.cos(a) * rr + lean.x * Math.max(hh, 0), y + hh, z + Math.sin(a) * rr + lean.z * Math.max(hh, 0));
      soil.setHex(0x75604a).lerp(new THREE.Color(0x56432f), 0.5 + 0.5 * noise3(Math.cos(a) * 3 + seed, Math.sin(a) * 3, ring * 0.8)).multiplyScalar(0.85 + 0.15 * (ring / profile.length));
      colour.push(soil.r, soil.g, soil.b);
      kind.push(0);
    }
  });
  for (let ring = 0; ring + 1 < profile.length; ring++) {
    for (let k = 0; k < sides; k++) {
      const v = ring * (sides + 1) + k;
      index.push(v, v + 1, v + sides + 1, v + 1, v + sides + 2, v + sides + 1);
    }
  }
  const mound = new THREE.BufferGeometry();
  mound.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  mound.setAttribute('color', new THREE.Float32BufferAttribute(colour, 3));
  mound.setAttribute('aKind', new THREE.Float32BufferAttribute(kind, 1));
  mound.setIndex(index);
  mound.computeVertexNormals();
  parts.push(mound);
  const m = new THREE.Matrix4();
  const c = new THREE.Color();
  // Clods of the spoil, dug out moist and darker, broken and half trodden into the heap and the grass round it.
  for (let k = 0, clods = 14 + Math.floor(random() * 6); k < clods; k++) {
    const a = random() * Math.PI * 2;
    const d = 0.14 + Math.pow(random(), 0.8) * 0.42;
    const size = 0.018 + Math.pow(random(), 2) * 0.05;
    const g = rockGeometry(2000 + Math.floor(random() * 1000), 1);
    const ground = d < 0.3 ? 0.11 * (1 - (d - 0.14) / 0.16) : 0;
    m.compose(
      new THREE.Vector3(x + Math.cos(a) * d + lean.x * 0.05, y + ground - size * 0.25, z + Math.sin(a) * d + lean.z * 0.05),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(random() * 3, random() * 6, random() * 3)),
      new THREE.Vector3(size * (0.8 + random() * 0.5), size * (0.45 + random() * 0.3), size * (0.8 + random() * 0.5)),
    );
    g.applyMatrix4(m);
    const count = g.getAttribute('position').count;
    c.setHex(random() < 0.5 ? 0x5a4632 : 0x6e563d).multiplyScalar(0.75 + 0.35 * random());
    const col = new Float32Array(count * 3);
    for (let v = 0; v < count; v++) col.set([c.r, c.g, c.b], v * 3);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aKind', new THREE.BufferAttribute(new Float32Array(count), 1));
    g.deleteAttribute('uv');
    parts.push(g.index ? g : indexed(g));
  }
  // Wedge stones: angular, tilted in against the pole, half buried in the heap; a few thrown aside.
  const stones = 6 + Math.floor(random() * 3);
  for (let k = 0; k < stones; k++) {
    const wedge = k < 5;
    const a = (k / 5) * Math.PI * 2 + random() * 0.8;
    const d = wedge ? 0.085 + random() * 0.04 : 0.3 + random() * 0.25;
    const size = wedge ? 0.075 + random() * 0.05 : 0.04 + random() * 0.05;
    const g = rockGeometry(900 + Math.floor(random() * 1000), 1);
    const e = new THREE.Euler(wedge ? Math.cos(a) * 0.9 : random(), a + random(), wedge ? -Math.sin(a) * 0.9 : random());
    m.compose(
      new THREE.Vector3(x + Math.cos(a) * d + lean.x * 0.1, y + (wedge ? 0.1 + random() * 0.04 : 0.0), z + Math.sin(a) * d + lean.z * 0.1),
      new THREE.Quaternion().setFromEuler(e),
      new THREE.Vector3(size * (0.6 + random() * 0.4), size * (wedge ? 1.5 : 0.7), size * (0.6 + random() * 0.5)),
    );
    g.applyMatrix4(m);
    const count = g.getAttribute('position').count;
    c.setHex([0x6d6558, 0x5a5449, 0x7a7264, 0x4c4840][Math.floor(random() * 4)]!).multiplyScalar(0.6 + 0.25 * random());
    const col = new Float32Array(count * 3);
    for (let v = 0; v < count; v++) col.set([c.r, c.g, c.b], v * 3);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aKind', new THREE.BufferAttribute(new Float32Array(count).fill(1), 1));
    g.deleteAttribute('uv');
    parts.push(g.index ? g : indexed(g));
  }
  return mergeGeometries(parts)!;
}

/** Gives a non-indexed geometry a trivial index, so it merges with indexed ones. */
function indexed(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const count = g.getAttribute('position').count;
  g.setIndex(Array.from({ length: count }, (_, i) => i));
  return g;
}

function shadowed<T extends THREE.Object3D>(o: T): T {
  o.castShadow = true;
  o.receiveShadow = true;
  return o;
}

export function createStructure({ rig, detail }: BuildContext): Part {
  const noise = createNoiseTexture(256);
  const wind = createWind();
  const random = createRandom(4242);

  // Static frame.
  const pairs = planFrame();
  const culms: THREE.BufferGeometry[] = [];
  // Each pole's free top sways about its lashing, and carries its crown of leaves with it.
  const crowns = new PlantBuilder();
  pairs.forEach((pair, pi) =>
    pair.poles.forEach((pole, i) => {
      const sway = poleSway(pole, pi * 2 + i);
      culms.push(culmGeometry(pole, 18, pi * 2 + i + 1, sway));
      growCrown(crowns, pole, 300 + pi * 2 + i, sway);
    }),
  );
  // (The crossbar is a log, not a culm: it has its own geometry and material.)
  const bamboo = createBambooMaterial(noise, wind);
  rig.scene.add(shadowed(new THREE.Mesh(mergeGeometries(culms)!, bamboo)));
  rig.scene.add(shadowed(new THREE.Mesh(logGeometry(), createLogMaterial(noise))));
  // (Not split into cells as the other plants are: it needs bounds of its own, with room to sway.)
  const crown = createPlantMesh(crowns.arrays(), wind, { stiffness: CROWN_STIFFNESS, carrier: CULM_STIFFNESS, swayRoom: 1 });
  crown.name = 'frame-crowns';
  crown.castShadow = true;
  rig.scene.add(crown);

  const lashings: THREE.BufferGeometry[] = [];
  const foliage = new Strips();
  const barCyl: Cylinder = { point: new THREE.Vector3(0, PIVOT_HEIGHT, 0), axis: new THREE.Vector3(1, 0, 0), radius: BAR_RADIUS };
  const joints: Joint[] = [];
  for (const pair of pairs) {
    const [a, b] = pair.poles.map((pole): Cylinder => {
      const foot = pole.pointAt(0, new THREE.Vector3());
      const s = pair.crossing.clone().sub(foot).dot(pole.axis);
      return { point: pole.pointAt(s, new THREE.Vector3()), axis: pole.axis.clone(), radius: pole.radiusAt(s) * 1.03 };
    }) as [Cylinder, Cylinder];
    const lashed = lashJoint(barCyl, a, b, pair.crossing, random);
    lashings.push(...lashed.geometry);
    joints.push(lashed.joint);
    strawTufts(foliage, lashed.joint, random);
  }
  redString(foliage, joints[0]!, random);
  for (const pair of pairs) for (const pole of pair.poles) nodeSheaths(foliage, pole, random);
  rig.scene.add(shadowed(new THREE.Mesh(mergeGeometries(lashings)!, createCordMaterial(noise))));

  // Footings, and the crossbar's cut ends (bamboo is hollow: a dark bore inside a pale wall).
  const footings: THREE.BufferGeometry[] = [];
  for (const side of [-1, 1]) {
    for (const end of [-1, 1]) {
      const lean = new THREE.Vector3(side * (CROSSBAR_HALF - POLE_FOOT_X), 0, -end * POLE_FOOT_Z).divideScalar(PIVOT_HEIGHT);
      footings.push(footing(side * POLE_FOOT_X, POLE_FOOT_Y, end * POLE_FOOT_Z, lean, random));
    }
  }
  rig.scene.add(shadowed(new THREE.Mesh(mergeGeometries(footings)!, createFootingMaterial(noise))));
  const logEnd = createLogEndMaterial(noise);
  for (const side of [-1, 1]) {
    const disc = new THREE.Mesh(new THREE.CircleGeometry(BAR_RADIUS * 0.985, 40), logEnd);
    disc.position.set(side * (CROSSBAR_HALF + BAR_OVERHANG + 0.0015), PIVOT_HEIGHT, 0);
    disc.rotation.y = (side * Math.PI) / 2;
    rig.scene.add(disc);
  }
  rig.scene.add(shadowed(new THREE.Mesh(foliage.build(), createSwayMaterial(wind, 14))));

  // Swinging parts, in the seat frame.
  const strands: THREE.BufferGeometry[] = [];
  const fuzz = new Strips();
  for (const side of [-1, 1] as const) {
    const line = sampleRopeLine(ropeControlPoints(side));
    strands.push(ropeStrands(line, side === -1 ? 1.3 : 7.9));
    if (detail > 0.3) ropeFuzz(fuzz, line, random);
    // The tail left over under the plank: knotted round itself, the end hanging and frayed.
    const xk = side * (SEAT.ropeHalfSpacing - 0.05);
    const tail: THREE.Vector3[] = [];
    for (let j = 0; j <= 30; j++) {
      const t = j / 30;
      const a = t * Math.PI * 2.5;
      tail.push(new THREE.Vector3(xk - side * 0.03 * t, -SEAT.thickness - 0.03 - 0.024 * Math.sin(a) * (1 - 0.3 * t), 0.02 + 0.024 * Math.cos(a)));
    }
    const drop = side < 0 ? 0.13 : 0.085;
    for (let j = 1; j <= 8; j++) {
      const t = j / 8;
      tail.push(tail[30]!.clone().add(new THREE.Vector3(-side * 0.012 * t, -drop * t, 0.02 * t * t)));
    }
    const tailLine = sampleRopeLine(tail);
    strands.push(ropeStrands(tailLine, side === -1 ? 3.1 : 5.7));
    const end = tail[tail.length - 1]!;
    for (let i = 0; i < 26; i++) {
      const d = new THREE.Vector3(random() - 0.5, -1.2 - random(), random() - 0.5).normalize();
      const len = 0.015 + random() * 0.035;
      const pts = [0, 1, 2, 3].map((j) => end.clone().addScaledVector(d, (j / 3) * len).add(new THREE.Vector3((random() - 0.5) * 0.004 * j, 0, (random() - 0.5) * 0.004 * j)));
      fuzz.add(pts, [0.0012, 0.001, 0.0008, 0.0004], new THREE.Vector3(random() - 0.5, 0, random() - 0.5), new THREE.Color(0x9a845a).multiplyScalar(0.7 + 0.5 * random()), 0, null);
    }
  }
  rig.seat.add(shadowed(new THREE.Mesh(mergeGeometries(strands)!, createRopeMaterial(noise))));
  rig.seat.add(shadowed(new THREE.Mesh(fuzz.build(), createFuzzMaterial())));

  const plankGeometry = roundedBox(SEAT.width, SEAT.thickness, SEAT.depth, 0.009);
  // Worn: a shallow dip where it is sat on, ends a little thinner.
  const pos = plankGeometry.getAttribute('position');
  for (let v = 0; v < pos.count; v++) {
    const x = pos.getX(v);
    const y = pos.getY(v);
    const z = pos.getZ(v);
    if (y > 0) pos.setY(v, y - 0.003 * Math.exp(-(x * x) / 0.02) - 0.002 * Math.pow(Math.abs(x) / (SEAT.width / 2), 4));
    // Hand-cut: the long edges wander, the ends are sawn off square only roughly, corners are knocked off.
    const edgeZ = Math.abs(z) / (SEAT.depth / 2), endX = Math.abs(x) / (SEAT.width / 2);
    pos.setZ(v, z * (1 + 0.07 * edgeZ * noise3(x * 7, Math.sign(z) * 3, 1.5) - 0.1 * Math.pow(endX, 6) * edgeZ * (0.5 + noise3(Math.sign(x) * 5, Math.sign(z) * 9, 0.3))));
    pos.setX(v, x * (1 + 0.012 * Math.pow(endX, 8) * noise3(z * 40, y * 40, Math.sign(x) * 2)));
    if (y < 0) pos.setY(v, pos.getY(v) + 0.0025 * noise3(x * 9, z * 14, 4.2));
  }
  plankGeometry.computeVertexNormals();
  const plank = shadowed(new THREE.Mesh(plankGeometry, createPlankMaterial(noise)));
  plank.position.y = -SEAT.thickness / 2;
  rig.seat.add(plank);

  return {
    update(frame) {
      wind.update(frame);
    },
  };
}
