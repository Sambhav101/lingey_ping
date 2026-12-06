import { describe, expect, it } from 'vitest';
import { SHOTS } from '../src/app/shots';
import { BROW_AHEAD, FLAT_HALF_X, ROPE_LENGTH, FLAT_HALF_Z, POLE_FOOT_LEVEL, POLE_FOOT_X, POLE_FOOT_Y, POLE_FOOT_Z } from '../src/core/layout';
import { buildCanopyData } from '../src/world/canopyTexture';
import { terrainLight } from '../src/world/shade';
import {
  CONFLUENCE_AHEAD,
  PEAKS,
  RIDGES,
  VALLEY_FLOOR,
  beyondBrow,
  curvatureDrop,
  groundHeight,
  browAhead,
  riverAhead,
  riverNorthX,
  SHOULDER_GRADE,
  SHOULDER_KNOLL,
  SHOULDER_O,
  SHOULDER_U,
  SLOPE_STEEPEST,
  settled,
  smax,
  valleyAt,
  type Valley,
} from '../src/world/terrain';

const DEG = 180 / Math.PI;
/** Height of the seated eye above the swing ground, m. */
const EYE = 1.45;
/** Whether the ground at (x, z) is in the seated eye's line of sight at rest (nothing nearer stands in front of it). */
function seenFromSeat(x: number, z: number): boolean {
  return seenFromSwing(x, z, 0);
}
/** The same from the seat at swing angle theta (radians, forward positive): the eye rides over the plank as it does at rest. */
function seenFromSwing(x: number, z: number, theta: number): boolean {
  const ez = -ROPE_LENGTH * Math.sin(theta);
  const ey = EYE + ROPE_LENGTH * (1 - Math.cos(theta));
  const target = groundHeight(x, z) - curvatureDrop(Math.hypot(x, z)) + 0.5;
  for (let t = 0.002; t < 0.995; t += 0.002) {
    const px = x * t;
    const pz = ez + (z - ez) * t;
    if (groundHeight(px, pz) - curvatureDrop(Math.hypot(px, pz)) >= ey + (target - ey) * t) return false;
  }
  return true;
}
/** Elevation angle of a point seen from the seated eye (~1.5 m up at the origin), degrees. */
function elevation(x: number, z: number): number {
  const r = Math.hypot(x, z);
  return Math.atan2(groundHeight(x, z) - curvatureDrop(r) - 1.5, r) * DEG;
}

describe('groundHeight', () => {
  it('is exactly flat on the swing ground, back from the brow', () => {
    for (let x = -FLAT_HALF_X; x <= FLAT_HALF_X; x += 0.25) {
      for (let z = 0; z <= FLAT_HALF_Z; z += 0.25) expect(groundHeight(x, z)).toBe(0);
      // Everything still on the hilltop side of the brow is level too.
      for (let z = -6; z < 0; z += 0.1) if (beyondBrow(x, z) <= 0) expect(groundHeight(x, z)).toBe(0);
    }
  });

  it('stands all four poles on the same level ground, the brow running straight across just beyond the front pair', () => {
    // The front legs stand on the same ground as the back two, not in the slope (the front pair
    // had stood on pads cut 0.55 m down the brow, which ran under the seat).
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        expect(groundHeight(sx * POLE_FOOT_X, sz * POLE_FOOT_Z)).toBe(POLE_FOOT_Y);
        // Level all round each foot (0.7 m), so no foot floats or is buried.
        for (let a = 0; a < 6.3; a += 0.4) {
          expect(groundHeight(sx * POLE_FOOT_X + POLE_FOOT_LEVEL * Math.cos(a), sz * POLE_FOOT_Z + POLE_FOOT_LEVEL * Math.sin(a))).toBe(POLE_FOOT_Y);
        }
      }
      // The front pair stands on the hilltop side of the brow.
      expect(beyondBrow(sx * POLE_FOOT_X, -POLE_FOOT_Z)).toBeLessThan(-POLE_FOOT_LEVEL);
    }
    expect(POLE_FOOT_LEVEL).toBeGreaterThanOrEqual(0.7);
    // The ground starts to roll over just beyond the front poles' footings, and no further out.
    expect(BROW_AHEAD).toBeGreaterThan(POLE_FOOT_Z + POLE_FOOT_LEVEL);
    expect(BROW_AHEAD).toBeLessThan(POLE_FOOT_Z + 1);
    // No notch: across the swing the brow wanders by centimetres, not metres.
    for (let x = -FLAT_HALF_X; x <= FLAT_HALF_X; x += 0.1) {
      expect(Math.abs(browAhead(x) - BROW_AHEAD)).toBeLessThan(0.2);
    }
  });

  it('falls away under the top of the forward swing, from just beyond the front poles', () => {
    // The seat at swing angle theta is 6.5 sin(theta) ahead. Swinging forward should show the depths
    // beneath the rider, and the front poles stand on the same level ground as the back two.
    // So the ground is level out to the front poles (it fell away from
    // under the seat) and from just beyond them only goes down, ahead and to either side of the seat's path.
    for (let x = -1.5; x <= 1.5; x += 0.5) {
      let previous = groundHeight(x, -BROW_AHEAD - 0.3);
      for (let z = -BROW_AHEAD - 0.4; z > -60; z -= 0.1) {
        const h = groundHeight(x, z);
        expect(h).toBeLessThan(previous);
        previous = h;
      }
      // The seat passes out over the brow from about 40 degrees of swing; at the top of the forward
      // swing (theta about 74 degrees) it hangs 2 m beyond it, over ground that has begun to fall;
      // 6 m further on that is more than 3 m below the poles' footing, 15 m on more than 8 m
      // (with the brow under the seat these were 1.8, 5 and 10 m).
      expect(Math.asin(BROW_AHEAD / ROPE_LENGTH) * DEG).toBeLessThan(42);
      const peak = -ROPE_LENGTH * Math.sin(SHOTS['eyes-forward']!.theta);
      expect(peak).toBeLessThan(-BROW_AHEAD - 1.8);
      expect(groundHeight(x, peak)).toBeLessThan(-0.1);
      expect(groundHeight(x, peak - 6)).toBeLessThan(-3);
      expect(groundHeight(x, peak - 15)).toBeLessThan(-8);
    }
  });

  it('rolls over a soft rounded brow into one long reclining slope, never a face', () => {
    const DEG_TAN = (deg: number): number => Math.tan(deg / DEG);
    for (const x of [-4, -1.5, 0, 1.5, 4, 12, -20]) {
      const brow = browAhead(x);
      const grade = (a: number, run: number): number => (groundHeight(x, -(brow + a)) - groundHeight(x, -(brow + a + run))) / run;
      // Rounded: level at the brow, the grade growing a little at a time (no hard edge).
      expect(grade(0, 0.25)).toBeLessThan(0.05);
      for (let a = 0; a < 40; a += 0.25) expect(Math.abs(grade(a + 0.25, 0.25) - grade(a, 0.25))).toBeLessThan(0.06);
      // Reclining: about 30-38 degrees from 10 m on, never steeper than about 42 even on a hummock.
      for (let a = 10; a < 600; a += 10) {
        expect(grade(a, 10)).toBeGreaterThan(DEG_TAN(18));
        expect(grade(a, 10)).toBeLessThan(DEG_TAN(40));
        expect(grade(a, 1)).toBeLessThan(DEG_TAN(44));
      }
      // It still goes all the way down to the valley.
      expect(groundHeight(x, -(brow + 700))).toBeLessThan(-400);
    }
    expect(Math.atan(SLOPE_STEEPEST) * DEG).toBeLessThan(38);
  });

  it('falls away under the forward swing, and shows the valley and its river beyond the brow at rest', () => {
    // Top of the forward swing: the seat is about 6.2 m ahead and 5.4 m up; 20 m further on the
    // ground is already more than 10 m below the swing ground, 100 m on, more than 56 m (60 m while
    // the slope began under the seat: it begins 4 m further out since the front poles stand on level ground).
    expect(groundHeight(0, -6.2 - 20)).toBeLessThan(-10);
    expect(groundHeight(0, -6.2 - 100)).toBeLessThan(-56);
    // From the seated eye at rest: the brow hides the ground no higher than about 12 degrees down,
    // and the river up the valley ahead is in plain sight from its narrows on and round the bend.
    let dip = 90;
    for (let d = 0.5; d < 3000; d += 0.25) dip = Math.min(dip, Math.atan2(EYE - groundHeight(0, -d) + curvatureDrop(d), d) * DEG);
    expect(dip).toBeGreaterThan(12);
    for (const d of [3000, 4000]) expect(seenFromSeat(riverNorthX(d), -d)).toBe(true);
    // Its broad reach under the hill lies behind the level ground out to the front poles at rest
    // (all four poles stand on the same ground; with the brow under the seat it was in
    // sight from 2 km), and comes into sight as the swing goes forward: all of it by 30 degrees.
    for (const d of [1400, 2000, 3000, 4000]) expect(seenFromSwing(riverNorthX(d), -d, 30 / DEG)).toBe(true);
  });

  it('loses the river between the hills: no reach runs on in sight to the head of the valley', () => {
    // The rivers should not look like a waterfall at the end; they should just
    // disappear between hills. The north reach used to be in sight all the way (6 km and beyond,
    // and painted on up the first far ridge): now the spur inside its last bend hides it for good.
    for (let d = 5000; d <= 7000; d += 250) expect(seenFromSeat(riverNorthX(d), -d)).toBe(false);
    // Its bed ends in the trees before the valley's head climbs the far ridge.
    for (const d of [7500, 8200, 9000]) expect(valleyAt(riverNorthX(d), -d).gravel).toBe(0);
    // Both ends of the cross reach turn away round the shoulders of our own hill.
    for (const x of [-2700, -3300, -4500, 4500, 5400]) expect(seenFromSeat(x, -riverAhead(x))).toBe(false);
    // The side stream is in sight below on the left for a way, a small river with a narrow bed: from
    // the forward swing (at rest it too lies behind the level ground out to the front poles now).
    expect([-700, -1000, -1300, -1600].filter((x) => seenFromSwing(x, -riverAhead(x), 30 / DEG)).length).toBeGreaterThanOrEqual(2);
    expect(valleyAt(-1200, -riverAhead(-1200)).size).toBeLessThan(0.5);
    expect(valleyAt(riverNorthX(3000), -3000).size).toBe(1);
  });

  it('has a river of clearly uneven width: a broad braided plain, a narrows between spurs, a wide bend, a gorge', () => {
    // Some parts of the river should be larger than others.
    const width = (d: number): Valley => valleyAt(riverNorthX(d), -d);
    expect(width(2100).gravel).toBeGreaterThan(160);
    expect(width(3100).gravel).toBeLessThan(50);
    expect(width(3900).gravel).toBeGreaterThan(120);
    expect(width(5500).gravel).toBeLessThan(50);
    // The valley floor follows: wide round the plain, pinched at the narrows and in the gorge.
    expect(width(2100).flat).toBeGreaterThan(2.2 * width(3150).flat);
    expect(width(5500).flat).toBeLessThan(80);
    // The bed never spills up the walls.
    for (let d = 1300; d <= 7000; d += 100) expect(width(d).gravel).toBeLessThanOrEqual(width(d).flat * 0.82 + 1e-9);
  });

  it('has a shoulder ahead-right whose crest goes down gently to a level knoll (the hillside seen going down)', () => {
    const at = (s: number, across = 0): number => groundHeight(SHOULDER_O.x + SHOULDER_U.x * s - SHOULDER_U.z * across, SHOULDER_O.z + SHOULDER_U.z * s + SHOULDER_U.x * across);
    // Along the crest: about 8-16 degrees down to the knoll, never a step.
    for (let s = 20; s < SHOULDER_KNOLL[0] - 10; s += 10) {
      const grade = (at(s) - at(s + 10)) / 10;
      expect(grade).toBeGreaterThan(Math.tan(6 / DEG));
      expect(grade).toBeLessThan(Math.tan(18 / DEG));
    }
    expect(Math.atan(SHOULDER_GRADE) * DEG).toBeLessThan(14);
    // The knoll is nearly level, and the ground falls away on both sides of the crest.
    expect(Math.abs(at(SHOULDER_KNOLL[0] + 10) - at(SHOULDER_KNOLL[1] - 10))).toBeLessThan(6);
    for (const s of [40, 80, 110]) {
      expect(at(s, 35)).toBeLessThan(at(s) - 8);
      expect(at(s, -35)).toBeLessThan(at(s) - 8);
    }
    // The whole crest lies above the seated eye's line over the brow (14 degrees down): it is seen.
    for (let s = 20; s <= SHOULDER_KNOLL[1]; s += 10) {
      const x = SHOULDER_O.x + SHOULDER_U.x * s;
      const z = SHOULDER_O.z + SHOULDER_U.z * s;
      expect(Math.atan2(1.5 - groundHeight(x, z), Math.hypot(x, z)) * DEG).toBeLessThan(13);
    }
    // It leaves the swing ground and the fall line straight ahead alone.
    expect(groundHeight(0, -40)).toBeLessThan(-18);
    for (let z = -6; z > -200; z -= 2) expect(Math.abs(groundHeight(13, z) - groundHeight(12.9, z))).toBeLessThan(0.3);
  });

  it('is continuous: no steps between neighbouring points anywhere it is seen', () => {
    for (let i = 0; i < 4000; i++) {
      const r = 6 + (i / 4000) ** 2 * 45000;
      const az = Math.sin(i * 12.9898) * 1.4;
      const x = r * Math.sin(az);
      const z = -r * Math.cos(az);
      const step = Math.max(r * 0.001, 0.05);
      const dh = Math.abs(groundHeight(x + step, z) - groundHeight(x, z));
      // Nowhere a face any more: steepest are mountain faces and ridge-noise crests (tan ~ 1.8-3).
      expect(dh / step).toBeLessThan(3);
    }
    // Straight down the fall line from the seat, over the brow: 2 cm samples never differ by more
    // than the steepest grade allows.
    for (let z = -2; z > -60; z -= 0.02) expect(Math.abs(groundHeight(0, z - 0.02) - groundHeight(0, z))).toBeLessThan(0.02 * 0.95);
  });

  it('has no cliff where a spur is cut off: within 500 m no face of our hill stands steeper than about 72 degrees', () => {
    // A few terrain errors here and there. The lower knoll's flank was cut off between
    // x = 13 and 17, a wall up to 36 m high and 4 m wide that the mesh drew as a stepped checker (a
    // house stood on its lip, on a tower of earth); the spurs' noses stopped dead at walls 100 m high.
    let steepest = 0;
    for (let x = -400; x <= 400; x += 4) {
      for (let z = -520; z <= 100; z += 4) {
        steepest = Math.max(steepest, Math.hypot(groundHeight(x + 1.5, z) - groundHeight(x - 1.5, z), groundHeight(x, z + 1.5) - groundHeight(x, z - 1.5)) / 3);
      }
    }
    expect(steepest).toBeLessThan(3.1);
  });

  it('keeps the hilltop meadow beside and behind the swing, rising behind', () => {
    expect(Math.abs(groundHeight(0, FLAT_HALF_Z + 0.5))).toBeLessThan(0.01);
    expect(Math.abs(groundHeight(FLAT_HALF_X + 0.5, 0))).toBeLessThan(0.01);
    expect(Math.abs(groundHeight(12, 6))).toBeLessThan(1);
    expect(groundHeight(0, -1500)).toBeLessThan(-450);
    expect(groundHeight(0, 400)).toBeGreaterThan(30);
    expect(groundHeight(0, 1500)).toBeGreaterThan(groundHeight(0, 400));
  });

  it('has a valley floor far below in front', () => {
    const floor = groundHeight(0, -2600);
    expect(floor).toBeLessThan(VALLEY_FLOOR + 80);
    expect(floor).toBeGreaterThan(VALLEY_FLOOR - 80);
  });

  it('stacks ridge layers that each rise above the one before (seen from the seat)', () => {
    let previous = -90;
    // Only the layers in front of the snow massif: since it moved to 14-21 km,
    // the ones behind it are hidden straight ahead and show only to the sides.
    for (const ridge of RIDGES.filter((r) => r.d < PEAKS[0]!.d - 1000)) {
      // Highest point of this ridge's crest zone straight ahead.
      let best = -90;
      for (let d = ridge.d - 1500; d <= ridge.d + 1500; d += 50) best = Math.max(best, elevation(0, -d));
      expect(best).toBeGreaterThan(previous - 0.5);
      previous = Math.max(previous, best);
    }
  });

  it('raises the snow massif close at the head of the valley, looming but inside the frame', () => {
    const [main] = PEAKS;
    const r = Math.hypot(main!.x, main!.d);
    // Much closer than the old 28-36 km range, and the highest thing in view.
    expect(r).toBeGreaterThan(10000);
    expect(r).toBeLessThan(18000);
    const summit = elevation(main!.x, -main!.d);
    for (const p of PEAKS) expect(elevation(p.x, -p.d)).toBeLessThanOrEqual(summit + 0.01);
    // High (the old summit stood 11 degrees up) but under the top of the eyes view at rest (~19).
    expect(summit).toBeGreaterThan(15);
    expect(summit).toBeLessThan(18);
    // It stands at least 9 degrees clear of the forested ridges in front of it on the same bearing.
    let front = -90;
    for (let t = 0.05; t < 0.72; t += 0.005) front = Math.max(front, elevation(main!.x * t, -main!.d * t));
    expect(summit - front).toBeGreaterThan(9);
    // A range, not a lone cone: above 8 degrees across at least 30 degrees of azimuth.
    let wide = 0;
    for (let az = -45; az <= 45; az += 1) {
      let best = -90;
      for (let d = 12000; d <= 24000; d += 100) {
        const a = az / DEG;
        best = Math.max(best, elevation((d * Math.sin(a)) / Math.cos(a), -d));
      }
      if (best > 8) wide++;
    }
    expect(wide).toBeGreaterThan(30);
  });

  it('is deterministic', () => {
    expect(groundHeight(1234.5, -6789)).toBe(groundHeight(1234.5, -6789));
  });
});

describe('the valley', () => {
  it('has a river coming down a valley ahead and turning along the foot of our hill', () => {
    for (const d of [1800, 3000, 4500, 6000]) {
      const x = riverNorthX(d);
      const v = valleyAt(x, -d);
      expect(v.river).toBeLessThan(40);
      expect(v.gravel).toBeGreaterThan(30);
      // The bed lies level with the valley floor there, which climbs gently upstream.
      expect(Math.abs(groundHeight(x, -d) - v.floor)).toBeLessThan(25);
      expect(v.floor).toBeGreaterThanOrEqual(VALLEY_FLOOR);
      expect(v.floor).toBeLessThan(VALLEY_FLOOR + 120);
    }
    for (const x of [-2500, 800, 2500]) expect(valleyAt(x, -riverAhead(x)).river).toBeLessThan(40);
    // The two meet close under the swing: looking down on the forward swing shows the water.
    expect(CONFLUENCE_AHEAD).toBeLessThan(1500);
    expect(Math.abs(riverAhead(riverNorthX(CONFLUENCE_AHEAD)) - CONFLUENCE_AHEAD)).toBeLessThan(120);
  });

  it('is enclosed: steep walls both sides of the river ahead, some of the hills above eye level', () => {
    let left = -Infinity;
    let right = -Infinity;
    for (let d = 2500; d <= 5000; d += 250) {
      const river = riverNorthX(d);
      for (let x = 400; x <= 4000; x += 200) {
        left = Math.max(left, groundHeight(river - x, -d));
        right = Math.max(right, groundHeight(river + x, -d));
      }
      // 600 m from the water the wall has already climbed well over 200 m.
      expect(groundHeight(river - 900, -d) - valleyAt(river, -d).floor).toBeGreaterThan(200);
      expect(groundHeight(river + 900, -d) - valleyAt(river, -d).floor).toBeGreaterThan(200);
    }
    expect(left).toBeGreaterThan(100);
    expect(right).toBeGreaterThan(100);
  });

  it('is farmed on the level floor beside the gravel and on some gentle slopes, never in the river', () => {
    const x = riverNorthX(3000);
    const v = valleyAt(x, -3000);
    expect(settled(x, -3000, v.floor, 1)).toBe(0);
    expect(settled(x + v.flat * 0.85 + 10, -3000, v.floor, 1)).toBeGreaterThan(0);
    // Too steep to terrace.
    expect(settled(-2600, -3900, groundHeight(-2600, -3900), 0.5)).toBe(0);
  });
});

describe('terrain shadows', () => {
  it('lights the air above the hills and shades ground behind them', () => {
    expect(terrainLight(0, 6000, -3000)).toBe(1);
    expect(terrainLight(0, 0.5, 0)).toBe(1);
    let lit = 0;
    let dark = 0;
    let total = 0;
    for (let d = 1500; d <= 6000; d += 150) {
      for (let x = -4000; x <= 4000; x += 160) {
        const light = terrainLight(x, groundHeight(x, -d), -d);
        expect(light).toBeGreaterThanOrEqual(0);
        expect(light).toBeLessThanOrEqual(1);
        total++;
        if (light > 0.95) lit++;
        if (light < 0.05) dark++;
      }
    }
    // A low sun from the left: a good part of the valley in sun, a good part in long shadow.
    expect(lit / total).toBeGreaterThan(0.25);
    expect(dark / total).toBeGreaterThan(0.15);
  });
});

describe('canopy texture', () => {
  it('is deterministic, fills its range and tiles', () => {
    const size = 96;
    const data = buildCanopyData(size);
    expect(buildCanopyData(size)).toEqual(data);
    let high = 0;
    let gaps = 0;
    for (let i = 0; i < size * size; i++) {
      if (data[i * 4]! > 180) high++;
      if (data[i * 4 + 2]! < 40) gaps++;
    }
    expect(high).toBeGreaterThan(size * size * 0.1);
    expect(gaps).toBeGreaterThan(size * size * 0.03);
    // Opposite edges continue each other: neighbouring texels across the seam differ no more than
    // neighbours anywhere else.
    let seam = 0;
    let inside = 0;
    for (let y = 0; y < size; y++) {
      seam += Math.abs(data[(y * size + size - 1) * 4]! - data[y * size * 4]!);
      inside += Math.abs(data[(y * size + 40) * 4]! - data[(y * size + 41) * 4]!);
    }
    expect(seam).toBeLessThan(inside * 2 + size * 4);
  });
});

describe('helpers', () => {
  it('smax is at least the max and blends near ties', () => {
    expect(smax(1, 5, 2)).toBe(5);
    expect(smax(3, 3, 2)).toBeGreaterThan(3);
  });
  it('curvature drop is about 60-70 m at 30 km', () => {
    expect(curvatureDrop(30000)).toBeGreaterThan(55);
    expect(curvatureDrop(30000)).toBeLessThan(75);
  });
});
