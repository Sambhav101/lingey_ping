import { describe, expect, it } from 'vitest';
import { HOUSE_STRIDE, MAP, TREE_STRIDE, buildHills, planHills } from '../src/world/hills';
import { BANDS, buildBandGeometry } from '../src/world/land';
import { formOf, polarRelief, squareRelief } from '../src/world/landform';
import { NEAR_RADIUS } from '../src/world/near/layout';
import { buildVillage } from '../src/world/near/villageBuild';
import { curvatureDrop, groundHeight, ownGround, settled, valleyAt } from '../src/world/terrain';

describe('the lie of the land', () => {
  it('reads a rib as proud, a gully as hollow and a plain slope as neither, on a square grid', () => {
    const n = 64;
    const h = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) h[j * n + i] = 3 * j + 0.7 * i + 10 * Math.exp(-(((i - 20) / 2) ** 2)) - 10 * Math.exp(-(((i - 44) / 2) ** 2));
    const relief = squareRelief(h, n, n, 3);
    expect(relief[32 * n + 20]).toBeGreaterThan(4);
    expect(relief[32 * n + 44]).toBeLessThan(-4);
    expect(Math.abs(relief[32 * n + 32]!)).toBeLessThan(0.01);
  });

  it('agrees on a polar grid, with no false relief on a plain slope, in the middle or at the edges', () => {
    const rings = 60;
    const columns = 360;
    const arc = (2 * Math.PI) / columns;
    const radii = Float64Array.from({ length: rings }, (_, j) => 1000 * 2 ** (j / (rings - 1)));
    const h = new Float32Array(rings * columns);
    // A cone with one rib running out along column 90, about 40 m wide.
    for (let j = 0; j < rings; j++) for (let i = 0; i < columns; i++) h[j * columns + i] = -0.4 * radii[j]! + 12 * Math.exp(-((((i - 90) * radii[j]! * arc) / 40) ** 2));
    const relief = polarRelief(h, radii, columns, true, arc, 90);
    expect(relief[30 * columns + 90]).toBeGreaterThan(5);
    for (const j of [0, 1, 30, 58, 59]) expect(Math.abs(relief[j * columns + 270]!)).toBeLessThan(0.05);
  });

  it('is -1..1 over the two sizes together', () => {
    expect(formOf(100, 500)).toBe(1);
    expect(formOf(-100, -500)).toBe(-1);
    expect(formOf(0, 0)).toBe(0);
    expect(formOf(8, 0)).toBeCloseTo(0.25);
  });

  it('farms the spurs before the gullies', () => {
    let more = 0;
    for (let x = -4000; x <= 4000; x += 400) {
      for (let z = -5000; z <= -1500; z += 350) {
        const h = groundHeight(x, z);
        const v = valleyAt(x, z);
        const spur = settled(x, z, h, 0.9, v, 1);
        expect(spur).toBeGreaterThanOrEqual(settled(x, z, h, 0.9, v, -1));
        if (spur > settled(x, z, h, 0.9, v, -1)) more++;
      }
    }
    expect(more).toBeGreaterThan(10);
  });
});

describe('the hills across the valley', () => {
  const started = performance.now();
  const plan = planHills();
  const planned = performance.now() - started;
  const houses = plan.houses.length / HOUSE_STRIDE;
  const trees = plan.trees.length / TREE_STRIDE;
  const lengthOf = (points: number[]): number => {
    let sum = 0;
    for (let n = 2; n < points.length; n += 2) sum += Math.hypot(points[n]! - points[n - 2]!, points[n + 1]! - points[n - 1]!);
    return sum;
  };
  const tracks = plan.lines.filter((line) => line.kind === 'track');

  it('stands many houses on the ground of the hills, clear of the rivers and of our own hill (so the hills do not look empty)', () => {
    const kinds = ['track', 'road', 'path'].map((kind) => {
      const mine = plan.lines.filter((line) => line.kind === kind);
      return `${kind} ${mine.length} (${Math.round(mine.reduce((sum, line) => sum + lengthOf(line.points), 0))} m)`;
    });
    console.log(`hills: ${houses} houses, ${trees} trees, ${kinds.join(', ')}, planned in ${Math.round(planned)} ms`);
    expect(houses).toBeGreaterThan(900);
    expect(houses).toBeLessThan(2600);
    for (let n = 0; n < plan.houses.length; n += HOUSE_STRIDE) {
      const x = plan.houses[n]!;
      const z = plan.houses[n + 2]!;
      const r = Math.hypot(x, z);
      expect(Math.abs(plan.houses[n + 1]! - (groundHeight(x, z) - curvatureDrop(r)))).toBeLessThan(0.01);
      expect(ownGround(x, z)).toBeLessThan(0.1);
      const v = valleyAt(x, z);
      expect(v.river).toBeGreaterThan(v.gravel);
      expect(r).toBeGreaterThan(850);
      expect(r).toBeLessThan(7800);
    }
  });

  it('gathers most of them into hamlets, and stands some of the hamlets high on the hills', () => {
    let gathered = 0;
    let high = 0;
    for (let a = 0; a < plan.houses.length; a += HOUSE_STRIDE) {
      let near = 0;
      for (let b = 0; b < plan.houses.length && near < 3; b += HOUSE_STRIDE) {
        if (a !== b && Math.hypot(plan.houses[a]! - plan.houses[b]!, plan.houses[a + 2]! - plan.houses[b + 2]!) < 120) near++;
      }
      if (near >= 3) gathered++;
      if (plan.houses[a + 1]! > -350) high++;
    }
    expect(gathered).toBeGreaterThan(houses * 0.4);
    expect(high).toBeGreaterThan(houses * 0.15);
  });

  it('climbs to the larger hamlets by earth tracks at a steady grade, in zigzags', () => {
    expect(tracks.length).toBeGreaterThanOrEqual(8);
    expect(tracks.reduce((sum, line) => sum + lengthOf(line.points), 0)).toBeGreaterThan(15000);
    const grades: number[] = [];
    let hairpins = 0;
    for (const { points } of tracks) {
      for (let n = 2; n + 3 < points.length; n += 2) {
        const ax = points[n]! - points[n - 2]!;
        const az = points[n + 1]! - points[n - 1]!;
        const bx = points[n + 2]! - points[n]!;
        const bz = points[n + 3]! - points[n + 1]!;
        grades.push(Math.abs(groundHeight(points[n]!, points[n + 1]!) - groundHeight(points[n - 2]!, points[n - 1]!)) / Math.hypot(ax, az));
        if (ax * bx + az * bz < 0) hairpins++;
      }
    }
    grades.sort((a, b) => a - b);
    // A jeep track: about 1 in 8, never a staircase (the survey is 32 m: a step here and there is steeper).
    expect(grades[Math.floor(grades.length / 2)]).toBeLessThan(0.2);
    expect(grades[Math.floor(grades.length * 0.9)]).toBeLessThan(0.35);
    expect(hairpins).toBeGreaterThanOrEqual(tracks.length);
  });

  it('plants the seen edges of the hills with trees, each on the ground', () => {
    expect(trees).toBeGreaterThan(1000);
    expect(trees).toBeLessThan(9000);
    for (let n = 0; n < plan.trees.length; n += TREE_STRIDE * 7) {
      const x = plan.trees[n]!;
      const z = plan.trees[n + 2]!;
      expect(Math.abs(plan.trees[n + 1]! + 1.5 - (groundHeight(x, z) - curvatureDrop(Math.hypot(x, z))))).toBeLessThan(0.01);
      expect(plan.trees[n + 3]).toBeGreaterThan(2);
    }
  });

  it('draws the tracks, the yards and the paths into the map the land reads', () => {
    const { map } = buildHills(plan);
    expect(map.length).toBe(MAP.width * MAP.height * 4);
    const at = (x: number, z: number, channel: number): number => map[(Math.floor((z - MAP.z0) / MAP.texel) * MAP.width + Math.floor((x - MAP.x0) / MAP.texel)) * 4 + channel]!;
    const inside = (x: number, z: number): boolean => x > MAP.x0 + 80 && x < MAP.x0 + MAP.width * MAP.texel - 80 && z > MAP.z0 + 80 && z < MAP.z0 + MAP.height * MAP.texel - 80;
    for (const { points } of tracks) for (let n = 0; n < points.length; n += 2) expect(at(points[n]!, points[n + 1]!, 0)).toBeGreaterThan(215);
    let yards = 0;
    for (let n = 0; n < plan.houses.length; n += HOUSE_STRIDE) {
      if (!inside(plan.houses[n]!, plan.houses[n + 2]!)) continue;
      expect(at(plan.houses[n]!, plan.houses[n + 2]!, 1)).toBeGreaterThan(215);
      yards++;
    }
    expect(yards).toBeGreaterThan(houses * 0.7);
    // The map's rim is empty: beyond it the texture's edge is repeated for ever.
    for (let i = 0; i < MAP.width; i++) for (const j of [0, MAP.height - 1]) expect(map[(j * MAP.width + i) * 4]! + map[(j * MAP.width + i) * 4 + 1]! + map[(j * MAP.width + i) * 4 + 2]!).toBe(0);
  });

  it('is the same every time', () => {
    const again = planHills();
    expect(again.houses).toEqual(plan.houses);
    expect(again.trees).toEqual(plan.trees);
    expect(again.lines.length).toBe(plan.lines.length);
  });
});

describe('the land under what stands on it', () => {
  // (Snow-covered hills behind on the left. They were hamlets and tree lines
  // standing on land that was not built there: the pale sky showed under them.)
  it('is built wherever a hill house or tree stands, all round the swing', () => {
    const plan = planHills();
    const built = buildVillage().far;
    let floating = 0;
    let behind = 0;
    for (const [data, stride] of [[plan.houses, HOUSE_STRIDE], [plan.trees, TREE_STRIDE], [built, HOUSE_STRIDE]] as const) {
      for (let n = 0; n < data.length; n += stride) {
        const x = data[n]!;
        const z = data[n + 2]!;
        const r = Math.hypot(x, z);
        const turned = Math.abs(Math.atan2(x, -z));
        if (turned > (2 * Math.PI) / 3 && r > 2700) behind++;
        if (r > NEAR_RADIUS && !BANDS.some((b) => r >= b.inner && r <= b.outer && turned <= b.halfAngle + 1e-9)) floating++;
      }
    }
    // (There are some far behind, or this would prove nothing.)
    expect(behind).toBeGreaterThan(50);
    expect(floating).toBe(0);
  });
});

describe('ground the swing never sees', () => {
  it('is not drawn: the backs of the hills are dropped, but nothing the eye can reach from anywhere it rides', () => {
    const band = BANDS[1]!;
    const geometry = buildBandGeometry(band);
    const position = geometry.getAttribute('position');
    const index = geometry.getIndex()!;
    const drawn = new Uint8Array(position.count);
    for (let n = 0; n < index.count; n++) drawn[index.getX(n)] = 1;
    const whole = band.angular * band.radial * 6;
    console.log(`land-mid: ${Math.round((100 * index.count) / whole)}% of its triangles drawn`);
    expect(index.count).toBeLessThan(whole * 0.8);
    expect(index.count).toBeGreaterThan(whole * 0.25);
    // No dropped vertex is in plain sight from the seat at rest, the top of the swing either way, the camera behind, or off to one side.
    const eyes = [[0, 1.45, 0], [0, 7.2, -6.2], [0, 7.2, 6.2], [0, 9, 12], [3, 5, 0]] as const;
    let checked = 0;
    for (let v = 17; v < position.count; v += 421) {
      if (drawn[v]) continue;
      checked++;
      const x = position.getX(v);
      const y = position.getY(v);
      const z = position.getZ(v);
      for (const [ex, ey, ez] of eyes) {
        const dx = x - ex;
        const dz = z - ez;
        const reach = Math.hypot(dx, dz);
        let hidden = false;
        for (let d = 40; d < reach - 30 && !hidden; d += Math.max(8, d * 0.01)) {
          const px = ex + (dx * d) / reach;
          const pz = ez + (dz * d) / reach;
          hidden = groundHeight(px, pz) - curvatureDrop(Math.hypot(px, pz)) > ey + ((y - ey) * d) / reach;
        }
        expect(hidden).toBe(true);
      }
    }
    expect(checked).toBeGreaterThan(100);
  });
});
