/**
 * What the village's houses are made of, drawn per pixel from what houseBuild.ts gives each
 * surface: its kind (`color.w`, HK), its base colour, and `aSurf` (u along it and v up or down it
 * in metres, a seed for the house, sunlight left by the eaves). Rubble stone laid in rough courses
 * with mud joints; mud plaster painted by hand (a red ochre band with a wandering edge, a dark
 * skirt, white clay above) that is blotched, rain-streaked, splashed at the foot and fallen away
 * in places to the mud and the stones; corrugated sheets with laps, rust running down from them
 * and chalked paint; slates in ragged courses with lichen; thatch in shaggy layers; weathered,
 * carved or painted wood; maize, firewood, wicker, copper. Every pattern is in relief as well as
 * colour and fades to its own mean before it is a few pixels across, so nothing shimmers far off.
 */
import * as THREE from 'three/webgpu';
import { attribute, color, cos, faceDirection, float, floor, fract, fwidth, hash, min, mix, normalWorld, smoothstep, step, texture, vec2, vec3 } from 'three/tsl';
import { SUN_DIRECTION } from '../../core/sun';
import { SHADOW_TINT, bumpNormal } from '../land';
import type { N } from '../../render/tsl';
import { HK } from './houseBuild';

/** `noise` is the shared baked noise texture (four channels of tiling value noise). */
export function createHouseMaterial(noise: THREE.Texture): THREE.MeshPhysicalNodeMaterial {
  // (Little mirror-like reflection: with the stock amount every roof and wall in shade took the sky's blue as a sheen.)
  const material = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.9, metalness: 0, side: THREE.DoubleSide, specularIntensity: 0.25 });
  const paint = attribute('color', 'vec4');
  const surf = attribute('aSurf', 'vec4');
  const whole = paint.w.add(0.05);
  const kind = floor(whole);
  /** The variant: tenths of the kind (see HK). */
  const variant = fract(whole);
  const is = (k: number): N => kind.sub(k).abs().lessThan(0.5).toFloat();
  const u = surf.x;
  const v = surf.y;
  const seed = surf.z;
  const lit = surf.w;
  const uv = vec2(u, v);
  /** Metres across a pixel, the coarser way. */
  const px = fwidth(u).max(fwidth(v));
  /** 1 while a pattern `size` m across is six pixels wide and more, 0 under two: it fades to its mean in between. */
  const seen = (size: number): N => smoothstep(size * 0.5, size * 0.17, px);
  const house = floor(seed.mul(997));

  // The one noise texture at unrelated sizes (each house reads its own part of it).
  const off = vec2(seed.mul(37.13), seed.mul(91.7));
  const A = texture(noise, uv.mul(0.043).add(off));
  const B = texture(noise, uv.mul(0.19).add(off.yx));
  const C = texture(noise, uv.mul(0.83).add(off));
  const D = texture(noise, uv.mul(5.3));
  // Drawn out down the wall or the roof (rain streaks, rust runs, thatch stalks), and along a timber (grain).
  const run = texture(noise, vec2(u.mul(1.3), v.mul(0.07)).add(off));
  const stalk = texture(noise, vec2(u.mul(7.3), v.mul(0.45)).add(off));
  const grain = texture(noise, vec2(u.mul(0.37), v.mul(9.5)).add(off));

  // Stone: rubble in rough courses that rise and dip, each stone its own size, grey and cast, proud of its mud joint.
  const stoneFace = (base: N): { color: N; relief: N } => {
    const course = v.div(0.19).add(C.r.sub(0.5).mul(0.5)).add(64);
    const row = floor(course);
    const fv = fract(course);
    const length = hash(row.add(11)).mul(0.5).add(0.75);
    const laid = u.div(0.34).mul(length).add(hash(row.add(3)).mul(9)).add(C.g.sub(0.5).mul(0.5)).add(256);
    const id = floor(laid).add(row.mul(57)).add(house);
    const fu = fract(laid);
    const joint = min(min(fu, fu.oneMinus()).mul(0.34), min(fv, fv.oneMinus()).mul(0.19));
    const width = hash(id.add(1)).mul(0.007).add(0.005);
    const face = smoothstep(width, width.add(0.012).add(px.mul(0.6)), joint);
    const tone = hash(id).mul(0.44).add(0.78);
    const cast = mix(vec3(0.95, 0.98, 1.05), vec3(1.12, 1.0, 0.84), hash(id.add(23)));
    const rock = base.mul(tone).mul(cast).mul(D.g.mul(0.3).add(0.85)).mul(C.a.mul(0.2).add(0.9));
    const mortar = color(0x6b5a49).mul(D.r.mul(0.4).add(0.8));
    const show = seen(0.19);
    return { color: mix(base.mul(0.95), mix(mortar, rock, face), show), relief: face.mul(0.014).add(tone.sub(1).mul(0.012).mul(face)).mul(show) };
  };
  const stone = stoneFace(paint.rgb);
  const under = stoneFace(color(0x8a7f70));

  // Plaster: the painted bands first (their edges wander, as a hand lays them), then the weather.
  const ochre = mix(color(0x9a4a2c), color(0xb4613a), fract(seed.mul(7.13)));
  const blue = step(0.5, variant).mul(step(variant, 0.7));
  const skirtColor = mix(color(0x4f2a1c), color(0x3f6a9a), blue);
  const wave = B.r.sub(0.5).mul(0.12).add(C.g.sub(0.5).mul(0.035));
  const below = (top: N): N => smoothstep(top.add(wave).add(px).add(0.01), top.add(wave).sub(px).sub(0.01), v);
  const bandTop = mix(float(-9), mix(float(2.56), float(1.3), step(0.3, variant)), step(0.1, variant).mul(step(variant, 0.5)));
  const skirtTop = mix(float(-9), mix(float(0.66), float(0.78), blue), step(0.1, variant));
  const painted = mix(mix(paint.rgb, ochre, below(bandTop)), skirtColor, below(skirtTop).mul(0.9));
  // The coat is smeared on by hand in overlapping sweeps (a faint wash of arcs) and dries unevenly.
  const smear = cos(B.g.mul(31).add(C.r.mul(4))).mul(0.035).mul(seen(0.3));
  const blotch = A.r.mul(0.16).add(B.g.mul(0.1)).add(0.87).add(smear);
  const streak = smoothstep(0.55, 0.85, run.b).mul(0.07);
  // Where the wash and the plaster have come away. Most houses were plastered afresh for the festival
  // and are whole; on the rest it has gone in a few broad, ragged patches, mostly in the bottom metre
  // where the rain splashes back. (Spots under a metre all over every wall read as a dappled hide.)
  const weathered = smoothstep(0.3, 0.95, fract(seed.mul(3.31)));
  const worn = A.b.mul(0.45).add(B.g.mul(0.35)).add(C.b.mul(0.2)).add(smoothstep(1.1, 0.2, v).mul(0.16)).add(weathered.mul(0.15));
  const patches = seen(0.6);
  const mudShows = smoothstep(0.84, 0.86, worn).mul(patches);
  const stoneShows = smoothstep(0.93, 0.95, worn).mul(patches);
  const mud = mix(color(0xa08260), color(0x86694e), C.r);
  const splash = smoothstep(0.85, 0.32, v.add(C.r.sub(0.5).mul(0.3)));
  // Dust and smoke settle on the coat from the foot up, browner on the older houses.
  const grime = smoothstep(1.8, 0.0, v.add(B.r.sub(0.5).mul(0.6))).mul(weathered.mul(0.14).add(0.06));
  const coat = painted.mul(blotch).mul(streak.oneMinus()).mul(D.r.mul(0.12).add(0.94)).mul(vec3(1).sub(vec3(0.3, 0.4, 0.52).mul(grime)));
  const dry = mix(mix(coat, mud, mudShows.mul(0.8)), under.color, stoneShows);
  const plaster = mix(dry, dry.mul(vec3(0.62, 0.55, 0.47)), splash.mul(weathered.mul(0.3).add(0.3)));
  // (Broad and shallow: the noise is value noise, and its finest octave in relief showed its own grid as a weave.)
  const plasterRelief = B.r.mul(0.012).add(C.r.mul(0.003)).add(smear.mul(0.06)).sub(mudShows.mul(0.004)).add(stoneShows.mul(under.relief.sub(0.012)));

  // Corrugated sheet: ribs down the slope, sheets lapped side by side and end on end, zinc dulled or
  // paint chalked in blotches, rust at the laps and running down from them.
  const sheet = floor(u.div(0.76)).add(64);
  const ribs = seen(0.076);
  const rib = cos(u.mul((Math.PI * 2) / 0.076)).mul(0.5).add(0.5);
  const beside = fract(u.div(0.76));
  const sideLap = smoothstep(0.03, 0.0, beside.min(beside.oneMinus())).mul(seen(0.25));
  const endLap = smoothstep(0.05, 0.0, fract(v.div(2.4).add(hash(sheet.add(house)).mul(0.6))));
  const rusting = B.r.mul(0.5).add(C.g.mul(0.3)).add(run.a.mul(0.4)).add(endLap.mul(0.12)).add(fract(seed.mul(3.7)).sub(0.5).mul(0.3));
  const rust = smoothstep(0.66, 0.9, rusting);
  const sheetColor = mix(paint.rgb.mul(hash(sheet.add(house).add(7)).mul(0.22).add(0.86)).mul(A.g.mul(0.25).add(0.88)), mix(color(0x7d4a2a), color(0x4a2c1d), D.r), rust.mul(0.9))
    .mul(mix(float(1), rib.mul(0.25).add(0.8), ribs))
    .mul(sideLap.mul(0.4).oneMinus());
  const metalRelief = rib.mul(0.008).mul(ribs);

  // Slate, as the hills roof with it: split stone slabs a hand thick and two spans wide, in courses,
  // each its own width, cast and length (ragged butts), the shadow of each course on the one
  // below, lichen in pale crusts.
  const slateCourse = v.div(0.26).add(C.r.sub(0.5).mul(0.25)).add(64);
  const slateRow = floor(slateCourse);
  const slateLaid = u.div(0.42).mul(hash(slateRow.add(5)).mul(0.5).add(0.75)).add(hash(slateRow).mul(7)).add(slateRow.mul(0.5)).add(256);
  const slateId = floor(slateLaid).add(slateRow.mul(131)).add(house);
  const slateU = fract(slateLaid);
  const slateV = fract(slateCourse.add(hash(slateId.add(7)).sub(0.5).mul(0.22)));
  const slateSeen = seen(0.26);
  const slateTone = hash(slateId).mul(0.36).add(0.8);
  const slateCast = mix(vec3(0.97, 0.99, 1.03), vec3(1.1, 1.0, 0.88), hash(slateId.add(41)).pow(2));
  const laidSlate = paint.rgb
    .mul(slateTone)
    .mul(slateCast)
    .mul(smoothstep(0.0, 0.16, slateV).mul(0.5).add(0.5))
    .mul(smoothstep(0.0, 0.05, slateU.min(slateU.oneMinus())).mul(0.45).add(0.55))
    .mul(D.b.mul(0.2).add(0.9));
  const lichen = smoothstep(0.64, 0.78, B.g.mul(0.5).add(C.b.mul(0.5))).mul(0.28);
  const slate = mix(mix(paint.rgb.mul(0.86), laidSlate, slateSeen), color(0x9d9f8c), lichen);
  // (Each course's butt is let down over at least a pixel and a half: a step in a height whose slope
  // is taken per 2x2 pixels lit up as rows of bright dots along the courses.)
  const saw = (f: N, size: number): N => f.mul(smoothstep(1, float(1).sub(px.div(size).mul(1.5).max(0.04)), f));
  const slateRelief = saw(slateV, 0.26).mul(0.02).add(slateTone.mul(0.004)).mul(slateSeen);

  // Thatch: stalks lying down the slope in shaggy layers, greyed by the weather, dark where it rots.
  const layer = fract(v.div(0.42).add(C.r.sub(0.5).mul(0.7)));
  const layers = seen(0.42);
  const aged = smoothstep(0.35, 0.75, A.r.mul(0.7).add(B.g.mul(0.3)));
  const thatch = mix(mix(paint.rgb, color(0x6e6a5e), aged.mul(0.7)), color(0x3b3a26), smoothstep(0.7, 0.85, B.a).mul(0.5))
    .mul(stalk.r.mul(0.5).add(0.72))
    .mul(D.a.mul(0.24).add(0.88))
    .mul(mix(float(1), smoothstep(0.0, 0.2, layer).mul(0.4).add(0.6), layers));
  const thatchRelief = stalk.r.mul(0.012).add(saw(layer, 0.42).mul(0.03).mul(layers));

  // Wood: grain along the piece, silvered where the weather reaches it, split by drying; frames
  // and capitals carved in a row of notches; painted trim chalked and peeling to the wood.
  const carved = step(0.1, variant).mul(step(variant, 0.3));
  const isPainted = step(0.3, variant);
  const notch = fract(u.div(0.055));
  const groove = smoothstep(0.0, 0.2, notch).mul(smoothstep(1.0, 0.8, notch));
  const carving = carved.mul(seen(0.055)).mul(0.8);
  const bare = paint.rgb.mul(grain.r.mul(0.55).add(0.7)).mul(grain.a.mul(0.2).add(0.9));
  const silvered = mix(bare, color(0x8b867b).mul(grain.r.mul(0.5).add(0.7)), smoothstep(0.35, 0.8, B.b).mul(0.45));
  const peeled = smoothstep(0.58, 0.64, C.b.mul(0.6).add(grain.g.mul(0.4)));
  const timber = mix(silvered, mix(paint.rgb.mul(A.g.mul(0.25).add(0.88)), color(0x6f6252).mul(grain.r.mul(0.5).add(0.7)), peeled), isPainted)
    .mul(smoothstep(0.8, 0.9, grain.b).mul(0.4).oneMinus())
    .mul(mix(float(1), groove.mul(0.55).add(0.45), carving));
  const woodRelief = grain.r.mul(0.003).add(groove.mul(0.006).mul(carving));

  // Stones on a roof: mottled, lichen-spotted. A maize cob: its own gold, the papery husk it is tied by at the top.
  const rock = paint.rgb.mul(C.r.mul(0.3).add(D.r.mul(0.2)).add(0.76)).mul(mix(vec3(1), vec3(1.2, 1.18, 0.98), smoothstep(0.5, 0.7, D.g).mul(0.4)));
  const kernels = cos(u.mul((Math.PI * 2) / 0.0095)).mul(0.5).add(0.5).mul(cos(v.mul((Math.PI * 2) / 0.012)).mul(0.2).add(0.8));
  const maize = mix(paint.rgb.mul(D.r.mul(0.4).add(0.8)).mul(mix(float(1), kernels.mul(0.45).add(0.62), seen(0.0095))), color(0xd9c9a0), smoothstep(0.04, 0.0, u).mul(0.8));
  const logEnd = paint.rgb.mul(D.r.mul(0.4).add(0.78));
  const weave = fract(v.div(0.08));
  const wicker = paint.rgb.mul(D.g.mul(0.4).add(0.75)).mul(mix(float(1), smoothstep(0.0, 0.15, weave).mul(0.3).add(0.7), seen(0.08)));
  const copper = mix(paint.rgb.mul(C.r.mul(0.3).add(0.8)), color(0x4a6a5a), smoothstep(0.7, 0.85, D.b).mul(0.4));
  const dark = paint.rgb.mul(B.r.mul(0.8).add(0.6));
  // The veranda's floor: red clay smeared on by hand in arcs, worn paler where feet go.
  const earth = mix(paint.rgb.mul(B.r.mul(0.3).add(0.82)).mul(D.r.mul(0.16).add(0.92)).mul(cos(C.r.mul(40)).mul(0.04).add(0.96)), color(0xa98a68), smoothstep(0.55, 0.8, A.b.mul(0.5).add(B.a.mul(0.5))).mul(0.35));

  let albedo: N = paint.rgb.mul(C.r.mul(0.2).add(0.9));
  albedo = mix(albedo, plaster, is(HK.plaster));
  albedo = mix(albedo, stone.color, is(HK.stone));
  albedo = mix(albedo, sheetColor, is(HK.metal));
  albedo = mix(albedo, slate, is(HK.slate));
  albedo = mix(albedo, thatch, is(HK.thatch));
  albedo = mix(albedo, timber, is(HK.wood));
  albedo = mix(albedo, rock, is(HK.rock));
  albedo = mix(albedo, maize, is(HK.maize));
  albedo = mix(albedo, logEnd, is(HK.logEnd));
  albedo = mix(albedo, wicker, is(HK.wicker));
  albedo = mix(albedo, copper, is(HK.copper));
  albedo = mix(albedo, dark, is(HK.dark));
  albedo = mix(albedo, earth, is(HK.earth));
  // The underside of a roof, seen from under the eaves: battens and soot, not slates.
  const roofing = is(HK.metal).add(is(HK.slate)).add(is(HK.thatch)).min(1);
  albedo = mix(albedo, color(0x2b2119).mul(grain.r.mul(0.6).add(0.7)), faceDirection.lessThan(0).toFloat().mul(roofing));
  // Under the eaves and the veranda's roof the low sun does not reach. What is left is less of the
  // open sky's blue than out in a tree's shadow and more of the sunlit yard thrown back up.
  const sunlit = smoothstep(-0.05, 0.05, lit.add(C.r.sub(0.5).mul(0.07)));
  // A face turned from the sun and up to the sky is lit by the sky alone, and the sky light's
  // straight down is a deep blue: a grey slate roof in its own shade came out as cobalt (sRGB
  // 24, 43, 73). Warm it by what the pale horizon and the glow round the sun would have added.
  const sun = vec3(SUN_DIRECTION.x, SUN_DIRECTION.y, SUN_DIRECTION.z);
  const skyOnly = smoothstep(0.15, -0.05, normalWorld.dot(sun)).mul(normalWorld.y.max(0));
  const skyFill = mix(vec3(1), vec3(1.7, 1.15, 0.68), skyOnly);
  // A wall in shade faces the sunlit yard and the red clay of the veranda floor, which throw warm
  // light back at it: white plaster under the veranda's roof, lit by the sky alone, came out the
  // blue-grey of the sky and read as a slit through the house with a ridge (the band's edge) beyond.
  const upright = smoothstep(0.6, 0.2, normalWorld.y.abs());
  const bounce = mix(vec3(1), vec3(1.3, 1.07, 0.8), sunlit.oneMinus().mul(upright));
  // Where the walls and the plinth stand on the yard: darker in the corner the ground makes with
  // them (less sky reaches it), damp and splashed with mud. (v is height above the yard there.)
  const wallish = is(HK.plaster).add(is(HK.stone)).min(1).mul(upright);
  const foot = smoothstep(0.5, -0.05, v.add(C.g.sub(0.5).mul(0.25))).mul(smoothstep(-0.45, -0.15, v)).mul(wallish);
  const contact = mix(vec3(1), vec3(0.52, 0.47, 0.42), foot);
  material.colorNode = albedo.mul(skyFill).mul(bounce).mul(contact).mul(mix(mix(SHADOW_TINT, vec3(0.46, 0.4, 0.34), 0.45), vec3(1), sunlit));

  let relief: N = float(0);
  relief = relief.add(plasterRelief.mul(is(HK.plaster)));
  relief = relief.add(stone.relief.mul(is(HK.stone)));
  relief = relief.add(metalRelief.mul(is(HK.metal)));
  relief = relief.add(slateRelief.mul(is(HK.slate)));
  relief = relief.add(thatchRelief.mul(is(HK.thatch)));
  relief = relief.add(woodRelief.mul(is(HK.wood)));
  // Each kernel a rounded bead in its row (as colour alone the cobs read as printed paper).
  relief = relief.add(kernels.mul(0.0016).mul(seen(0.0095)).mul(is(HK.maize)));
  material.normalNode = bumpNormal(relief);

  const zinc = is(HK.metal).mul(step(variant, 0.1)).mul(rust.oneMinus());
  let rough: N = float(0.92);
  rough = mix(rough, mix(float(0.62), float(0.9), rust), is(HK.metal));
  rough = mix(rough, float(0.86), is(HK.slate));
  rough = mix(rough, float(0.82), is(HK.wood));
  rough = mix(rough, float(0.34), is(HK.copper));
  material.roughnessNode = rough;
  material.metalnessNode = zinc.mul(0.3).add(is(HK.copper).mul(0.85));
  // (The intensity scales the grazing reflection too: at 0.25 a split-stone roof seen edge-on, as
  // from the swing, mirrored the blue sky and read as cobalt paint. Slate and thatch get almost none.)
  const dull = is(HK.slate).add(is(HK.thatch)).min(1);
  material.specularIntensityNode = mix(mix(float(0.25), float(0.08), dull), float(1), zinc.add(is(HK.copper)).min(1));
  return material;
}
