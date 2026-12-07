/**
 * Post pipeline: scene pass with motion vectors -> temporal anti-aliasing (TRAA) -> a little
 * bloom -> exposure, AgX tone mapping and sRGB -> a photographic grade (contrast, saturation,
 * warm highlights over cool shadows, a faint vignette) with dither against banding in the sky.
 */
import * as THREE from 'three/webgpu';
import { Fn, dot, float, interleavedGradientNoise, mix, mrt, output, pass, renderOutput, screenCoordinate, screenUV, smoothstep, vec2, vec3, vec4, velocity } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import type { BuildContext, Pipeline } from '../core/types';
import type { N } from './tsl';

export const EXPOSURE = 0.8;
/** The grade: S-curve strength, saturation and vignette depth at the corners. */
const CONTRAST = 0.42;
const SATURATION = 1.15;
const VIGNETTE = 0.2;

/** Display-referred grade on the tone-mapped, sRGB-encoded image. */
const grade = Fn(([encoded]: [N]) => {
  const c = encoded.rgb.clamp(0, 1).toVar();
  const luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c.assign(mix(vec3(luma), c, SATURATION).clamp(0, 1));
  c.assign(mix(c, smoothstep(0, 1, c), CONTRAST));
  // Split tone: sun-warm highlights, sky-cool shadows.
  c.mulAssign(mix(vec3(0.97, 1.0, 1.05), vec3(1.035, 1.0, 0.955), smoothstep(0.15, 0.8, luma)));
  const fromCentre = screenUV.sub(0.5).mul(vec2(1, 0.8)).length();
  c.mulAssign(float(1).sub(smoothstep(0.25, 0.75, fromCentre).mul(VIGNETTE)));
  c.addAssign(interleavedGradientNoise(screenCoordinate.xy).sub(0.5).div(255));
  return vec4(c, 1);
});

export function createPipeline({ renderer, rig, camera, detail }: BuildContext): Pipeline {
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = EXPOSURE;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scenePass = pass(rig.scene, camera);
  // A phone (reduced detail) draws the scene once and grades it: no motion-vector target, temporal
  // anti-aliasing or bloom, which cost it more than all the rest of the frame's passes.
  const lean = detail < 1;
  let picture: N;
  if (lean) {
    picture = scenePass.getTextureNode('output');
  } else {
    scenePass.setMRT(mrt({ output, velocity }));
    const color = scenePass.getTextureNode('output');
    const antialiased = traa(color, scenePass.getTextureNode('depth'), scenePass.getTextureNode('velocity'), camera);
    // Restrained: only things far brighter than sunlit snow (the sun disc, glints) bloom.
    const glow = bloom(antialiased, 0.12, 0.35, 2.2);
    // (A quarter of the picture's size, not half: it is faint and wide, and costs a quarter as much.)
    glow.setResolutionScale(0.25);
    picture = antialiased.add(glow);
  }

  const pipeline = new THREE.RenderPipeline(renderer);
  // Tone mapping and the colour space are applied here by hand, so the grade can follow them.
  pipeline.outputColorTransform = false;
  pipeline.outputNode = grade(renderOutput(picture, THREE.AgXToneMapping, THREE.SRGBColorSpace));
  return {
    render: () => pipeline.render(),
  };
}
