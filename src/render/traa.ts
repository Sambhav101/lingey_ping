/**
 * Temporal anti-aliasing: three.js's TRAANode (examples/jsm/tsl/display/TRAANode.js, r187, MIT) with
 * the same shader maths and the same picture, for less work at 4K:
 * - three resolves into one target, then copies it into a history target and the scene's depth into
 *   a second one (two full-screen copies a frame). Here two targets take turns: one is read as
 *   history while the other is written, and the resolve writes the depth it saw beside its colour.
 * - The 3×3 depth search reads its nine depths with four textureGather calls on WebGPU (nine loads
 *   on WebGL 2, which has no gather), then weighs them in three's order, so ties go the same way.
 */
import * as THREE from 'three/webgpu';
import * as TSL from 'three/tsl';
import { clipAABB, computeHaltonOffsets, flickerReduction, sampleCurrentDepth, samplePreviousDepth } from 'three/addons/tsl/utils/TAAUtils.js';
import type { N } from './tsl';

// (The pipeline hooks, passTexture and outputStruct are missing from @types/three's declarations.)
const tsl = TSL as unknown as Record<string, N>;
const { Fn, If, context, convertToTexture, float, ivec2, max, mix, texture, uniform, uv, vec2, vec4 } = tsl;
const { OnAfterRenderPipeline, OnBeforeRenderPipeline, outputStruct, passTexture } = tsl;

/** History is dropped where the depth moved further than this (a disocclusion). */
const DEPTH_THRESHOLD = 0.0005;
/** A 3×3 neighbourhood spanning more depth than this is an edge, where history is kept. */
const EDGE_DEPTH_DIFF = 0.001;
/** History's weight falls to nothing as the motion reaches this many pixels a frame. */
const MAX_VELOCITY = 128;
/** The eight neighbours that bound the history's colour (three's order). */
const NEIGHBOURS = [[-1, -1], [-1, 1], [1, -1], [1, 1], [1, 0], [0, -1], [0, 1], [-1, 0]] as const;

const quad = new (THREE.QuadMesh as unknown as new () => N)();
const size = new THREE.Vector2();
const jitter: readonly (readonly number[])[] = computeHaltonOffsets(32);

/**
 * The 3×3 neighbours' depths come from four gathers, one at each corner of this pixel's texel (as
 * offsets from it). WGSL's textureGather returns the 2×2 texels round a corner in this order, as
 * offsets from the corner: (umin, vmax), (umax, vmax), (umax, vmin), (umin, vmin).
 */
export const CORNERS = [[0, 0], [1, 0], [0, 1], [1, 1]] as const;
export const GATHER_ORDER = [[-1, 0], [0, 0], [0, -1], [-1, -1]] as const;

/** Which gather and component holds the neighbour at offset (x, y), each -1..1. */
export function gatherSource(x: number, y: number): [number, number] {
  if (Math.abs(x) > 1 || Math.abs(y) > 1) throw new RangeError(`(${x}, ${y}) is outside the 3×3`);
  const cx = x > 0 ? 1 : 0;
  const cy = y > 0 ? 1 : 0;
  return [cx + 2 * cy, GATHER_ORDER.findIndex(([ox, oy]) => ox === x - cx && oy === y - cy)];
}

/**
 * three's sampleCurrentDepth (TAAUtils.js) from gathers: the nearest and farthest depth of the 3×3
 * and where the nearest is, visiting x then y from -1 to 1 and keeping the first of equals.
 */
const gatheredCurrentDepth = (depthNode: N, texel: N, reversed: boolean): { closestDepth: N; closestPositionTexel: N; farthestDepth: N } => {
  const base = texel.floor();
  const sizeF = vec2(depthNode.size());
  const gathered = CORNERS.map(([cx, cy]) => depthNode.sample(base.add(vec2(cx, cy)).div(sizeF)).gather().toVar());
  const closestDepth = float(2).toVar();
  const closestPositionTexel = vec2(0).toVar();
  const farthestDepth = float(-1).toVar();
  for (let x = -1; x <= 1; ++x) {
    for (let y = -1; y <= 1; ++y) {
      const [g, c] = gatherSource(x, y);
      const raw = gathered[g]!.element(c);
      const depth = (reversed ? raw.oneMinus() : raw).toVar();
      If(depth.lessThan(closestDepth), () => {
        closestDepth.assign(depth);
        closestPositionTexel.assign(texel.add(vec2(x, y)));
      });
      If(depth.greaterThan(farthestDepth), () => {
        farthestDepth.assign(depth);
      });
    }
  }
  return { closestDepth, closestPositionTexel, farthestDepth };
};

/** three's sampleCurrentDepth result in the same shape as gatheredCurrentDepth's. */
const nearestFields = (struct: N): { closestDepth: N; closestPositionTexel: N; farthestDepth: N } => ({
  closestDepth: struct.get('closestDepth'),
  closestPositionTexel: struct.get('closestPositionTexel'),
  farthestDepth: struct.get('farthestDepth'),
});

/** One of the two targets that take turns: the resolved colour, and the raw depth it was made from. */
function createTarget(): THREE.RenderTarget {
  const target = new THREE.RenderTarget(1, 1, { depthBuffer: false, type: THREE.HalfFloatType, count: 2 });
  const [color, depth] = target.textures as [THREE.Texture, THREE.Texture];
  color.name = 'TRAA.color';
  depth.name = 'TRAA.depth';
  depth.format = THREE.RedFormat;
  depth.type = THREE.FloatType;
  depth.minFilter = THREE.NearestFilter;
  depth.magFilter = THREE.NearestFilter;
  return target;
}

// (three walks a node's own properties for child nodes and skips those named with a leading underscore.)
class TemporalResolveNode extends (THREE.Node as unknown as new (type: string) => N) {
  /** The last frame's result, read as history; and the target this frame is written to. */
  private read = createTarget();
  private write = createTarget();
  private jitterIndex = 0;
  private readonly material = new THREE.NodeMaterial();
  private readonly _historyColor: N;
  private readonly _historyDepth: N;
  private readonly _output: N;
  private _velocity: N = null;
  private _state: N = undefined;
  private readonly _unjittered = new THREE.Matrix4();
  private readonly _nearFar = uniform(new THREE.Vector2());
  private readonly _world = uniform(new THREE.Matrix4());
  private readonly _worldInverse = uniform(new THREE.Matrix4());
  private readonly _projectionInverse = uniform(new THREE.Matrix4());
  private readonly _previousWorld = uniform(new THREE.Matrix4());
  private readonly _previousProjectionInverse = uniform(new THREE.Matrix4());

  constructor(
    private readonly beautyNode: N,
    private readonly depthNode: N,
    private readonly velocityNode: N,
    private readonly camera: THREE.PerspectiveCamera,
  ) {
    super('vec4');
    this.updateBeforeType = THREE.NodeUpdateType.FRAME;
    this.material.name = 'TRAA.resolve';
    // (Made here, once: their values are swapped every frame. At the first build the two targets'
    // textures must differ, or the shader would bind one uniform for both.)
    this._historyColor = texture(this.read.textures[0]);
    this._historyDepth = texture(this.read.textures[1]);
    this._output = passTexture(this, this.write.textures[0]);
  }

  static get type(): string {
    return 'TemporalResolveNode';
  }

  getTextureNode(): N {
    return this._output;
  }

  /** Shifts the camera by a part of a pixel for this frame; motion vectors keep the unshifted matrix. */
  private setViewOffset(width: number, height: number): void {
    this.camera.updateProjectionMatrix();
    this._unjittered.copy(this.camera.projectionMatrix);
    this._velocity.setProjectionMatrix(this._unjittered);
    const [x, y] = jitter[this.jitterIndex] as [number, number];
    this.camera.setViewOffset(width, height, x - 0.5, y - 0.5, width, height);
  }

  private clearViewOffset(): void {
    this.camera.clearViewOffset();
    this._velocity.setProjectionMatrix(null);
    this.jitterIndex = (this.jitterIndex + 1) % jitter.length;
  }

  updateBefore(frame: N): void {
    const renderer = frame.renderer as N;
    const camera = this.camera;
    this._previousWorld.value.copy(this._world.value);
    this._previousProjectionInverse.value.copy(this._projectionInverse.value);
    this._nearFar.value.set(camera.near, camera.far);
    this._world.value.copy(camera.matrixWorld);
    this._worldInverse.value.copy(camera.matrixWorldInverse);
    this._projectionInverse.value.copy(camera.projectionMatrixInverse);

    const beauty = (this.beautyNode.isRTTNode ? this.beautyNode.renderTarget : this.beautyNode.passNode.renderTarget).texture;
    const { width, height } = beauty as { width: number; height: number };
    const { read, write } = this;
    this._state = (THREE.RendererUtils as N).resetRendererState(renderer, this._state);
    if (read.width !== width || read.height !== height) {
      for (const target of [read, write]) {
        target.setSize(width, height);
        renderer.initRenderTarget(target);
      }
      // Fresh history is this frame's picture, not black (the picture would fade up from it), as three does.
      renderer.copyTextureToTexture(beauty, read.textures[0]);
    }
    this._historyColor.value = read.textures[0];
    this._historyDepth.value = read.textures[1];
    this._output.value = write.textures[0];
    renderer.setRenderTarget(write);
    quad.material = this.material;
    quad.name = 'TRAA';
    quad.render(renderer);
    renderer.setRenderTarget(null);
    [this.read, this.write] = [write, read];
    (THREE.RendererUtils as N).restoreRendererState(renderer, this._state);
  }

  setup(builder: N): N {
    this.depthNode.build(builder);
    this.velocityNode.build(builder);
    this.beautyNode.build(builder);
    const renderer = builder.renderer as N;
    if (builder.renderPipeline && !builder.context.renderPipelineState.viewOffsetOwner) {
      builder.context.renderPipelineState.viewOffsetOwner = this;
      OnBeforeRenderPipeline(() => {
        const buffer = renderer.getDrawingBufferSize(size) as THREE.Vector2;
        this.setViewOffset(buffer.width, buffer.height);
      });
      OnAfterRenderPipeline(() => this.clearViewOffset());
    }
    this._velocity = builder.context.velocity ?? tsl.velocity;
    // (Gathers have no WebGL 2 form; three's loop of loads there. A logarithmic depth is not gathered either.)
    const gathers = renderer.backend.isWebGPUBackend === true && !renderer.logarithmicDepthBuffer;

    // Variance clipping: https://developer.download.nvidia.com/gameworks/events/GDC2016/msalvi_temporal_supersampling.pdf
    const clipToNeighbours = Fn(([texel, current, history, gamma]: N[]) => {
      const first = current.toVar();
      const second = current.pow2().toVar();
      for (const [x, y] of NEIGHBOURS) {
        // (max() keeps a NaN from spreading.)
        const neighbour = this.beautyNode.offset(ivec2(x, y)).load(texel).max(0);
        first.addAssign(neighbour);
        second.addAssign(neighbour.pow2());
      }
      const count = float(NEIGHBOURS.length + 1);
      const mean = first.div(count);
      const spread = second.div(count).sub(mean.pow2()).max(0).sqrt().mul(gamma);
      const low = mean.sub(spread);
      const high = mean.add(spread);
      return clipAABB(mean.clamp(low, high), history, low, high);
    });

    // How far from a whole pixel the motion is, 0..1.
    const subpixel = Fn(
      ([motion, textureSize]: N[]) => {
        const phase = motion.mul(textureSize).fract().abs();
        const weight = max(phase, phase.oneMinus());
        return weight.x.mul(weight.y).oneMinus().div(0.75);
      },
      { motion: 'vec2', textureSize: 'ivec2', return: 'float' },
    );

    const resolve = Fn(() => {
      const at = uv();
      const textureSize = this.beautyNode.size(); // (All the buffers are one size.)
      const texel = at.mul(textureSize);
      const { closestDepth, closestPositionTexel, farthestDepth } = gathers
        ? gatheredCurrentDepth(this.depthNode, texel, renderer.reversedDepthBuffer)
        : nearestFields(sampleCurrentDepth(this.depthNode, texel, this._nearFar));
      const motion = this.velocityNode.load(closestPositionTexel).xy.mul(vec2(0.5, -0.5));
      const historyAt = at.sub(motion);
      const previousDepth = samplePreviousDepth(this._historyDepth, historyAt, this._previousProjectionInverse, this._previousWorld, this._worldInverse, this._nearFar, this.camera);

      const inView = historyAt.greaterThanEqual(0).all().and(historyAt.lessThanEqual(1).all());
      const onEdge = farthestDepth.sub(closestDepth).greaterThan(EDGE_DEPTH_DIFF);
      const uncovered = closestDepth.sub(previousDepth).greaterThan(DEPTH_THRESHOLD);
      const usable = inView.and(onEdge.or(uncovered.not()));

      const current = this.beautyNode.sample(at);
      const history = this._historyColor.sample(historyAt);
      // More of the current frame under motion, and where the motion is a fraction of a pixel.
      const speed = at.sub(historyAt).mul(textureSize).length().div(MAX_VELOCITY).saturate();
      const weight = float(0.05).toVar();
      weight.addAssign(subpixel(motion, textureSize).mul(0.25));
      weight.assign(usable.select(weight.add(speed).saturate(), 1));
      const gamma = mix(0.5, 1, speed.oneMinus().pow2());
      return flickerReduction(current, clipToNeighbours(texel, current, history, gamma), weight);
    });

    this.material.contextNode = context(builder.getSharedContext());
    // (As three's colorNode path gave it: no negative colour, alpha 1; beside it this pixel's raw depth.)
    this.material.fragmentNode = outputStruct(vec4(resolve().rgb.max(0), 1), this.depthNode.load(uv().mul(this.beautyNode.size())).r);
    return this._output;
  }

  dispose(): void {
    (super.dispose as () => void)();
    this.read.dispose();
    this.write.dispose();
    this.material.dispose();
  }
}

/** The anti-aliased picture of `color`, as a texture node; same arguments as three's `traa`. */
export const traa = (color: N, depth: N, velocity: N, camera: THREE.PerspectiveCamera): N => new TemporalResolveNode(convertToTexture(color), depth, velocity, camera);
