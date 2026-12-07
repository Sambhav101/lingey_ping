import type * as THREE from 'three/webgpu';
import type { Look } from '../app/cameraPose';
import type { Breeze } from '../sim/breeze';
import type { RiderPose } from '../sim/pose';
import type { SwingState } from '../sim/swing';

export type ViewName = 'eyes' | 'behind';

/** Everything a part may read on a frame. Parts never write to it. */
export interface Frame {
  /** Where the viewer has turned, relative to the automatic gaze. */
  look: Readonly<Look>;
  /** Seconds of simulation time. */
  time: number;
  dt: number;
  swing: Readonly<SwingState>;
  pose: Readonly<RiderPose>;
  breeze: Readonly<Breeze>;
  view: ViewName;
  camera: THREE.PerspectiveCamera;
}

/** The scene graph the moving things hang from. */
export interface Rig {
  scene: THREE.Scene;
  /** At the pivot on the crossbar; rotation.x = swing angle (plus a little twist and sway). */
  swing: THREE.Group;
  /** The seat frame of src/sim/pose.ts; a child of `swing`. */
  seat: THREE.Group;
}

export interface BuildContext {
  renderer: THREE.WebGPURenderer;
  rig: Rig;
  camera: THREE.PerspectiveCamera;
  /** Fraction of full detail, 0..1. */
  detail: number;
}

export interface Part {
  update?(frame: Frame): void;
}

export interface Pipeline {
  render(): void;
}

export interface Soundscape {
  /** 'off' until started, then the audio context's state. */
  readonly state: string;
  /** Must be called from a user gesture. Safe to call again. */
  start(): void;
  update(frame: Frame): void;
  /** Silences or restores the whole mix (works before the sound has started); returns whether it is now muted. */
  toggleMute(): boolean;
}
