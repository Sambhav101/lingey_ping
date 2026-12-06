/** Hangs the swing group from the pivot and moves it, and the camera, from the simulation. */
import * as THREE from 'three/webgpu';
import { PIVOT_HEIGHT, ROPE_LENGTH } from '../core/layout';
import type { Frame, Rig } from '../core/types';
import { cameraPose, createCameraPose, fovForAspect } from './cameraPose';

export function createRig(scene: THREE.Scene): Rig {
  const swing = new THREE.Group();
  swing.name = 'swing';
  swing.position.set(0, PIVOT_HEIGHT, 0);
  swing.rotation.order = 'XYZ';
  const seat = new THREE.Group();
  seat.name = 'seat';
  seat.position.set(0, -ROPE_LENGTH, 0);
  swing.add(seat);
  scene.add(swing);
  return { scene, swing, seat };
}

export function createRigUpdater(rig: Rig, camera: THREE.PerspectiveCamera): (frame: Frame) => void {
  const placement = createCameraPose();
  const part = new THREE.Quaternion();
  const across = new THREE.Vector3(1, 0, 0);
  const up = new THREE.Vector3(0, 1, 0);
  rig.seat.add(camera);
  return (frame) => {
    const { swing, time, view, pose, look } = frame;
    // A real rope swing never tracks a perfect plane: a little twist and side sway with speed.
    const live = Math.min(Math.abs(swing.omega), 1.5);
    rig.swing.rotation.set(
      swing.theta,
      0.012 * live * Math.sin(time * 1.9) + 0.006 * Math.sin(time * 0.53),
      0.004 * live * Math.sin(time * 1.31 + 1),
    );
    cameraPose(view, pose, swing, look, placement);
    camera.position.set(placement.x, placement.y, placement.z);
    camera.quaternion
      .setFromAxisAngle(across, placement.tilt)
      .multiply(part.setFromAxisAngle(up, placement.yaw))
      .multiply(part.setFromAxisAngle(across, placement.pitch));
    const fov = fovForAspect(placement.fov, camera.aspect);
    if (Math.abs(camera.fov - fov) > 0.01) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
  };
}
