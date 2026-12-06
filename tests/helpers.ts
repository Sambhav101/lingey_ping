/** Shared test helpers (not a test file itself). */
import type { Vec3 } from '../src/sim/pose';

export const dist = (a: Vec3, b: Vec3): number => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
