/**
 * The swing: a pendulum about the crossbar whose mass distribution the rider changes.
 *
 * The only external forces on rope + plank + rider are gravity, drag and the support at the pivot,
 * so about the pivot:  dH/dt = gravity torque + drag torque + friction (+ push),
 * with  H = Σ m r² (θ' + α')  for point masses at distance r and body-frame angle α.
 * Leaning and kicking change α and r. theta > 0 means swung forward.
 *
 * Honest limit: on a rope this long, seated body motion alone adds only a few degrees (see the
 * tests). Most of the height comes from `push`, a tuned torque that is not physics.
 *
 * No three.js here. Fixed time step.
 */
import { NEUTRAL_LEAN, createMasses, createPose, massesFromPose, poseFromLean, type RiderPose } from './pose';

export const GRAVITY = 9.81;

export interface SwingConfig {
  /** Pivot to plank top, metres. */
  ropeLength: number;
  /** Air density × drag coefficient × frontal area, kg/m. */
  dragArea: number;
  /** Viscous rope-on-bamboo friction, N·m·s. */
  pivotDamping: number;
  /** Constant (dry) friction torque at the bar, N·m. */
  pivotFriction: number;
  /**
   * Extra torque along the direction of travel while pumping, N·m. 0 = pure body-motion physics.
   * Anything above 0 is tuning, not physics.
   */
  push: number;
  /** Pushing fades out toward this; the swing levels off a few degrees below it (about 81°). */
  maxAmplitude: number;
  /** Seconds the controller looks ahead to make up for how long the body takes to move. */
  leanLead: number;
  /** Natural frequency of the body's critically damped movement, rad/s. */
  leanRate: number;
}

export const DEFAULT_SWING: Readonly<SwingConfig> = {
  ropeLength: 6.5,
  dragArea: 0.55,
  pivotDamping: 14,
  pivotFriction: 6,
  push: 170,
  maxAmplitude: (86 * Math.PI) / 180,
  leanLead: 0.25,
  leanRate: 7,
};

export const STEP = 1 / 240;
export { NEUTRAL_LEAN };

export interface SwingState {
  time: number;
  theta: number;
  omega: number;
  alpha: number;
  lean: number;
  leanVelocity: number;
  /** Estimated peak angle from the current energy, radians. */
  amplitude: number;
  /** Rope tension per unit mass, m/s². Below zero the ropes would be slack. */
  tension: number;
  pumping: boolean;
}

export interface Swing {
  readonly config: Readonly<SwingConfig>;
  readonly state: Readonly<SwingState>;
  readonly pose: Readonly<RiderPose>;
  /** Advance by `dt` seconds (any size; it is split into fixed steps). */
  advance(dt: number, pumping: boolean, windForward?: number): void;
  /** Put the swing in an exact state (review shots and tests). */
  place(theta: number, omega: number, lean: number): void;
}

export function createSwing(overrides: Partial<SwingConfig> = {}): Swing {
  const config: SwingConfig = { ...DEFAULT_SWING, ...overrides };
  const L = config.ropeLength;
  const state: SwingState = {
    time: 0,
    theta: 0,
    omega: 0,
    alpha: 0,
    lean: NEUTRAL_LEAN,
    leanVelocity: 0,
    amplitude: 0,
    tension: GRAVITY,
    pumping: false,
  };
  const pose = createPose();
  const masses = createMasses();
  const radius = new Float64Array(masses.length);
  const angle = new Float64Array(masses.length);
  const mass = new Float64Array(masses.length);
  /** Angular momentum about the pivot. */
  let momentum = 0;
  let inertia = 0;
  let totalMass = 0;
  let comRadius = L;
  let accumulator = 0;
  let direction = -1;

  /** Reads the pose into polar coordinates; returns Σ m r² Δα since the previous call. */
  function readBody(): number {
    poseFromLean(state.lean, pose);
    massesFromPose(pose, masses);
    let carried = 0;
    let moment = 0;
    inertia = 0;
    totalMass = 0;
    for (let i = 0; i < masses.length; i++) {
      const m = masses[i]!;
      const forward = -m.z;
      const down = L - m.y;
      const r = Math.hypot(forward, down);
      const a = Math.atan2(forward, down);
      carried += m.mass * r * r * (a - angle[i]!);
      radius[i] = r;
      angle[i] = a;
      mass[i] = m.mass;
      inertia += m.mass * r * r;
      moment += m.mass * r;
      totalMass += m.mass;
    }
    comRadius = moment / totalMass;
    return carried;
  }

  function gravityTorque(): number {
    let torque = 0;
    for (let i = 0; i < radius.length; i++) {
      torque -= GRAVITY * mass[i]! * radius[i]! * Math.sin(state.theta + angle[i]!);
    }
    return torque;
  }

  function updateDerived(): void {
    const cos = Math.cos(state.theta) - (comRadius * state.omega * state.omega) / (2 * GRAVITY);
    state.amplitude = Math.acos(Math.min(Math.max(cos, -1), 1));
    state.tension = GRAVITY * Math.cos(state.theta) + comRadius * state.omega * state.omega;
  }

  /** 1 well below the height limit, fading to 0 at it. */
  function room(): number {
    return Math.min(Math.max((config.maxAmplitude - state.amplitude) / 0.12, 0), 1);
  }

  function targetLean(): number {
    if (!state.pumping) return NEUTRAL_LEAN;
    const ahead = state.omega + state.alpha * config.leanLead;
    if (ahead > 0.01) direction = 1;
    else if (ahead < -0.01) direction = -1;
    // Lie back with legs out while going forward; sit up and tuck while going back.
    const full = direction > 0 ? 1 : 0;
    return NEUTRAL_LEAN + (full - NEUTRAL_LEAN) * (0.4 + 0.6 * room());
  }

  function step(windForward: number): void {
    const dt = STEP;
    const k = config.leanRate;
    state.leanVelocity += (k * k * (targetLean() - state.lean) - 2 * k * state.leanVelocity) * dt;
    state.lean = Math.min(Math.max(state.lean + state.leanVelocity * dt, 0), 1);
    const carried = readBody();

    // Quadratic air drag against the wind the rider actually feels.
    const air = windForward * Math.cos(state.theta) - comRadius * state.omega;
    let torque = gravityTorque() + 0.5 * config.dragArea * air * Math.abs(air) * comRadius;
    torque -= config.pivotDamping * state.omega;
    torque -= config.pivotFriction * Math.tanh(state.omega / 0.02);
    if (state.pumping) torque += config.push * Math.tanh(state.omega / 0.1) * room();

    momentum += torque * dt;
    const previous = state.omega;
    // θ' = (H - Σ m r² α') / I, with the α' term applied as the exact change in α this step.
    const delta = (momentum * dt - carried) / inertia;
    state.theta += delta;
    state.omega = delta / dt;
    state.alpha = (state.omega - previous) / dt;
    state.time += dt;
    updateDerived();
  }

  function place(theta: number, omega: number, lean: number): void {
    state.theta = theta;
    state.omega = omega;
    state.alpha = (-GRAVITY / L) * Math.sin(theta);
    state.lean = lean;
    state.leanVelocity = 0;
    readBody();
    momentum = inertia * omega;
    accumulator = 0;
    direction = omega > 0 ? 1 : -1;
    updateDerived();
  }

  place(0, 0, NEUTRAL_LEAN);

  return {
    config,
    state,
    pose,
    advance(dt, pumping, windForward = 0) {
      state.pumping = pumping;
      accumulator += dt;
      while (accumulator >= STEP - 1e-12) {
        step(windForward);
        accumulator -= STEP;
      }
    },
    place,
  };
}
