import { describe, expect, it } from 'vitest';
import { byCost, jobCost } from '../src/app/jobs';
import type { JobName } from '../src/app/jobRunner';
import { FACE_IN_EYES, createFaceMaterial } from '../src/rider/materials';
import { BONE, bindFrames } from '../src/rider/skeleton';

describe('the head seen from its own eyes', () => {
  // The eye camera sits inside the head: the face's outer side, wherever it bulges back across a
  // ray from the eye, was drawn as shards in the sky (eyes-up, since the face of 2f90f0a).
  it('is cut away near the lens in the eyes view only, and still casts its shadow', () => {
    const material = createFaceMaterial(bindFrames().frames[BONE.head]!);
    expect(material.maskNode).not.toBeNull();
    // The shadow pass takes maskShadowNode first: the head's shadow must not be cut with it.
    expect(material.maskShadowNode).not.toBeNull();
    expect(material.maskShadowNode).not.toBe(material.maskNode);
    // Off until the rider says the camera is the eyes (rider/index.ts update).
    expect(FACE_IN_EYES.value).toBe(0);
  });
});

describe('build job order', () => {
  // What the load asks for at once (world/index.ts prefetchWorld, then rider/index.ts riderSurfaces).
  const asked: [JobName, unknown][] = [
    ['band', 2], ['hills', null], ['band', 0], ['ground', null], ['village', null], ['grass', null], ['band', 1], ['trees', null], ['band', 3],
    ...(['hands', 'head', 'top', 'trousers', 'feet', 'cap'] as const).map((name): [JobName, unknown] => ['part', { name, h: 0.002, mirror: false, smoothing: 2 }]),
    ['hairline', null], ['dupatta', null], ['noise', null],
  ];
  const order = asked
    .map(([name, arg], id) => ({ id, cost: jobCost(name, arg), label: name === 'part' ? (arg as { name: string }).name : `${name}${arg ?? ''}` }))
    .sort(byCost)
    .map((j) => j.label);

  it('hands out the longest first, so the rider is not left waiting on parts asked for last', () => {
    expect(order[0]).toBe('band2');
    // Started in the order asked for, the hands and head began only after seven world jobs.
    expect(order.indexOf('hands')).toBeLessThan(7);
    expect(order.indexOf('head')).toBeLessThan(7);
    expect(order.slice(-3)).toContain('cap');
    expect(order.indexOf('trees')).toBeGreaterThan(order.indexOf('feet'));
  });

  it('keeps the order asked for among equal costs, and knows every job', () => {
    const tie = [{ id: 2, cost: 750 }, { id: 1, cost: 750 }].sort(byCost);
    expect(tie.map((j) => j.id)).toEqual([1, 2]);
    for (const [name, arg] of asked) expect(jobCost(name, arg)).toBeGreaterThan(0);
  });
});
