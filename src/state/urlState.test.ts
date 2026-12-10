import { describe, expect, it } from 'vitest';
import { decodeState, encodeState, hydrate, type ShareState } from './urlState';

const base: ShareState = {
  dataset: 'circle',
  noise: 0.04,
  samples: 140,
  seed: 7,
  hidden: [6, 6],
  activation: 'relu',
  loss: 'cross_entropy',
  optimizer: 'adam',
  lr: 0.06,
  l2: 0,
  customPoints: [],
};

describe('url state', () => {
  it('round-trips a full configuration', () => {
    const state: ShareState = {
      ...base,
      dataset: 'custom',
      hidden: [8, 4],
      activation: 'tanh',
      loss: 'mse',
      optimizer: 'momentum',
      lr: 0.0125,
      l2: 0.01,
      customPoints: [
        { x: 0.25, y: -0.5, label: 1 },
        { x: -1, y: 1, label: 0 },
      ],
    };
    const restored = hydrate(base, encodeState(state));
    expect(restored.dataset).toBe('custom');
    expect(restored.hidden).toEqual([8, 4]);
    expect(restored.activation).toBe('tanh');
    expect(restored.loss).toBe('mse');
    expect(restored.optimizer).toBe('momentum');
    expect(restored.lr).toBeCloseTo(0.0125, 4);
    expect(restored.l2).toBeCloseTo(0.01, 4);
    expect(restored.customPoints).toEqual([
      { x: 0.25, y: -0.5, label: 1 },
      { x: -1, y: 1, label: 0 },
    ]);
  });

  it('drops invalid values back to the defaults', () => {
    const restored = hydrate(base, '?ds=nope&h=0,99,3&lr=abc&act=gelu&loss=no');
    expect(restored.dataset).toBe('circle');
    expect(restored.hidden).toEqual([3]);
    expect(restored.lr).toBe(base.lr);
    expect(restored.activation).toBe('relu');
    expect(restored.loss).toBe('cross_entropy');
  });

  it('treats an empty layer list as no hidden layers', () => {
    expect(decodeState('h=').hidden).toEqual([]);
  });

  it('leaves defaults alone when the query is empty', () => {
    expect(decodeState('')).toEqual({});
    expect(hydrate(base, '').lr).toBe(base.lr);
    expect(hydrate(base, '').samples).toBe(base.samples);
    expect(hydrate(base, '').seed).toBe(base.seed);
  });
});
