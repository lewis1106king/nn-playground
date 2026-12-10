import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Mat } from '../engine/mat';
import { Network } from '../engine/network';
import { buildStory } from './story';

const banned = /[\u3040-\u30ff\u3400-\u9fff\u3000-\u303f]/;

describe('backprop story', () => {
  it('explains softmax cross-entropy in Korean and keeps the probability gap', () => {
    const net = new Network({
      inputSize: 2,
      hiddenSizes: [2],
      outputSize: 2,
      activation: 'tanh',
      loss: 'cross_entropy',
      l2: 0.01,
      seed: 3,
    });
    const trace = net.explain(Mat.fromRows([[0.2, -0.4]]), Mat.fromRows([[1, 0]]));
    const steps = buildStory(trace, 0.05);
    expect(steps.map((step) => step.phase)).toEqual(['data', 'forward', 'forward', 'loss', 'backward', 'backward']);
    const text = steps.map((step) => `${step.title}\n${step.body}`).join('\n');
    expect(text).toContain('소프트맥스');
    expect(text).toContain('교차 엔트로피');
    expect(text).not.toMatch(banned);
    const backward = steps.find((step) => step.id === 'backward-1');
    expect(backward?.body).toContain('예측 확률에서 정답을 뺀');
  });

  it('does not call mean squared error a softmax', () => {
    const net = new Network({
      inputSize: 2,
      hiddenSizes: [2],
      outputSize: 2,
      activation: 'relu',
      loss: 'mse',
      l2: 0,
      seed: 6,
    });
    const trace = net.explain(Mat.fromRows([[-0.3, 0.8]]), Mat.fromRows([[0, 1]]));
    const text = buildStory(trace, 0.05)
      .map((step) => step.body)
      .join('\n');
    expect(text).toContain('평균제곱오차');
    expect(text).not.toContain('소프트맥스');
    expect(text).not.toMatch(banned);
    for (const layer of trace.layers) {
      for (const value of [...layer.z, ...layer.a, ...layer.gradZ, ...layer.gradW.flat()]) {
        expect(Number.isFinite(value)).toBe(true);
      }
    }
  });
});

describe('copy', () => {
  it('keeps source and the readme free of Chinese and Japanese characters', () => {
    const roots = ['src', 'index.html', 'README.md', 'e2e'];
    const offenders: string[] = [];
    const walk = (path: string) => {
      let stats: ReturnType<typeof statSync>;
      try {
        stats = statSync(path);
      } catch {
        return;
      }
      if (stats.isDirectory()) {
        for (const entry of readdirSync(path)) walk(join(path, entry));
        return;
      }
      if (!/\.(ts|tsx|css|html|md)$/.test(path)) return;
      const text = readFileSync(path, 'utf8');
      if (banned.test(text)) offenders.push(path);
    };
    for (const root of roots) walk(root);
    expect(offenders).toEqual([]);
  });
});
