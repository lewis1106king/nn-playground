import { pointsToBatch } from '../engine/batch';
import { evaluateGrid } from '../engine/predict';
import { accuracyOf, createTrainer, lossOf, replaceOptimizer, trainSteps, type Trainer } from '../engine/train';
import type { Point } from '../data/types';
import type { Snapshot, WorkerIn, WorkerOut } from '../shared/messages';

const FIELD_SIZE = 56;
const NEURON_SIZE = 28;

let generation = -1;
let trainer: Trainer | null = null;
let points: Point[] = [];
let learningRate = 0.06;

const ctx = self as unknown as {
  onmessage: ((event: MessageEvent<WorkerIn>) => void) | null;
  postMessage: (message: WorkerOut) => void;
};

function post(message: WorkerOut): void {
  ctx.postMessage(message);
}

function publish(): void {
  if (!trainer) return;
  const evaluated = evaluateGrid(trainer.network, FIELD_SIZE, NEURON_SIZE);
  const snapshot: Snapshot = {
    step: trainer.step,
    lastLoss: points.length ? lossOf(trainer.network, points) : 0,
    accuracy: accuracyOf(trainer.network, points),
    recentLoss: trainer.recentLoss.slice(),
    layers: trainer.network.layers.map((layer) => ({
      in: layer.inSize,
      out: layer.outSize,
      activation: layer.activation,
      weights: layer.W.toRows(),
      bias: layer.b.toRows()[0] ?? [],
    })),
    gridSize: evaluated.gridSize,
    field: Array.from(evaluated.field),
    neuronGridSize: NEURON_SIZE,
    neurons: evaluated.neurons.map((map) => Array.from(map)),
    layerSizes: evaluated.layerSizes,
  };
  post({ type: 'snapshot', generation, snapshot });
}

ctx.onmessage = (event: MessageEvent<WorkerIn>) => {
  const message = event.data;
  try {
    if (message.type === 'init') {
      generation = message.generation;
      trainer = createTrainer(message.config, message.optimizer);
      points = message.points;
      learningRate = message.lr;
      if (points.length) {
        const loss = lossOf(trainer.network, points);
        trainer.lastLoss = loss;
        trainer.recentLoss = [loss];
      }
      publish();
      return;
    }
    if (!trainer || message.generation !== generation) return;
    if (message.type === 'setHyper') {
      trainer.network.setL2(message.l2);
      learningRate = message.lr;
      if (trainer.optimizer.name !== message.optimizer) replaceOptimizer(trainer, message.optimizer);
      publish();
      return;
    }
    if (message.type === 'setPoints') {
      points = message.points;
      publish();
      return;
    }
    if (message.type === 'train') {
      trainSteps(trainer, points, learningRate, message.steps);
      publish();
      return;
    }
    if (message.type === 'explain') {
      if (points.length === 0) {
        post({ type: 'error', generation, message: '설명할 점이 없습니다.' });
        return;
      }
      const index = Math.min(points.length - 1, Math.max(0, message.index));
      const sample = points[index];
      const batch = pointsToBatch([sample]);
      post({ type: 'explain', generation, trace: trainer.network.explain(batch.x, batch.y) });
    }
  } catch {
    post({
      type: 'error',
      generation: message.generation,
      message: '계산을 마치지 못했습니다. 구조와 학습률을 확인해 주세요.',
    });
  }
};
