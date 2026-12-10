import type { Point } from '../data/types';
import { pointsToBatch } from './batch';
import { createOptimizer, Optimizer } from './optimizers';
import { Network } from './network';
import type { NetworkConfig, OptimizerName } from './types';

export interface Trainer {
  network: Network;
  optimizer: Optimizer;
  step: number;
  lastLoss: number;
  recentLoss: number[];
}

export function createTrainer(config: NetworkConfig, optimizer: OptimizerName): Trainer {
  const network = new Network(config);
  return {
    network,
    optimizer: createOptimizer(optimizer, network.layers),
    step: 0,
    lastLoss: 0,
    recentLoss: [],
  };
}

export function replaceOptimizer(trainer: Trainer, name: OptimizerName): void {
  trainer.optimizer = createOptimizer(name, trainer.network.layers);
}

export function lossOf(network: Network, points: Point[]): number {
  if (points.length === 0) return 0;
  const { x, y } = pointsToBatch(points);
  return network.computeLoss(x, y);
}

export function accuracyOf(network: Network, points: Point[]): number {
  if (points.length === 0) return 0;
  const { x } = pointsToBatch(points);
  const scores = network.classScores(network.forward(x).output);
  let correct = 0;
  for (let i = 0; i < points.length; i++) {
    const predicted = scores.at(i, 1) > scores.at(i, 0) ? 1 : 0;
    if (predicted === points[i].label) correct += 1;
  }
  return correct / points.length;
}

/** One step is a full-batch gradient update. */
export function trainSteps(trainer: Trainer, points: Point[], lr: number, steps: number): void {
  if (points.length === 0 || steps <= 0) return;
  const { x, y } = pointsToBatch(points);
  for (let s = 0; s < steps; s++) {
    const result = trainer.network.backward(x, y);
    trainer.optimizer.step(trainer.network.layers, result.layers, lr);
    trainer.step += 1;
    trainer.lastLoss = result.loss;
    trainer.recentLoss.push(result.loss);
    if (trainer.recentLoss.length > 240) trainer.recentLoss.shift();
  }
}
