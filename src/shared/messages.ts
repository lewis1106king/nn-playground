import type { Point } from '../data/types';
import type { ExplainTrace, NetworkConfig, OptimizerName } from '../engine/types';

export interface LayerView {
  in: number;
  out: number;
  activation: string;
  weights: number[][];
  bias: number[];
}

export interface Snapshot {
  step: number;
  lastLoss: number;
  accuracy: number;
  recentLoss: number[];
  layers: LayerView[];
  gridSize: number;
  field: number[];
  neuronGridSize: number;
  neurons: number[][];
  layerSizes: number[];
}

export type WorkerIn =
  | {
      type: 'init';
      generation: number;
      config: NetworkConfig;
      optimizer: OptimizerName;
      lr: number;
      points: Point[];
    }
  | {
      type: 'setHyper';
      generation: number;
      l2: number;
      lr: number;
      optimizer: OptimizerName;
    }
  | { type: 'setPoints'; generation: number; points: Point[] }
  | { type: 'train'; generation: number; steps: number }
  | { type: 'explain'; generation: number; index: number };

export type WorkerOut =
  | { type: 'snapshot'; generation: number; snapshot: Snapshot }
  | { type: 'explain'; generation: number; trace: ExplainTrace }
  | { type: 'error'; generation: number; message: string };
