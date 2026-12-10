import { mulberry32, randn } from '../engine/rng';
import type { DatasetName, Point } from './types';

export interface DatasetSpec {
  id: DatasetName;
  label: string;
  hint: string;
}

export const DATASETS: DatasetSpec[] = [
  { id: 'circle', label: '원', hint: '안쪽과 바깥' },
  { id: 'xor', label: 'XOR', hint: '대각선이 같은 부류' },
  { id: 'spiral', label: '나선', hint: '얕은 망으로는 잘 안 갈립니다' },
  { id: 'gaussian', label: '가우시안', hint: '두 개의 덩어리' },
  { id: 'custom', label: '직접 그리기', hint: '칸을 눌러 점을 찍습니다' },
];

function clampUnit(value: number): number {
  return Math.max(-1, Math.min(1, value));
}

function finish(points: Point[]): Point[] {
  return points.map((point) => ({
    x: clampUnit(point.x),
    y: clampUnit(point.y),
    label: point.label,
  }));
}

export function generateDataset(
  name: Exclude<DatasetName, 'custom'>,
  count: number,
  noise: number,
  seed: number,
): Point[] {
  const n = Math.max(2, count - (count % 2));
  const rng = mulberry32(seed);
  const half = n / 2;
  if (name === 'circle') return finish(makeCircle(half, noise, rng));
  if (name === 'xor') return finish(makeClusters(half, noise, rng, xorCenters()));
  if (name === 'gaussian') return finish(makeGaussian(half, noise, rng));
  return finish(makeSpiral(half, noise, rng));
}

function makeCircle(half: number, noise: number, rng: () => number): Point[] {
  const points: Point[] = [];
  for (let i = 0; i < half; i++) {
    const innerT = rng() * Math.PI * 2;
    const innerR = 0.32 * Math.sqrt(rng());
    points.push({
      x: innerR * Math.cos(innerT) + randn(rng) * noise,
      y: innerR * Math.sin(innerT) + randn(rng) * noise,
      label: 0,
    });
    const outerT = rng() * Math.PI * 2;
    const outerR = 0.62 + rng() * 0.28;
    points.push({
      x: outerR * Math.cos(outerT) + randn(rng) * noise,
      y: outerR * Math.sin(outerT) + randn(rng) * noise,
      label: 1,
    });
  }
  return points;
}

function xorCenters(): { x: number; y: number; label: 0 | 1 }[] {
  return [
    { x: -0.55, y: -0.55, label: 0 },
    { x: 0.55, y: 0.55, label: 0 },
    { x: -0.55, y: 0.55, label: 1 },
    { x: 0.55, y: -0.55, label: 1 },
  ];
}

function makeClusters(
  half: number,
  noise: number,
  rng: () => number,
  centers: { x: number; y: number; label: 0 | 1 }[],
): Point[] {
  const points: Point[] = [];
  const spread = 0.12 + noise;
  for (const center of centers) {
    const count = Math.ceil(half / 2);
    for (let i = 0; i < count; i++) {
      points.push({
        x: center.x + randn(rng) * spread,
        y: center.y + randn(rng) * spread,
        label: center.label,
      });
    }
  }
  return points.slice(0, half * 2);
}

function makeGaussian(half: number, noise: number, rng: () => number): Point[] {
  const points: Point[] = [];
  const spread = 0.18 + noise;
  for (let i = 0; i < half; i++) {
    points.push({ x: -0.45 + randn(rng) * spread, y: -0.45 + randn(rng) * spread, label: 0 });
    points.push({ x: 0.45 + randn(rng) * spread, y: 0.45 + randn(rng) * spread, label: 1 });
  }
  return points;
}

function makeSpiral(half: number, noise: number, rng: () => number): Point[] {
  const points: Point[] = [];
  for (let label = 0; label < 2; label++) {
    for (let i = 0; i < half; i++) {
      const t = (i / half) * 3.1 * Math.PI + label * Math.PI;
      const radius = 0.08 + (i / half) * 0.82;
      points.push({
        x: radius * Math.cos(t) + randn(rng) * noise,
        y: radius * Math.sin(t) + randn(rng) * noise,
        label: label as 0 | 1,
      });
    }
  }
  return points;
}

export function nearestPoint(points: Point[], x: number, y: number, maxDistance = 0.08): number {
  let best = -1;
  let bestDistance = maxDistance * maxDistance;
  for (let i = 0; i < points.length; i++) {
    const dx = points[i].x - x;
    const dy = points[i].y - y;
    const distance = dx * dx + dy * dy;
    if (distance <= bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best;
}

export function resolvePoints(config: {
  dataset: DatasetName;
  samples: number;
  noise: number;
  seed: number;
  customPoints: Point[];
}): Point[] {
  if (config.dataset === 'custom') return config.customPoints;
  return generateDataset(config.dataset, config.samples, config.noise, config.seed);
}
