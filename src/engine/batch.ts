import type { Point } from '../data/types';
import { Mat } from './mat';

export function pointsToBatch(points: Point[]): { x: Mat; y: Mat } {
  if (points.length === 0) {
    throw new Error('pointsToBatch needs at least one point');
  }
  const x = Mat.zeros(points.length, 2);
  const y = Mat.zeros(points.length, 2);
  for (let i = 0; i < points.length; i++) {
    x.set(i, 0, points[i].x);
    x.set(i, 1, points[i].y);
    y.set(i, points[i].label, 1);
  }
  return { x, y };
}
