import { useEffect, useMemo, useRef } from 'react';
import type { ExplainTrace } from '../engine/types';
import type { EdgeMode, StoryPhase } from '../explain/story';
import type { Snapshot } from '../shared/messages';
import { neuronColor } from '../viz/color';

const NODE = 28;
const GAP = 6;
const COL = 84;
const PAD_X = 8;
const PAD_TOP = 6;
const PAD_BOTTOM = 22;

function coordinateMaps(grid: number): number[][] {
  const xValues: number[] = [];
  const yValues: number[] = [];
  for (let iy = 0; iy < grid; iy++) {
    const y = 1 - (iy / (grid - 1)) * 2;
    for (let ix = 0; ix < grid; ix++) {
      xValues.push(-1 + (ix / (grid - 1)) * 2);
      yValues.push(y);
    }
  }
  return [xValues, yValues];
}

function NeuronFace({ values, grid, dark }: { values: number[]; grid: number; dark: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx || values.length < grid * grid) return;
    canvas.width = grid;
    canvas.height = grid;
    let min = Infinity;
    let max = -Infinity;
    for (const value of values) {
      if (value < min) min = value;
      if (value > max) max = value;
    }
    const image = ctx.createImageData(grid, grid);
    for (let i = 0; i < grid * grid; i++) {
      const color = neuronColor(values[i] ?? 0, min, max, dark);
      const offset = i * 4;
      image.data[offset] = color.r;
      image.data[offset + 1] = color.g;
      image.data[offset + 2] = color.b;
      image.data[offset + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }, [values, grid, dark]);
  return <canvas ref={ref} className="h-full w-full" aria-hidden="true" />;
}

export function NetworkGraph({
  snapshot,
  dark,
  highlightLayer,
  phase,
  edgeMode,
  trace,
}: {
  snapshot: Snapshot | null;
  dark: boolean;
  highlightLayer: number | null;
  phase: StoryPhase | null;
  edgeMode: EdgeMode;
  trace: ExplainTrace | null;
}) {
  const model = useMemo(() => {
    if (!snapshot) return null;
    const grid = snapshot.neuronGridSize;
    const inputs = coordinateMaps(grid);
    const groups: number[][][] = [inputs];
    let cursor = 0;
    for (const size of snapshot.layerSizes) {
      groups.push(snapshot.neurons.slice(cursor, cursor + size));
      cursor += size;
    }
    const names = ['입력', ...snapshot.layerSizes.map((_, index) => (index === snapshot.layerSizes.length - 1 ? '출력' : `은닉 ${index + 1}`))];
    const counts = groups.map((group) => group.length);
    const maxCount = Math.max(...counts);
    const height = PAD_TOP + PAD_BOTTOM + maxCount * NODE + Math.max(0, maxCount - 1) * GAP;
    const width = PAD_X * 2 + Math.max(0, counts.length - 1) * COL + NODE;
    return { groups, names, counts, height, width, grid };
  }, [snapshot]);

  if (!snapshot || !model) {
    return <p className="text-[13px] text-muted">망을 준비하고 있습니다.</p>;
  }

  const nodeCenter = (column: number, index: number, count: number) => {
    const group = count * NODE + Math.max(0, count - 1) * GAP;
    const top = PAD_TOP + (model.height - PAD_TOP - PAD_BOTTOM - group) / 2;
    const y = top + index * (NODE + GAP) + NODE / 2;
    const x = PAD_X + column * COL + NODE / 2;
    return { x, y };
  };

  const edges: { x1: number; y1: number; x2: number; y2: number; weight: number; key: string }[] = [];
  for (let layer = 0; layer < snapshot.layers.length; layer++) {
    const source = edgeMode === 'grad' && trace ? trace.layers[layer]?.gradW : snapshot.layers[layer]?.weights;
    if (!source) continue;
    const inCount = model.counts[layer] ?? 0;
    const outCount = model.counts[layer + 1] ?? 0;
    for (let i = 0; i < inCount; i++) {
      for (let j = 0; j < outCount; j++) {
        const from = nodeCenter(layer, i, inCount);
        const to = nodeCenter(layer + 1, j, outCount);
        edges.push({
          x1: from.x,
          y1: from.y,
          x2: to.x,
          y2: to.y,
          weight: source[i]?.[j] ?? 0,
          key: `${layer}-${i}-${j}`,
        });
      }
    }
  }
  const maxAbs = edges.reduce((max, edge) => Math.max(max, Math.abs(edge.weight)), 0);

  return (
    <div className="overflow-x-auto">
      <div className="relative" style={{ width: model.width, height: model.height }} aria-hidden="true">
        <svg width={model.width} height={model.height} className="absolute inset-0">
          {edges.map((edge) => {
            const magnitude = maxAbs === 0 ? 0 : Math.abs(edge.weight) / maxAbs;
            const positive = edge.weight >= 0;
            return (
              <line
                key={edge.key}
                x1={edge.x1}
                y1={edge.y1}
                x2={edge.x2}
                y2={edge.y2}
                stroke={positive ? 'var(--class-a)' : 'var(--class-b)'}
                strokeWidth={0.6 + magnitude * 2.4}
                strokeOpacity={0.28 + magnitude * 0.62}
              />
            );
          })}
        </svg>
        {model.groups.map((group, column) =>
          group.map((values, index) => {
            const count = group.length;
            const groupHeight = count * NODE + Math.max(0, count - 1) * GAP;
            const top = PAD_TOP + (model.height - PAD_TOP - PAD_BOTTOM - groupHeight) / 2;
            const highlighted = highlightLayer !== null && column === highlightLayer + 1;
            return (
              <div
                key={`${column}-${index}`}
                className="absolute overflow-hidden rounded-full border border-line bg-surface"
                style={{
                  left: PAD_X + column * COL,
                  top: top + index * (NODE + GAP),
                  width: NODE,
                  height: NODE,
                  boxShadow: highlighted
                    ? `0 0 0 2px ${phase === 'backward' ? 'var(--class-b)' : 'var(--accent)'}`
                    : undefined,
                }}
              >
                <NeuronFace values={values} grid={model.grid} dark={dark} />
              </div>
            );
          }),
        )}
        {model.names.map((name, column) => (
          <div
            key={name}
            className="absolute text-center text-[11px] text-muted"
            style={{ left: PAD_X + column * COL - 12, top: model.height - 16, width: NODE + 24 }}
          >
            {name}
          </div>
        ))}
      </div>
    </div>
  );
}
