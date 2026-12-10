import { useEffect, useRef, type MouseEvent } from 'react';
import type { Point } from '../data/types';
import type { DrawTool } from '../hooks/usePlayground';
import { probabilityColor } from '../viz/color';

const PAD = 18;

function toScreen(x: number, y: number, width: number, height: number): [number, number] {
  const sx = ((x + 1) / 2) * (width - PAD * 2) + PAD;
  const sy = ((1 - y) / 2) * (height - PAD * 2) + PAD;
  return [sx, sy];
}

function toData(px: number, py: number, width: number, height: number): { x: number; y: number } {
  const x = ((px - PAD) / (width - PAD * 2)) * 2 - 1;
  const y = 1 - ((py - PAD) / (height - PAD * 2)) * 2;
  return { x, y };
}

export function DecisionCanvas({
  field,
  gridSize,
  points,
  dark,
  selected,
  drawing,
  onPick,
}: {
  field: number[] | null;
  gridSize: number;
  points: Point[];
  dark: boolean;
  selected: number | null;
  drawing: boolean;
  onPick: (x: number, y: number, tool?: DrawTool) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const width = rect.width;
      const height = rect.height;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = dark ? '#171b22' : '#ffffff';
      ctx.fillRect(0, 0, width, height);

      if (field && gridSize >= 2) {
        const off = document.createElement('canvas');
        off.width = gridSize;
        off.height = gridSize;
        const offCtx = off.getContext('2d');
        if (offCtx) {
          const image = offCtx.createImageData(gridSize, gridSize);
          for (let i = 0; i < gridSize * gridSize; i++) {
            const color = probabilityColor(field[i] ?? 0.5, dark);
            const offset = i * 4;
            image.data[offset] = color.r;
            image.data[offset + 1] = color.g;
            image.data[offset + 2] = color.b;
            image.data[offset + 3] = 255;
          }
          offCtx.putImageData(image, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(off, PAD, PAD, width - PAD * 2, height - PAD * 2);
        }
      }

      ctx.strokeStyle = dark ? 'rgba(242,244,246,0.18)' : 'rgba(25,31,40,0.12)';
      ctx.lineWidth = 1;
      const [zx] = toScreen(0, 0, width, height);
      const [, zy] = toScreen(0, 0, width, height);
      ctx.beginPath();
      ctx.moveTo(PAD, zy);
      ctx.lineTo(width - PAD, zy);
      ctx.moveTo(zx, PAD);
      ctx.lineTo(zx, height - PAD);
      ctx.stroke();

      ctx.fillStyle = dark ? 'rgba(242,244,246,0.55)' : 'rgba(25,31,40,0.45)';
      ctx.font = '11px Pretendard, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (const tick of [-1, 0, 1]) {
        const [tx] = toScreen(tick, -1, width, height);
        ctx.fillText(String(tick), tx, height - PAD + 4);
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const tick of [-1, 0, 1]) {
        const [, ty] = toScreen(-1, tick, width, height);
        ctx.fillText(String(tick), PAD - 4, ty);
      }

      points.forEach((point, index) => {
        const [sx, sy] = toScreen(point.x, point.y, width, height);
        const chosen = index === selected;
        ctx.beginPath();
        if (point.label === 0) {
          ctx.arc(sx, sy, chosen ? 7 : 5.2, 0, Math.PI * 2);
        } else {
          const r = chosen ? 8 : 6;
          ctx.moveTo(sx, sy - r);
          ctx.lineTo(sx + r * 0.92, sy + r * 0.72);
          ctx.lineTo(sx - r * 0.92, sy + r * 0.72);
          ctx.closePath();
        }
        ctx.fillStyle = point.label === 0 ? (dark ? '#6ea2ff' : '#1b64da') : dark ? '#ff7b86' : '#d63b4a';
        ctx.fill();
        ctx.lineWidth = chosen ? 2.4 : 1.5;
        ctx.strokeStyle = dark ? '#101318' : '#ffffff';
        ctx.stroke();
        if (chosen) {
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = dark ? '#f2f4f6' : '#191f28';
          ctx.stroke();
        }
      });
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [field, gridSize, points, dark, selected]);

  const pick = (event: MouseEvent<HTMLCanvasElement>, tool?: DrawTool) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const point = toData(event.clientX - rect.left, event.clientY - rect.top, rect.width, rect.height);
    onPick(point.x, point.y, tool);
  };

  return (
    <canvas
      ref={ref}
      data-testid="decision"
      role="img"
      aria-label={
        drawing
          ? '결정 경계. 클릭하면 점을 추가하고, 오른쪽 클릭하면 가까운 점을 지웁니다.'
          : '두 클래스의 결정 경계와 데이터 점'
      }
      className={`h-full w-full rounded-xl ${drawing ? 'cursor-crosshair' : 'cursor-default'}`}
      onClick={(event) => pick(event)}
      onContextMenu={(event) => {
        if (!drawing) return;
        event.preventDefault();
        pick(event, 'erase');
      }}
    />
  );
}
