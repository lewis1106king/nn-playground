import { DATASETS } from '../data/datasets';
import type { DatasetName } from '../data/types';
import type { DrawTool } from '../hooks/usePlayground';
import { formatFixed } from '../explain/format';
import { Button, Panel, Slider } from './ui';

export function DataPanel({
  dataset,
  noise,
  samples,
  seed,
  pointCount,
  drawClass,
  drawTool,
  onDataset,
  onNoise,
  onSamples,
  onSeed,
  onDrawClass,
  onDrawTool,
  onClear,
}: {
  dataset: DatasetName;
  noise: number;
  samples: number;
  seed: number;
  pointCount: number;
  drawClass: 0 | 1;
  drawTool: DrawTool;
  onDataset: (dataset: DatasetName) => void;
  onNoise: (noise: number) => void;
  onSamples: (samples: number) => void;
  onSeed: (seed: number) => void;
  onDrawClass: (label: 0 | 1) => void;
  onDrawTool: (tool: DrawTool) => void;
  onClear: () => void;
}) {
  const custom = dataset === 'custom';
  return (
    <Panel title="데이터">
      <p className="mb-3 text-[13px] leading-5 text-muted">평면 위의 점을 두 클래스로 나누는 작은 신경망입니다.</p>
      <fieldset>
        <legend className="sr-only">데이터 종류</legend>
        <div className="grid gap-1.5">
          {DATASETS.map((item) => {
            const active = item.id === dataset;
            return (
              <label
                key={item.id}
                className={`choice relative flex cursor-pointer items-center justify-between rounded-lg border px-2.5 py-2 ${
                  active ? 'border-accent bg-soft' : 'border-line hover:bg-soft'
                }`}
              >
                <span>
                  <span className="block text-[13px] font-medium">{item.label}</span>
                  <span className="block text-[12px] text-muted">{item.hint}</span>
                </span>
                <input
                  type="radio"
                  name="dataset"
                  value={item.id}
                  checked={active}
                  onChange={() => onDataset(item.id)}
                  className="absolute inset-0 cursor-pointer opacity-0"
                />
                <span
                  aria-hidden="true"
                  className={`h-2.5 w-2.5 rounded-full border ${active ? 'border-accent bg-accent' : 'border-line'}`}
                />
              </label>
            );
          })}
        </div>
      </fieldset>
      <div className="mt-3 grid gap-3">
        <Slider
          label="노이즈"
          value={noise}
          min={0}
          max={0.2}
          step={0.005}
          display={formatFixed(noise, 3)}
          disabled={custom}
          onChange={onNoise}
        />
        <Slider
          label="점 개수"
          value={samples}
          min={40}
          max={240}
          step={10}
          display={custom ? `${pointCount}개` : String(samples)}
          disabled={custom}
          onChange={onSamples}
        />
        <label className="block">
          <span className="text-[13px] font-medium">시드</span>
          <input
            type="number"
            min={0}
            max={1000000}
            value={seed}
            onChange={(event) => onSeed(Number(event.target.value) || 0)}
            className="mt-1.5 w-full rounded-lg border border-line bg-app px-2 py-1.5 text-sm"
          />
          <span className="mt-1 block text-[12px] leading-5 text-muted">
            {custom ? '가중치를 다시 뽑을 때 씁니다.' : '데이터와 처음 가중치를 같이 정합니다.'}
          </span>
        </label>
      </div>
      <p className="mt-3 text-[12px] text-muted">점 {pointCount}개</p>
      {custom ? (
        <div className="mt-3 grid gap-2">
          <div className="grid grid-cols-2 gap-1">
            <Button tone={drawClass === 0 && drawTool === 'add' ? 'primary' : 'default'} onClick={() => { onDrawTool('add'); onDrawClass(0); }}>
              클래스 A
            </Button>
            <Button tone={drawClass === 1 && drawTool === 'add' ? 'primary' : 'default'} onClick={() => { onDrawTool('add'); onDrawClass(1); }}>
              클래스 B
            </Button>
          </div>
          <div className="grid grid-cols-2 gap-1">
            <Button tone={drawTool === 'erase' ? 'primary' : 'default'} onClick={() => onDrawTool('erase')}>
              지우개
            </Button>
            <Button onClick={onClear}>모두 지우기</Button>
          </div>
          <p className="text-[12px] leading-5 text-muted">칸을 눌러 점을 찍습니다. 오른쪽 클릭은 가까운 점을 지웁니다. 링크에는 120개까지 담깁니다.</p>
        </div>
      ) : null}
    </Panel>
  );
}
