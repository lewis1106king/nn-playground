import type { HiddenActivation, LossName, OptimizerName } from '../engine/types';
import { formatFixed } from '../explain/format';
import { Button, Panel, Segmented, Slider } from './ui';

export function HyperPanel({
  hidden,
  activation,
  loss,
  optimizer,
  lr,
  l2,
  onHidden,
  onAdd,
  onRemove,
  onActivation,
  onLoss,
  onOptimizer,
  onLearningRate,
  onL2,
  onReset,
}: {
  hidden: number[];
  activation: HiddenActivation;
  loss: LossName;
  optimizer: OptimizerName;
  lr: number;
  l2: number;
  onHidden: (index: number, neurons: number) => void;
  onAdd: () => void;
  onRemove: (index: number) => void;
  onActivation: (activation: HiddenActivation) => void;
  onLoss: (loss: LossName) => void;
  onOptimizer: (optimizer: OptimizerName) => void;
  onLearningRate: (lr: number) => void;
  onL2: (l2: number) => void;
  onReset: () => void;
}) {
  const logMin = Math.log10(0.0001);
  const logMax = Math.log10(1);
  return (
    <div className="grid gap-3">
      <Panel
        title="신경망"
        action={
          <Button onClick={onAdd} disabled={hidden.length >= 4}>
            층 추가
          </Button>
        }
      >
        <div className="grid gap-2.5">
          <LayerReadout name="입력" value="2" />
          {hidden.map((neurons, index) => (
            <div key={`hidden-${index}`} className="grid grid-cols-[64px_minmax(0,1fr)_28px_28px] items-center gap-2">
              <span className="text-[13px]">은닉 {index + 1}</span>
              <input
                type="range"
                min={1}
                max={8}
                step={1}
                value={neurons}
                aria-label={`은닉 ${index + 1}층 뉴런 수`}
                aria-valuetext={`${neurons}개`}
                onChange={(event) => onHidden(index, Number(event.target.value))}
              />
              <span className="tabular text-right text-[13px]">{neurons}</span>
              <button
                type="button"
                aria-label={`은닉 ${index + 1}층 삭제`}
                onClick={() => onRemove(index)}
                className="h-7 rounded-md border border-line text-muted hover:bg-soft hover:text-ink"
              >
                ×
              </button>
            </div>
          ))}
          <LayerReadout name="출력" value="2" />
        </div>
        <p className="mt-3 text-[12px] leading-5 text-muted">데이터, 시드, 구조를 바꾸면 가중치를 다시 뽑습니다.</p>
        <div className="mt-3">
          <Button onClick={onReset}>가중치 초기화</Button>
        </div>
      </Panel>
      <Panel title="학습">
        <div className="grid gap-3">
          <Segmented
            label="활성화"
            value={activation}
            onChange={onActivation}
            options={[
              { id: 'relu', label: 'ReLU', hint: '음수는 0, 양수는 그대로 통과합니다.' },
              { id: 'tanh', label: 'tanh', hint: '값을 -1과 1 사이로 누릅니다.' },
              { id: 'sigmoid', label: '시그모이드', hint: '값을 0과 1 사이로 바꿉니다.' },
            ]}
          />
          <Segmented
            label="손실"
            value={loss}
            onChange={onLoss}
            options={[
              { id: 'cross_entropy', label: '교차 엔트로피', hint: '소프트맥스 확률과 정답을 비교합니다.' },
              { id: 'mse', label: '평균제곱오차', hint: '시그모이드 출력과 정답의 제곱 차입니다.' },
            ]}
          />
          <Segmented
            label="옵티마이저"
            value={optimizer}
            onChange={onOptimizer}
            options={[
              { id: 'sgd', label: 'SGD', hint: '기울기 그대로 내려갑니다.' },
              { id: 'momentum', label: '모멘텀', hint: '속도에 0.9를 곱해 관성을 줍니다.' },
              { id: 'adam', label: 'Adam', hint: '기울기의 평균과 제곱을 보정해 움직입니다.' },
            ]}
          />
          <Slider
            label="학습률"
            value={Math.log10(lr)}
            min={logMin}
            max={logMax}
            step={0.01}
            display={formatFixed(lr, 4)}
            onChange={(value) => onLearningRate(10 ** value)}
          />
          <Slider
            label="L2 규제"
            hint="가중치 제곱의 합에 λ/2를 손실에 더합니다."
            value={l2}
            min={0}
            max={0.1}
            step={0.001}
            display={l2 === 0 ? '없음' : formatFixed(l2, 3)}
            onChange={onL2}
          />
        </div>
      </Panel>
    </div>
  );
}

function LayerReadout({ name, value }: { name: string; value: string }) {
  return (
    <div className="flex items-center justify-between text-[13px] text-muted">
      <span>{name}</span>
      <span className="tabular">{value}</span>
    </div>
  );
}
