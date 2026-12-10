import { usePlayground } from '../hooks/usePlayground';
import { BackpropPanel } from './BackpropPanel';
import { DataPanel } from './DataPanel';
import { DecisionCanvas } from './DecisionCanvas';
import { Header } from './Header';
import { HyperPanel } from './HyperPanel';
import { LossChart } from './LossChart';
import { NetworkGraph } from './NetworkGraph';
import { Button } from './ui';

export function Playground() {
  const model = usePlayground();
  const step = model.explainOn ? model.steps[model.stepCursor] : undefined;
  const dark = model.theme === 'dark';
  const loss = model.snapshot ? model.snapshot.lastLoss : null;
  const accuracy = model.snapshot ? model.snapshot.accuracy : null;

  return (
    <div className="flex min-h-screen flex-col bg-app text-ink lg:h-screen lg:overflow-hidden" data-ready={model.snapshot ? 'true' : 'false'}>
      <Header
        playing={model.playing}
        canPlay={model.points.length > 0}
        loss={loss}
        accuracy={accuracy}
        step={model.snapshot?.step ?? 0}
        dark={dark}
        onTogglePlay={model.togglePlay}
        onToggleTheme={() => model.setTheme(dark ? 'light' : 'dark')}
        onShare={() => void model.share()}
      />
      <main id="main" className="mx-auto grid w-full max-w-[1440px] flex-1 gap-3 p-3 lg:min-h-0 lg:grid-cols-[272px_minmax(0,1fr)_300px] lg:overflow-hidden">
        <div className="lg:overflow-auto">
          <DataPanel
            dataset={model.config.dataset}
            noise={model.config.noise}
            samples={model.config.samples}
            seed={model.config.seed}
            pointCount={model.points.length}
            drawClass={model.drawClass}
            drawTool={model.drawTool}
            onDataset={(dataset) => model.patch({ dataset })}
            onNoise={(noise) => model.patch({ noise })}
            onSamples={(samples) => model.patch({ samples })}
            onSeed={(seed) => model.patch({ seed: Math.max(0, Math.min(1_000_000, Math.round(seed))) })}
            onDrawClass={model.setDrawClass}
            onDrawTool={model.setDrawTool}
            onClear={model.clearPoints}
          />
        </div>
        <section className="flex min-h-0 flex-col gap-3 lg:overflow-auto" aria-label="결정 경계와 신경망">
          <div className="shrink-0 rounded-xl border border-line bg-surface p-3">
            <div className="mx-auto w-full max-w-[440px]">
              <div className="relative mx-auto w-full" style={{ height: 400, maxWidth: 440 }}>
                <div className="absolute inset-0">
                  <DecisionCanvas
                    field={model.snapshot?.field ?? null}
                    gridSize={model.snapshot?.gridSize ?? 0}
                    points={model.points}
                    dark={dark}
                    selected={model.explainOn ? model.explainIndex : null}
                    drawing={model.config.dataset === 'custom' && !model.explainOn}
                    onPick={model.canvasClick}
                  />
                </div>
              </div>
              <div className="mt-2 flex items-center gap-2 text-[12px] text-muted">
                <span className="inline-flex items-center gap-1">
                  <svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="4" fill="var(--class-a)" /></svg>
                  A
                </span>
                <span className="inline-flex items-center gap-1">
                  <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                    <path d="M5 1 L9 9 L1 9 Z" fill="var(--class-b)" />
                  </svg>
                  B
                </span>
                <div
                  className="h-2 flex-1 rounded-full border border-line"
                  style={{
                    background: dark
                      ? 'linear-gradient(90deg, #6ea2ff, #171b22, #ff7b86)'
                      : 'linear-gradient(90deg, #1b64da, #ffffff, #d63b4a)',
                  }}
                />
                <span>B 확률</span>
              </div>
            </div>
          </div>
          <div className="shrink-0 rounded-xl border border-line bg-surface p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="text-[13px] font-semibold">연결</h2>
              <Button onClick={model.explainOn ? model.closeExplain : model.openExplain}>
                {model.explainOn ? '설명 닫기' : '역전파 살펴보기'}
              </Button>
            </div>
            <NetworkGraph
              snapshot={model.snapshot}
              dark={dark}
              highlightLayer={step?.highlightLayer ?? null}
              phase={step?.phase ?? null}
              edgeMode={step?.edgeMode ?? 'weight'}
              trace={model.explainOn ? model.trace : null}
            />
            <p className="mt-2 text-[12px] leading-5 text-muted">
              {step?.edgeMode === 'grad'
                ? '지금은 가중치 대신 이 점의 기울기를 그립니다. 굵을수록 절댓값이 큽니다.'
                : '파란 선은 양의 가중치, 붉은 선은 음의 가중치입니다. 굵을수록 절댓값이 크고, 원 안은 그 뉴런의 출력입니다.'}
            </p>
          </div>
        </section>
        <div className="grid content-start gap-3 lg:overflow-auto">
          {model.explainOn ? (
            <BackpropPanel
              steps={model.steps}
              cursor={model.stepCursor}
              onCursor={model.setStepCursor}
              onClose={model.closeExplain}
            />
          ) : (
            <section className="rounded-xl border border-line bg-surface p-3">
              <LossChart losses={model.snapshot?.recentLoss ?? []} />
            </section>
          )}
          <HyperPanel
            hidden={model.config.hidden}
            activation={model.config.activation}
            loss={model.config.loss}
            optimizer={model.config.optimizer}
            lr={model.config.lr}
            l2={model.config.l2}
            onHidden={model.setHiddenAt}
            onAdd={model.addLayer}
            onRemove={model.removeLayer}
            onActivation={(activation) => model.patch({ activation })}
            onLoss={(loss) => model.patch({ loss })}
            onOptimizer={(optimizer) => model.patch({ optimizer })}
            onLearningRate={(lr) => model.patch({ lr })}
            onL2={(l2) => model.patch({ l2 })}
            onReset={model.resetWeights}
          />
        </div>
      </main>
      {model.toast ? (
        <div role="status" className="fixed bottom-4 left-1/2 z-20 -translate-x-1/2 rounded-full border border-line bg-surface px-4 py-2 text-sm shadow-none">
          {model.toast}
        </div>
      ) : null}
    </div>
  );
}
