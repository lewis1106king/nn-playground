import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { nearestPoint, resolvePoints } from '../data/datasets';
import type { Point } from '../data/types';
import { buildStory, type StoryStep } from '../explain/story';
import type { ExplainTrace } from '../engine/types';
import type { Snapshot, WorkerIn, WorkerOut } from '../shared/messages';
import { defaultConfig } from '../state/defaults';
import { encodeState, hydrate, type ShareState } from '../state/urlState';

export type ThemeName = 'light' | 'dark';
export type DrawTool = 'add' | 'erase';

function readTheme(): ThemeName {
  return document.documentElement.classList.contains('dark') ? 'dark' : 'light';
}

function netConfig(config: ShareState) {
  return {
    inputSize: 2,
    hiddenSizes: config.hidden,
    outputSize: 2,
    activation: config.activation,
    loss: config.loss,
    l2: config.l2,
    seed: config.seed,
  };
}

export function usePlayground() {
  const [config, setConfig] = useState<ShareState>(() => hydrate(defaultConfig, window.location.search));
  const [theme, setTheme] = useState<ThemeName>(readTheme);
  const [playing, setPlaying] = useState(false);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [explainOn, setExplainOn] = useState(false);
  const [explainIndex, setExplainIndex] = useState(0);
  const [trace, setTrace] = useState<ExplainTrace | null>(null);
  const [stepCursor, setStepCursor] = useState(0);
  const [toast, setToast] = useState<string | null>(null);
  const [drawClass, setDrawClass] = useState<0 | 1>(0);
  const [drawTool, setDrawTool] = useState<DrawTool>('add');
  const [resetToken, setResetToken] = useState(0);

  const workerRef = useRef<Worker | null>(null);
  const genRef = useRef(0);
  const playingRef = useRef(false);
  const explainRef = useRef(false);
  playingRef.current = playing;
  explainRef.current = explainOn;

  const points = useMemo(
    () => resolvePoints(config),
    [config.dataset, config.samples, config.noise, config.seed, config.customPoints],
  );

  const experimentKey = JSON.stringify({
    hidden: config.hidden,
    activation: config.activation,
    loss: config.loss,
    seed: config.seed,
    resetToken,
    dataset: config.dataset,
    noise: config.dataset === 'custom' ? 0 : config.noise,
    samples: config.dataset === 'custom' ? 0 : config.samples,
  });

  const post = useCallback((message: WorkerIn) => {
    workerRef.current?.postMessage(message);
  }, []);

  useEffect(() => {
    const worker = new Worker(new URL('../worker/nn.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (event: MessageEvent<WorkerOut>) => {
      const message = event.data;
      if (message.generation !== genRef.current) return;
      if (message.type === 'snapshot') {
        setSnapshot(message.snapshot);
        if (playingRef.current && !explainRef.current) {
          const generation = genRef.current;
          window.setTimeout(() => {
            if (!playingRef.current || explainRef.current || generation !== genRef.current) return;
            worker.postMessage({ type: 'train', generation, steps: 4 } satisfies WorkerIn);
          }, 48);
        }
      } else if (message.type === 'explain') {
        setTrace(message.trace);
      } else {
        setToast(message.message);
      }
    };
    worker.onerror = () => {
      setToast('학습 스레드를 시작하지 못했습니다.');
    };
    return () => {
      worker.terminate();
      if (workerRef.current === worker) workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    genRef.current += 1;
    post({
      type: 'init',
      generation: genRef.current,
      config: netConfig(config),
      optimizer: config.optimizer,
      lr: config.lr,
      points,
    });
    setTrace(null);
  }, [experimentKey]);

  useEffect(() => {
    post({
      type: 'setHyper',
      generation: genRef.current,
      l2: config.l2,
      lr: config.lr,
      optimizer: config.optimizer,
    });
  }, [config.l2, config.lr, config.optimizer, experimentKey, post]);

  useEffect(() => {
    post({ type: 'setPoints', generation: genRef.current, points });
  }, [points, experimentKey, post]);

  useEffect(() => {
    if (!playing || explainOn) return;
    post({ type: 'train', generation: genRef.current, steps: 4 });
  }, [playing, explainOn, post]);

  useEffect(() => {
    if (!explainOn) return;
    const index = points.length === 0 ? 0 : Math.min(explainIndex, points.length - 1);
    post({ type: 'explain', generation: genRef.current, index });
  }, [explainOn, explainIndex, points, experimentKey, config.l2, post]);

  useEffect(() => {
    setStepCursor(0);
  }, [trace]);

  useEffect(() => {
    const query = encodeState(config);
    const next = `${window.location.pathname}?${query}`;
    window.history.replaceState(null, '', next);
  }, [config]);

  useEffect(() => {
    const onPop = () => setConfig(hydrate(defaultConfig, window.location.search));
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    localStorage.setItem('nn-theme', theme);
  }, [theme]);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 2200);
    return () => window.clearTimeout(id);
  }, [toast]);

  const steps = useMemo<StoryStep[]>(() => (trace ? buildStory(trace, config.lr) : []), [trace, config.lr]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (explainRef.current && (event.key === 'ArrowRight' || event.key === 'ArrowLeft')) {
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        if (target?.closest('[role="radiogroup"]')) return;
        event.preventDefault();
        setStepCursor((cursor) => {
          const last = Math.max(0, steps.length - 1);
          if (event.key === 'ArrowRight') return Math.min(last, cursor + 1);
          return Math.max(0, cursor - 1);
        });
        return;
      }
      if (event.key === 'Escape' && explainRef.current) {
        explainRef.current = false;
        setExplainOn(false);
        return;
      }
      if (event.key === ' ' || event.code === 'Space') {
        if (target?.closest('button, a, input, textarea, select, [role="radio"]')) return;
        event.preventDefault();
        if (points.length === 0) return;
        setPlaying((value) => {
          const next = !value;
          if (next) {
            explainRef.current = false;
            setExplainOn(false);
          }
          return next;
        });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [points.length, steps.length]);

  const togglePlay = () => {
    if (!playing && points.length === 0) {
      setToast('학습할 점이 없습니다.');
      return;
    }
    setPlaying((value) => {
      const next = !value;
      if (next) {
        explainRef.current = false;
        setExplainOn(false);
      }
      return next;
    });
  };

  const openExplain = () => {
    if (points.length === 0) {
      setToast('먼저 점을 놓아 주세요.');
      return;
    }
    playingRef.current = false;
    setPlaying(false);
    setExplainOn(true);
    setExplainIndex((index) => Math.min(index, points.length - 1));
  };

  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setToast('링크를 복사했습니다');
    } catch {
      setToast('복사하지 못했습니다. 주소창의 링크를 사용해 주세요.');
    }
  };

  const patch = (partial: Partial<ShareState>) => setConfig((current) => ({ ...current, ...partial }));

  const setHiddenAt = (index: number, neurons: number) => {
    setConfig((current) => {
      const hidden = current.hidden.slice();
      hidden[index] = neurons;
      return { ...current, hidden };
    });
  };

  const addLayer = () => {
    setConfig((current) => {
      if (current.hidden.length >= 4) return current;
      return { ...current, hidden: [...current.hidden, 4] };
    });
  };

  const removeLayer = (index: number) => {
    setConfig((current) => ({
      ...current,
      hidden: current.hidden.filter((_, layer) => layer !== index),
    }));
  };

  const canvasClick = (x: number, y: number, tool: DrawTool = drawTool) => {
    if (config.dataset === 'custom' && !explainOn) {
      if (tool === 'erase') {
        const index = nearestPoint(points, x, y);
        if (index >= 0) {
          setConfig((current) => ({
            ...current,
            customPoints: current.customPoints.filter((_, pointIndex) => pointIndex !== index),
          }));
        }
        return;
      }
      const point: Point = {
        x: Math.max(-1, Math.min(1, x)),
        y: Math.max(-1, Math.min(1, y)),
        label: drawClass,
      };
      setConfig((current) => ({
        ...current,
        customPoints: [...current.customPoints, point].slice(0, 120),
      }));
      return;
    }
    if (explainOn) {
      const index = nearestPoint(points, x, y, 0.12);
      if (index >= 0) setExplainIndex(index);
    }
  };

  return {
    config,
    theme,
    setTheme,
    playing,
    togglePlay,
    snapshot,
    points,
    explainOn,
    trace,
    openExplain,
    closeExplain: () => setExplainOn(false),
    explainIndex,
    steps,
    stepCursor,
    setStepCursor,
    toast,
    drawClass,
    setDrawClass,
    drawTool,
    setDrawTool,
    share,
    patch,
    setHiddenAt,
    addLayer,
    removeLayer,
    resetWeights: () => setResetToken((value) => value + 1),
    canvasClick,
    clearPoints: () => patch({ dataset: 'custom', customPoints: [] }),
  };
}
