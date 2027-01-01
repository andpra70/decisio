import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  LinearScale,
  Tooltip,
  type ChartConfiguration,
} from 'chart.js';
import {
  Download,
  GraduationCap,
  Layers,
  Network,
  Play,
  Upload,
  X,
} from 'lucide-react';
import {
  computeAudioFeaturesFromSamples,
  decodeAudioFileToFeatures,
  encodeTabularSeriesTo16Features,
  encodeTextTo16Features,
  extractLocalQaSpan,
  generateSyntheticAudioSamples,
  MODALITY_LABELS,
  OUTPUT_KIND_LABELS,
  runUnifiedOnnxPrediction,
  UnifiedInferenceOutput,
  UnifiedModelSpec,
} from '../lib/unifiedModelRegistry';
import { extractCustomVisionFeatures } from '../lib/customVisionTrainer';
import { extractSectorMetricsFromCanvas, SectorMetrics } from '../lib/visionDecisionEngine';
import { IMAGE_SCENARIOS } from '../lib/exampleDatasets';
import {
  DownloadProgressInfo,
  downloadZooModelToCache,
} from '../lib/opfsModelCache';
import { formatBytesCompact, getZooDownloadEntry } from '../lib/zooDownloadCatalog';
import { RealOnnxRunResult, runRealOnnxInference } from '../lib/realOnnxRunner';

Chart.register(BarController, BarElement, CategoryScale, LinearScale, Tooltip);

interface ModelPlayerPanelProps {
  model: UnifiedModelSpec;
  onnxBytes: Uint8Array;
  realOnnxBytes?: Uint8Array | null;
  temperature: number;
  isDark: boolean;
  onRealModelDownloaded?: (zooId: string, bytes: Uint8Array) => void;
  onOpenModels: () => void;
  onOpenInspector: () => void;
  onOpenTrainer: () => void;
}

const SAMPLE_TEXT_PROMPTS = [
  {
    label: 'Rischio impianto',
    context:
      'Alle 14:00 la temperatura della linea 2 ha raggiunto 95°C con vibrazioni critiche a 7.8 mm/s. Rilevata anomalia urgente: rischio guasto immediato entro oggi, necessario blocco preventivo e verifica sensori.',
    query: 'Qual è l’anomalia critica rilevata e quando serve intervenire?',
  },
  {
    label: 'Audit positivo',
    context:
      'Tutti i 12 fornitori principali risultano conformi agli standard qualità. Puntualità media al 94%, difetti scesi allo 0.9% e bilancio trimestrale in crescita stabile con margini approvati.',
    query: 'Qual è la puntualità media dei fornitori?',
  },
  {
    label: 'Revisione contrattuale',
    context:
      'Il contratto di fornitura scade tra 30 giorni. Sono presenti due ritardi parziali nelle consegne del mese scorso, ma la documentazione tecnica risulta regolare. Consigliata revisione delle clausole SLA prima del rinnovo.',
    query: 'Cosa fare prima del rinnovo del contratto?',
  },
];

const SAMPLE_SERIES = [
  { label: 'Crescita costante', csv: '380, 405, 432, 460, 490, 522, 548, 576, 604, 630, 658, 685' },
  { label: 'Allerta sensori', csv: '68.2, 72.5, 79.0, 84.6, 91.2, 88.4, 95.1, 92.0, 98.5, 94.3, 101.2, 99.8' },
  { label: 'Domanda volatile', csv: '120, 290, 85, 310, 95, 275, 110, 340, 70, 260, 140, 325' },
];

function parseSeriesText(raw: string): number[] {
  return raw
    .split(/[\s,;\n]+/)
    .map((s) => Number(s.replace(',', '.')))
    .filter((n) => Number.isFinite(n));
}

function drawWaveform(canvas: HTMLCanvasElement | null, waveform: number[], isDark: boolean) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = isDark ? '#0f172a' : '#f8fafc';
  ctx.fillRect(0, 0, w, h);
  const mid = h / 2;
  ctx.strokeStyle = isDark ? '#334155' : '#cbd5e1';
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  const barW = Math.max(2, w / Math.max(1, waveform.length) - 1);
  ctx.fillStyle = '#2563eb';
  waveform.forEach((amp, i) => {
    const bh = Math.max(2, amp * (h - 16));
    const x = (i / Math.max(1, waveform.length)) * w;
    ctx.fillRect(x, mid - bh / 2, barW, bh);
  });
}

function renderFilteredPreview(
  srcUrl: string,
  targetCanvas: HTMLCanvasElement | null,
  modelId: string,
) {
  if (!targetCanvas || !srcUrl) return;
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    const w = 240;
    const h = 180;
    targetCanvas.width = w;
    targetCanvas.height = h;
    const ctx = targetCanvas.getContext('2d');
    if (!ctx) return;
    if (modelId.includes('candy')) {
      ctx.filter = 'contrast(1.45) saturate(1.85) hue-rotate(18deg)';
    } else if (modelId.includes('mosaic')) {
      ctx.filter = 'contrast(1.25) saturate(1.3)';
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, 0, 0, 48, 36);
      ctx.drawImage(targetCanvas, 0, 0, 48, 36, 0, 0, w, h);
      ctx.filter = 'none';
      return;
    } else {
      ctx.filter = 'contrast(1.18) brightness(1.04) saturate(1.12)';
    }
    ctx.drawImage(img, 0, 0, w, h);
    ctx.filter = 'none';
  };
  img.src = srcUrl;
}

export function ModelPlayerPanel({
  model,
  onnxBytes,
  realOnnxBytes = null,
  temperature,
  isDark,
  onRealModelDownloaded,
  onOpenModels,
  onOpenInspector,
  onOpenTrainer,
}: ModelPlayerPanelProps) {
  // Image input state
  const [imageUrl, setImageUrl] = useState(IMAGE_SCENARIOS[0].imageUrl);
  const [imageName, setImageName] = useState(IMAGE_SCENARIOS[0].title);
  const [sectors, setSectors] = useState<[SectorMetrics, SectorMetrics, SectorMetrics] | null>(null);

  // Text input state
  const [textContext, setTextContext] = useState(SAMPLE_TEXT_PROMPTS[0].context);
  const [textQuery, setTextQuery] = useState(SAMPLE_TEXT_PROMPTS[0].query);

  // Tabular input state
  const [seriesText, setSeriesText] = useState(SAMPLE_SERIES[0].csv);

  // Audio input state
  const [audioLabel, setAudioLabel] = useState('Segnale vocale locale (sintetizzato)');
  const [audioStats, setAudioStats] = useState<{
    vector: number[];
    waveform: number[];
    durationSec: number;
    rms: number;
    peak: number;
    zcr: number;
  } | null>(null);

  // Execution state
  const [isRunning, setIsRunning] = useState(false);
  const [inferProgress, setInferProgress] = useState<{
    stage: string;
    percent: number;
    elapsedMs?: number;
  }>({ stage: 'Pronto', percent: 0 });
  const [error, setError] = useState<string | null>(null);
  const [output, setOutput] = useState<UnifiedInferenceOutput | null>(null);
  const [realOutput, setRealOutput] = useState<RealOnnxRunResult | null>(null);

  // Real GitHub download state
  const [isDownloadingReal, setIsDownloadingReal] = useState(false);
  const [dlProgress, setDlProgress] = useState<DownloadProgressInfo | null>(null);
  const dlAbortRef = useRef<AbortController | null>(null);
  const zooDownloadSpec = useMemo(
    () => (model.sourceKind === 'zoo' && model.zooId ? getZooDownloadEntry(model.zooId) : null),
    [model.sourceKind, model.zooId],
  );

  const imgInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const textFileRef = useRef<HTMLInputElement | null>(null);
  const chartCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const filterCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Reset output whenever active model changes
  useEffect(() => {
    setOutput(null);
    setError(null);
    setSectors(null);
    setInferProgress({ stage: 'Modello pronto', percent: 0 });
  }, [model.id]);

  // Initialize default synthetic audio signal when entering an audio model
  useEffect(() => {
    if (model.inputModality === 'audio' && !audioStats) {
      const { samples, sampleRate } = generateSyntheticAudioSamples('voice');
      setAudioStats(computeAudioFeaturesFromSamples(samples, sampleRate));
    }
  }, [model.inputModality, audioStats]);

  // Draw waveform whenever audioStats change
  useEffect(() => {
    if (model.inputModality === 'audio' && audioStats) {
      drawWaveform(waveCanvasRef.current, audioStats.waveform, isDark);
    }
  }, [model.inputModality, audioStats, isDark]);

  // Draw manipulation filter preview when applicable
  useEffect(() => {
    if (model.inputModality === 'image' && model.outputKind === 'manipulation') {
      renderFilteredPreview(imageUrl, filterCanvasRef.current, model.id);
    }
  }, [model.inputModality, model.outputKind, imageUrl, model.id, output]);

  // Chart.js probability bars (real ONNX top-K or proxy output)
  useEffect(() => {
    const canvas = chartCanvasRef.current;
    const realBars = realOutput?.topPredictions;
    const activeBars =
      realBars && realBars.length > 0
        ? realBars.map((p, idx) => ({
            label: p.label,
            pct: Number((p.prob * 100).toFixed(1)),
            isTop: idx === 0,
          }))
        : output
          ? output.probabilities.map((p, idx) => ({
              label: p.label,
              pct: Number((p.prob * 100).toFixed(1)),
              isTop: idx === output.predictedIndex,
            }))
          : null;

    if (!canvas || !activeBars) return;
    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const tickColor = isDark ? '#94a3b8' : '#475569';
    const gridColor = isDark ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';

    const cfg: ChartConfiguration<'bar'> = {
      type: 'bar',
      data: {
        labels: activeBars.map((b) => b.label),
        datasets: [
          {
            label: 'Probabilità (%)',
            data: activeBars.map((b) => b.pct),
            backgroundColor: activeBars.map((b) =>
              b.isTop ? '#2563eb' : isDark ? '#334155' : '#cbd5e1',
            ),
            borderRadius: 6,
            barThickness: 20,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 220 },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: isDark ? '#0f172a' : '#1e293b',
            callbacks: {
              label: (ctx) => `${Number(ctx.raw).toFixed(1)}%`,
            },
          },
        },
        scales: {
          x: {
            min: 0,
            max: 100,
            ticks: { color: tickColor, font: { size: 10 }, callback: (v) => `${v}%` },
            grid: { color: gridColor },
          },
          y: {
            ticks: { color: tickColor, font: { size: 11 } },
            grid: { display: false },
          },
        },
      },
    };
    chartRef.current = new Chart(canvas, cfg);
    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [output, realOutput, isDark]);

  const parsedSeriesValues = useMemo(() => parseSeriesText(seriesText), [seriesText]);

  const executeModel = async (overrides?: { imageUrl?: string; textContext?: string; seriesText?: string; audioVec?: number[]; forceRealBytes?: Uint8Array }) => {
    setIsRunning(true);
    setError(null);
    const t0 = performance.now();
    const activeRealBytes = overrides?.forceRealBytes ?? (model.sourceKind === 'zoo' ? realOnnxBytes : null);

    try {
      // Run REAL official downloaded ONNX binary when available!
      if (activeRealBytes && activeRealBytes.byteLength > 0) {
        const res = await runRealOnnxInference({
          cacheKey: model.id,
          onnxBytes: activeRealBytes,
          zooId: model.zooId,
          imageUrl: overrides?.imageUrl ?? imageUrl,
          textInput: `${overrides?.textContext ?? textContext} ${textQuery}`.trim(),
          onProgress: (stage, percent) =>
            setInferProgress({ stage, percent, elapsedMs: performance.now() - t0 }),
        });
        setRealOutput(res);
        setOutput(null);
        setInferProgress({
          stage: `Inferenza reale completata (${res.rawSummaryText})`,
          percent: 100,
          elapsedMs: res.latencyMs,
        });
        return;
      }

      setRealOutput(null);
      setInferProgress({ stage: `Estrazione feature (${MODALITY_LABELS[model.inputModality]})…`, percent: 22 });
      let vec: number[];
      if (model.inputModality === 'image') {
        const targetImg = overrides?.imageUrl ?? imageUrl;
        vec = await extractCustomVisionFeatures(targetImg, model.descriptorProfile);
        if (model.outputKind === 'detection' || model.presetId === 'vision-arcade' || model.presetId === 'vision-robot') {
          const imgEl = await new Promise<HTMLImageElement>((resolve, reject) => {
            const el = new Image();
            el.crossOrigin = 'anonymous';
            el.onload = () => resolve(el);
            el.onerror = () => reject(new Error('Impossibile leggere i pixel dell’immagine.'));
            el.src = targetImg;
          });
          const c = document.createElement('canvas');
          c.width = 160;
          c.height = 120;
          const ctx = c.getContext('2d', { willReadFrequently: true });
          if (ctx) {
            ctx.drawImage(imgEl, 0, 0, 160, 120);
            const sectorData = extractSectorMetricsFromCanvas(c);
            setSectors(sectorData.sectors);
            if (model.presetId === 'vision-arcade' || model.presetId === 'vision-robot') {
              vec = sectorData.visionVector;
            }
          }
        }
      } else if (model.inputModality === 'text') {
        vec = encodeTextTo16Features(overrides?.textContext ?? textContext, textQuery);
      } else if (model.inputModality === 'audio') {
        vec = overrides?.audioVec ?? audioStats?.vector ?? new Array<number>(16).fill(0.25);
      } else {
        const nums = parseSeriesText(overrides?.seriesText ?? seriesText);
        vec = encodeTabularSeriesTo16Features(nums);
      }

      setInferProgress({ stage: `Esecuzione ONNX WASM (${model.inputShapeLabel})…`, percent: 62 });
      const res = await runUnifiedOnnxPrediction(model, onnxBytes, vec, temperature);
      setInferProgress({
        stage: `Inferenza completata · ${res.predictedLabel}`,
        percent: 100,
        elapsedMs: Math.max(0.1, performance.now() - t0),
      });
      setOutput(res);
    } catch (err) {
      setInferProgress({ stage: 'Errore inferenza', percent: 0 });
      setError(
        err instanceof Error ? `Errore inferenza Player: ${err.message}` : 'Errore esecuzione modello.',
      );
    } finally {
      setIsRunning(false);
    }
  };

  const handleDownloadAndPlay = async () => {
    if (!model.zooId || !zooDownloadSpec?.available || isDownloadingReal) return;
    setError(null);
    setIsDownloadingReal(true);
    const controller = new AbortController();
    dlAbortRef.current = controller;
    try {
      const res = await downloadZooModelToCache(
        model.zooId,
        model.name,
        {
          opset: zooDownloadSpec.opset,
          inputShape: model.inputShapeLabel,
          outputSummary: model.outputSummary,
        },
        (info) => setDlProgress(info),
        controller.signal,
      );
      onRealModelDownloaded?.(model.zooId, res.bytes);
      await executeModel({ forceRealBytes: res.bytes });
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        setError('Download annullato.');
      } else {
        setError(err instanceof Error ? err.message : 'Errore durante il download del modello.');
      }
    } finally {
      setIsDownloadingReal(false);
      setDlProgress(null);
      dlAbortRef.current = null;
    }
  };

  const handleLoadAudioPreset = (preset: 'voice' | 'noise' | 'silence', label: string) => {
    const { samples, sampleRate } = generateSyntheticAudioSamples(preset);
    const stats = computeAudioFeaturesFromSamples(samples, sampleRate);
    setAudioStats(stats);
    setAudioLabel(label);
    void executeModel({ audioVec: stats.vector });
  };

  const qaSpan = useMemo(() => {
    if (model.inputModality !== 'text') return '';
    return extractLocalQaSpan(textContext, textQuery);
  }, [model.inputModality, textContext, textQuery]);

  return (
    <div className="space-y-5">
      {/* Header & Model Switch Strip */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Player · Ingresso automatico: {MODALITY_LABELS[model.inputModality]} · Uscita: {OUTPUT_KIND_LABELS[model.outputKind]}
          </p>
          <h1 className="mt-0.5 text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            {model.name}
          </h1>
          <p className="mt-1 max-w-3xl text-xs text-slate-600 dark:text-slate-400">
            {model.description}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenModels}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Cambia modello</span>
          </button>
          <button
            type="button"
            onClick={onOpenInspector}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Network className="h-3.5 w-3.5" />
            <span>Inspector</span>
          </button>
          <button
            type="button"
            onClick={onOpenTrainer}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <GraduationCap className="h-3.5 w-3.5" />
            <span>Addestra</span>
          </button>
        </div>
      </div>

      {/* Real ONNX status / download banner for Zoo models */}
      {model.sourceKind === 'zoo' && zooDownloadSpec?.available && (
        <div className={`space-y-2.5 rounded-xl border px-4 py-3 text-xs ${
          realOnnxBytes
            ? 'border-emerald-200 bg-emerald-50/70 text-emerald-950 dark:border-emerald-900/50 dark:bg-emerald-950/25 dark:text-emerald-100'
            : 'border-blue-200 bg-blue-50/70 text-blue-950 dark:border-blue-900/50 dark:bg-blue-950/25 dark:text-blue-100'
        }`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="font-semibold">
                {realOnnxBytes
                  ? `Modalità reale attiva · ${zooDownloadSpec.fileName} (${formatBytesCompact(realOnnxBytes.byteLength)})`
                  : `Modello reale disponibile su GitHub · ${zooDownloadSpec.fileName} (${formatBytesCompact(zooDownloadSpec.sizeBytes)})`}
              </p>
              <p className="text-[11px] opacity-85">
                {realOnnxBytes
                  ? 'Premendo “Esegui modello” il browser esegue in WebAssembly il vero grafo ONNX scaricato dalla cache OPFS.'
                  : 'Attualmente è pronto il proxy leggero locale. Scarica il file reale per eseguire Play direttamente sui pesi ufficiali.'}
              </p>
            </div>
            {!realOnnxBytes && !isDownloadingReal && (
              <button
                type="button"
                onClick={() => void handleDownloadAndPlay()}
                className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 text-xs font-medium"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Scarica ed esegui reale</span>
              </button>
            )}
            {isDownloadingReal && (
              <button
                type="button"
                onClick={() => dlAbortRef.current?.abort()}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-red-300 bg-white px-2.5 text-xs font-medium text-red-700"
              >
                <X className="h-3.5 w-3.5" />
                <span>Annulla</span>
              </button>
            )}
          </div>
          {isDownloadingReal && dlProgress && (
            <div className="space-y-1">
              <div className="flex justify-between font-mono text-[10px]">
                <span>{dlProgress.stage}</span>
                <span>
                  {formatBytesCompact(dlProgress.receivedBytes)} / {formatBytesCompact(dlProgress.totalBytes)} ({Math.round(dlProgress.percent)}%)
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-blue-200 dark:bg-blue-950">
                <div
                  className="h-full rounded-full bg-blue-600 transition-all duration-150"
                  style={{ width: `${Math.max(2, dlProgress.percent)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs font-medium text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
        >
          {error}
        </div>
      )}

      {(isRunning || inferProgress.percent > 0) && (
        <div className="space-y-1 rounded-xl border border-slate-200 bg-white px-4 py-2.5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="truncate font-medium text-slate-700 dark:text-slate-300">
              {inferProgress.stage}
            </span>
            <span className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
              {typeof inferProgress.elapsedMs === 'number'
                ? `${inferProgress.elapsedMs.toFixed(1)} ms · `
                : ''}
              {inferProgress.percent}%
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-150 ${
                isRunning ? 'bg-indigo-600' : 'bg-emerald-600'
              }`}
              style={{ width: `${inferProgress.percent}%` }}
            />
          </div>
        </div>
      )}

      {/* Adaptive 2-column Input / Output Layout */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* INPUT PANEL (adapts automatically to model.inputModality) */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Ingresso ({MODALITY_LABELS[model.inputModality]})
              </h2>
              <p className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                Tensore atteso: {model.inputShapeLabel}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void executeModel()}
              disabled={isRunning}
              className="btn-accent inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 text-xs font-semibold disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>{isRunning ? 'Esecuzione…' : 'Esegui modello'}</span>
            </button>
          </div>

          <div className="flex-1 space-y-4 p-5">
            {/* IMAGE INPUT */}
            {model.inputModality === 'image' && (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs text-slate-600 dark:text-slate-400">
                    {imageName}
                  </span>
                  <button
                    type="button"
                    onClick={() => imgInputRef.current?.click()}
                    className="inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>Carica immagine</span>
                  </button>
                  <input
                    ref={imgInputRef}
                    type="file"
                    accept="image/*"
                    className="sr-only"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const reader = new FileReader();
                      reader.onload = () => {
                        const url = String(reader.result);
                        setImageUrl(url);
                        setImageName(f.name);
                        void executeModel({ imageUrl: url });
                      };
                      reader.readAsDataURL(f);
                      e.target.value = '';
                    }}
                  />
                </div>

                {/* Preview with optional spatial sector overlay for detection models */}
                <div className="relative aspect-[4/3] overflow-hidden rounded-lg border border-slate-200 bg-slate-900 dark:border-slate-700">
                  <img
                    src={imageUrl}
                    alt={imageName}
                    className="h-full w-full object-cover"
                  />
                  {sectors && model.outputKind === 'detection' && (
                    <div className="pointer-events-none absolute inset-0 grid grid-cols-3 divide-x divide-white/40">
                      {sectors.map((s) => {
                        const alpha = Math.min(0.45, Math.max(0.08, s.occupancy * 0.55));
                        const bg =
                          s.hazardRatio > 0.25
                            ? `rgba(220, 38, 38, ${alpha})`
                            : s.occupancy > 0.45
                              ? `rgba(217, 119, 6, ${alpha})`
                              : `rgba(22, 163, 74, ${alpha * 0.7})`;
                        return (
                          <div
                            key={s.name}
                            style={{ backgroundColor: bg }}
                            className="flex flex-col justify-end p-2.5 text-white drop-shadow"
                          >
                            <span className="text-[11px] font-semibold">{s.name}</span>
                            <span className="font-mono text-[10px] tabular-nums">
                              Ingombro {Math.round(s.occupancy * 100)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Built-in image scenario thumbnails */}
                <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                  {IMAGE_SCENARIOS.map((sc) => (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => {
                        setImageUrl(sc.imageUrl);
                        setImageName(sc.title);
                        void executeModel({ imageUrl: sc.imageUrl });
                      }}
                      className={`aspect-[4/3] overflow-hidden rounded-md border transition-colors ${
                        imageUrl === sc.imageUrl
                          ? 'border-blue-600 ring-2 ring-blue-500/30'
                          : 'border-slate-200 hover:border-slate-400 dark:border-slate-700'
                      }`}
                      title={sc.title}
                    >
                      <img src={sc.imageUrl} alt={sc.title} className="h-full w-full object-cover" />
                    </button>
                  ))}
                </div>
              </>
            )}

            {/* TEXT / NLP INPUT */}
            {model.inputModality === 'text' && (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {SAMPLE_TEXT_PROMPTS.map((sp) => (
                      <button
                        key={sp.label}
                        type="button"
                        onClick={() => {
                          setTextContext(sp.context);
                          setTextQuery(sp.query);
                          void executeModel({ textContext: sp.context });
                        }}
                        className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                      >
                        {sp.label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => textFileRef.current?.click()}
                    className="inline-flex h-7 items-center gap-1 rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    <Upload className="h-3 w-3" />
                    <span>.txt/.md</span>
                  </button>
                  <input
                    ref={textFileRef}
                    type="file"
                    accept=".txt,.md,.csv,.log,.json"
                    className="sr-only"
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const txt = await f.text();
                      setTextContext(txt.slice(0, 4000));
                      void executeModel({ textContext: txt.slice(0, 4000) });
                      e.target.value = '';
                    }}
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Testo / documento di contesto
                  </label>
                  <textarea
                    rows={6}
                    value={textContext}
                    onChange={(e) => setTextContext(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-900 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Domanda / istruzione (opzionale)
                  </label>
                  <input
                    type="text"
                    value={textQuery}
                    onChange={(e) => setTextQuery(e.target.value)}
                    className="mt-1 h-9 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs text-slate-900 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                  />
                </div>
              </>
            )}

            {/* TABULAR / SERIES INPUT */}
            {model.inputModality === 'tabular' && (
              <>
                <div className="flex flex-wrap items-center gap-1.5">
                  {SAMPLE_SERIES.map((ss) => (
                    <button
                      key={ss.label}
                      type="button"
                      onClick={() => {
                        setSeriesText(ss.csv);
                        void executeModel({ seriesText: ss.csv });
                      }}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      {ss.label}
                    </button>
                  ))}
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Valori numerici (separati da virgola, spazio o a capo)
                  </label>
                  <textarea
                    rows={5}
                    value={seriesText}
                    onChange={(e) => setSeriesText(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-900 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                  />
                </div>
                {parsedSeriesValues.length > 0 && (
                  <div className="grid grid-cols-3 divide-x divide-slate-200 rounded-lg border border-slate-200 bg-slate-50/70 text-center dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-800/40">
                    <div className="p-2.5">
                      <p className="text-[10px] text-slate-500">Punti</p>
                      <p className="font-mono text-sm font-semibold tabular-nums">
                        {parsedSeriesValues.length}
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="text-[10px] text-slate-500">Media</p>
                      <p className="font-mono text-sm font-semibold tabular-nums">
                        {(
                          parsedSeriesValues.reduce((a, b) => a + b, 0) /
                          parsedSeriesValues.length
                        ).toFixed(1)}
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="text-[10px] text-slate-500">Min / Max</p>
                      <p className="font-mono text-sm font-semibold tabular-nums">
                        {Math.min(...parsedSeriesValues).toFixed(0)}–{Math.max(...parsedSeriesValues).toFixed(0)}
                      </p>
                    </div>
                  </div>
                )}
              </>
            )}

            {/* AUDIO INPUT */}
            {model.inputModality === 'audio' && (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleLoadAudioPreset('voice', 'Tono vocale simulato (440/880Hz)')}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      Tono vocale
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoadAudioPreset('noise', 'Rumore banda larga')}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      Rumore
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoadAudioPreset('silence', 'Silenzio di fondo')}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      Silenzio
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => audioInputRef.current?.click()}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>Carica audio</span>
                  </button>
                  <input
                    ref={audioInputRef}
                    type="file"
                    accept="audio/*"
                    className="sr-only"
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      try {
                        const stats = await decodeAudioFileToFeatures(f);
                        setAudioStats(stats);
                        setAudioLabel(f.name);
                        await executeModel({ audioVec: stats.vector });
                      } catch (err) {
                        setError(err instanceof Error ? err.message : 'File audio non leggibile.');
                      }
                      e.target.value = '';
                    }}
                  />
                </div>

                <div className="space-y-2">
                  <p className="text-xs font-medium text-slate-700 dark:text-slate-300">{audioLabel}</p>
                  <canvas
                    ref={waveCanvasRef}
                    width={520}
                    height={140}
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700"
                  />
                </div>

                {audioStats && (
                  <div className="grid grid-cols-4 divide-x divide-slate-200 rounded-lg border border-slate-200 bg-slate-50/70 text-center dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-800/40">
                    <div className="p-2">
                      <p className="text-[10px] text-slate-500">Durata</p>
                      <p className="font-mono text-xs font-semibold tabular-nums">{audioStats.durationSec.toFixed(2)}s</p>
                    </div>
                    <div className="p-2">
                      <p className="text-[10px] text-slate-500">RMS</p>
                      <p className="font-mono text-xs font-semibold tabular-nums">{audioStats.rms.toFixed(3)}</p>
                    </div>
                    <div className="p-2">
                      <p className="text-[10px] text-slate-500">Picco</p>
                      <p className="font-mono text-xs font-semibold tabular-nums">{audioStats.peak.toFixed(2)}</p>
                    </div>
                    <div className="p-2">
                      <p className="text-[10px] text-slate-500">ZCR</p>
                      <p className="font-mono text-xs font-semibold tabular-nums">{audioStats.zcr.toFixed(3)}</p>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </section>

        {/* OUTPUT PANEL (adapts automatically to model.outputKind) */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Uscita ({OUTPUT_KIND_LABELS[model.outputKind]})
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {realOutput
                ? `${realOutput.backend} · ${realOutput.latencyMs.toFixed(1)} ms${realOutput.sessionCreateMs > 0 ? ` (compile ${realOutput.sessionCreateMs.toFixed(0)} ms)` : ''}`
                : output
                  ? `${output.backend} · ${output.tensorShape} · ${output.latencyMs.toFixed(2)} ms`
                  : 'Premi “Esegui modello” per ottenere il risultato ONNX reale.'}
            </p>
          </div>

          <div className="flex-1 space-y-4 p-5">
            {realOutput ? (
              <>
                <div className="grid grid-cols-3 divide-x divide-slate-200 rounded-lg border border-emerald-200 bg-emerald-50/50 dark:divide-slate-800 dark:border-emerald-900/50 dark:bg-emerald-950/20">
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Top output</p>
                    <p className="mt-0.5 truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {realOutput.topPredictions[0]?.label ??
                        (realOutput.isImageOutput ? 'Immagine generata' : `${realOutput.outputs.length} tensori`)}
                    </p>
                  </div>
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Confidenza / Shape</p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {realOutput.topPredictions[0]
                        ? `${(realOutput.topPredictions[0].prob * 100).toFixed(1)}%`
                        : realOutput.outputImageDims
                          ? `${realOutput.outputImageDims[0]}×${realOutput.outputImageDims[1]}`
                          : `[${realOutput.outputs[0]?.dims.join('×') ?? ''}]`}
                    </p>
                  </div>
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Latenza WASM reale</p>
                    <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {realOutput.latencyMs.toFixed(1)} ms
                    </p>
                  </div>
                </div>

                {realOutput.outputImageDataUrl && (
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <p className="mb-1 text-[10px] font-medium text-slate-500">Ingresso</p>
                      <img src={imageUrl} alt="Ingresso" className="aspect-[4/3] w-full rounded-lg border border-slate-200 object-cover dark:border-slate-700" />
                    </div>
                    <div>
                      <p className="mb-1 text-[10px] font-medium text-slate-500">
                        Output reale ONNX ({realOutput.outputImageDims?.[0]}×{realOutput.outputImageDims?.[1]})
                      </p>
                      <img src={realOutput.outputImageDataUrl} alt="Output ONNX reale" className="aspect-[4/3] w-full rounded-lg border border-emerald-300 object-contain bg-slate-900" />
                    </div>
                  </div>
                )}

                {realOutput.topPredictions.length > 0 && (
                  <div className="h-56 w-full rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950/50">
                    <canvas ref={chartCanvasRef} />
                  </div>
                )}

                <div className="space-y-1.5 border-t border-slate-200 pt-3 text-[11px] dark:border-slate-800">
                  <p className="font-semibold text-slate-700 dark:text-slate-300">Tensori reali I/O eseguiti</p>
                  {realOutput.inputSummary.map((inp) => (
                    <div key={`in-${inp.name}`} className="flex items-center justify-between gap-2 font-mono text-[10.5px] text-slate-600 dark:text-slate-400">
                      <span className="truncate">IN · {inp.name} ({inp.type})</span>
                      <span>[{inp.dims.join(', ')}]</span>
                    </div>
                  ))}
                  {realOutput.outputs.map((out) => (
                    <div key={`out-${out.name}`} className="flex items-center justify-between gap-2 font-mono text-[10.5px] text-slate-800 dark:text-slate-200">
                      <span className="truncate">OUT · {out.name} ({out.type})</span>
                      <span>
                        [{out.dims.join(', ')}] · min {out.min.toFixed(2)} / max {out.max.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            ) : !output ? (
              <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-300 px-6 text-center text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
                Nessuna inferenza eseguita ancora per {model.name}.
              </div>
            ) : (
              <>
                {/* Main decision summary */}
                <div className="grid grid-cols-3 divide-x divide-slate-200 rounded-lg border border-slate-200 bg-slate-50/70 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-800/40">
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Risultato prevalente</p>
                    <p className="mt-0.5 truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {output.predictedLabel}
                    </p>
                  </div>
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Confidenza</p>
                    <p className="mt-0.5 font-mono text-lg font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {(output.confidence * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div className="p-3">
                    <p className="text-[10px] text-slate-500">Latenza / Rischio</p>
                    <p className="mt-0.5 font-mono text-xs font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {output.latencyMs.toFixed(2)} ms · {(output.riskScore * 100).toFixed(0)}%
                    </p>
                  </div>
                </div>

                {/* Specialized output blocks by outputKind */}
                {model.outputKind === 'qa_nlp' && (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-800/50">
                    <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                      Passaggio più rilevante estratto localmente
                    </p>
                    <p className="mt-1 leading-relaxed text-slate-800 dark:text-slate-200">
                      {qaSpan}
                    </p>
                  </div>
                )}

                {model.outputKind === 'manipulation' && model.inputModality === 'image' && (
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <p className="mb-1 text-[10px] font-medium text-slate-500">Originale</p>
                      <img src={imageUrl} alt="Originale" className="aspect-[4/3] w-full rounded-lg object-cover border border-slate-200 dark:border-slate-700" />
                    </div>
                    <div>
                      <p className="mb-1 text-[10px] font-medium text-slate-500">Anteprima trasformata</p>
                      <canvas ref={filterCanvasRef} className="aspect-[4/3] w-full rounded-lg border border-slate-200 bg-slate-900 dark:border-slate-700" />
                    </div>
                  </div>
                )}

                {/* Chart.js probability bar chart */}
                <div className="h-56 w-full rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950/50">
                  <canvas ref={chartCanvasRef} />
                </div>

                {/* Feature activation snapshot */}
                <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-slate-200 pt-3 text-[11px] dark:border-slate-800">
                  {output.inputVector.slice(0, 6).map((v, i) => (
                    <div key={i} className="flex items-center justify-between gap-2 tabular-nums">
                      <span className="truncate text-slate-500 dark:text-slate-400">
                        {model.featureLabels[i] ?? `F${i + 1}`}
                      </span>
                      <span className="font-mono text-slate-800 dark:text-slate-200">
                        {v.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
