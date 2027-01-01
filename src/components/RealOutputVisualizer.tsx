import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArcElement,
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  DoughnutController,
  Filler,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
  type ChartConfiguration,
} from 'chart.js';
import { RefreshCw } from 'lucide-react';
import { RealOnnxRunResult } from '../lib/realOnnxRunner';
import { loadOutputDataset } from '../lib/zooOutputDatasets';

Chart.register(
  BarController,
  BarElement,
  DoughnutController,
  ArcElement,
  LineController,
  LineElement,
  PointElement,
  Filler,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
);

interface RealOutputVisualizerProps {
  result: RealOnnxRunResult;
  inputImageUrl?: string;
  isDark: boolean;
  onDatasetRefreshed?: () => void;
}

export function RealOutputVisualizer({
  result,
  inputImageUrl,
  isDark,
  onDatasetRefreshed,
}: RealOutputVisualizerProps) {
  const [chartType, setChartType] = useState<'bar' | 'doughnut'>('bar');
  const [detThreshold, setDetThreshold] = useState(0.25);
  const [segOpacity, setSegOpacity] = useState(0.6);
  const [refreshingLabels, setRefreshingLabels] = useState(false);

  const chartRef = useRef<Chart | null>(null);
  const chartCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const detCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const visibleDetections = useMemo(
    () => result.detections.filter((d) => d.score >= detThreshold),
    [result.detections, detThreshold],
  );

  // Draw detection bounding boxes directly onto original image canvas
  useEffect(() => {
    if (result.visualKind !== 'detection' || !inputImageUrl) return;
    const canvas = detCanvasRef.current;
    if (!canvas) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const w = 520;
      const h = Math.round((img.height / Math.max(1, img.width)) * w);
      canvas.width = w;
      canvas.height = Math.max(200, Math.min(420, h));
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      for (const box of visibleDetections) {
        const bx = box.x1 * canvas.width;
        const by = box.y1 * canvas.height;
        const bw = Math.max(8, (box.x2 - box.x1) * canvas.width);
        const bh = Math.max(8, (box.y2 - box.y1) * canvas.height);
        ctx.strokeStyle = box.color || '#2563eb';
        ctx.lineWidth = 2.5;
        ctx.strokeRect(bx, by, bw, bh);

        const tag = `${box.label} ${(box.score * 100).toFixed(0)}%`;
        ctx.font = 'bold 11px system-ui, sans-serif';
        const tw = ctx.measureText(tag).width + 10;
        const ly = Math.max(0, by - 18);
        ctx.fillStyle = box.color || '#2563eb';
        ctx.fillRect(bx, ly, tw, 18);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(tag, bx + 5, ly + 13);
      }
    };
    img.src = inputImageUrl;
  }, [result.visualKind, inputImageUrl, visibleDetections]);

  // Adaptive Chart.js rendering for EVERY output visualKind
  useEffect(() => {
    const canvas = chartCanvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const tickColor = isDark ? '#94a3b8' : '#475569';
    const gridColor = isDark ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';
    let cfg: ChartConfiguration<'bar'> | ChartConfiguration<'doughnut'> | ChartConfiguration<'line'> | null = null;

    if (result.visualKind === 'segmentation' && result.segments.length > 0) {
      const top = result.segments.slice(0, 12);
      cfg =
        chartType === 'doughnut'
          ? {
              type: 'doughnut',
              data: {
                labels: top.map((s) => `${s.label} (${s.percent}%)`),
                datasets: [
                  {
                    data: top.map((s) => s.percent),
                    backgroundColor: top.map((s) => s.color),
                    borderWidth: 1,
                    borderColor: isDark ? '#0f172a' : '#ffffff',
                  },
                ],
              },
              options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '58%',
                plugins: {
                  legend: { position: 'right', labels: { color: tickColor, font: { size: 10 }, boxWidth: 12 } },
                },
              },
            } satisfies ChartConfiguration<'doughnut'>
          : {
              type: 'bar',
              data: {
                labels: top.map((s) => s.label),
                datasets: [
                  {
                    label: 'Quota area immagine (%)',
                    data: top.map((s) => s.percent),
                    backgroundColor: top.map((s) => s.color),
                    borderRadius: 6,
                    barThickness: 18,
                  },
                ],
              },
              options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                  x: { min: 0, max: 100, ticks: { color: tickColor, callback: (v) => `${v}%` }, grid: { color: gridColor } },
                  y: { ticks: { color: tickColor, font: { size: 11 } }, grid: { display: false } },
                },
              },
            };
    } else if (result.visualKind === 'detection' && visibleDetections.length > 0) {
      // Aggregate detected classes or list top boxes
      const top = visibleDetections.slice(0, 10);
      cfg = {
        type: 'bar',
        data: {
          labels: top.map((d, i) => `${d.label} #${i + 1}`),
          datasets: [
            {
              label: 'Confidenza rilevazione (%)',
              data: top.map((d) => Number((d.score * 100).toFixed(1))),
              backgroundColor: top.map((d) => d.color),
              borderRadius: 6,
              barThickness: 18,
            },
          ],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { min: 0, max: 100, ticks: { color: tickColor, callback: (v) => `${v}%` }, grid: { color: gridColor } },
            y: { ticks: { color: tickColor, font: { size: 11 } }, grid: { display: false } },
          },
        },
      };
    } else if (result.visualKind === 'image_out' && result.outputHistogram) {
      cfg = {
        type: 'line',
        data: {
          labels: result.outputHistogram.bins,
          datasets: [
            {
              label: 'Rosso',
              data: result.outputHistogram.r,
              borderColor: '#ef4444',
              backgroundColor: 'rgba(239,68,68,0.12)',
              tension: 0.3,
              fill: true,
              pointRadius: 1.5,
            },
            {
              label: 'Verde',
              data: result.outputHistogram.g,
              borderColor: '#22c55e',
              backgroundColor: 'rgba(34,197,94,0.12)',
              tension: 0.3,
              fill: true,
              pointRadius: 1.5,
            },
            {
              label: 'Blu',
              data: result.outputHistogram.b,
              borderColor: '#3b82f6',
              backgroundColor: 'rgba(59,130,246,0.12)',
              tension: 0.3,
              fill: true,
              pointRadius: 1.5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { color: tickColor, font: { size: 10 } } } },
          scales: {
            x: { ticks: { color: tickColor, font: { size: 9 } }, grid: { color: gridColor } },
            y: { ticks: { color: tickColor, font: { size: 9 }, callback: (v) => `${v}%` }, grid: { color: gridColor } },
          },
        },
      };
    } else if (result.visualKind === 'embedding' && result.embeddingStats) {
      cfg = {
        type: 'bar',
        data: {
          labels: result.embeddingStats.bins,
          datasets: [
            {
              label: `Distribuzione ${result.embeddingStats.dim} dimensioni`,
              data: result.embeddingStats.counts,
              backgroundColor: '#2563eb',
              borderRadius: 4,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: tickColor, font: { size: 9 } }, grid: { display: false } },
            y: { ticks: { color: tickColor, font: { size: 10 } }, grid: { color: gridColor } },
          },
        },
      };
    } else if (result.visualKind === 'nlp_qa' && result.tokenCurves) {
      cfg = {
        type: 'line',
        data: {
          labels: result.tokenCurves.tokens,
          datasets: [
            {
              label: 'Prob. Inizio risposta (%)',
              data: result.tokenCurves.startProbs,
              borderColor: '#2563eb',
              backgroundColor: 'rgba(37,99,235,0.16)',
              tension: 0.25,
              fill: true,
            },
            {
              label: 'Prob. Fine risposta (%)',
              data: result.tokenCurves.endProbs,
              borderColor: '#16a34a',
              backgroundColor: 'rgba(22,163,74,0.12)',
              tension: 0.25,
              fill: true,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { color: tickColor, font: { size: 10 } } } },
          scales: {
            x: { ticks: { color: tickColor, font: { size: 9 } }, grid: { display: false } },
            y: { ticks: { color: tickColor, font: { size: 9 }, callback: (v) => `${v}%` }, grid: { color: gridColor } },
          },
        },
      };
    } else if (result.topPredictions.length > 0) {
      const top = result.topPredictions.slice(0, 8);
      cfg =
        chartType === 'doughnut'
          ? {
              type: 'doughnut',
              data: {
                labels: top.map((p) => p.label),
                datasets: [
                  {
                    data: top.map((p) => Number((p.prob * 100).toFixed(1))),
                    backgroundColor: top.map((p, i) => (i === 0 ? '#2563eb' : p.color)),
                    borderWidth: 1,
                    borderColor: isDark ? '#0f172a' : '#ffffff',
                  },
                ],
              },
              options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '58%',
                plugins: {
                  legend: { position: 'right', labels: { color: tickColor, font: { size: 10 }, boxWidth: 12 } },
                },
              },
            } satisfies ChartConfiguration<'doughnut'>
          : {
              type: 'bar',
              data: {
                labels: top.map((p) => p.label),
                datasets: [
                  {
                    label: 'Probabilità (%)',
                    data: top.map((p) => Number((p.prob * 100).toFixed(1))),
                    backgroundColor: top.map((_, i) => (i === 0 ? '#2563eb' : isDark ? '#334155' : '#cbd5e1')),
                    borderRadius: 6,
                    barThickness: 18,
                  },
                ],
              },
              options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                  x: { min: 0, max: 100, ticks: { color: tickColor, callback: (v) => `${v}%` }, grid: { color: gridColor } },
                  y: { ticks: { color: tickColor, font: { size: 11 } }, grid: { display: false } },
                },
              },
            };
    }

    if (cfg) {
      chartRef.current = new Chart(canvas, cfg as ChartConfiguration);
    }
    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [result, visibleDetections, chartType, isDark]);

  const handleRefreshLabels = async () => {
    if (result.dataset.id === 'none' || refreshingLabels) return;
    setRefreshingLabels(true);
    try {
      await loadOutputDataset(result.dataset.id, true);
      onDatasetRefreshed?.();
    } finally {
      setRefreshingLabels(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Dataset Class / Output Contract Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/80 px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
        <div className="min-w-0">
          <p className="font-semibold text-slate-900 dark:text-slate-100">
            Dataset output: {result.dataset.name}
          </p>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            {result.dataset.labels.length > 0
              ? `${result.dataset.labels.length} etichette caricate (${
                  result.dataset.source === 'remote-cached' || result.dataset.source === 'remote-live'
                    ? 'scaricate da GitHub'
                    : 'specifica integrata'
                })`
              : `Output tensore nativo · ${result.outputs.map((o) => `${o.name} [${o.dims.join('×')}]`).join(', ')}`}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {(result.visualKind === 'classification' || result.visualKind === 'segmentation') && (
            <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5 dark:border-slate-700 dark:bg-slate-900">
              <button
                type="button"
                onClick={() => setChartType('bar')}
                className={`h-6 rounded px-2 text-[11px] font-medium ${
                  chartType === 'bar'
                    ? 'bg-slate-900 text-white dark:bg-blue-600'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Barre
              </button>
              <button
                type="button"
                onClick={() => setChartType('doughnut')}
                className={`h-6 rounded px-2 text-[11px] font-medium ${
                  chartType === 'doughnut'
                    ? 'bg-slate-900 text-white dark:bg-blue-600'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Ciambella
              </button>
            </div>
          )}

          {result.dataset.id !== 'none' && (
            <button
              type="button"
              disabled={refreshingLabels}
              onClick={() => void handleRefreshLabels()}
              className="inline-flex h-7 items-center gap-1 rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <RefreshCw className={`h-3 w-3 ${refreshingLabels ? 'animate-spin' : ''}`} />
              <span>Aggiorna classi</span>
            </button>
          )}
        </div>
      </div>

      {/* Primary KPI summary */}
      <div className="grid grid-cols-3 divide-x divide-slate-200 rounded-lg border border-emerald-200 bg-emerald-50/50 dark:divide-slate-800 dark:border-emerald-900/50 dark:bg-emerald-950/20">
        <div className="p-3">
          <p className="text-[10px] text-slate-500">
            {result.visualKind === 'detection'
              ? 'Oggetti rilevati'
              : result.visualKind === 'segmentation'
                ? 'Segmento dominante'
                : result.visualKind === 'embedding'
                  ? 'Norma L2 embedding'
                  : 'Top output'}
          </p>
          <p className="mt-0.5 truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
            {result.visualKind === 'detection'
              ? `${visibleDetections.length} box`
              : result.visualKind === 'segmentation'
                ? result.segments[0]?.label ?? '—'
                : result.visualKind === 'embedding'
                  ? result.embeddingStats?.l2Norm.toFixed(2) ?? '—'
                  : result.visualKind === 'image_out'
                    ? `${result.outputImageDims?.[0] ?? 0}×${result.outputImageDims?.[1] ?? 0} px`
                    : result.topPredictions[0]?.label ?? `${result.outputs.length} tensori`}
          </p>
        </div>
        <div className="p-3">
          <p className="text-[10px] text-slate-500">
            {result.visualKind === 'segmentation'
              ? 'Copertura area'
              : result.visualKind === 'embedding'
                ? 'Dimensioni'
                : 'Confidenza'}
          </p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {result.visualKind === 'segmentation'
              ? `${result.segments[0]?.percent ?? 0}%`
              : result.visualKind === 'embedding'
                ? `${result.embeddingStats?.dim ?? 0}-dim`
                : result.visualKind === 'detection'
                  ? visibleDetections[0]
                    ? `${(visibleDetections[0].score * 100).toFixed(1)}%`
                    : '—'
                  : result.topPredictions[0]
                    ? `${(result.topPredictions[0].prob * 100).toFixed(1)}%`
                    : '—'}
          </p>
        </div>
        <div className="p-3">
          <p className="text-[10px] text-slate-500">Latenza WASM reale</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {result.latencyMs.toFixed(1)} ms
          </p>
        </div>
      </div>

      {/* 1. OBJECT DETECTION CANVAS WITH BOUNDING BOXES */}
      {result.visualKind === 'detection' && (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-3 text-[11px] text-slate-600 dark:text-slate-400">
            <span>Soglia confidenza box: <strong>{Math.round(detThreshold * 100)}%</strong></span>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={detThreshold}
              onChange={(e) => setDetThreshold(Number(e.target.value))}
              className="w-40 accent-blue-600"
            />
          </div>
          <canvas
            ref={detCanvasRef}
            className="w-full rounded-lg border border-slate-200 bg-slate-950 dark:border-slate-700"
          />
          {visibleDetections.length === 0 ? (
            <p className="text-center text-xs text-slate-500">
              Nessun oggetto sopra la soglia del {Math.round(detThreshold * 100)}%. Prova ad abbassare lo slider o caricare un’altra immagine.
            </p>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {visibleDetections.slice(0, 12).map((d, i) => (
                <span
                  key={i}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: d.color }} />
                  {d.label} <span className="font-mono text-slate-500">{(d.score * 100).toFixed(0)}%</span>
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* 2. SEMANTIC SEGMENTATION MASK + OVERLAY */}
      {result.visualKind === 'segmentation' && result.segmentationMaskDataUrl && (
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-3 text-[11px] text-slate-600 dark:text-slate-400">
            <span>Opacità maschera: <strong>{Math.round(segOpacity * 100)}%</strong></span>
            <input
              type="range"
              min={0.1}
              max={1}
              step={0.05}
              value={segOpacity}
              onChange={(e) => setSegOpacity(Number(e.target.value))}
              className="w-40 accent-blue-600"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="relative overflow-hidden rounded-lg border border-slate-200 bg-slate-900 dark:border-slate-700">
              {inputImageUrl && (
                <img src={inputImageUrl} alt="Ingresso" className="aspect-[4/3] w-full object-cover" />
              )}
              <img
                src={result.segmentationMaskDataUrl}
                alt="Overlay segmentazione"
                className="pointer-events-none absolute inset-0 h-full w-full object-cover"
                style={{ opacity: segOpacity }}
              />
            </div>
            <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-950 dark:border-slate-700">
              <img
                src={result.segmentationMaskDataUrl}
                alt="Maschera segmenti pura"
                className="aspect-[4/3] w-full object-contain"
              />
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {result.segments.slice(0, 12).map((s) => (
              <span
                key={s.classId}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: s.color }} />
                {s.label} <span className="font-mono text-slate-500">{s.percent}%</span>
              </span>
            ))}
          </div>
        </div>
      )}

      {/* 3. IMAGE-TO-IMAGE (STYLE / SUPER RESOLUTION) */}
      {result.visualKind === 'image_out' && result.outputImageDataUrl && (
        <div className="grid grid-cols-2 gap-3">
          <div>
            <p className="mb-1 text-[10px] font-medium text-slate-500">Originale</p>
            {inputImageUrl && (
              <img src={inputImageUrl} alt="Originale" className="aspect-[4/3] w-full rounded-lg border border-slate-200 object-cover dark:border-slate-700" />
            )}
          </div>
          <div>
            <p className="mb-1 text-[10px] font-medium text-slate-500">
              Output ONNX ({result.outputImageDims?.[0]}×{result.outputImageDims?.[1]})
            </p>
            <img src={result.outputImageDataUrl} alt="Output ONNX" className="aspect-[4/3] w-full rounded-lg border border-emerald-300 bg-slate-900 object-contain" />
          </div>
        </div>
      )}

      {/* 4. NLP EXTRACTED SPAN */}
      {result.visualKind === 'nlp_qa' && result.tokenCurves && (
        <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-3 text-xs dark:border-blue-900/50 dark:bg-blue-950/30">
          <p className="text-[10px] font-semibold uppercase tracking-wide text-blue-700 dark:text-blue-300">
            Span risposta estratto dal modello
          </p>
          <p className="mt-1 font-medium text-slate-900 dark:text-slate-100">
            {result.tokenCurves.extractedSpan}
          </p>
        </div>
      )}

      {/* 5. CLASSIFIER TAG CHIPS */}
      {(result.visualKind === 'classification' || result.visualKind === 'nlp_class') && result.topPredictions.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {result.topPredictions.slice(0, 6).map((p, idx) => (
            <span
              key={p.index}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium ${
                idx === 0
                  ? 'border-blue-300 bg-blue-50 text-blue-900 dark:border-blue-800 dark:bg-blue-950/40 dark:text-blue-200'
                  : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
              }`}
            >
              <span>{p.label}</span>
              <span className="font-mono text-[10px] opacity-75">{(p.prob * 100).toFixed(1)}%</span>
            </span>
          ))}
        </div>
      )}

      {/* Adaptive Chart.js container */}
      {(result.topPredictions.length > 0 ||
        result.segments.length > 0 ||
        visibleDetections.length > 0 ||
        Boolean(result.outputHistogram) ||
        Boolean(result.embeddingStats) ||
        Boolean(result.tokenCurves)) && (
        <div className="h-60 w-full rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950/50">
          <canvas ref={chartCanvasRef} />
        </div>
      )}

      {/* Raw tensor contract footer */}
      <div className="space-y-1 border-t border-slate-200 pt-3 text-[11px] dark:border-slate-800">
        <p className="font-semibold text-slate-700 dark:text-slate-300">Tensori reali I/O eseguiti</p>
        {result.inputSummary.map((inp) => (
          <div key={`in-${inp.name}`} className="flex items-center justify-between gap-2 font-mono text-[10.5px] text-slate-600 dark:text-slate-400">
            <span className="truncate">IN · {inp.name} ({inp.type})</span>
            <span>[{inp.dims.join(', ')}]</span>
          </div>
        ))}
        {result.outputs.map((out) => (
          <div key={`out-${out.name}`} className="flex items-center justify-between gap-2 font-mono text-[10.5px] text-slate-800 dark:text-slate-200">
            <span className="truncate">OUT · {out.name} ({out.type})</span>
            <span>[{out.dims.join(', ')}] · {out.min.toFixed(2)}..{out.max.toFixed(2)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
