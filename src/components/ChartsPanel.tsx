import { useEffect, useMemo, useRef } from 'react';
import {
  ArcElement,
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  ChartConfiguration,
  DoughnutController,
  Filler,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  RadarController,
  RadialLinearScale,
  Tooltip,
} from 'chart.js';
import { Pause, Play, RefreshCw } from 'lucide-react';
import {
  ChartViewMode,
  DistributionChartType,
  InferenceResult,
  LiveMetricPoint,
  OnnxModelPreset,
  TrendForecast,
  UserPreferences,
} from '../types';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  BarController,
  BarElement,
  RadarController,
  RadialLinearScale,
  DoughnutController,
  ArcElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
  Filler,
);

interface ChartsPanelProps {
  mode: ChartViewMode;
  onModeChange: (mode: ChartViewMode) => void;
  distributionType: DistributionChartType;
  onDistributionTypeChange: (type: DistributionChartType) => void;
  liveHistory: LiveMetricPoint[];
  latestInference: InferenceResult | null;
  activePreset: OnnxModelPreset | null;
  customClassLabels?: string[];
  forecast: TrendForecast | null;
  forecastDocName: string;
  preferences: UserPreferences;
  isLiveRunning: boolean;
  onToggleLive: () => void;
  onTriggerSample: () => void;
  expanded?: boolean;
}

export function ChartsPanel({
  mode,
  onModeChange,
  distributionType,
  onDistributionTypeChange,
  liveHistory,
  latestInference,
  activePreset,
  customClassLabels,
  forecast,
  forecastDocName,
  preferences,
  isLiveRunning,
  onToggleLive,
  onTriggerSample,
  expanded = false,
}: ChartsPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);

  const isDark = preferences.theme === 'dark';

  const chartPalette = useMemo(() => {
    const accentMap = {
      cobalt: isDark ? '#60A5FA' : '#1D4ED8',
      teal: isDark ? '#2DD4BF' : '#0F766E',
      slate: isDark ? '#CBD5E1' : '#334155',
      amber: isDark ? '#FBBF24' : '#B45309',
    };
    return {
      primary: accentMap[preferences.accent],
      risk: isDark ? '#F87171' : '#DC2626',
      coherence: isDark ? '#34D399' : '#059669',
      forecast: isDark ? '#FBBF24' : '#D97706',
      text: isDark ? '#CBD5E1' : '#334155',
      muted: isDark ? '#94A3B8' : '#64748B',
      grid: isDark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(15, 23, 42, 0.07)',
      tooltipBg: isDark ? '#0F172A' : '#0F172A',
      tooltipBorder: isDark ? '#334155' : '#1E293B',
    };
  }, [isDark, preferences.accent]);

  const classLabels = useMemo(() => {
    if (activePreset) return activePreset.classes.map((c) => c.label);
    if (customClassLabels && customClassLabels.length > 0) {
      const count = latestInference?.probabilities.length ?? customClassLabels.length;
      return Array.from({ length: count }, (_, i) => customClassLabels[i] ?? `Classe ${i + 1}`);
    }
    const count = latestInference?.probabilities.length ?? 4;
    return Array.from({ length: count }, (_, i) => `Classe ${i + 1}`);
  }, [activePreset, customClassLabels, latestInference]);

  const classColors = useMemo(() => {
    if (activePreset) return activePreset.classes.map((c) => c.color);
    const palette = ['#16A34A', '#2563EB', '#D97706', '#DC2626', '#7C3AED', '#0D9488', '#DB2777', '#4F46E5'];
    return classLabels.map((_, i) => palette[i % palette.length]);
  }, [activePreset, classLabels]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const animDuration = preferences.smoothAnimations ? 320 : 0;
    const baseFont = {
      family: '"Plus Jakarta Sans", system-ui, sans-serif',
      size: 11,
    };

    const commonTooltip = {
      backgroundColor: chartPalette.tooltipBg,
      borderColor: chartPalette.tooltipBorder,
      borderWidth: 1,
      titleColor: '#F8FAFC',
      bodyColor: '#E2E8F0',
      padding: 10,
      cornerRadius: 8,
      displayColors: true,
      titleFont: { ...baseFont, weight: 600 as const },
      bodyFont: { family: '"JetBrains Mono", monospace', size: 11 },
    };

    let config: ChartConfiguration;

    if (mode === 'realtime') {
      const labels = liveHistory.map((p) => p.label);
      const confidenceData = liveHistory.map((p) => Number(p.confidence.toFixed(1)));
      const riskData = liveHistory.map((p) => Number(p.riskScore.toFixed(1)));
      const coherenceData = liveHistory.map((p) => Number(p.coherence.toFixed(1)));
      const thresholdLine = liveHistory.map(() => Number((preferences.confidenceThreshold * 100).toFixed(0)));

      config = {
        type: 'line',
        data: {
          labels,
          datasets: [
            {
              label: 'Confidenza %',
              data: confidenceData,
              borderColor: chartPalette.primary,
              backgroundColor: isDark ? 'rgba(96, 165, 250, 0.14)' : 'rgba(29, 78, 216, 0.08)',
              fill: true,
              tension: 0.32,
              borderWidth: 2,
              pointRadius: 3,
              pointHoverRadius: 5,
              pointBackgroundColor: chartPalette.primary,
            },
            {
              label: 'Rischio %',
              data: riskData,
              borderColor: chartPalette.risk,
              backgroundColor: 'transparent',
              tension: 0.32,
              borderWidth: 1.8,
              pointRadius: 2.5,
              pointHoverRadius: 5,
              pointBackgroundColor: chartPalette.risk,
            },
            {
              label: 'Coerenza %',
              data: coherenceData,
              borderColor: chartPalette.coherence,
              backgroundColor: 'transparent',
              tension: 0.32,
              borderWidth: 1.6,
              borderDash: [4, 3],
              pointRadius: 2,
              pointHoverRadius: 4,
              pointBackgroundColor: chartPalette.coherence,
            },
            {
              label: `Soglia (${Math.round(preferences.confidenceThreshold * 100)}%)`,
              data: thresholdLine,
              borderColor: isDark ? 'rgba(248, 250, 252, 0.25)' : 'rgba(15, 23, 42, 0.22)',
              borderDash: [6, 6],
              borderWidth: 1,
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: animDuration },
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: {
              display: preferences.showChartLegend,
              position: 'top',
              align: 'start',
              labels: {
                color: chartPalette.text,
                boxWidth: 10,
                boxHeight: 10,
                usePointStyle: true,
                pointStyle: 'circle',
                font: baseFont,
                padding: 14,
              },
            },
            tooltip: {
              ...commonTooltip,
              callbacks: {
                afterBody: (items) => {
                  const idx = items[0]?.dataIndex;
                  if (idx === undefined || !liveHistory[idx]) return '';
                  return `Latenza ONNX: ${liveHistory[idx].latencyMs.toFixed(2)} ms`;
                },
              },
            },
          },
          scales: {
            x: {
              grid: { display: false },
              ticks: { color: chartPalette.muted, font: { family: '"JetBrains Mono", monospace', size: 10 }, maxTicksLimit: 8 },
            },
            y: {
              min: 0,
              max: 100,
              grid: { display: preferences.showChartGrid, color: chartPalette.grid },
              ticks: {
                color: chartPalette.muted,
                font: { family: '"JetBrains Mono", monospace', size: 10 },
                callback: (val) => `${val}%`,
              },
            },
          },
        },
      };
    } else if (mode === 'distribution') {
      const probs = (latestInference?.probabilities ?? [0.25, 0.25, 0.25, 0.25]).map((p) =>
        Number((p * 100).toFixed(1)),
      );
      const colors = classColors.slice(0, probs.length);

      if (distributionType === 'radar') {
        config = {
          type: 'radar',
          data: {
            labels: classLabels,
            datasets: [
              {
                label: 'Probabilità ONNX (%)',
                data: probs,
                borderColor: chartPalette.primary,
                backgroundColor: isDark ? 'rgba(96, 165, 250, 0.2)' : 'rgba(29, 78, 216, 0.14)',
                borderWidth: 2,
                pointBackgroundColor: colors,
                pointRadius: 4,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: animDuration },
            plugins: {
              legend: { display: preferences.showChartLegend, labels: { color: chartPalette.text, font: baseFont } },
              tooltip: commonTooltip,
            },
            scales: {
              r: {
                min: 0,
                max: 100,
                angleLines: { color: chartPalette.grid },
                grid: { display: preferences.showChartGrid, color: chartPalette.grid },
                pointLabels: { color: chartPalette.text, font: { ...baseFont, weight: 500 } },
                ticks: {
                  color: chartPalette.muted,
                  backdropColor: 'transparent',
                  stepSize: 25,
                  font: { family: '"JetBrains Mono", monospace', size: 10 },
                },
              },
            },
          },
        };
      } else if (distributionType === 'doughnut') {
        const doughnutConfig: ChartConfiguration<'doughnut'> = {
          type: 'doughnut',
          data: {
            labels: classLabels,
            datasets: [
              {
                data: probs,
                backgroundColor: colors,
                borderColor: isDark ? '#0F172A' : '#FFFFFF',
                borderWidth: 2,
                hoverOffset: 8,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '64%',
            animation: { duration: animDuration },
            plugins: {
              legend: {
                display: preferences.showChartLegend,
                position: 'right',
                labels: {
                  color: chartPalette.text,
                  usePointStyle: true,
                  pointStyle: 'circle',
                  padding: 16,
                  font: baseFont,
                },
              },
              tooltip: {
                ...commonTooltip,
                callbacks: {
                  label: (item) => ` ${item.label}: ${item.formattedValue}%`,
                },
              },
            },
          },
        };
        config = doughnutConfig as unknown as ChartConfiguration;
      } else {
        config = {
          type: 'bar',
          data: {
            labels: classLabels,
            datasets: [
              {
                label: 'Probabilità (%)',
                data: probs,
                backgroundColor: colors,
                borderRadius: 6,
                barPercentage: 0.56,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: animDuration },
            plugins: {
              legend: { display: false },
              tooltip: {
                ...commonTooltip,
                callbacks: {
                  label: (item) => ` Probabilità ONNX: ${item.formattedValue}%`,
                },
              },
            },
            scales: {
              x: {
                grid: { display: false },
                ticks: { color: chartPalette.text, font: { ...baseFont, weight: 500 } },
              },
              y: {
                min: 0,
                max: 100,
                grid: { display: preferences.showChartGrid, color: chartPalette.grid },
                ticks: {
                  color: chartPalette.muted,
                  font: { family: '"JetBrains Mono", monospace', size: 10 },
                  callback: (v) => `${v}%`,
                },
              },
            },
          },
        };
      }
    } else if (mode === 'features') {
      const top = (latestInference?.contributions ?? []).slice(0, 8);
      const labels = top.map((c) => c.label);
      const impacts = top.map((c) => Number((c.impact * 100).toFixed(2)));
      const bg = impacts.map((v) => (v >= 0 ? chartPalette.primary : chartPalette.risk));

      config = {
        type: 'bar',
        data: {
          labels,
          datasets: [
            {
              label: 'Impatto sulla classe (%)',
              data: impacts,
              backgroundColor: bg,
              borderRadius: 4,
              barPercentage: 0.62,
            },
          ],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: animDuration },
          plugins: {
            legend: { display: false },
            tooltip: {
              ...commonTooltip,
              callbacks: {
                label: (item) => {
                  const val = Number(item.raw);
                  return ` Impatto: ${val >= 0 ? '+' : ''}${val.toFixed(2)}%`;
                },
              },
            },
          },
          scales: {
            x: {
              grid: { display: preferences.showChartGrid, color: chartPalette.grid },
              ticks: {
                color: chartPalette.muted,
                font: { family: '"JetBrains Mono", monospace', size: 10 },
                callback: (v) => `${Number(v) >= 0 ? '+' : ''}${v}%`,
              },
            },
            y: {
              grid: { display: false },
              ticks: { color: chartPalette.text, font: baseFont },
            },
          },
        },
      };
    } else {
      // Trend & linear forecast
      const hist = forecast?.historical ?? [];
      const proj = forecast?.projected ?? [];
      const labels = [...hist.map((h) => h.label), ...proj.map((p) => p.label)];
      const histSeries: Array<number | null> = [...hist.map((h) => h.value), ...proj.map(() => null)];
      const projSeries: Array<number | null> = [
        ...hist.slice(0, -1).map(() => null),
        hist.length > 0 ? hist[hist.length - 1].value : null,
        ...proj.map((p) => p.value),
      ];

      config = {
        type: 'line',
        data: {
          labels: labels.length > 0 ? labels : ['Nessun dato'],
          datasets: [
            {
              label: forecastDocName ? `Storico (${forecastDocName})` : 'Serie storica',
              data: histSeries.length > 0 ? histSeries : [0],
              borderColor: chartPalette.primary,
              backgroundColor: isDark ? 'rgba(96, 165, 250, 0.14)' : 'rgba(29, 78, 216, 0.08)',
              fill: true,
              tension: 0.25,
              borderWidth: 2,
              pointRadius: 3.5,
              pointBackgroundColor: chartPalette.primary,
            },
            {
              label: 'Proiezione lineare',
              data: projSeries.length > 0 ? projSeries : [null],
              borderColor: chartPalette.forecast,
              borderDash: [5, 5],
              backgroundColor: 'transparent',
              tension: 0.2,
              borderWidth: 2,
              pointRadius: 4,
              pointBackgroundColor: chartPalette.forecast,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: animDuration },
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: {
              display: preferences.showChartLegend,
              position: 'top',
              align: 'start',
              labels: { color: chartPalette.text, usePointStyle: true, font: baseFont },
            },
            tooltip: commonTooltip,
          },
          scales: {
            x: {
              grid: { display: false },
              ticks: { color: chartPalette.muted, font: { family: '"JetBrains Mono", monospace', size: 10 } },
            },
            y: {
              grid: { display: preferences.showChartGrid, color: chartPalette.grid },
              ticks: { color: chartPalette.muted, font: { family: '"JetBrains Mono", monospace', size: 10 } },
            },
          },
        },
      };
    }

    chartRef.current = new Chart(ctx, config);

    return () => {
      chartRef.current?.destroy();
      chartRef.current = null;
    };
  }, [
    mode,
    distributionType,
    liveHistory,
    latestInference,
    forecast,
    forecastDocName,
    preferences.showChartGrid,
    preferences.showChartLegend,
    preferences.smoothAnimations,
    preferences.confidenceThreshold,
    chartPalette,
    classLabels,
    classColors,
    isDark,
  ]);

  const modeTabs: Array<{ id: ChartViewMode; label: string }> = [
    { id: 'realtime', label: 'Tempo reale' },
    { id: 'distribution', label: 'Distribuzione' },
    { id: 'features', label: 'Contributi' },
    { id: 'trend', label: 'Previsione' },
  ];

  const subtitle =
    mode === 'realtime'
      ? `Metriche inferenza ONNX aggiornate in locale · ${liveHistory.length} rilevazioni`
      : mode === 'distribution'
        ? `Probabilità calcolate dal modello "${latestInference?.modelName ?? 'Locale'}" (T=${preferences.softmaxTemperature.toFixed(1)})`
        : mode === 'features'
          ? 'Peso delle caratteristiche di ingresso sulla classe prevista'
          : forecast
            ? `Regressione lineare su ${forecastDocName} · R² ${(forecast.rSquared * 100).toFixed(0)}%`
            : 'Carica un file CSV, JSON o testo con valori numerici per la proiezione';

  return (
    <section className="flex h-full flex-col rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Visualizzazione metriche
          </h2>
          <p className="mt-0.5 truncate text-xs text-slate-500 dark:text-slate-400">
            {subtitle}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            {modeTabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => onModeChange(tab.id)}
                className={`whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  mode === tab.id
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {mode === 'realtime' && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={onToggleLive}
                className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-200 px-2.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                title={isLiveRunning ? 'Metti in pausa aggiornamento automatico' : 'Avvia aggiornamento automatico'}
              >
                {isLiveRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isLiveRunning ? 'Pausa' : 'Avvia'}</span>
              </button>
              <button
                type="button"
                onClick={onTriggerSample}
                className="inline-flex h-8 w-8 items-center justify-center shrink-0 rounded-lg border border-slate-200 text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                title="Esegui nuova inferenza adesso"
                aria-label="Esegui nuova inferenza adesso"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {mode === 'distribution' && (
            <div className="flex items-center rounded-lg border border-slate-200 p-0.5 dark:border-slate-700">
              {(['bar', 'radar', 'doughnut'] as DistributionChartType[]).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => onDistributionTypeChange(t)}
                  className={`whitespace-nowrap shrink-0 rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                    distributionType === t
                      ? 'bg-accent-soft text-accent'
                      : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t === 'bar' ? 'Barre' : t === 'radar' ? 'Radar' : 'Ciambella'}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className={`relative flex-1 px-5 py-4 ${expanded ? 'min-h-[420px]' : 'min-h-[300px]'}`}>
        {mode === 'trend' && !forecast ? (
          <div className="flex h-full min-h-[260px] flex-col items-center justify-center text-center">
            <p className="text-sm font-medium text-slate-700 dark:text-slate-300">
              Nessuna serie numerica sufficiente
            </p>
            <p className="mt-1 max-w-sm text-xs text-slate-500 dark:text-slate-400">
              Trascina un file CSV, JSON o un documento con almeno 3 valori numerici per calcolare la proiezione lineare.
            </p>
          </div>
        ) : (
          <canvas ref={canvasRef} />
        )}
      </div>

      {latestInference && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 px-5 py-2.5 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
          <div className="flex flex-wrap items-center gap-2">
            <span>Esito:</span>
            <span className="font-semibold text-slate-800 dark:text-slate-100">
              {latestInference.predictedLabel}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">
              Confidenza {(latestInference.confidence * 100).toFixed(1)}%
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">
              Rischio {(latestInference.riskScore * 100).toFixed(1)}%
            </span>
          </div>
          <span className="font-mono tabular-nums">
            Inferenza: {latestInference.latencyMs.toFixed(2)} ms
          </span>
        </div>
      )}
    </section>
  );
}
