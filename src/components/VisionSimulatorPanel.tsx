import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  LinearScale,
  Tooltip,
} from 'chart.js';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Download,
  FilePlus2,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from 'lucide-react';
import { UserPreferences } from '../types';
import { downloadImageAsset, IMAGE_SCENARIOS, ImageScenarioSpec } from '../lib/exampleDatasets';
import {
  analyzeCanvasWithOnnx,
  analyzeImageSourceWithOnnx,
  VisionAnalysisResult,
} from '../lib/visionDecisionEngine';

Chart.register(BarController, BarElement, CategoryScale, LinearScale, Tooltip);

interface VisionSimulatorPanelProps {
  preferences: UserPreferences;
  selectedScenarioId: string | null;
  onScenarioConsumed?: () => void;
  onSendImageToDataset: (url: string, fileName: string) => Promise<void>;
}

interface ObstacleRect {
  lane: 0 | 1 | 2;
  y: number;
  h: number;
}

interface RobotPose {
  x: number;
  y: number;
  angleDeg: number; // -90 = up
  trail: Array<{ x: number; y: number }>;
}

const ACTION_ICONS = [ArrowLeft, ArrowUp, ArrowRight, ArrowDown];

export function VisionSimulatorPanel({
  preferences,
  selectedScenarioId,
  onScenarioConsumed,
  onSendImageToDataset,
}: VisionSimulatorPanelProps) {
  const [domain, setDomain] = useState<'arcade' | 'robot'>('arcade');
  const [activeScenario, setActiveScenario] = useState<ImageScenarioSpec>(IMAGE_SCENARIOS[0]);
  const [customImageUrl, setCustomImageUrl] = useState<string | null>(null);
  const [customImageName, setCustomImageName] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<VisionAnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [sentNotice, setSentNotice] = useState<string | null>(null);

  // Live Arcade Mini-Sim state
  const [isSimRunning, setIsSimRunning] = useState(false);
  const [simScore, setSimScore] = useState(0);
  const [simLastAction, setSimLastAction] = useState<string>('In pausa');
  const [simLatency, setSimLatency] = useState<number>(0);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const shipLaneRef = useRef<0 | 1 | 2>(1);
  const obstaclesRef = useRef<ObstacleRect[]>([
    { lane: 0, y: 12, h: 42 },
    { lane: 2, y: -90, h: 42 },
  ]);
  const simScoreRef = useRef(0);
  const simTickRef = useRef(0);
  const isEvaluatingRef = useRef(false);

  // Robot 2D Arena state
  const [robotPose, setRobotPose] = useState<RobotPose>({
    x: 160,
    y: 168,
    angleDeg: -90,
    trail: [{ x: 160, y: 168 }],
  });
  const [robotSteps, setRobotSteps] = useState<Array<{ action: string; conf: number }>>([]);

  // Probability chart
  const probCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const probChartRef = useRef<Chart | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const scenariosForDomain = useMemo(
    () => IMAGE_SCENARIOS.filter((s) => s.domain === domain),
    [domain],
  );

  // React to scenario selection triggered from the Burger Menu
  useEffect(() => {
    if (!selectedScenarioId) return;
    const found = IMAGE_SCENARIOS.find((s) => s.id === selectedScenarioId);
    if (found) {
      setCustomImageUrl(null);
      setCustomImageName(null);
      setDomain(found.domain);
      setActiveScenario(found);
      setIsSimRunning(false);
      onScenarioConsumed?.();
    }
  }, [selectedScenarioId, onScenarioConsumed]);

  // Keep active scenario synchronized when user toggles Arcade / Robot tabs
  const handleDomainSwitch = (nextDomain: 'arcade' | 'robot') => {
    setDomain(nextDomain);
    setCustomImageUrl(null);
    setCustomImageName(null);
    setIsSimRunning(false);
    const first = IMAGE_SCENARIOS.find((s) => s.domain === nextDomain);
    if (first) setActiveScenario(first);
  };

  const currentImageUrl = customImageUrl ?? activeScenario.imageUrl;
  const currentImageLabel = customImageName ?? activeScenario.fileName;

  // Run real local ONNX vision analysis whenever the selected image or domain changes
  useEffect(() => {
    let cancelled = false;
    async function run() {
      setIsAnalyzing(true);
      setError(null);
      try {
        const res = await analyzeImageSourceWithOnnx(
          currentImageUrl,
          domain,
          preferences,
          currentImageLabel,
        );
        if (!cancelled) {
          setAnalysis(res);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Errore durante l’analisi visiva locale ONNX.',
          );
        }
      } finally {
        if (!cancelled) setIsAnalyzing(false);
      }
    }
    void run();
    return () => {
      cancelled = true;
    };
  }, [
    currentImageUrl,
    currentImageLabel,
    domain,
    preferences.executionBackend,
    preferences.softmaxTemperature,
    preferences.confidenceThreshold,
  ]);

  // Render Chart.js action probability bar chart
  useEffect(() => {
    const canvas = probCanvasRef.current;
    if (!canvas || !analysis) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (probChartRef.current) {
      probChartRef.current.destroy();
      probChartRef.current = null;
    }

    const isDark = preferences.theme === 'dark';
    const labels =
      domain === 'arcade'
        ? ['Sinistra', 'Avanza', 'Destra', 'Frena / Scudo']
        : ['Gira SX', 'Avanza', 'Gira DX', 'Stop / Retro'];
    const colors = ['#2563EB', '#16A34A', '#0F766E', '#DC2626'];
    const probs = analysis.inference.probabilities.map((p) => Number((p * 100).toFixed(1)));

    probChartRef.current = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            data: probs,
            backgroundColor: colors.map((c, idx) =>
              idx === analysis.inference.predictedIndex ? c : `${c}66`,
            ),
            borderRadius: 6,
            barPercentage: 0.58,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: preferences.smoothAnimations ? 260 : 0 },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#0F172A',
            titleColor: '#F8FAFC',
            bodyColor: '#E2E8F0',
            padding: 10,
            cornerRadius: 8,
            callbacks: {
              label: (item) => ` Probabilità ONNX: ${item.formattedValue}%`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: isDark ? '#CBD5E1' : '#334155',
              font: { family: '"Plus Jakarta Sans", sans-serif', size: 11, weight: 500 },
            },
          },
          y: {
            min: 0,
            max: 100,
            grid: {
              display: preferences.showChartGrid,
              color: isDark ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.07)',
            },
            ticks: {
              color: isDark ? '#94A3B8' : '#64748B',
              font: { family: '"JetBrains Mono", monospace', size: 10 },
              callback: (v) => `${v}%`,
            },
          },
        },
      },
    });

    return () => {
      probChartRef.current?.destroy();
      probChartRef.current = null;
    };
  }, [analysis, domain, preferences.theme, preferences.showChartGrid, preferences.smoothAnimations]);

  // Draw Arcade mini-sim frame and run real ONNX inference periodically on the live canvas!
  const drawArcadeFrame = useCallback((ctx: CanvasRenderingContext2D, w: number, h: number) => {
    // Deep navy arcade lane
    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, w, h);

    // Subtle lane dividers
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1.5;
    for (let i = 1; i <= 2; i++) {
      ctx.beginPath();
      ctx.moveTo((w / 3) * i, 0);
      ctx.lineTo((w / 3) * i, h);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Draw bright red-orange obstacle blocks
    const laneW = w / 3;
    for (const obs of obstaclesRef.current) {
      const ox = obs.lane * laneW + 14;
      const ow = laneW - 28;
      ctx.fillStyle = '#EF4444';
      ctx.fillRect(ox, obs.y, ow, obs.h);
      ctx.fillStyle = '#F97316';
      ctx.fillRect(ox + 4, obs.y + 4, ow - 8, obs.h - 16);
    }

    // Draw player craft
    const shipX = shipLaneRef.current * laneW + laneW / 2;
    const shipY = h - 26;
    ctx.fillStyle = '#E2E8F0';
    ctx.beginPath();
    ctx.moveTo(shipX, shipY - 12);
    ctx.lineTo(shipX - 11, shipY + 10);
    ctx.lineTo(shipX + 11, shipY + 10);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#38BDF8';
    ctx.fillRect(shipX - 3, shipY - 2, 6, 6);
  }, []);

  // Paint initial static frame for Arcade sim
  useEffect(() => {
    if (domain !== 'arcade') return;
    const canvas = simCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) drawArcadeFrame(ctx, canvas.width, canvas.height);
  }, [domain, drawArcadeFrame]);

  // Live Arcade loop powered by real local ONNX decisions over canvas pixels
  useEffect(() => {
    if (!isSimRunning || domain !== 'arcade') return;
    let rafId = 0;

    const tick = () => {
      const canvas = simCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const speed = 2.1;
      for (const obs of obstaclesRef.current) {
        obs.y += speed;
        if (obs.y > canvas.height + 10) {
          obs.y = -48 - Math.random() * 60;
          // Ensure at least one lane remains clear
          const occupied = new Set(obstaclesRef.current.filter((o) => o !== obs && o.y < 100).map((o) => o.lane));
          const choices = ([0, 1, 2] as const).filter((l) => !occupied.has(l) || occupied.size < 2);
          obs.lane = choices[Math.floor(Math.random() * choices.length)] ?? 0;
          simScoreRef.current += 1;
          setSimScore(simScoreRef.current);
        }
      }

      drawArcadeFrame(ctx, canvas.width, canvas.height);

      // Every 10 frames (~6Hz) run real ONNX inference directly on the live arcade canvas pixels
      simTickRef.current += 1;
      if (simTickRef.current % 10 === 0 && !isEvaluatingRef.current) {
        isEvaluatingRef.current = true;
        // Create tiny offscreen copy without the player craft so sectors measure obstacles
        const probe = document.createElement('canvas');
        probe.width = 96;
        probe.height = 72;
        const pCtx = probe.getContext('2d');
        if (pCtx) {
          pCtx.drawImage(canvas, 0, 0, probe.width, probe.height);
          void analyzeCanvasWithOnnx(probe, 'arcade', preferences, 'Frame Arcade live')
            .then((res) => {
              const idx = res.inference.predictedIndex;
              setSimLatency(res.inference.latencyMs);
              setSimLastAction(res.inference.predictedLabel);
              const [left, center, right] = res.sectors;

              if (idx === 0 && left.occupancy < 0.45) {
                shipLaneRef.current = 0;
              } else if (idx === 2 && right.occupancy < 0.45) {
                shipLaneRef.current = 2;
              } else if (idx === 1 && center.occupancy < 0.45) {
                shipLaneRef.current = 1;
              } else {
                // Choose lane with lowest real measured hazard/occupancy
                const bestLane = ([left, center, right] as const)
                  .map((s, lane) => ({ lane: lane as 0 | 1 | 2, occ: s.occupancy + s.hazardRatio }))
                  .sort((a, b) => a.occ - b.occ)[0].lane;
                shipLaneRef.current = bestLane;
              }
            })
            .finally(() => {
              isEvaluatingRef.current = false;
            });
        } else {
          isEvaluatingRef.current = false;
        }
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isSimRunning, domain, drawArcadeFrame, preferences]);

  const handleExecuteRobotStep = () => {
    if (!analysis) return;
    const actionIdx = analysis.inference.predictedIndex;
    setRobotPose((prev) => {
      let nextAngle = prev.angleDeg;
      let stepDist = 0;
      if (actionIdx === 0) {
        nextAngle -= 35;
        stepDist = 14;
      } else if (actionIdx === 1) {
        stepDist = 28;
      } else if (actionIdx === 2) {
        nextAngle += 35;
        stepDist = 14;
      } else {
        // Stop / reverse safely
        stepDist = -16;
      }
      const rad = (nextAngle * Math.PI) / 180;
      const nx = Math.max(24, Math.min(296, prev.x + Math.cos(rad) * stepDist));
      const ny = Math.max(24, Math.min(196, prev.y + Math.sin(rad) * stepDist));
      return {
        x: nx,
        y: ny,
        angleDeg: nextAngle,
        trail: [...prev.trail.slice(-18), { x: nx, y: ny }],
      };
    });
    setRobotSteps((prev) => [
      { action: analysis.inference.predictedLabel, conf: analysis.inference.confidence * 100 },
      ...prev.slice(0, 5),
    ]);
  };

  const handleResetRobot = () => {
    setRobotPose({ x: 160, y: 168, angleDeg: -90, trail: [{ x: 160, y: 168 }] });
    setRobotSteps([]);
  };

  const handleCustomImageUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setCustomImageUrl(reader.result);
        setCustomImageName(file.name);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSendToDataset = async () => {
    await onSendImageToDataset(currentImageUrl, currentImageLabel);
    setSentNotice(`"${currentImageLabel}" aggiunto al dataset locale.`);
    window.setTimeout(() => setSentNotice(null), 3200);
  };

  const matchesExpected =
    !customImageUrl &&
    analysis &&
    analysis.inference.predictedIndex === activeScenario.expectedActionIndex;

  const PredictedIcon = ACTION_ICONS[analysis?.inference.predictedIndex ?? 1] ?? ArrowUp;

  return (
    <div className="space-y-5">
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Decisioni su immagini — Arcade e Robot
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Analisi spaziale a 3 settori (Sinistra, Centro, Destra) eseguita interamente in locale dal modello ONNX WebAssembly.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => handleDomainSwitch('arcade')}
              className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                domain === 'arcade'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              Gioco Arcade
            </button>
            <button
              type="button"
              onClick={() => handleDomainSwitch('robot')}
              className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                domain === 'robot'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              Simulatore Robot
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="sr-only"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleCustomImageUpload(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Prova tua immagine</span>
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {sentNotice && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-300">
          {sentNotice}
        </div>
      )}

      {/* Scenario selector cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {scenariosForDomain.map((sc) => {
          const isSelected = !customImageUrl && activeScenario.id === sc.id;
          return (
            <button
              key={sc.id}
              type="button"
              onClick={() => {
                setCustomImageUrl(null);
                setCustomImageName(null);
                setActiveScenario(sc);
              }}
              className={`group flex flex-col overflow-hidden rounded-xl border text-left transition-colors ${
                isSelected
                  ? 'border-blue-600 bg-accent-soft/60 dark:border-blue-400'
                  : 'border-slate-200 bg-white hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-slate-700'
              }`}
            >
              <div className="aspect-[4/3] w-full overflow-hidden bg-slate-100 dark:bg-slate-800">
                <img
                  src={sc.imageUrl}
                  alt={sc.title}
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                />
              </div>
              <div className="p-3.5">
                <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {sc.title}
                </p>
                <p className="mt-1 line-clamp-2 text-xs text-slate-500 dark:text-slate-400">
                  {sc.explanation}
                </p>
                <p className="mt-2 text-[11px] font-medium text-slate-600 dark:text-slate-300">
                  Azione attesa: {sc.expectedAction}
                </p>
              </div>
            </button>
          );
        })}
      </div>

      {/* Main inspection split: 3-Sector Vision Overlay + ONNX Decision & Chart.js */}
      <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12">
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <div className="min-w-0">
              <h2 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                {customImageName ? `Immagine personalizzata: ${customImageName}` : activeScenario.title}
              </h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                {customImageName
                  ? 'Analisi dei pixel suddivisa nei tre settori frontali'
                  : activeScenario.howToEvaluate}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className="whitespace-nowrap shrink-0 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {showOverlay ? 'Nascondi settori' : 'Mostra settori'}
            </button>
          </div>

          <div className="relative aspect-[4/3] w-full overflow-hidden bg-slate-950">
            <img
              src={currentImageUrl}
              alt={currentImageLabel}
              referrerPolicy="no-referrer"
              className="h-full w-full object-cover"
            />
            {showOverlay && analysis && (
              <div className="pointer-events-none absolute inset-x-0 top-[18%] bottom-[18%] grid grid-cols-3 border-y border-white/40">
                {analysis.sectors.map((sec, idx) => {
                  const highRisk = sec.hazardRatio >= 0.25 || sec.occupancy >= 0.52;
                  return (
                    <div
                      key={sec.name}
                      className={`flex flex-col justify-between p-2.5 ${idx > 0 ? 'border-l border-dashed border-white/45' : ''} ${
                        highRisk ? 'bg-red-600/20' : 'bg-emerald-500/12'
                      }`}
                    >
                      <span className="text-[11px] font-semibold text-white drop-shadow-sm">
                        {sec.name}
                      </span>
                      <div className="space-y-0.5 rounded-md bg-slate-950/75 px-2 py-1.5 font-mono text-[10px] text-slate-100 tabular-nums">
                        <div>Ingombro: {Math.round(sec.occupancy * 100)}%</div>
                        <div>Caldo: {Math.round(sec.hazardRatio * 100)}%</div>
                        <div>Libero: {Math.round(sec.clearance * 100)}%</div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 px-5 py-3 dark:border-slate-800">
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Modello: {domain === 'arcade' ? 'Guida Arcade ONNX' : 'Navigazione Robot ONNX'}
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void downloadImageAsset(currentImageUrl, currentImageLabel)}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Scarica</span>
              </button>
              <button
                type="button"
                onClick={() => void handleSendToDataset()}
                className="btn-accent inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium transition-colors"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                <span>Aggiungi al dataset</span>
              </button>
            </div>
          </div>
        </section>

        {/* Right column: ONNX Decision readout + Chart.js probabilities */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Decisione del modello ONNX
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {isAnalyzing
                ? 'Elaborazione dei settori visivi in locale…'
                : analysis
                  ? `Inferenza completata in ${analysis.inference.latencyMs.toFixed(2)} ms · WebAssembly SIMD`
                  : 'Seleziona un’immagine per avviare l’inferenza'}
            </p>
          </div>

          <div className="flex flex-1 flex-col gap-4 p-5">
            {analysis && (
              <>
                <div className="flex items-center gap-3.5 rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-800/50">
                  <div
                    className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-white"
                    style={{ backgroundColor: analysis.inference.predictedColor }}
                  >
                    <PredictedIcon className="h-5 w-5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="text-xs text-slate-500 dark:text-slate-400">Azione consigliata</p>
                    <p className="truncate text-lg font-semibold text-slate-900 dark:text-slate-100">
                      {analysis.inference.predictedLabel}
                    </p>
                    <p className="font-mono text-xs text-slate-600 tabular-nums dark:text-slate-300">
                      Confidenza {(analysis.inference.confidence * 100).toFixed(1)}% · Rischio{' '}
                      {(analysis.inference.riskScore * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>

                {!customImageUrl && (
                  <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                    <CheckCircle2
                      className={`h-4 w-4 shrink-0 ${
                        matchesExpected ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'
                      }`}
                    />
                    <span>
                      {matchesExpected
                        ? `Coerente con la valutazione attesa (${activeScenario.expectedAction}).`
                        : `Atteso: ${activeScenario.expectedAction} · Rilevato: ${analysis.inference.predictedLabel}.`}
                    </span>
                  </div>
                )}

                <div className="h-44 w-full">
                  <canvas ref={probCanvasRef} />
                </div>

                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                  {analysis.explanation}
                </p>
              </>
            )}
          </div>
        </section>
      </div>

      {/* Live interactive Arcade / Robot Mini-Simulator */}
      <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              {domain === 'arcade'
                ? 'Simulatore Arcade in tempo reale (pilota ONNX)'
                : 'Arena 2D Robot mobile (comandi ONNX)'}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {domain === 'arcade'
                ? 'La navicella analizza continuamente i pixel del canvas a 3 corsie tramite il modello ONNX locale e evita gli ostacoli.'
                : 'Esegui un passo per applicare la decisione corrente del modello ONNX (Avanza, Ruota SX/DX, Stop) e osserva la traiettoria.'}
            </p>
          </div>

          <div className="flex items-center gap-2">
            {domain === 'arcade' ? (
              <>
                <button
                  type="button"
                  onClick={() => setIsSimRunning((v) => !v)}
                  className="btn-accent inline-flex h-9 items-center gap-1.5 rounded-lg px-3.5 text-xs font-medium transition-colors"
                >
                  {isSimRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  <span>{isSimRunning ? 'Pausa simulazione' : 'Avvia simulazione'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    simScoreRef.current = 0;
                    setSimScore(0);
                    shipLaneRef.current = 1;
                    obstaclesRef.current = [
                      { lane: 0, y: 12, h: 42 },
                      { lane: 2, y: -90, h: 42 },
                    ];
                  }}
                  className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                  aria-label="Reimposta simulatore arcade"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleExecuteRobotStep}
                  disabled={!analysis}
                  className="btn-accent inline-flex h-9 items-center gap-1.5 rounded-lg px-3.5 text-xs font-medium transition-colors disabled:opacity-40"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Esegui comando ONNX</span>
                </button>
                <button
                  type="button"
                  onClick={handleResetRobot}
                  className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Azzera</span>
                </button>
              </>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 items-center gap-6 p-5 md:grid-cols-[320px_1fr]">
          {domain === 'arcade' ? (
            <canvas
              ref={simCanvasRef}
              width={320}
              height={220}
              className="w-full max-w-[320px] rounded-xl border border-slate-200 dark:border-slate-700"
            />
          ) : (
            <svg
              viewBox="0 0 320 220"
              className="w-full max-w-[320px] rounded-xl border border-slate-200 bg-slate-50 dark:border-slate-700 dark:bg-slate-950"
              aria-label="Mappa arena simulatore robot"
            >
              {/* Grid lines */}
              {[40, 80, 120, 160, 200, 240, 280].map((x) => (
                <line key={`gx-${x}`} x1={x} y1={0} x2={x} y2={220} stroke="currentColor" className="text-slate-200 dark:text-slate-800" strokeWidth={1} />
              ))}
              {[40, 80, 120, 160, 200].map((y) => (
                <line key={`gy-${y}`} x1={0} y1={y} x2={320} y2={y} stroke="currentColor" className="text-slate-200 dark:text-slate-800" strokeWidth={1} />
              ))}
              {/* Trail */}
              {robotPose.trail.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  points={robotPose.trail.map((p) => `${p.x},${p.y}`).join(' ')}
                />
              )}
              {/* Robot body + heading cone */}
              <g transform={`translate(${robotPose.x}, ${robotPose.y}) rotate(${robotPose.angleDeg + 90})`}>
                <path d="M 0 0 L -22 -42 L 22 -42 Z" fill="rgba(37, 99, 235, 0.14)" />
                <circle r={11} fill="var(--accent)" />
                <polygon points="0,-13 -5,-4 5,-4" fill="#FFFFFF" />
              </g>
            </svg>
          )}

          <div className="space-y-3 text-sm">
            {domain === 'arcade' ? (
              <>
                <div className="flex flex-wrap items-center gap-6 border-b border-slate-100 pb-3 dark:border-slate-800">
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Ostacoli superati</p>
                    <p className="font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {simScore}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Ultima manovra ONNX</p>
                    <p className="text-base font-semibold text-slate-900 dark:text-slate-100">
                      {simLastAction}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Latenza frame</p>
                    <p className="font-mono text-base font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {simLatency > 0 ? `${simLatency.toFixed(2)} ms` : '—'}
                    </p>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                  Durante l’esecuzione il sistema legge direttamente i pixel di questa schermata arcade, estrae il vettore di ingombro e pericolo sui tre settori e invoca il modello ONNX locale senza alcuna logica esterna.
                </p>
              </>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-6 border-b border-slate-100 pb-3 dark:border-slate-800">
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Posizione X / Y</p>
                    <p className="font-mono text-base font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {Math.round(robotPose.x)} · {Math.round(robotPose.y)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Orientamento</p>
                    <p className="font-mono text-base font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {Math.round(((robotPose.angleDeg + 90) % 360 + 360) % 360)}°
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">Passi eseguiti</p>
                    <p className="font-mono text-base font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                      {robotSteps.length}
                    </p>
                  </div>
                </div>

                {robotSteps.length > 0 ? (
                  <div className="space-y-1.5">
                    <p className="text-xs font-medium text-slate-700 dark:text-slate-300">
                      Cronologia comandi applicati
                    </p>
                    <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
                      {robotSteps.map((st, idx) => (
                        <span key={`${st.action}-${idx}`} className="font-mono tabular-nums">
                          {idx > 0 ? '· ' : ''}
                          {st.action} ({st.conf.toFixed(0)}%)
                        </span>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    Cambia scena sopra (corridoio libero, cassa arancione, parete scura) e premi &ldquo;Esegui comando ONNX&rdquo; per verificare la risposta del robot nella mappa 2D.
                  </p>
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
