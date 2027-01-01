import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Chart,
  CategoryScale,
  Filler,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
  type ChartConfiguration,
} from 'chart.js';
import {
  ArrowRight,
  Download,
  ExternalLink,
  ImagePlus,
  Network,
  Play,
  Plus,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { TrainedVisionModel } from '../types';
import {
  getZooModelById,
  ONNX_MODEL_ZOO,
  OnnxZooModel,
  VISION_ZOO_MODELS,
  ZOO_CATEGORY_LABELS,
  ZooCategory,
} from '../lib/onnxModelZoo';
import {
  runTrainedVisionPrediction,
  TaggedTrainingImage,
  trainCustomVisionOnnxModel,
  TrainingEpochLog,
} from '../lib/customVisionTrainer';
import { downloadOnnxModelBytes } from '../lib/onnxEngine';
import { IMAGE_SCENARIOS } from '../lib/exampleDatasets';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Tooltip,
  Legend,
  Filler,
);

interface CustomVisionPanelProps {
  trainedModels: TrainedVisionModel[];
  onModelTrained: (model: TrainedVisionModel) => void;
  onDeleteModel: (id: string) => void;
  onInspectModel: (model: TrainedVisionModel) => Promise<void>;
  onOpenGraphBuilder: () => void;
  isDark: boolean;
}

type FilterCategory = 'vision' | 'all' | ZooCategory;

const PREDEFINED_EXAMPLE_TAGS: Record<string, string> = {
  img_arcade_hazard_center: 'ostacolo_frontale',
  img_robot_obstacle_ahead: 'ostacolo_frontale',
  img_arcade_clear_center: 'spazio_libero',
  img_robot_corridor_open: 'spazio_libero',
  img_arcade_obstacle_left: 'deviazione_laterale',
  img_robot_turn_right: 'deviazione_laterale',
};

const PROFILE_LABELS: Record<OnnxZooModel['descriptorProfile'], string> = {
  balanced_cnn: 'Bilanciato (colore, contrasto, bordi, settori)',
  spatial_grid: 'Griglia spaziale 3×1 (ingombro e ostacoli)',
  edge_heavy: 'Alta sensibilità ai bordi e gradienti',
  color_emotion: 'Cromatico e luminanza frontale',
  texture_style: 'Texture, entropia e contrasto fine',
  compact_fast: 'Compatto bilanciato per edge/WASM',
  text_semantic: 'Profilo standard (architettura non visiva)',
};

function readImageDimensions(dataUrl: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth || 0, height: img.naturalHeight || 0 });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = dataUrl;
  });
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`Impossibile leggere ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export function CustomVisionPanel({
  trainedModels,
  onModelTrained,
  onDeleteModel,
  onInspectModel,
  onOpenGraphBuilder,
  isDark,
}: CustomVisionPanelProps) {
  // Base model zoo selection
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<FilterCategory>('vision');
  const [selectedBaseId, setSelectedBaseId] = useState<string>('mobilenet-v2');

  // Training dataset & tags
  const [availableTags, setAvailableTags] = useState<string[]>([
    'spazio_libero',
    'ostacolo_frontale',
    'deviazione_laterale',
  ]);
  const [newTagInput, setNewTagInput] = useState('');
  const [images, setImages] = useState<TaggedTrainingImage[]>([]);
  const [isDragging, setIsDragging] = useState(false);

  // Training config & live progress
  const [modelName, setModelName] = useState('Custom-MobileNetV2');
  const [epochs, setEpochs] = useState(45);
  const [learningRate, setLearningRate] = useState(0.12);
  const [isTraining, setIsTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [epochHistory, setEpochHistory] = useState<TrainingEpochLog[]>([]);
  const [lastPredictionsMap, setLastPredictionsMap] = useState<
    Record<string, { predictedLabel: string; confidence: number; correct: boolean }>
  >({});

  // Test bench for trained model
  const [activeTestModelId, setActiveTestModelId] = useState<string | null>(
    trainedModels[0]?.id ?? null,
  );
  const [testImageUrl, setTestImageUrl] = useState<string>(IMAGE_SCENARIOS[0]?.imageUrl ?? '');
  const [testImageName, setTestImageName] = useState<string>(IMAGE_SCENARIOS[0]?.title ?? '');
  const [testResult, setTestResult] = useState<{
    predictedLabel: string;
    confidence: number;
    probabilities: Array<{ label: string; prob: number }>;
    latencyMs: number;
  } | null>(null);
  const [isTesting, setIsTesting] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const testFileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);

  const selectedBase = useMemo(() => getZooModelById(selectedBaseId), [selectedBaseId]);

  useEffect(() => {
    setModelName(`Custom-${selectedBase.name.replace(/[^a-zA-Z0-9]+/g, '-')}`);
  }, [selectedBase.name]);

  useEffect(() => {
    if (!activeTestModelId && trainedModels.length > 0) {
      setActiveTestModelId(trainedModels[0].id);
    } else if (activeTestModelId && !trainedModels.some((m) => m.id === activeTestModelId)) {
      setActiveTestModelId(trainedModels[0]?.id ?? null);
    }
  }, [trainedModels, activeTestModelId]);

  const filteredZoo = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return ONNX_MODEL_ZOO.filter((m) => {
      if (categoryFilter === 'vision' && !m.visionCompatible) return false;
      if (categoryFilter !== 'vision' && categoryFilter !== 'all' && m.category !== categoryFilter) {
        return false;
      }
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.task.toLowerCase().includes(q) ||
        m.categoryLabel.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.repoPath.toLowerCase().includes(q)
      );
    });
  }, [searchQuery, categoryFilter]);

  const tagCounts = useMemo(() => {
    const map = new Map<string, number>();
    for (const t of availableTags) map.set(t, 0);
    for (const img of images) {
      map.set(img.tag, (map.get(img.tag) ?? 0) + 1);
    }
    return map;
  }, [availableTags, images]);

  const distinctUsedTags = useMemo(
    () => new Set(images.map((i) => i.tag.trim()).filter(Boolean)).size,
    [images],
  );

  // Render & update Chart.js dual-axis loss/accuracy chart
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const tickColor = isDark ? '#94a3b8' : '#64748b';
    const gridColor = isDark ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';

    const config: ChartConfiguration<'line'> = {
      type: 'line',
      data: {
        labels: epochHistory.map((e) => `E${e.epoch}`),
        datasets: [
          {
            label: 'Loss (Cross-Entropy)',
            data: epochHistory.map((e) => Number(e.loss.toFixed(4))),
            yAxisID: 'yLoss',
            borderColor: '#dc2626',
            backgroundColor: 'rgba(220, 38, 38, 0.08)',
            borderWidth: 2,
            pointRadius: epochHistory.length > 25 ? 0 : 2.5,
            tension: 0.25,
            fill: true,
          },
          {
            label: 'Accuratezza (%)',
            data: epochHistory.map((e) => Number(e.accuracy.toFixed(1))),
            yAxisID: 'yAcc',
            borderColor: '#2563eb',
            backgroundColor: 'rgba(37, 99, 235, 0.08)',
            borderWidth: 2,
            pointRadius: epochHistory.length > 25 ? 0 : 2.5,
            tension: 0.25,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 120 },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            labels: {
              color: tickColor,
              boxWidth: 10,
              boxHeight: 10,
              font: { size: 11 },
            },
          },
          tooltip: {
            backgroundColor: isDark ? '#0f172a' : '#1e293b',
            titleColor: '#f8fafc',
            bodyColor: '#e2e8f0',
            padding: 10,
          },
        },
        scales: {
          x: {
            ticks: { color: tickColor, font: { size: 10 }, maxTicksLimit: 12 },
            grid: { color: gridColor },
          },
          yLoss: {
            type: 'linear',
            position: 'left',
            beginAtZero: true,
            title: { display: true, text: 'Loss', color: tickColor, font: { size: 11 } },
            ticks: { color: tickColor, font: { size: 10 } },
            grid: { color: gridColor },
          },
          yAcc: {
            type: 'linear',
            position: 'right',
            min: 0,
            max: 100,
            title: { display: true, text: 'Accuratezza %', color: tickColor, font: { size: 11 } },
            ticks: { color: tickColor, font: { size: 10 } },
            grid: { drawOnChartArea: false },
          },
        },
      },
    };

    chartRef.current = new Chart(canvas, config);
    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [epochHistory, isDark]);

  const handleAddFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
    if (files.length === 0) return;

    const defaultTag = availableTags[0] ?? 'classe_1';
    const next: TaggedTrainingImage[] = [];
    for (const file of files) {
      const dataUrl = await fileToDataUrl(file);
      const dims = await readImageDimensions(dataUrl);
      next.push({
        id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        name: file.name,
        dataUrl,
        tag: defaultTag,
        width: dims.width,
        height: dims.height,
      });
    }
    setImages((prev) => [...next, ...prev]);
    setTrainError(null);
  };

  const handleLoadBuiltInExamples = async () => {
    const added: TaggedTrainingImage[] = [];
    for (const sc of IMAGE_SCENARIOS) {
      const dims = await readImageDimensions(sc.imageUrl);
      added.push({
        id: `ex_${sc.id}`,
        name: sc.fileName,
        dataUrl: sc.imageUrl,
        tag: PREDEFINED_EXAMPLE_TAGS[sc.id] ?? 'spazio_libero',
        width: dims.width,
        height: dims.height,
      });
    }
    const existingIds = new Set(added.map((a) => a.id));
    setAvailableTags((prev) => {
      const merged = new Set([...prev, 'spazio_libero', 'ostacolo_frontale', 'deviazione_laterale']);
      return Array.from(merged);
    });
    setImages((prev) => [...added, ...prev.filter((p) => !existingIds.has(p.id))]);
    setTrainError(null);
  };

  const handleAddTag = () => {
    const clean = newTagInput
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '_');
    if (!clean) return;
    if (!availableTags.includes(clean)) {
      setAvailableTags((prev) => [...prev, clean]);
    }
    setNewTagInput('');
  };

  const handleTrain = async () => {
    setTrainError(null);
    setEpochHistory([]);
    setLastPredictionsMap({});
    if (images.length < 2 || distinctUsedTags < 2) {
      setTrainError('Carica almeno 2 immagini assegnando almeno 2 tag/classi distinte.');
      return;
    }

    setIsTraining(true);
    try {
      const result = await trainCustomVisionOnnxModel({
        modelName: modelName.trim() || `Custom-${selectedBase.id}`,
        baseModelId: selectedBase.id,
        baseModelName: selectedBase.name,
        profile: selectedBase.descriptorProfile,
        images,
        epochs,
        learningRate,
        onEpoch: (log) => {
          setEpochHistory((prev) => [...prev, log]);
        },
      });

      const predMap: Record<string, { predictedLabel: string; confidence: number; correct: boolean }> = {};
      for (const p of result.finalTestPredictions) {
        predMap[p.imageId] = {
          predictedLabel: p.predictedLabel,
          confidence: p.confidence,
          correct: p.correct,
        };
      }
      setLastPredictionsMap(predMap);
      onModelTrained(result.model);
      setActiveTestModelId(result.model.id);
      setTestResult(null);
    } catch (err) {
      setTrainError(
        err instanceof Error
          ? `Addestramento fallito: ${err.message}`
          : 'Errore imprevisto durante la creazione del modello ONNX.',
      );
    } finally {
      setIsTraining(false);
    }
  };

  const activeTestModel = useMemo(
    () => trainedModels.find((m) => m.id === activeTestModelId) ?? null,
    [trainedModels, activeTestModelId],
  );

  const handleRunTest = async (urlOverride?: string, nameOverride?: string) => {
    if (!activeTestModel) return;
    const targetUrl = urlOverride ?? testImageUrl;
    if (!targetUrl) return;
    if (urlOverride) setTestImageUrl(urlOverride);
    if (nameOverride) setTestImageName(nameOverride);
    setIsTesting(true);
    try {
      const base = getZooModelById(activeTestModel.baseModelId);
      const res = await runTrainedVisionPrediction(
        activeTestModel,
        targetUrl,
        base.descriptorProfile,
      );
      setTestResult(res);
    } catch (err) {
      setTrainError(
        err instanceof Error ? `Errore test inferenza: ${err.message}` : 'Errore inferenza di test.',
      );
    } finally {
      setIsTesting(false);
    }
  };

  const handleTestFileSelected = async (file: File) => {
    const dataUrl = await fileToDataUrl(file);
    await handleRunTest(dataUrl, file.name);
  };

  const filterButtons: Array<{ id: FilterCategory; label: string }> = [
    { id: 'vision', label: `Visione (${VISION_ZOO_MODELS.length})` },
    { id: 'all', label: `Tutti (${ONNX_MODEL_ZOO.length})` },
    { id: 'classification', label: 'Classificazione' },
    { id: 'detection', label: 'Detection / Seg.' },
    { id: 'body_face', label: 'Volto e corpo' },
    { id: 'manipulation', label: 'Stile / Upscaling' },
    { id: 'nlp', label: 'NLP' },
    { id: 'audio', label: 'Audio' },
  ];

  const lastLog = epochHistory[epochHistory.length - 1] ?? null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Custom Vision Cognitive System
          </h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-600 dark:text-slate-400">
            Scegli singolarmente qualsiasi architettura di base elencata in{' '}
            <a
              href="https://github.com/onnx/models"
              target="_blank"
              rel="noreferrer"
              className="font-medium text-accent underline-offset-2 hover:underline"
            >
              github.com/onnx/models
            </a>
            , carica immagini taggate e addestra nel browser un classificatore ONNX esportabile e utilizzabile nel Grafo Cognitivo.
          </p>
        </div>
        <button
          type="button"
          onClick={onOpenGraphBuilder}
          className="inline-flex h-9 shrink-0 items-center gap-1.5 self-start whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 lg:self-auto dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
        >
          <span>Apri Grafo Cognitivo</span>
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Transparent local-only note */}
      <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs leading-relaxed text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        <strong className="font-semibold text-slate-800 dark:text-slate-200">
          Esecuzione offline trasparente:
        </strong>{' '}
        poiché l’applicazione non scarica file esterni da centinaia di MB (Git LFS) da{' '}
        <span className="font-mono text-[11px]">github.com/onnx/models</span>, selezionare un modello base
        configura il suo contratto architetturale esatto (shape tensore, opset, metadati) e il profilo locale di
        pesatura delle feature visive, mentre l’addestramento esegue vera discesa del gradiente (cross-entropy +
        softmax) ed emette un binario <span className="font-mono text-[11px]">.onnx</span> eseguibile via
        WebAssembly.
      </div>

      {/* STEP 1: Base Model Selector (ONNX Model Zoo) */}
      <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-col gap-3 border-b border-slate-200 px-5 py-4 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              1. Modello base da ONNX Model Zoo
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Selezionato: <strong className="text-slate-800 dark:text-slate-200">{selectedBase.name}</strong>{' '}
              · {selectedBase.inputShape} · {selectedBase.paramsLabel} parametri · {selectedBase.opset}
            </p>
          </div>
          <div className="relative w-full lg:w-72">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Cerca modello (es. ResNet, YOLO, VGG)…"
              className="h-9 w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:bg-slate-900"
            />
          </div>
        </div>

        {/* Category Filter Tabs */}
        <div className="flex items-center gap-1.5 overflow-x-auto border-b border-slate-200 px-5 py-2.5 dark:border-slate-800">
          {filterButtons.map((btn) => {
            const active = categoryFilter === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => setCategoryFilter(btn.id)}
                className={`whitespace-nowrap shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-accent-soft text-accent'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                }`}
              >
                {btn.label}
              </button>
            );
          })}
        </div>

        {/* Individually Selectable Base Models Grid */}
        <div className="grid max-h-[300px] grid-cols-1 gap-2.5 overflow-y-auto p-5 sm:grid-cols-2 lg:grid-cols-3">
          {filteredZoo.map((model) => {
            const isSelected = model.id === selectedBaseId;
            return (
              <button
                key={model.id}
                type="button"
                onClick={() => setSelectedBaseId(model.id)}
                className={`flex flex-col items-start rounded-lg border p-3 text-left transition-colors ${
                  isSelected
                    ? 'border-accent bg-accent-soft/60 dark:bg-accent-soft/30'
                    : 'border-slate-200 bg-slate-50/50 hover:border-slate-300 hover:bg-white dark:border-slate-800 dark:bg-slate-800/40 dark:hover:border-slate-700 dark:hover:bg-slate-800'
                }`}
              >
                <div className="flex w-full items-start justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    {model.name}
                  </span>
                  <span className="font-mono text-[10px] text-slate-500 whitespace-nowrap dark:text-slate-400">
                    {model.paramsLabel}
                  </span>
                </div>
                <span className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                  {ZOO_CATEGORY_LABELS[model.category]} · {model.opset}
                </span>
                <span className="mt-1.5 font-mono text-[10px] text-slate-600 dark:text-slate-300">
                  {model.inputShape} → {model.outputSummary}
                </span>
                <p className="mt-1.5 line-clamp-2 text-[11px] leading-snug text-slate-600 dark:text-slate-400">
                  {model.description}
                </p>
                {!model.visionCompatible && (
                  <span className="mt-1.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
                    Architettura {model.category.toUpperCase()} — adattata a descrittori locali
                  </span>
                )}
              </button>
            );
          })}
          {filteredZoo.length === 0 && (
            <div className="col-span-full py-8 text-center text-xs text-slate-500 dark:text-slate-400">
              Nessun modello trovato per “{searchQuery}”.
            </div>
          )}
        </div>

        {/* Selected Base Summary Footer */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50/70 px-5 py-2.5 text-[11px] text-slate-600 dark:border-slate-800 dark:bg-slate-800/40 dark:text-slate-400">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              <strong className="font-medium text-slate-800 dark:text-slate-200">Profilo descrittori:</strong>{' '}
              {PROFILE_LABELS[selectedBase.descriptorProfile]}
            </span>
            <span aria-hidden="true">·</span>
            <span>
              <strong className="font-medium text-slate-800 dark:text-slate-200">Compito:</strong>{' '}
              {selectedBase.task}
            </span>
          </div>
          <a
            href={selectedBase.repoUrl}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 font-medium text-accent hover:underline whitespace-nowrap"
          >
            <span>Scheda su onnx/models</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </section>

      {/* STEP 2 & STEP 3: Dataset Tagging + Training Controls & Chart.js */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Dataset Upload & Tagging */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4 dark:border-slate-800">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                2. Immagini e etichette di addestramento
              </h2>
              <p className="mt-0.5 text-xs text-slate-500 tabular-nums dark:text-slate-400">
                {images.length} immagini · {distinctUsedTags} classi utilizzate
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void handleLoadBuiltInExamples()}
                className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                <span>Carica 6 esempi Arcade/Robot</span>
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium"
              >
                <Upload className="h-3.5 w-3.5" />
                <span>Aggiungi</span>
              </button>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="image/*"
                className="sr-only"
                onChange={(e) => {
                  if (e.target.files) void handleAddFiles(e.target.files);
                  e.target.value = '';
                }}
              />
            </div>
          </div>

          {/* Tag manager */}
          <div className="flex flex-col gap-2.5 border-b border-slate-200 px-5 py-3 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
              {availableTags.map((tag) => (
                <span key={tag} className="inline-flex items-center gap-1 tabular-nums">
                  <span className="font-mono font-medium text-slate-800 dark:text-slate-200">{tag}</span>
                  <span className="text-slate-400">({tagCounts.get(tag) ?? 0})</span>
                </span>
              ))}
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <input
                type="text"
                value={newTagInput}
                onChange={(e) => setNewTagInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    handleAddTag();
                  }
                }}
                placeholder="Nuovo tag…"
                className="h-8 w-36 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
              <button
                type="button"
                onClick={handleAddTag}
                className="inline-flex h-8 items-center gap-1 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Tag</span>
              </button>
            </div>
          </div>

          {/* Drop zone / Image Grid */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              if (e.dataTransfer.files) void handleAddFiles(e.dataTransfer.files);
            }}
            className={`flex-1 p-5 transition-colors ${
              isDragging ? 'bg-accent-soft/40' : ''
            }`}
          >
            {images.length === 0 ? (
              <div className="flex h-64 flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-6 text-center dark:border-slate-700 dark:bg-slate-800/30">
                <Upload className="h-7 w-7 text-slate-400" />
                <p className="mt-2.5 text-sm font-medium text-slate-800 dark:text-slate-200">
                  Trascina qui le immagini da taggare
                </p>
                <p className="mt-1 max-w-sm text-xs text-slate-500 dark:text-slate-400">
                  Carica foto PNG/JPG/WebP per il tuo dominio oppure premi “Carica 6 esempi Arcade/Robot” per provare subito l’addestramento locale.
                </p>
              </div>
            ) : (
              <div className="grid max-h-[380px] grid-cols-1 gap-3 overflow-y-auto pr-1 sm:grid-cols-2">
                {images.map((img) => {
                  const pred = lastPredictionsMap[img.id];
                  return (
                    <div
                      key={img.id}
                      className="flex flex-col overflow-hidden rounded-lg border border-slate-200 bg-slate-50/60 dark:border-slate-800 dark:bg-slate-800/40"
                    >
                      <div className="relative h-28 bg-slate-900">
                        <img
                          src={img.dataUrl}
                          alt={img.name}
                          className="h-full w-full object-cover"
                        />
                        <button
                          type="button"
                          onClick={() => setImages((prev) => prev.filter((item) => item.id !== img.id))}
                          aria-label={`Rimuovi ${img.name}`}
                          className="absolute right-2 top-2 inline-flex h-6 w-6 items-center justify-center rounded-md bg-slate-950/70 text-white hover:bg-red-600"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                      <div className="space-y-2 p-3">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-xs font-medium text-slate-800 dark:text-slate-200">
                            {img.name}
                          </span>
                          <span className="font-mono text-[10px] text-slate-400 whitespace-nowrap tabular-nums">
                            {img.width}×{img.height}
                          </span>
                        </div>
                        <select
                          value={img.tag}
                          onChange={(e) => {
                            const val = e.target.value;
                            setImages((prev) =>
                              prev.map((item) => (item.id === img.id ? { ...item, tag: val } : item)),
                            );
                          }}
                          className="h-8 w-full rounded-md border border-slate-200 bg-white px-2 text-xs font-mono text-slate-800 focus:border-slate-400 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                        >
                          {availableTags.map((t) => (
                            <option key={t} value={t}>
                              {t}
                            </option>
                          ))}
                        </select>
                        {pred && (
                          <p
                            className={`text-[11px] font-medium tabular-nums ${
                              pred.correct
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-amber-700 dark:text-amber-400'
                            }`}
                          >
                            ONNX: {pred.predictedLabel} ({(pred.confidence * 100).toFixed(0)}%) ·{' '}
                            {pred.correct ? 'Corretto' : 'Diverso'}
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* Training Controls + Live Chart.js */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-5 py-4 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              3. Addestramento ONNX locale
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              MLP <span className="font-mono">16 → 12 (ReLU) → {Math.max(2, distinctUsedTags)}</span> compilato in binario .onnx
            </p>
          </div>

          <div className="space-y-4 p-5">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Nome modello addestrato
              </label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="mt-1 h-9 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs text-slate-900 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-slate-700 dark:text-slate-300">Epoche</label>
                  <span className="font-mono tabular-nums text-slate-500">{epochs}</span>
                </div>
                <input
                  type="range"
                  min={15}
                  max={100}
                  step={5}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1.5 w-full accent-blue-600"
                />
              </div>
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-slate-700 dark:text-slate-300">Learning rate</label>
                  <span className="font-mono tabular-nums text-slate-500">{learningRate.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.02}
                  max={0.25}
                  step={0.01}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="mt-1.5 w-full accent-blue-600"
                />
              </div>
            </div>

            <button
              type="button"
              disabled={isTraining || images.length < 2 || distinctUsedTags < 2}
              onClick={() => void handleTrain()}
              className="btn-accent inline-flex h-10 w-full items-center justify-center gap-2 rounded-lg text-xs font-semibold transition-colors disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>
                {isTraining
                  ? `Addestramento in corso… (epoca ${lastLog?.epoch ?? 0}/${epochs})`
                  : 'Addestra modello ONNX'}
              </span>
            </button>

            {trainError && (
              <div
                role="alert"
                className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
              >
                {trainError}
              </div>
            )}

            {/* Live metrics strip */}
            <div className="grid grid-cols-3 divide-x divide-slate-200 rounded-lg border border-slate-200 bg-slate-50/70 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-800/40">
              <div className="px-3 py-2">
                <p className="text-[10px] text-slate-500 dark:text-slate-400">Epoca</p>
                <p className="font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                  {lastLog ? `${lastLog.epoch}/${epochs}` : '—'}
                </p>
              </div>
              <div className="px-3 py-2">
                <p className="text-[10px] text-slate-500 dark:text-slate-400">Loss</p>
                <p className="font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                  {lastLog ? lastLog.loss.toFixed(3) : '—'}
                </p>
              </div>
              <div className="px-3 py-2">
                <p className="text-[10px] text-slate-500 dark:text-slate-400">Accuratezza</p>
                <p className="font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                  {lastLog ? `${lastLog.accuracy.toFixed(1)}%` : '—'}
                </p>
              </div>
            </div>

            {/* Chart.js training curve */}
            <div className="relative h-56 w-full rounded-lg border border-slate-200 bg-white p-2 dark:border-slate-800 dark:bg-slate-950/60">
              {epochHistory.length === 0 ? (
                <div className="flex h-full items-center justify-center px-4 text-center text-xs text-slate-400">
                  La curva Loss e Accuratezza apparirà in tempo reale durante l’addestramento.
                </div>
              ) : (
                <canvas ref={canvasRef} />
              )}
            </div>
          </div>
        </section>
      </div>

      {/* STEP 4: Trained Models & Live Test Bench */}
      <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              4. Modelli addestrati e banco di test
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {trainedModels.length} modelli pronti per test, download .onnx, ispezione grafo o uso nel Grafo Cognitivo.
            </p>
          </div>
        </div>

        {trainedModels.length === 0 ? (
          <div className="px-5 py-10 text-center text-xs text-slate-500 dark:text-slate-400">
            Nessun modello Custom Vision ancora addestrato. Completa i passaggi sopra per generare il tuo primo file{' '}
            <span className="font-mono">.onnx</span>.
          </div>
        ) : (
          <div className="grid grid-cols-1 divide-y divide-slate-200 lg:grid-cols-12 lg:divide-x lg:divide-y-0 dark:divide-slate-800">
            {/* Trained models list */}
            <div className="space-y-3 p-5 lg:col-span-6">
              {trainedModels.map((tm) => {
                const isActive = tm.id === activeTestModelId;
                return (
                  <article
                    key={tm.id}
                    className={`rounded-lg border p-4 transition-colors ${
                      isActive
                        ? 'border-accent bg-accent-soft/40'
                        : 'border-slate-200 bg-slate-50/50 dark:border-slate-800 dark:bg-slate-800/40'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <h3 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                          {tm.name}
                        </h3>
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                          Base: {tm.baseModelName} · {tm.sampleCount} immagini · {formatBytes(tm.onnxBytes.byteLength)}
                        </p>
                      </div>
                      <div className="text-right font-mono tabular-nums">
                        <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                          {tm.accuracy.toFixed(1)}%
                        </p>
                        <p className="text-[10px] text-slate-500">loss {tm.finalLoss.toFixed(3)}</p>
                      </div>
                    </div>

                    <p className="mt-2 text-[11px] font-mono text-slate-600 dark:text-slate-300">
                      Classi: {tm.labels.join(' · ')}
                    </p>

                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setActiveTestModelId(tm.id);
                          setTestResult(null);
                        }}
                        className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium"
                      >
                        <Play className="h-3 w-3" />
                        <span>Testa</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => downloadOnnxModelBytes(tm.onnxBytes, `${tm.name}.onnx`)}
                        className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <Download className="h-3 w-3" />
                        <span>.onnx</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void onInspectModel(tm)}
                        className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <Network className="h-3 w-3" />
                        <span>Inspector</span>
                      </button>
                      <button
                        type="button"
                        onClick={onOpenGraphBuilder}
                        className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <span>Nel grafo</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteModel(tm.id)}
                        aria-label={`Elimina ${tm.name}`}
                        className="ml-auto inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-500 hover:border-red-300 hover:text-red-600 dark:border-slate-700 dark:bg-slate-900 dark:hover:border-red-800 dark:hover:text-red-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>

            {/* Live test panel */}
            <div className="space-y-4 p-5 lg:col-span-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Test inferenza su immagine
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Modello attivo: {activeTestModel?.name ?? '—'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => testFileInputRef.current?.click()}
                  className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Carica immagine test</span>
                </button>
                <input
                  ref={testFileInputRef}
                  type="file"
                  accept="image/*"
                  className="sr-only"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleTestFileSelected(file);
                    e.target.value = '';
                  }}
                />
              </div>

              {/* Quick scenario strip */}
              <div className="flex gap-2 overflow-x-auto pb-1">
                {IMAGE_SCENARIOS.map((sc) => (
                  <button
                    key={sc.id}
                    type="button"
                    onClick={() => void handleRunTest(sc.imageUrl, sc.title)}
                    className={`h-14 w-20 shrink-0 overflow-hidden rounded-lg border transition-colors ${
                      testImageUrl === sc.imageUrl
                        ? 'border-accent ring-1 ring-blue-500/40'
                        : 'border-slate-200 hover:border-slate-400 dark:border-slate-700'
                    }`}
                    title={sc.title}
                  >
                    <img src={sc.imageUrl} alt={sc.title} className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-[180px_1fr]">
                <div className="aspect-[4/3] overflow-hidden rounded-lg bg-slate-900">
                  {testImageUrl && (
                    <img
                      src={testImageUrl}
                      alt={testImageName || 'Anteprima test'}
                      className="h-full w-full object-cover"
                    />
                  )}
                </div>
                <div className="flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-medium text-slate-700 dark:text-slate-300">
                        {testImageName || 'Immagine selezionata'}
                      </span>
                      <button
                        type="button"
                        disabled={!activeTestModel || isTesting}
                        onClick={() => void handleRunTest()}
                        className="btn-accent inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 text-xs font-medium disabled:opacity-50"
                      >
                        <Play className="h-3 w-3" />
                        <span>{isTesting ? 'Esecuzione…' : 'Esegui ONNX'}</span>
                      </button>
                    </div>

                    {testResult ? (
                      <div className="mt-3 space-y-2">
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
                            {testResult.predictedLabel}
                          </span>
                          <span className="font-mono text-xs text-slate-500 tabular-nums">
                            {(testResult.confidence * 100).toFixed(1)}% · {testResult.latencyMs.toFixed(2)} ms
                          </span>
                        </div>
                        <div className="space-y-1.5">
                          {testResult.probabilities.map((p) => (
                            <div key={p.label} className="space-y-0.5">
                              <div className="flex justify-between text-[11px] font-mono tabular-nums">
                                <span className="text-slate-700 dark:text-slate-300">{p.label}</span>
                                <span className="text-slate-500">{(p.prob * 100).toFixed(1)}%</span>
                              </div>
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                                <div
                                  className="h-full rounded-full bg-blue-600 transition-all"
                                  style={{ width: `${Math.max(2, Math.round(p.prob * 100))}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
                        Seleziona una miniatura o carica un’immagine e premi “Esegui ONNX” per eseguire l’inferenza reale sul binario appena addestrato.
                      </p>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
