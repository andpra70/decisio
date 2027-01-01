import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Camera,
  FileStack,
  FileUp,
  GraduationCap,
  HardDrive,
  Layers,
  LayoutDashboard,
  Menu,
  Moon,
  Network,
  Play,
  ScanSearch,
  SlidersHorizontal,
  Sun,
  Workflow,
} from 'lucide-react';
import {
  ChartViewMode,
  CustomModelMeta,
  DEFAULT_PREFERENCES,
  DistributionChartType,
  InferenceResult,
  LiveMetricPoint,
  NavSection,
  ParsedDocument,
  QaMessage,
  TrainedVisionModel,
  UserPreferences,
} from './types';
import {
  clearCustomRuntime,
  downloadOnnxModelBytes,
  LoadedOnnxRuntime,
  loadCustomOnnxSession,
  loadPresetSession,
  runOnnxInference,
} from './lib/onnxEngine';
import {
  CachedModelEntry,
  clearOpfsCache,
  getCachedModelBytes,
  getOpfsCacheStats,
  OpfsCacheStats,
  readCachedModelBytes,
} from './lib/opfsModelCache';
import {
  InferenceProgressState,
  LoadProgressState,
  RuntimeProgressBar,
} from './components/RuntimeProgressBar';
import { aggregateFeatureVectors } from './lib/featureExtractor';
import { isOnnxFile, parseUploadedFile } from './lib/fileParsers';
import { answerQuestionLocally, pickPrimaryForecast } from './lib/localQaEngine';
import { createSampleDocuments } from './lib/sampleData';
import { ChartsPanel } from './components/ChartsPanel';
import { DropZone } from './components/DropZone';
import { QaPanel } from './components/QaPanel';
import { DocumentsTable } from './components/DocumentsTable';
import { DocumentDrawer } from './components/DocumentDrawer';
import { PreferencesPanel } from './components/PreferencesPanel';
import { VisionSimulatorPanel } from './components/VisionSimulatorPanel';
import { ExamplesBurgerDrawer } from './components/ExamplesBurgerDrawer';
import { SystemGuideSection } from './components/SystemGuideSection';
import { ModelInspectorPanel } from './components/ModelInspectorPanel';
import { ZooArchitectureInspector } from './components/ZooArchitectureInspector';
import { CacheManagerPanel } from './components/CacheManagerPanel';
import { CustomVisionPanel } from './components/CustomVisionPanel';
import { CognitiveGraphPanel } from './components/CognitiveGraphPanel';
import { ModelSelectorPanel } from './components/ModelSelectorPanel';
import { ModelPlayerPanel } from './components/ModelPlayerPanel';
import { ModelTrainerPanel } from './components/ModelTrainerPanel';
import {
  buildUnifiedModelCatalog,
  getOrBuildUnifiedOnnxBytes,
  MODALITY_LABELS,
} from './lib/unifiedModelRegistry';
import { getZooModelById } from './lib/onnxModelZoo';
import { CSV_EXAMPLES, CsvExampleSpec, ImageScenarioSpec } from './lib/exampleDatasets';

const PREFS_KEY = 'decisio_preferences_v1';
const HISTORY_KEY = 'decisio_qa_history_v1';

function loadSavedPreferences(): UserPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFERENCES;
    return { ...DEFAULT_PREFERENCES, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

function loadSavedHistory(): QaMessage[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(-30) : [];
  } catch {
    return [];
  }
}

function timeTickLabel(ts = Date.now()): string {
  return new Date(ts).toLocaleTimeString('it-IT', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export default function App() {
  const [preferences, setPreferences] = useState<UserPreferences>(loadSavedPreferences);
  const [activeNav, setActiveNav] = useState<NavSection>('overview');
  const [examplesMenuOpen, setExamplesMenuOpen] = useState(false);
  const [selectedVisionScenarioId, setSelectedVisionScenarioId] = useState<string | null>(null);
  const [trainedVisionModels, setTrainedVisionModels] = useState<TrainedVisionModel[]>([]);
  const [selectedUnifiedModelId, setSelectedUnifiedModelId] = useState<string>('preset:risk-compliance');
  const [inspectorSubView, setInspectorSubView] = useState<'arch' | 'proxy'>('arch');
  const [activeRealZoo, setActiveRealZoo] = useState<{ zooId: string; bytes: Uint8Array } | null>(null);

  const [documents, setDocuments] = useState<ParsedDocument[]>(() => createSampleDocuments());
  const [inspectedDocId, setInspectedDocId] = useState<string | null>(null);
  const [isProcessingFiles, setIsProcessingFiles] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [runtime, setRuntime] = useState<LoadedOnnxRuntime | null>(null);
  const [customModelMeta, setCustomModelMeta] = useState<CustomModelMeta | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [latestInference, setLatestInference] = useState<InferenceResult | null>(null);
  const [liveHistory, setLiveHistory] = useState<LiveMetricPoint[]>([]);
  const [isLiveRunning, setIsLiveRunning] = useState<boolean>(preferences.liveMonitorEnabled);

  const [loadProgress, setLoadProgress] = useState<LoadProgressState>({
    active: false,
    modelName: 'Rischio e Conformità',
    stage: 'In attesa di inizializzazione…',
    percent: 0,
  });
  const [inferenceProgress, setInferenceProgress] = useState<InferenceProgressState>({
    active: false,
    stage: 'Pronto',
    percent: 0,
  });
  const [opfsStats, setOpfsStats] = useState<OpfsCacheStats>({
    supported: typeof navigator !== 'undefined' && Boolean(navigator.storage?.getDirectory),
    fileCount: 0,
    realModelCount: 0,
    totalBytes: 0,
    quotaBytes: null,
    usageBytes: null,
    keys: [],
  });

  const [chartMode, setChartMode] = useState<ChartViewMode>(preferences.defaultChartView);
  const [distributionType, setDistributionType] = useState<DistributionChartType>(
    preferences.distributionChartType,
  );

  const [messages, setMessages] = useState<QaMessage[]>(() =>
    loadSavedPreferences().persistHistory ? loadSavedHistory() : [],
  );
  const [isAnswering, setIsAnswering] = useState(false);

  const headerFileInputRef = useRef<HTMLInputElement | null>(null);
  const docsRef = useRef(documents);
  docsRef.current = documents;
  const runtimeRef = useRef(runtime);
  runtimeRef.current = runtime;
  const prefsRef = useRef(preferences);
  prefsRef.current = preferences;

  // Apply theme & accent on documentElement
  useEffect(() => {
    const root = document.documentElement;
    if (preferences.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    root.setAttribute('data-accent', preferences.accent);
  }, [preferences.theme, preferences.accent]);

  // Persist preferences locally
  useEffect(() => {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(preferences));
    } catch {
      // ignore storage quota errors
    }
  }, [preferences]);

  // Persist Q&A history if enabled
  useEffect(() => {
    try {
      if (preferences.persistHistory) {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(messages.slice(-30)));
      } else {
        localStorage.removeItem(HISTORY_KEY);
      }
    } catch {
      // ignore
    }
  }, [messages, preferences.persistHistory]);

  // Keep live toggle synced with preference
  useEffect(() => {
    setIsLiveRunning(preferences.liveMonitorEnabled);
  }, [preferences.liveMonitorEnabled]);

  const appendLiveMetric = useCallback(
    (inf: InferenceResult, source: LiveMetricPoint['source'], labelOverride?: string) => {
      const entropy = inf.probabilities.reduce(
        (sum, p) => sum - (p > 1e-6 ? p * Math.log(p) : 0),
        0,
      );
      const maxEntropy = Math.log(Math.max(2, inf.probabilities.length));
      const coherence = Math.max(0, Math.min(100, (1 - entropy / maxEntropy) * 100));

      const point: LiveMetricPoint = {
        id: `pt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        timestamp: inf.timestamp,
        label: labelOverride ?? timeTickLabel(inf.timestamp),
        confidence: inf.confidence * 100,
        riskScore: inf.riskScore * 100,
        latencyMs: inf.latencyMs,
        coherence,
        source,
      };

      setLiveHistory((prev) => [...prev.slice(-19), point]);
    },
    [],
  );

  // Re-evaluate all docs and aggregate vector using a given runtime with live progress
  const evaluateAllWithRuntime = useCallback(
    async (
      activeRt: LoadedOnnxRuntime,
      targetDocs: ParsedDocument[],
      prefs: UserPreferences,
      source: LiveMetricPoint['source'] = 'inference',
      resetHistory = false,
      modelLabelOverride?: string,
    ) => {
      const tStart = performance.now();
      const totalSteps = Math.max(1, targetDocs.length + 1);
      setInferenceProgress({
        active: true,
        stage: `Avvio inferenza su ${targetDocs.length} documenti…`,
        percent: 8,
        current: 0,
        total: totalSteps,
      });

      const updatedDocs: ParsedDocument[] = [];
      for (let idx = 0; idx < targetDocs.length; idx++) {
        const doc = targetDocs[idx];
        const pct = Math.round(((idx + 0.5) / totalSteps) * 100);
        setInferenceProgress({
          active: true,
          stage: `Inferenza su ${doc.name}`,
          percent: pct,
          current: idx + 1,
          total: totalSteps,
          elapsedMs: performance.now() - tStart,
        });
        const inf = await runOnnxInference(activeRt, doc.featureVector, prefs, doc.name);
        updatedDocs.push({ ...doc, lastInference: inf });
        await new Promise((r) => window.setTimeout(r, 0));
      }
      setDocuments(updatedDocs);

      setInferenceProgress({
        active: true,
        stage: 'Aggregazione tensore globale…',
        percent: 92,
        current: totalSteps,
        total: totalSteps,
        elapsedMs: performance.now() - tStart,
      });

      const agg = aggregateFeatureVectors(updatedDocs);
      const aggInf = await runOnnxInference(activeRt, agg, prefs, 'Dataset aggregato');
      setLatestInference(aggInf);

      const elapsedMs = Math.max(0.1, performance.now() - tStart);
      if (resetHistory) {
        const entropy = aggInf.probabilities.reduce(
          (sum, p) => sum - (p > 1e-6 ? p * Math.log(p) : 0),
          0,
        );
        const maxEntropy = Math.log(Math.max(2, aggInf.probabilities.length));
        const coherence = Math.max(0, Math.min(100, (1 - entropy / maxEntropy) * 100));
        const shortTag = (modelLabelOverride ?? aggInf.modelName).slice(0, 14);
        setLiveHistory([
          {
            id: `pt_${Date.now()}_init`,
            timestamp: aggInf.timestamp,
            label: shortTag,
            confidence: aggInf.confidence * 100,
            riskScore: aggInf.riskScore * 100,
            latencyMs: aggInf.latencyMs,
            coherence,
            source,
          },
        ]);
      } else {
        appendLiveMetric(aggInf, source, modelLabelOverride?.slice(0, 14));
      }

      setInferenceProgress({
        active: false,
        stage: `${aggInf.modelName} → ${aggInf.predictedLabel} (${(aggInf.confidence * 100).toFixed(1)}%)`,
        percent: 100,
        current: totalSteps,
        total: totalSteps,
        elapsedMs,
      });
    },
    [appendLiveMetric],
  );

  // Refresh OPFS cache stats on mount
  useEffect(() => {
    void getOpfsCacheStats().then(setOpfsStats);
  }, []);

  // Unified loader: whenever ANY model (preset, Git/Zoo, trained, uploaded) is selected,
  // cache/retrieve its ONNX binary from OPFS, compile WASM session, and update all charts & scores.
  const unifiedCatalog = useMemo(
    () => buildUnifiedModelCatalog(trainedVisionModels, customModelMeta),
    [trainedVisionModels, customModelMeta],
  );

  const activeUnifiedModel = useMemo(
    () => unifiedCatalog.find((m) => m.id === selectedUnifiedModelId) ?? unifiedCatalog[0],
    [unifiedCatalog, selectedUnifiedModelId],
  );

  const activeUnifiedBytes = useMemo(
    () =>
      getOrBuildUnifiedOnnxBytes(
        activeUnifiedModel,
        trainedVisionModels,
        runtime && !runtime.preset ? runtime.modelBytes : null,
      ),
    [activeUnifiedModel, trainedVisionModels, runtime],
  );

  const trainedModelsRef = useRef(trainedVisionModels);
  trainedModelsRef.current = trainedVisionModels;

  useEffect(() => {
    let cancelled = false;
    const spec = activeUnifiedModel;
    if (!spec) return;

    async function loadSelectedModel() {
      const t0 = performance.now();
      setModelError(null);
      setLoadProgress({
        active: true,
        modelName: spec.name,
        stage: 'Controllo cache OPFS…',
        percent: 8,
      });

      try {
        // 1. Check / store ONNX binary in OPFS cache
        const cached = await getCachedModelBytes(
          spec.id,
          () =>
            getOrBuildUnifiedOnnxBytes(
              spec,
              trainedModelsRef.current,
              runtimeRef.current && !runtimeRef.current.preset
                ? runtimeRef.current.modelBytes
                : null,
            ),
          (stage, percent, detail) => {
            if (!cancelled) {
              setLoadProgress({
                active: true,
                modelName: spec.name,
                stage,
                percent,
                detail,
                elapsedMs: performance.now() - t0,
              });
            }
          },
        );
        if (cancelled) return;

        // 2. Compile real ONNX Runtime WASM session
        setLoadProgress({
          active: true,
          modelName: spec.name,
          stage: 'Compilazione grafo ONNX Runtime (WASM)…',
          percent: 78,
          cacheOrigin: cached.origin,
          sizeBytes: cached.bytes.byteLength,
          elapsedMs: performance.now() - t0,
        });

        let rt: LoadedOnnxRuntime;
        if (spec.sourceKind === 'preset' && spec.presetId) {
          rt = await loadPresetSession(spec.presetId, prefsRef.current.executionBackend);
        } else {
          rt = await loadCustomOnnxSession(`${spec.name}.onnx`, cached.bytes, {
            modelDisplayName: spec.name,
            classLabels: spec.classLabels,
            featureLabels: spec.featureLabels,
            cacheKey: spec.id,
          });
        }
        if (cancelled) return;

        setRuntime(rt);
        runtimeRef.current = rt;
        void getOpfsCacheStats().then((st) => {
          if (!cancelled) setOpfsStats(st);
        });

        setLoadProgress({
          active: false,
          modelName: spec.name,
          stage: 'Pronto',
          percent: 100,
          cacheOrigin: cached.origin,
          sizeBytes: cached.bytes.byteLength,
          elapsedMs: Math.max(0.1, performance.now() - t0),
        });

        // 3. Re-evaluate dataset immediately so ChartsPanel, KPIs, and Table update for THIS model
        await evaluateAllWithRuntime(
          rt,
          docsRef.current,
          prefsRef.current,
          'inference',
          true,
          spec.shortName,
        );
      } catch (err) {
        if (!cancelled) {
          setLoadProgress({
            active: false,
            modelName: spec.name,
            stage: 'Errore caricamento',
            percent: 0,
          });
          setModelError(
            err instanceof Error
              ? `Errore inizializzazione ONNX locale (${spec.name}): ${err.message}`
              : 'Impossibile avviare il motore ONNX locale.',
          );
        }
      }
    }

    void loadSelectedModel();
    return () => {
      cancelled = true;
    };
    // Trigger whenever the chosen unified model or execution backend changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedUnifiedModelId, preferences.executionBackend, evaluateAllWithRuntime]);

  // Re-score swiftly when calibration sliders change
  useEffect(() => {
    const rt = runtimeRef.current;
    if (!rt) return;
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      if (cancelled) return;
      await evaluateAllWithRuntime(rt, docsRef.current, preferences, 'inference');
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    preferences.confidenceThreshold,
    preferences.softmaxTemperature,
    preferences.weightText,
    preferences.weightNumeric,
    preferences.weightVisual,
    evaluateAllWithRuntime,
  ]);

  // Real-time monitoring loop running actual local ONNX inferences on slight sampling jitter
  const triggerLiveInference = useCallback(async () => {
    const rt = runtimeRef.current;
    if (!rt) return;
    const currentDocs = docsRef.current;
    const baseVec = aggregateFeatureVectors(currentDocs);
    // Subtle real-time perturbation representing live streaming window evaluation
    const jittered = baseVec.map((v, i) => {
      if (i >= 12 && i <= 14) return v;
      const delta = (Math.random() - 0.5) * 0.04;
      return Math.max(0, Math.min(1, v + delta));
    });
    const inf = await runOnnxInference(rt, jittered, prefsRef.current, 'Monitoraggio live');
    setLatestInference(inf);
    appendLiveMetric(inf, 'monitor');
  }, [appendLiveMetric]);

  useEffect(() => {
    if (!isLiveRunning || !runtime || preferences.liveIntervalMs <= 0) return;
    const id = window.setInterval(() => {
      void triggerLiveInference();
    }, preferences.liveIntervalMs);
    return () => window.clearInterval(id);
  }, [isLiveRunning, runtime, preferences.liveIntervalMs, triggerLiveInference]);

  const updatePreference = useCallback(
    <K extends keyof UserPreferences>(key: K, value: UserPreferences[K]) => {
      setPreferences((prev) => ({ ...prev, [key]: value }));
      if (key === 'defaultChartView') setChartMode(value as ChartViewMode);
      if (key === 'distributionChartType') setDistributionType(value as DistributionChartType);
      if (key === 'activeModelId' && value !== 'custom') {
        setSelectedUnifiedModelId(`preset:${String(value)}`);
      }
    },
    [],
  );

  const handleUploadCustomOnnx = useCallback(
    async (file: File) => {
      setUploadError(null);
      setModelError(null);
      try {
        const buffer = await file.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        const uploadId = `uploaded:${file.name}`;
        await getCachedModelBytes(uploadId, () => bytes);
        const rt = await loadCustomOnnxSession(file.name, bytes, {
          modelDisplayName: file.name,
          cacheKey: uploadId,
        });
        setCustomModelMeta(rt.customMeta);
        setRuntime(rt);
        setSelectedUnifiedModelId(uploadId);
        setPreferences((prev) => ({ ...prev, activeModelId: 'custom' }));
        void getOpfsCacheStats().then(setOpfsStats);
        await evaluateAllWithRuntime(rt, docsRef.current, prefsRef.current, 'upload', true, file.name);
      } catch (err) {
        setModelError(
          err instanceof Error
            ? `Modello ONNX non valido (${file.name}): ${err.message}`
            : `Impossibile caricare il modello ${file.name}.`,
        );
      }
    },
    [evaluateAllWithRuntime],
  );

  const handleFilesSelected = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;

      setIsProcessingFiles(true);
      setUploadError(null);
      const errors: string[] = [];
      const addedDocs: ParsedDocument[] = [];

      for (const file of files) {
        if (isOnnxFile(file)) {
          await handleUploadCustomOnnx(file);
          continue;
        }
        try {
          const parsed = await parseUploadedFile(file);
          if (runtimeRef.current && prefsRef.current.autoAnalyzeOnUpload) {
            const inf = await runOnnxInference(
              runtimeRef.current,
              parsed.featureVector,
              prefsRef.current,
              parsed.name,
            );
            parsed.lastInference = inf;
          }
          addedDocs.push(parsed);
        } catch (err) {
          errors.push(
            err instanceof Error ? err.message : `Errore durante la lettura di ${file.name}.`,
          );
        }
      }

      if (addedDocs.length > 0) {
        const nextDocs = [...addedDocs, ...docsRef.current];
        setDocuments(nextDocs);
        if (runtimeRef.current && prefsRef.current.autoAnalyzeOnUpload) {
          const agg = aggregateFeatureVectors(nextDocs);
          const aggInf = await runOnnxInference(
            runtimeRef.current,
            agg,
            prefsRef.current,
            `Caricamento (${addedDocs.length} file)`,
          );
          setLatestInference(aggInf);
          appendLiveMetric(aggInf, 'upload');
        }
      }

      if (errors.length > 0) {
        setUploadError(errors.join(' '));
      }
      setIsProcessingFiles(false);
    },
    [appendLiveMetric, handleUploadCustomOnnx],
  );

  const handleRemoveDocument = useCallback(
    async (id: string) => {
      const next = docsRef.current.filter((d) => d.id !== id);
      setDocuments(next);
      if (inspectedDocId === id) setInspectedDocId(null);
      if (runtimeRef.current && next.length > 0) {
        const agg = aggregateFeatureVectors(next);
        const aggInf = await runOnnxInference(runtimeRef.current, agg, prefsRef.current, 'Dataset aggiornato');
        setLatestInference(aggInf);
        appendLiveMetric(aggInf, 'inference');
      } else if (next.length === 0) {
        setLatestInference(null);
      }
    },
    [appendLiveMetric, inspectedDocId],
  );

  const handleClearAllDocuments = useCallback(() => {
    setDocuments([]);
    setInspectedDocId(null);
    setLatestInference(null);
  }, []);

  const handleLoadSamples = useCallback(async () => {
    const samples = createSampleDocuments();
    if (runtimeRef.current) {
      await evaluateAllWithRuntime(runtimeRef.current, samples, prefsRef.current, 'upload');
    } else {
      setDocuments(samples);
    }
  }, [evaluateAllWithRuntime]);

  const handleAsk = useCallback(
    async (question: string) => {
      const rt = runtimeRef.current;
      if (!rt) return;

      const userMsg: QaMessage = {
        id: `u_${Date.now()}`,
        role: 'user',
        text: question,
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, userMsg]);
      setIsAnswering(true);

      try {
        const answer = await answerQuestionLocally(question, docsRef.current, rt, prefsRef.current);
        setLatestInference(answer.inference);
        appendLiveMetric(answer.inference, 'query', 'Query');

        const botMsg: QaMessage = {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: answer.text,
          timestamp: Date.now(),
          inference: answer.inference,
          citations: answer.citations,
          forecast: answer.forecast,
          highlights: answer.highlights,
        };
        setMessages((prev) => [...prev, botMsg]);
      } finally {
        setIsAnswering(false);
      }
    },
    [appendLiveMetric],
  );

  const handleExportJson = useCallback(() => {
    const payload = {
      exportedAt: new Date().toISOString(),
      model: runtime?.preset?.name ?? customModelMeta?.fileName ?? 'Locale',
      preferences,
      latestInference,
      documents: documents.map((d) => ({
        name: d.name,
        kind: d.kind,
        sizeBytes: d.sizeBytes,
        wordCount: d.wordCount,
        keywords: d.keywords,
        lastInference: d.lastInference,
      })),
      liveHistory,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `decisio-report-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [runtime, customModelMeta, preferences, latestInference, documents, liveHistory]);

  const handleExportCsv = useCallback(() => {
    const header = 'Ora,Origine,Confidenza_%,Rischio_%,Coerenza_%,Latenza_ms\n';
    const rows = liveHistory
      .map(
        (p) =>
          `${p.label},${p.source},${p.confidence.toFixed(2)},${p.riskScore.toFixed(2)},${p.coherence.toFixed(2)},${p.latencyMs.toFixed(3)}`,
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `decisio-metriche-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }, [liveHistory]);

  const handleDownloadActiveOnnx = useCallback(() => {
    if (!runtime) return;
    const baseName = runtime.preset ? `decisio-${runtime.preset.id}.onnx` : customModelMeta?.fileName ?? 'decisio-model.onnx';
    downloadOnnxModelBytes(runtime.modelBytes, baseName);
  }, [runtime, customModelMeta]);

  const handleClearCustomModel = useCallback(() => {
    clearCustomRuntime();
    setCustomModelMeta(null);
    setSelectedUnifiedModelId('preset:risk-compliance');
    setPreferences((prev) => ({ ...prev, activeModelId: 'risk-compliance' }));
  }, []);

  const handleResetPreferences = useCallback(() => {
    setPreferences(DEFAULT_PREFERENCES);
    setChartMode(DEFAULT_PREFERENCES.defaultChartView);
    setDistributionType(DEFAULT_PREFERENCES.distributionChartType);
  }, []);

  const handleLoadCsvExample = useCallback(
    async (example: CsvExampleSpec, askQuestion = false) => {
      const file = new File([example.content], example.fileName, { type: 'text/csv' });
      const parsed = await parseUploadedFile(file);
      parsed.isSample = true;

      const targetModel = example.recommendedModelId;
      const nextPrefs: UserPreferences = { ...prefsRef.current, activeModelId: targetModel };
      setPreferences(nextPrefs);

      const rt = await loadPresetSession(targetModel, nextPrefs.executionBackend);
      setRuntime(rt);

      const nextDocs = [parsed, ...docsRef.current.filter((d) => d.name !== example.fileName)];
      setActiveNav('overview');
      setChartMode(targetModel === 'demand-forecast' ? 'trend' : 'distribution');
      await evaluateAllWithRuntime(rt, nextDocs, nextPrefs, 'upload');

      if (askQuestion) {
        await handleAsk(example.suggestedQuestion);
      }
    },
    [evaluateAllWithRuntime, handleAsk],
  );

  const handleLoadAllCsvExamples = useCallback(async () => {
    setIsProcessingFiles(true);
    try {
      const files = CSV_EXAMPLES.map(
        (ex) => new File([ex.content], ex.fileName, { type: 'text/csv' }),
      );
      const parsedList: ParsedDocument[] = [];
      for (const file of files) {
        const parsed = await parseUploadedFile(file);
        parsed.isSample = true;
        parsedList.push(parsed);
      }
      const existingNames = new Set(CSV_EXAMPLES.map((ex) => ex.fileName));
      const nextDocs = [...parsedList, ...docsRef.current.filter((d) => !existingNames.has(d.name))];
      setActiveNav('documents');
      if (runtimeRef.current) {
        await evaluateAllWithRuntime(runtimeRef.current, nextDocs, prefsRef.current, 'upload');
      } else {
        setDocuments(nextDocs);
      }
    } finally {
      setIsProcessingFiles(false);
    }
  }, [evaluateAllWithRuntime]);

  const handleOpenImageScenario = useCallback((scenario: ImageScenarioSpec) => {
    setSelectedVisionScenarioId(scenario.id);
    setActiveNav('vision');
  }, []);

  const handleLoadImageIntoDataset = useCallback(
    async (url: string, fileName: string) => {
      const res = await fetch(url);
      const blob = await res.blob();
      const file = new File([blob], fileName, { type: blob.type || 'image/jpeg' });
      await handleFilesSelected([file]);
      setActiveNav('documents');
    },
    [handleFilesSelected],
  );

  const handleInspectTrainedModel = useCallback(async (model: TrainedVisionModel) => {
    setModelError(null);
    setSelectedUnifiedModelId(`trained:${model.id}`);
    setPreferences((prev) => ({ ...prev, activeModelId: 'custom' }));
    setActiveNav('inspector');
  }, []);

  const handleSelectUnifiedModel = useCallback((id: string) => {
    setSelectedUnifiedModelId(id);
    setInspectorSubView('arch');
    if (id.startsWith('preset:')) {
      const presetId = id.replace('preset:', '') as UserPreferences['activeModelId'];
      setPreferences((prev) => ({ ...prev, activeModelId: presetId }));
    } else {
      setPreferences((prev) => ({ ...prev, activeModelId: 'custom' }));
    }
  }, []);

  const refreshOpfsStats = useCallback(async () => {
    const st = await getOpfsCacheStats();
    setOpfsStats(st);
  }, []);

  // Automatically load cached real Zoo `.onnx` bytes whenever a `zoo:*` model is selected
  useEffect(() => {
    let cancelled = false;
    if (activeUnifiedModel.sourceKind !== 'zoo' || !activeUnifiedModel.zooId) {
      return;
    }
    const zooId = activeUnifiedModel.zooId;
    if (activeRealZoo?.zooId === zooId) return;
    void readCachedModelBytes(`zoo-real:${zooId}`).then((bytes) => {
      if (cancelled) return;
      if (bytes && bytes.byteLength > 0) {
        setActiveRealZoo({ zooId, bytes });
        setInspectorSubView('proxy');
      }
    });
    return () => {
      cancelled = true;
    };
  }, [activeUnifiedModel.sourceKind, activeUnifiedModel.zooId, activeRealZoo?.zooId]);

  const handleRealZooDownloaded = useCallback(
    (zooId: string, bytes: Uint8Array) => {
      setActiveRealZoo({ zooId, bytes });
      setInspectorSubView('proxy');
      void refreshOpfsStats();
    },
    [refreshOpfsStats],
  );

  const handleOpenCachedEntry = useCallback(
    async (entry: CachedModelEntry, targetNav: 'inspector' | 'player') => {
      if (entry.source === 'zoo-real') {
        const zooId = entry.zooId ?? entry.modelId.replace(/^zoo-real:/, '').replace(/^zoo-real_/, '');
        const bytes = await readCachedModelBytes(entry.modelId);
        if (bytes) setActiveRealZoo({ zooId, bytes });
        setSelectedUnifiedModelId(`zoo:${zooId}`);
        setPreferences((prev) => ({ ...prev, activeModelId: 'custom' }));
        setInspectorSubView('proxy');
        setActiveNav(targetNav);
        return;
      }
      if (entry.modelId.startsWith('preset:')) {
        handleSelectUnifiedModel(entry.modelId);
      } else if (entry.modelId.startsWith('trained:')) {
        handleSelectUnifiedModel(entry.modelId);
      } else if (entry.modelId.startsWith('zoo:')) {
        handleSelectUnifiedModel(entry.modelId);
      }
      setActiveNav(targetNav);
    },
    [handleSelectUnifiedModel],
  );

  const handleClearOpfsCache = useCallback(async () => {
    await clearOpfsCache();
    setActiveRealZoo(null);
    await refreshOpfsStats();
  }, [refreshOpfsStats]);

  const handleModelRefined = useCallback(
    (refined: TrainedVisionModel, activateImmediately: boolean) => {
      setTrainedVisionModels((prev) => [refined, ...prev]);
      if (activateImmediately) {
        setSelectedUnifiedModelId(`trained:${refined.id}`);
        setPreferences((prev) => ({ ...prev, activeModelId: 'custom' }));
      }
    },
    [],
  );

  const { forecast, docName: forecastDocName } = useMemo(() => pickPrimaryForecast(documents), [documents]);

  const inspectedDoc = useMemo(
    () => documents.find((d) => d.id === inspectedDocId) ?? null,
    [documents, inspectedDocId],
  );

  const averageConfidence = useMemo(() => {
    const scored = documents.filter((d) => d.lastInference);
    if (scored.length === 0) return latestInference ? latestInference.confidence * 100 : null;
    const sum = scored.reduce((acc, d) => acc + (d.lastInference?.confidence ?? 0) * 100, 0);
    return sum / scored.length;
  }, [documents, latestInference]);

  const activeModelLabel = activeUnifiedModel?.name ?? runtime?.preset?.name ?? 'Modello ONNX locale';

  const densityPad =
    preferences.density === 'compact'
      ? 'p-4 lg:p-5 gap-4'
      : preferences.density === 'comfortable'
        ? 'p-6 lg:p-8 gap-7'
        : 'p-5 lg:p-6 gap-5';

  const navItems: Array<{ id: NavSection; label: string; icon: typeof LayoutDashboard }> = [
    { id: 'overview', label: 'Analisi', icon: LayoutDashboard },
    { id: 'models', label: 'Scelta modello', icon: Layers },
    { id: 'inspector', label: 'Inspector', icon: Network },
    { id: 'player', label: 'Player', icon: Play },
    { id: 'train', label: 'Addestra', icon: GraduationCap },
    { id: 'cache', label: 'Cache', icon: HardDrive },
    { id: 'documents', label: 'Documenti', icon: FileStack },
    { id: 'vision', label: 'Visione e Robot', icon: Camera },
    { id: 'custom-vision', label: 'Custom Vision', icon: ScanSearch },
    { id: 'graph-builder', label: 'Grafo Cognitivo', icon: Workflow },
    { id: 'charts', label: 'Grafici', icon: BarChart3 },
    { id: 'preferences', label: 'Preferenze', icon: SlidersHorizontal },
  ];

  const sectionTitles: Record<NavSection, string> = {
    overview: 'Analisi',
    models: 'Scelta modello',
    inspector: 'Inspector',
    player: 'Player',
    train: 'Addestra',
    cache: 'Cache modelli',
    documents: 'Documenti',
    vision: 'Visione e Robot',
    'custom-vision': 'Custom Vision',
    'graph-builder': 'Grafo Cognitivo',
    charts: 'Grafici',
    preferences: 'Preferenze',
  };

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex dark:border-slate-800 dark:bg-slate-900">
        <div className="flex h-15 items-center border-b border-slate-200 px-5 dark:border-slate-800">
          <button
            type="button"
            onClick={() => setActiveNav('overview')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap dark:text-slate-100"
          >
            Decisio
          </button>
        </div>

        <nav className="flex-1 space-y-1 p-3" aria-label="Navigazione principale">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveNav(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'bg-accent-soft text-accent'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="flex-1 text-left">{item.label}</span>
                {item.id === 'cache' && opfsStats.realModelCount > 0 && (
                  <span className="font-mono text-[11px] font-semibold text-blue-700 tabular-nums dark:text-blue-400">
                    {opfsStats.realModelCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-200 p-4 dark:border-slate-800">
          <p className="text-xs font-medium text-slate-800 dark:text-slate-200 truncate">
            {activeModelLabel}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
            Esecuzione 100% locale · Nessun servizio esterno
          </p>
          <button
            type="button"
            onClick={() => updatePreference('theme', preferences.theme === 'light' ? 'dark' : 'light')}
            className="mt-3 flex w-full items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <span>{preferences.theme === 'light' ? 'Tema chiaro' : 'Tema scuro'}</span>
            {preferences.theme === 'light' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-15 items-center justify-between gap-8 border-b border-slate-200 bg-white/95 px-5 backdrop-blur-xs lg:px-6 dark:border-slate-800 dark:bg-slate-900/95">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setExamplesMenuOpen(true)}
              aria-label="Apri menu esempi e navigazione"
              className="inline-flex h-9 items-center gap-2 shrink-0 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 transition-colors hover:border-slate-300 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <Menu className="h-4 w-4" />
              <span className="hidden sm:inline">Esempi</span>
            </button>
            <div className="flex items-center gap-2 text-sm whitespace-nowrap truncate">
              <span className="text-slate-500 dark:text-slate-400">Decisio</span>
              <span className="text-slate-300 dark:text-slate-700">/</span>
              <span className="font-semibold text-slate-900 dark:text-slate-100">
                {sectionTitles[activeNav]}
              </span>
            </div>
          </div>

          <div className="hidden items-center gap-2 text-xs text-slate-500 md:flex whitespace-nowrap shrink-0 dark:text-slate-400">
            <span>{activeModelLabel}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">{documents.length} file</span>
            <span aria-hidden="true">·</span>
            <span>Solo locale</span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <input
              ref={headerFileInputRef}
              type="file"
              multiple
              accept=".pdf,.txt,.csv,.json,.md,.log,.tsv,.png,.jpg,.jpeg,.webp,.gif,.bmp,.svg,.onnx"
              className="sr-only"
              onChange={(e) => {
                if (e.target.files) void handleFilesSelected(e.target.files);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => headerFileInputRef.current?.click()}
              className="btn-accent inline-flex h-9 items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg px-3.5 text-xs font-medium transition-colors"
            >
              <FileUp className="h-3.5 w-3.5" />
              <span>Carica file</span>
            </button>
          </div>
        </header>

        <main className={`mx-auto flex w-full max-w-[1440px] flex-1 flex-col ${densityPad}`}>
          {modelError && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
            >
              {modelError}
            </div>
          )}

          <RuntimeProgressBar
            loadProgress={loadProgress}
            inferenceProgress={inferenceProgress}
            opfsStats={opfsStats}
            onClearOpfsCache={() => void handleClearOpfsCache()}
            compact={activeNav === 'overview' && !loadProgress.active && !inferenceProgress.active}
          />

          {activeNav === 'overview' && (
            <>
              <SystemGuideSection
                onOpenExamples={() => setExamplesMenuOpen(true)}
                onOpenVision={() => setActiveNav('vision')}
                onOpenInspector={() => setActiveNav('inspector')}
                onOpenPreferences={() => setActiveNav('preferences')}
              />

              {/* Compact 4-metric KPI strip */}
              <section
                aria-label="Metriche principali"
                className="grid grid-cols-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white sm:grid-cols-4 sm:divide-x sm:divide-y-0 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900"
              >
                <div className="px-5 py-3.5">
                  <p className="text-xs text-slate-500 dark:text-slate-400">File nel dataset</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                    {documents.length}
                  </p>
                </div>
                <div className="px-5 py-3.5">
                  <p className="text-xs text-slate-500 dark:text-slate-400">Classe prevalente</p>
                  <p className="mt-1 truncate text-xl font-semibold text-slate-900 dark:text-slate-100">
                    {latestInference?.predictedLabel ?? '—'}
                  </p>
                </div>
                <div className="px-5 py-3.5">
                  <p className="text-xs text-slate-500 dark:text-slate-400">Confidenza media</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                    {averageConfidence !== null ? `${averageConfidence.toFixed(1)}%` : '—'}
                  </p>
                </div>
                <div className="px-5 py-3.5">
                  <p className="text-xs text-slate-500 dark:text-slate-400">Latenza ONNX</p>
                  <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                    {latestInference ? `${latestInference.latencyMs.toFixed(2)} ms` : '—'}
                  </p>
                </div>
              </section>

              {/* Main 2-column split: Chart.js + Local Q&A */}
              <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <ChartsPanel
                    mode={chartMode}
                    onModeChange={setChartMode}
                    distributionType={distributionType}
                    onDistributionTypeChange={setDistributionType}
                    liveHistory={liveHistory}
                    latestInference={latestInference}
                    activePreset={runtime?.preset ?? null}
                    customClassLabels={runtime?.customMeta?.classLabels ?? activeUnifiedModel.classLabels}
                    forecast={forecast}
                    forecastDocName={forecastDocName}
                    preferences={preferences}
                    isLiveRunning={isLiveRunning}
                    onToggleLive={() => setIsLiveRunning((v) => !v)}
                    onTriggerSample={() => void triggerLiveInference()}
                  />
                </div>
                <div className="lg:col-span-5">
                  <QaPanel
                    messages={messages}
                    onAsk={handleAsk}
                    onClearHistory={() => setMessages([])}
                    isBusy={isAnswering || !runtime}
                    documentCount={documents.length}
                    activeModelName={activeModelLabel}
                  />
                </div>
              </div>

              {/* Compact drag and drop upload bar */}
              <DropZone
                compact
                onFilesSelected={(files) => void handleFilesSelected(files)}
                isProcessing={isProcessingFiles}
                error={uploadError}
              />

              {/* Documents table */}
              <DocumentsTable
                documents={documents}
                onInspect={(d) => setInspectedDocId(d.id)}
                onRemove={(id) => void handleRemoveDocument(id)}
                onClearAll={handleClearAllDocuments}
                onLoadSamples={() => void handleLoadSamples()}
                compact={preferences.density === 'compact'}
              />
            </>
          )}

          {activeNav === 'documents' && (
            <div className="space-y-5">
              <div>
                <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
                  Caricamento e gestione documenti
                </h1>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                  Carica PDF, immagini, CSV, JSON, file di testo oppure importa direttamente un modello ONNX locale.
                </p>
              </div>

              <DropZone
                onFilesSelected={(files) => void handleFilesSelected(files)}
                isProcessing={isProcessingFiles}
                error={uploadError}
              />

              <DocumentsTable
                documents={documents}
                onInspect={(d) => setInspectedDocId(d.id)}
                onRemove={(id) => void handleRemoveDocument(id)}
                onClearAll={handleClearAllDocuments}
                onLoadSamples={() => void handleLoadSamples()}
                compact={preferences.density === 'compact'}
              />
            </div>
          )}

          {activeNav === 'vision' && (
            <VisionSimulatorPanel
              preferences={preferences}
              selectedScenarioId={selectedVisionScenarioId}
              onScenarioConsumed={() => setSelectedVisionScenarioId(null)}
              onSendImageToDataset={handleLoadImageIntoDataset}
            />
          )}

          {activeNav === 'custom-vision' && (
            <CustomVisionPanel
              trainedModels={trainedVisionModels}
              onModelTrained={(model) => setTrainedVisionModels((prev) => [model, ...prev])}
              onDeleteModel={(id) =>
                setTrainedVisionModels((prev) => prev.filter((m) => m.id !== id))
              }
              onInspectModel={handleInspectTrainedModel}
              onOpenGraphBuilder={() => setActiveNav('graph-builder')}
              isDark={preferences.theme === 'dark'}
            />
          )}

          {activeNav === 'graph-builder' && (
            <CognitiveGraphPanel
              preferences={preferences}
              trainedModels={trainedVisionModels}
              onOpenCustomVision={() => setActiveNav('custom-vision')}
            />
          )}

          {activeNav === 'charts' && (
            <div className="space-y-5">
              <div>
                <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
                  Grafici interattivi Chart.js
                </h1>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                  Analisi in tempo reale delle inferenze ONNX, distribuzione delle classi, peso delle caratteristiche e previsione lineare.
                </p>
              </div>

              <div className="min-h-[460px]">
                <ChartsPanel
                  expanded
                  mode={chartMode}
                  onModeChange={setChartMode}
                  distributionType={distributionType}
                  onDistributionTypeChange={setDistributionType}
                  liveHistory={liveHistory}
                  latestInference={latestInference}
                  activePreset={runtime?.preset ?? null}
                  customClassLabels={runtime?.customMeta?.classLabels ?? activeUnifiedModel.classLabels}
                  forecast={forecast}
                  forecastDocName={forecastDocName}
                  preferences={preferences}
                  isLiveRunning={isLiveRunning}
                  onToggleLive={() => setIsLiveRunning((v) => !v)}
                  onTriggerSample={() => void triggerLiveInference()}
                />
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <ChartsPanel
                  mode="distribution"
                  onModeChange={setChartMode}
                  distributionType={distributionType}
                  onDistributionTypeChange={setDistributionType}
                  liveHistory={liveHistory}
                  latestInference={latestInference}
                  activePreset={runtime?.preset ?? null}
                  customClassLabels={runtime?.customMeta?.classLabels ?? activeUnifiedModel.classLabels}
                  forecast={forecast}
                  forecastDocName={forecastDocName}
                  preferences={preferences}
                  isLiveRunning={isLiveRunning}
                  onToggleLive={() => setIsLiveRunning((v) => !v)}
                  onTriggerSample={() => void triggerLiveInference()}
                />
                <ChartsPanel
                  mode="features"
                  onModeChange={setChartMode}
                  distributionType={distributionType}
                  onDistributionTypeChange={setDistributionType}
                  liveHistory={liveHistory}
                  latestInference={latestInference}
                  activePreset={runtime?.preset ?? null}
                  customClassLabels={runtime?.customMeta?.classLabels ?? activeUnifiedModel.classLabels}
                  forecast={forecast}
                  forecastDocName={forecastDocName}
                  preferences={preferences}
                  isLiveRunning={isLiveRunning}
                  onToggleLive={() => setIsLiveRunning((v) => !v)}
                  onTriggerSample={() => void triggerLiveInference()}
                />
              </div>
            </div>
          )}

          {activeNav === 'models' && (
            <ModelSelectorPanel
              catalog={unifiedCatalog}
              selectedModel={activeUnifiedModel}
              onSelectModel={handleSelectUnifiedModel}
              onOpenInspector={(id) => {
                handleSelectUnifiedModel(id);
                setActiveNav('inspector');
              }}
              onOpenPlayer={(id) => {
                handleSelectUnifiedModel(id);
                setActiveNav('player');
              }}
              onOpenTrainer={(id) => {
                handleSelectUnifiedModel(id);
                setActiveNav('train');
              }}
            />
          )}

          {activeNav === 'player' && (
            <ModelPlayerPanel
              model={activeUnifiedModel}
              onnxBytes={activeUnifiedBytes}
              realOnnxBytes={
                activeUnifiedModel.sourceKind === 'zoo' &&
                activeUnifiedModel.zooId &&
                activeRealZoo?.zooId === activeUnifiedModel.zooId
                  ? activeRealZoo.bytes
                  : null
              }
              temperature={preferences.softmaxTemperature}
              isDark={preferences.theme === 'dark'}
              onRealModelDownloaded={handleRealZooDownloaded}
              onOpenModels={() => setActiveNav('models')}
              onOpenInspector={() => setActiveNav('inspector')}
              onOpenTrainer={() => setActiveNav('train')}
            />
          )}

          {activeNav === 'cache' && (
            <CacheManagerPanel
              onCacheChanged={() => {
                void refreshOpfsStats();
                if (activeRealZoo) {
                  void readCachedModelBytes(`zoo-real:${activeRealZoo.zooId}`).then((b) => {
                    if (!b) setActiveRealZoo(null);
                  });
                }
              }}
              onInspectModel={(entry) => void handleOpenCachedEntry(entry, 'inspector')}
              onPlayModel={(entry) => void handleOpenCachedEntry(entry, 'player')}
            />
          )}

          {activeNav === 'train' && (
            <ModelTrainerPanel
              model={activeUnifiedModel}
              currentOnnxBytes={activeUnifiedBytes}
              isDark={preferences.theme === 'dark'}
              onModelRefined={handleModelRefined}
              onOpenModels={() => setActiveNav('models')}
              onOpenInspector={() => setActiveNav('inspector')}
              onOpenPlayer={() => setActiveNav('player')}
            />
          )}

          {activeNav === 'inspector' && (() => {
            const isZooModel = activeUnifiedModel.sourceKind === 'zoo' && Boolean(activeUnifiedModel.zooId);
            const activeZooModel = isZooModel && activeUnifiedModel.zooId
              ? getZooModelById(activeUnifiedModel.zooId)
              : null;
            const presetModels = unifiedCatalog.filter((m) => m.sourceKind === 'preset');
            const trainedModels = unifiedCatalog.filter((m) => m.sourceKind === 'trained');
            const zooModels = unifiedCatalog.filter((m) => m.sourceKind === 'zoo');
            const uploadedModels = unifiedCatalog.filter((m) => m.sourceKind === 'uploaded');

            return (
              <div className="space-y-4">
                <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800 dark:bg-slate-900">
                  <div className="flex min-w-0 flex-1 flex-col gap-1 sm:flex-row sm:items-center sm:gap-3">
                    <div className="min-w-0">
                      <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                        Modello attivo · {MODALITY_LABELS[activeUnifiedModel.inputModality]} · {activeUnifiedModel.opset}
                      </p>
                      <p className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {activeUnifiedModel.name}
                      </p>
                    </div>
                    <select
                      aria-label="Seleziona modello da ispezionare"
                      value={selectedUnifiedModelId}
                      onChange={(e) => handleSelectUnifiedModel(e.target.value)}
                      className="h-8 max-w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-800 focus:border-blue-500 focus:outline-none sm:max-w-[270px] dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                    >
                      <optgroup label="ONNX integrati">
                        {presetModels.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.name}
                          </option>
                        ))}
                      </optgroup>
                      {trainedModels.length > 0 && (
                        <optgroup label="Addestrati / Rifiniti">
                          {trainedModels.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {uploadedModels.length > 0 && (
                        <optgroup label="File .onnx importato">
                          {uploadedModels.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      <optgroup label="ONNX Model Zoo (Git)">
                        {zooModels.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.name}
                          </option>
                        ))}
                      </optgroup>
                    </select>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    {activeZooModel && (
                      <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800">
                        <button
                          type="button"
                          onClick={() => setInspectorSubView('arch')}
                          className={`h-7 whitespace-nowrap rounded-md px-2.5 text-xs font-medium transition-colors ${
                            inspectorSubView === 'arch'
                              ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-slate-100'
                              : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                          }`}
                        >
                          Architettura Git
                        </button>
                        <button
                          type="button"
                          onClick={() => setInspectorSubView('proxy')}
                          className={`h-7 whitespace-nowrap rounded-md px-2.5 text-xs font-medium transition-colors ${
                            inspectorSubView === 'proxy'
                              ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-slate-100'
                              : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                          }`}
                        >
                          {activeRealZoo?.zooId === activeZooModel.id ? 'Grafo ONNX reale' : 'Grafo WASM locale'}
                        </button>
                      </div>
                    )}
                    <button
                      type="button"
                      onClick={() => setActiveNav('models')}
                      className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      <Layers className="h-3.5 w-3.5" />
                      <span>Catalogo</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveNav('player')}
                      className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium"
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>Player</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveNav('train')}
                      className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      <GraduationCap className="h-3.5 w-3.5" />
                      <span>Addestra</span>
                    </button>
                  </div>
                </div>

                {activeZooModel && inspectorSubView === 'arch' ? (
                  <ZooArchitectureInspector
                    key={activeZooModel.id}
                    zooModel={activeZooModel}
                    isRealCached={activeRealZoo?.zooId === activeZooModel.id}
                    onImportRealOnnx={(file) => void handleUploadCustomOnnx(file)}
                    onRealModelDownloaded={handleRealZooDownloaded}
                    onShowLocalProxyGraph={() => setInspectorSubView('proxy')}
                  />
                ) : (() => {
                  const realBytesForActive =
                    activeZooModel && activeRealZoo?.zooId === activeZooModel.id
                      ? activeRealZoo.bytes
                      : null;
                  const bytesToInspect =
                    realBytesForActive ??
                    (activeUnifiedModel.sourceKind === 'preset' ? null : activeUnifiedBytes);
                  return (
                    <ModelInspectorPanel
                      key={`${activeUnifiedModel.id}-${inspectorSubView}-${realBytesForActive ? 'real' : 'proxy'}`}
                      activeModelId={
                        activeUnifiedModel.sourceKind === 'preset' && activeUnifiedModel.presetId
                          ? activeUnifiedModel.presetId
                          : 'custom'
                      }
                      latestInference={latestInference}
                      customModelBytes={bytesToInspect}
                      customModelMeta={
                        activeUnifiedModel.sourceKind === 'preset' && !realBytesForActive
                          ? null
                          : {
                              fileName: realBytesForActive
                                ? `${activeZooModel?.id ?? activeUnifiedModel.name}.onnx (reale GitHub)`
                                : `${activeUnifiedModel.name}.onnx`,
                              sizeBytes: (bytesToInspect ?? activeUnifiedBytes).byteLength,
                              inputNames: ['input'],
                              outputNames: ['logits', 'risk_score'],
                              inputShape: [1, activeUnifiedModel.inputDim],
                              loadedAt: 0,
                            }
                      }
                    />
                  );
                })()}
              </div>
            );
          })()}

          {activeNav === 'preferences' && (
            <PreferencesPanel
              preferences={preferences}
              onChange={updatePreference}
              onReset={handleResetPreferences}
              onExportJson={handleExportJson}
              onExportCsv={handleExportCsv}
              onDownloadActiveOnnx={handleDownloadActiveOnnx}
              onUploadCustomOnnx={(file) => void handleUploadCustomOnnx(file)}
              customModelMeta={customModelMeta}
              onClearCustomModel={handleClearCustomModel}
            />
          )}
        </main>
      </div>

      <ExamplesBurgerDrawer
        open={examplesMenuOpen}
        onClose={() => setExamplesMenuOpen(false)}
        activeNav={activeNav}
        onNavigate={setActiveNav}
        onLoadCsvExample={handleLoadCsvExample}
        onLoadAllCsvExamples={handleLoadAllCsvExamples}
        onOpenImageScenario={handleOpenImageScenario}
        onLoadImageIntoDataset={handleLoadImageIntoDataset}
      />

      <DocumentDrawer document={inspectedDoc} onClose={() => setInspectedDocId(null)} />
    </div>
  );
}
