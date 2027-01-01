import { useEffect, useMemo, useRef, useState } from 'react';
import {
  CategoryScale,
  Chart,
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
  Download,
  ImagePlus,
  Layers,
  Network,
  Play,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import { TrainedVisionModel } from '../types';
import {
  computeAudioFeaturesFromSamples,
  decodeAudioFileToFeatures,
  FineTuneEpochLog,
  generateSyntheticAudioSamples,
  MODALITY_LABELS,
  trainOrRefineUnifiedModel,
  TrainingSampleItem,
  UnifiedModelSpec,
} from '../lib/unifiedModelRegistry';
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

interface ModelTrainerPanelProps {
  model: UnifiedModelSpec;
  currentOnnxBytes: Uint8Array;
  isDark: boolean;
  onModelRefined: (refined: TrainedVisionModel, activateImmediately: boolean) => void;
  onOpenModels: () => void;
  onOpenInspector: () => void;
  onOpenPlayer: () => void;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`Impossibile leggere ${file.name}`));
    reader.readAsDataURL(file);
  });
}

function parseSeries(raw: string): number[] {
  return raw
    .split(/[\s,;\n]+/)
    .map((x) => Number(x.replace(',', '.')))
    .filter((n) => Number.isFinite(n));
}

export function ModelTrainerPanel({
  model,
  currentOnnxBytes,
  isDark,
  onModelRefined,
  onOpenModels,
  onOpenInspector,
  onOpenPlayer,
}: ModelTrainerPanelProps) {
  const [availableTags, setAvailableTags] = useState<string[]>(model.classLabels);
  const [newTag, setNewTag] = useState('');
  const [samples, setSamples] = useState<TrainingSampleItem[]>([]);

  // Draft editors for non-image modalities
  const [draftText, setDraftText] = useState('');
  const [draftSeries, setDraftSeries] = useState('100, 115, 130, 145, 160');
  const [draftLabel, setDraftLabel] = useState('');
  const [draftTag, setDraftTag] = useState(model.classLabels[0] ?? 'classe_1');

  // Training settings
  const [refinedName, setRefinedName] = useState(`${model.shortName}-Rifinito`);
  const [warmStart, setWarmStart] = useState(true);
  const [activateImmediately, setActivateImmediately] = useState(true);
  const [epochs, setEpochs] = useState(40);
  const [learningRate, setLearningRate] = useState(0.08);
  const [isTraining, setIsTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [history, setHistory] = useState<FineTuneEpochLog[]>([]);
  const [predMap, setPredMap] = useState<Record<string, { predictedLabel: string; confidence: number; correct: boolean }>>({});
  const [lastRefined, setLastRefined] = useState<{ model: TrainedVisionModel; usedWarmStart: boolean } | null>(null);

  const fileRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLInputElement | null>(null);
  const chartCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);

  // Sync labels and clear incompatible examples when the globally chosen model changes
  useEffect(() => {
    setAvailableTags(model.classLabels);
    setDraftTag(model.classLabels[0] ?? 'classe_1');
    setRefinedName(`${model.shortName}-Rifinito`);
    setSamples([]);
    setHistory([]);
    setPredMap({});
    setTrainError(null);
    setLastRefined(null);
  }, [model.id, model.classLabels, model.shortName]);

  const distinctUsedTags = useMemo(
    () => new Set(samples.map((s) => s.tag.trim()).filter(Boolean)).size,
    [samples],
  );

  // Chart.js live training chart
  useEffect(() => {
    const canvas = chartCanvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const tickColor = isDark ? '#94a3b8' : '#64748b';
    const gridColor = isDark ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';

    const cfg: ChartConfiguration<'line'> = {
      type: 'line',
      data: {
        labels: history.map((h) => `E${h.epoch}`),
        datasets: [
          {
            label: 'Loss',
            data: history.map((h) => Number(h.loss.toFixed(4))),
            yAxisID: 'yLoss',
            borderColor: '#dc2626',
            backgroundColor: 'rgba(220,38,38,0.08)',
            borderWidth: 2,
            pointRadius: history.length > 25 ? 0 : 2.5,
            tension: 0.25,
            fill: true,
          },
          {
            label: 'Accuratezza (%)',
            data: history.map((h) => Number(h.accuracy.toFixed(1))),
            yAxisID: 'yAcc',
            borderColor: '#2563eb',
            borderWidth: 2,
            pointRadius: history.length > 25 ? 0 : 2.5,
            tension: 0.25,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 110 },
        plugins: {
          legend: {
            display: true,
            labels: { color: tickColor, boxWidth: 10, boxHeight: 10, font: { size: 11 } },
          },
        },
        scales: {
          x: { ticks: { color: tickColor, font: { size: 10 }, maxTicksLimit: 10 }, grid: { color: gridColor } },
          yLoss: {
            type: 'linear',
            position: 'left',
            beginAtZero: true,
            ticks: { color: tickColor, font: { size: 10 } },
            grid: { color: gridColor },
          },
          yAcc: {
            type: 'linear',
            position: 'right',
            min: 0,
            max: 100,
            ticks: { color: tickColor, font: { size: 10 } },
            grid: { drawOnChartArea: false },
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
  }, [history, isDark]);

  const handleAddTag = () => {
    const clean = newTag.trim();
    if (!clean) return;
    if (!availableTags.includes(clean)) {
      setAvailableTags((prev) => [...prev, clean]);
    }
    setDraftTag(clean);
    setNewTag('');
  };

  const handleLoadStarterExamples = () => {
    const tags = availableTags.length >= 2 ? availableTags : ['Classe A', 'Classe B'];
    const t0 = tags[0];
    const t1 = tags[1] ?? tags[0];
    const t2 = tags[2] ?? t1;

    if (model.inputModality === 'image') {
      const mapping = [t0, t1, t2, t0, t2, t1];
      const added: TrainingSampleItem[] = IMAGE_SCENARIOS.map((sc, i) => ({
        id: `st_${sc.id}`,
        label: sc.title,
        tag: mapping[i % mapping.length],
        modality: 'image',
        imageUrl: sc.imageUrl,
      }));
      setSamples((prev) => [...added, ...prev.filter((p) => !p.id.startsWith('st_'))]);
    } else if (model.inputModality === 'text') {
      const added: TrainingSampleItem[] = [
        {
          id: 'st_txt_1',
          label: 'Report positivo',
          tag: t0,
          modality: 'text',
          textContent: 'Andamento regolare, conforme agli obiettivi trimestrali con crescita costante e zero ritardi.',
        },
        {
          id: 'st_txt_2',
          label: 'Allerta sensori',
          tag: t2,
          modality: 'text',
          textContent: 'Critico: guasto urgente linea produzione, temperatura 98°C, rischio blocco immediato entro oggi.',
        },
        {
          id: 'st_txt_3',
          label: 'Nota monitoraggio',
          tag: t1,
          modality: 'text',
          textContent: 'Verifica parziale programmata per la prossima settimana con lieve scostamento sui tempi.',
        },
        {
          id: 'st_txt_4',
          label: 'Consegna conforme',
          tag: t0,
          modality: 'text',
          textContent: 'Audit approvato con ottimo rendimento e documentazione completa e regolare.',
        },
      ];
      setSamples((prev) => [...added, ...prev.filter((p) => !p.id.startsWith('st_'))]);
    } else if (model.inputModality === 'audio') {
      const mk = (preset: 'voice' | 'noise' | 'silence', id: string, label: string, tag: string): TrainingSampleItem => {
        const { samples: raw, sampleRate } = generateSyntheticAudioSamples(preset);
        const st = computeAudioFeaturesFromSamples(raw, sampleRate);
        return {
          id,
          label,
          tag,
          modality: 'audio',
          audioVector: st.vector,
          audioSummary: `RMS ${st.rms.toFixed(2)} · ZCR ${st.zcr.toFixed(3)}`,
        };
      };
      setSamples([
        mk('voice', 'st_au_1', 'Comando vocale 1', t0),
        mk('voice', 'st_au_2', 'Parlato chiaro 2', t0),
        mk('noise', 'st_au_3', 'Rumore banda larga', t1),
        mk('silence', 'st_au_4', 'Silenzio ambiente', t2),
      ]);
    } else {
      const added: TrainingSampleItem[] = [
        { id: 'st_tb_1', label: 'Trend positivo A', tag: t0, modality: 'tabular', numericSeries: [100, 120, 140, 165, 190, 220] },
        { id: 'st_tb_2', label: 'Trend positivo B', tag: t0, modality: 'tabular', numericSeries: [320, 340, 355, 380, 410, 440] },
        { id: 'st_tb_3', label: 'Serie stabile', tag: t1, modality: 'tabular', numericSeries: [200, 204, 198, 201, 203, 199] },
        { id: 'st_tb_4', label: 'Picco critico', tag: t2, modality: 'tabular', numericSeries: [60, 72, 85, 92, 101, 99] },
      ];
      setSamples((prev) => [...added, ...prev.filter((p) => !p.id.startsWith('st_'))]);
    }
    setTrainError(null);
  };

  const handleAddImageFiles = async (files: FileList | File[]) => {
    const imgs = Array.from(files).filter((f) => f.type.startsWith('image/'));
    if (imgs.length === 0) return;
    const tag = draftTag || availableTags[0] || 'classe_1';
    const items: TrainingSampleItem[] = [];
    for (const f of imgs) {
      const url = await fileToDataUrl(f);
      items.push({
        id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
        label: f.name,
        tag,
        modality: 'image',
        imageUrl: url,
      });
    }
    setSamples((prev) => [...items, ...prev]);
  };

  const handleAddAudioFiles = async (files: FileList | File[]) => {
    const tag = draftTag || availableTags[0] || 'classe_1';
    for (const f of Array.from(files)) {
      try {
        const st = await decodeAudioFileToFeatures(f);
        setSamples((prev) => [
          {
            id: `au_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
            label: f.name,
            tag,
            modality: 'audio',
            audioVector: st.vector,
            audioSummary: `${st.durationSec.toFixed(1)}s · RMS ${st.rms.toFixed(2)}`,
          },
          ...prev,
        ]);
      } catch {
        setTrainError(`Impossibile decodificare ${f.name}.`);
      }
    }
  };

  const handleAddManualSample = () => {
    if (model.inputModality === 'text') {
      if (!draftText.trim()) return;
      setSamples((prev) => [
        {
          id: `txt_${Date.now()}`,
          label: draftLabel.trim() || draftText.trim().slice(0, 34),
          tag: draftTag,
          modality: 'text',
          textContent: draftText.trim(),
        },
        ...prev,
      ]);
      setDraftText('');
      setDraftLabel('');
    } else if (model.inputModality === 'tabular') {
      const vals = parseSeries(draftSeries);
      if (vals.length < 2) {
        setTrainError('Inserisci almeno 2 valori numerici.');
        return;
      }
      setSamples((prev) => [
        {
          id: `tb_${Date.now()}`,
          label: draftLabel.trim() || `Serie (${vals.length} valori)`,
          tag: draftTag,
          modality: 'tabular',
          numericSeries: vals,
        },
        ...prev,
      ]);
      setDraftLabel('');
    }
  };

  const handleRunTraining = async () => {
    setTrainError(null);
    setHistory([]);
    setPredMap({});
    if (samples.length < 2 || distinctUsedTags < 2) {
      setTrainError('Aggiungi almeno 2 esempi con almeno 2 etichette distinte.');
      return;
    }

    setIsTraining(true);
    try {
      const res = await trainOrRefineUnifiedModel({
        baseSpec: model,
        currentOnnxBytes,
        modelName: refinedName.trim() || `${model.shortName}-Rifinito`,
        samples,
        epochs,
        learningRate,
        warmStart,
        onEpoch: (log) => setHistory((prev) => [...prev, log]),
      });
      const pm: Record<string, { predictedLabel: string; confidence: number; correct: boolean }> = {};
      for (const p of res.predictions) {
        pm[p.sampleId] = {
          predictedLabel: p.predictedLabel,
          confidence: p.confidence,
          correct: p.correct,
        };
      }
      setPredMap(pm);
      setLastRefined({ model: res.model, usedWarmStart: res.usedWarmStart });
      onModelRefined(res.model, activateImmediately);
    } catch (err) {
      setTrainError(
        err instanceof Error ? `Errore addestramento: ${err.message}` : 'Errore addestramento.',
      );
    } finally {
      setIsTraining(false);
    }
  };

  const lastLog = history[history.length - 1] ?? null;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Addestra / Rifinisci · Ingresso adattato a: {MODALITY_LABELS[model.inputModality]}
          </p>
          <h1 className="mt-0.5 text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Rifinisci {model.name}
          </h1>
          <p className="mt-1 max-w-3xl text-xs text-slate-600 dark:text-slate-400">
            Aggiungi nuovi esempi coerenti con l’ingresso del modello scelto ({MODALITY_LABELS[model.inputModality]} → {model.classLabels.length} classi), aggiorna le etichette e genera una nuova versione <span className="font-mono">.onnx</span> direttamente nel browser.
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
            onClick={onOpenPlayer}
            className="inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Player</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Examples & Tags editor adapted to modality */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                1. Esempi di rifinitura ({MODALITY_LABELS[model.inputModality]})
              </h2>
              <p className="text-xs text-slate-500 tabular-nums dark:text-slate-400">
                {samples.length} esempi · {distinctUsedTags} etichette usate
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleLoadStarterExamples}
                className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-medium text-slate-700 hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                <span>Carica esempi pronti</span>
              </button>
              {model.inputModality === 'image' && (
                <>
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>Aggiungi foto</span>
                  </button>
                  <input
                    ref={fileRef}
                    type="file"
                    multiple
                    accept="image/*"
                    className="sr-only"
                    onChange={(e) => {
                      if (e.target.files) void handleAddImageFiles(e.target.files);
                      e.target.value = '';
                    }}
                  />
                </>
              )}
              {model.inputModality === 'audio' && (
                <>
                  <button
                    type="button"
                    onClick={() => audioRef.current?.click()}
                    className="btn-accent inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>Aggiungi audio</span>
                  </button>
                  <input
                    ref={audioRef}
                    type="file"
                    multiple
                    accept="audio/*"
                    className="sr-only"
                    onChange={(e) => {
                      if (e.target.files) void handleAddAudioFiles(e.target.files);
                      e.target.value = '';
                    }}
                  />
                </>
              )}
            </div>
          </div>

          {/* Output classes/tags editor */}
          <div className="flex flex-col gap-2 border-b border-slate-200 px-5 py-3 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
              <span className="font-medium text-slate-500">Classi:</span>
              {availableTags.map((t) => (
                <span key={t} className="font-mono text-[11px] text-slate-800 dark:text-slate-200">
                  {t}
                </span>
              ))}
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <input
                type="text"
                value={newTag}
                onChange={(e) => setNewTag(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    handleAddTag();
                  }
                }}
                placeholder="Nuova classe…"
                className="h-8 w-36 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
              <button
                type="button"
                onClick={handleAddTag}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Aggiungi</span>
              </button>
            </div>
          </div>

          <div className="space-y-4 p-5">
            {/* Inline quick composer for text or tabular models */}
            {(model.inputModality === 'text' || model.inputModality === 'tabular') && (
              <div className="space-y-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 dark:border-slate-800 dark:bg-slate-800/40">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <input
                    type="text"
                    value={draftLabel}
                    onChange={(e) => setDraftLabel(e.target.value)}
                    placeholder="Nome esempio (opzionale)"
                    className="h-8 rounded-lg border border-slate-200 bg-white px-2.5 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  />
                  <select
                    value={draftTag}
                    onChange={(e) => setDraftTag(e.target.value)}
                    className="h-8 rounded-lg border border-slate-200 bg-white px-2 text-xs font-mono dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  >
                    {availableTags.map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                </div>
                {model.inputModality === 'text' ? (
                  <textarea
                    rows={2}
                    value={draftText}
                    onChange={(e) => setDraftText(e.target.value)}
                    placeholder="Scrivi un testo di esempio da associare alla classe…"
                    className="w-full rounded-lg border border-slate-200 bg-white p-2.5 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  />
                ) : (
                  <input
                    type="text"
                    value={draftSeries}
                    onChange={(e) => setDraftSeries(e.target.value)}
                    placeholder="Es: 100, 120, 145, 170"
                    className="h-8 w-full rounded-lg border border-slate-200 bg-white px-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  />
                )}
                <button
                  type="button"
                  onClick={handleAddManualSample}
                  className="btn-accent inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Aggiungi esempio</span>
                </button>
              </div>
            )}

            {/* List / Grid of samples */}
            {samples.length === 0 ? (
              <div className="flex h-48 items-center justify-center rounded-lg border border-dashed border-slate-300 px-6 text-center text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
                Nessun esempio caricato. Premi “Carica esempi pronti” o aggiungi i tuoi dati ({MODALITY_LABELS[model.inputModality]}) per rifinire {model.name}.
              </div>
            ) : (
              <div className="grid max-h-[380px] grid-cols-1 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2">
                {samples.map((s) => {
                  const pred = predMap[s.id];
                  return (
                    <div
                      key={s.id}
                      className="flex flex-col gap-2 rounded-lg border border-slate-200 bg-slate-50/50 p-3 dark:border-slate-800 dark:bg-slate-800/40"
                    >
                      {s.modality === 'image' && s.imageUrl && (
                        <img src={s.imageUrl} alt={s.label} className="h-24 w-full rounded object-cover" />
                      )}
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <p className="truncate text-xs font-medium text-slate-900 dark:text-slate-100">
                            {s.label}
                          </p>
                          {s.textContent && (
                            <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-500 dark:text-slate-400">
                              {s.textContent}
                            </p>
                          )}
                          {s.numericSeries && (
                            <p className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                              [{s.numericSeries.join(', ')}]
                            </p>
                          )}
                          {s.audioSummary && (
                            <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                              {s.audioSummary}
                            </p>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => setSamples((prev) => prev.filter((item) => item.id !== s.id))}
                          className="shrink-0 rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/30"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <select
                        value={s.tag}
                        onChange={(e) => {
                          const val = e.target.value;
                          setSamples((prev) =>
                            prev.map((item) => (item.id === s.id ? { ...item, tag: val } : item)),
                          );
                        }}
                        className="h-7 w-full rounded border border-slate-200 bg-white px-2 text-[11px] font-mono dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                      >
                        {availableTags.map((t) => (
                          <option key={t} value={t}>{t}</option>
                        ))}
                      </select>
                      {pred && (
                        <p className={`text-[10px] font-medium tabular-nums ${pred.correct ? 'text-emerald-700 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-400'}`}>
                          Esito ONNX: {pred.predictedLabel} ({(pred.confidence * 100).toFixed(0)}%)
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* Right: Training controls + Live Chart.js */}
        <section className="flex flex-col rounded-xl border border-slate-200 bg-white lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              2. Configurazione e rifinitura ONNX
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Discesa del gradiente reale con cross-entropy e softmax
            </p>
          </div>

          <div className="space-y-4 p-5">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Nome modello rifinito
              </label>
              <input
                type="text"
                value={refinedName}
                onChange={(e) => setRefinedName(e.target.value)}
                className="mt-1 h-9 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs">
                  <span>Epoche</span>
                  <span className="font-mono tabular-nums text-slate-500">{epochs}</span>
                </div>
                <input
                  type="range"
                  min={15}
                  max={100}
                  step={5}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs">
                  <span>Learning rate</span>
                  <span className="font-mono tabular-nums text-slate-500">{learningRate.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.02}
                  max={0.25}
                  step={0.01}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </div>
            </div>

            <div className="space-y-2 text-xs text-slate-700 dark:text-slate-300">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={warmStart}
                  onChange={(e) => setWarmStart(e.target.checked)}
                  className="rounded accent-blue-600"
                />
                <span>Rifinisci dai pesi attuali del modello (warm-start se dimensioni compatibili)</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={activateImmediately}
                  onChange={(e) => setActivateImmediately(e.target.checked)}
                  className="rounded accent-blue-600"
                />
                <span>Imposta subito il modello rifinito come modello attivo</span>
              </label>
            </div>

            <button
              type="button"
              disabled={isTraining || samples.length < 2 || distinctUsedTags < 2}
              onClick={() => void handleRunTraining()}
              className="btn-accent inline-flex h-10 w-full items-center justify-center gap-2 rounded-lg text-xs font-semibold disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>
                {isTraining
                  ? `Rifinitura… (${lastLog?.epoch ?? 0}/${epochs})`
                  : 'Avvia rifinitura ONNX'}
              </span>
            </button>

            {trainError && (
              <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300">
                {trainError}
              </div>
            )}

            <div className="relative h-52 w-full rounded-lg border border-slate-200 bg-white p-2 dark:border-slate-800 dark:bg-slate-950/60">
              {history.length === 0 ? (
                <div className="flex h-full items-center justify-center text-center text-xs text-slate-400">
                  Le curve Loss e Accuratezza verranno mostrate qui in tempo reale.
                </div>
              ) : (
                <canvas ref={chartCanvasRef} />
              )}
            </div>

            {lastRefined && (
              <div className="space-y-2.5 rounded-lg border border-emerald-200 bg-emerald-50/60 p-3.5 text-xs dark:border-emerald-900/50 dark:bg-emerald-950/20">
                <p className="font-semibold text-emerald-900 dark:text-emerald-200">
                  Salvato: {lastRefined.model.name} ({lastRefined.model.accuracy.toFixed(1)}%)
                </p>
                <p className="text-[11px] text-emerald-800 dark:text-emerald-300">
                  Modalità: {lastRefined.usedWarmStart ? 'Warm-start sui pesi esistenti' : 'Inizializzazione nuova testa ONNX'} · Loss finale {lastRefined.model.finalLoss.toFixed(3)}
                </p>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => downloadOnnxModelBytes(lastRefined.model.onnxBytes, `${lastRefined.model.name}.onnx`)}
                    className="inline-flex h-8 items-center gap-1 rounded-lg border border-emerald-300 bg-white px-2.5 text-[11px] font-medium text-emerald-900 dark:border-emerald-800 dark:bg-slate-900 dark:text-emerald-200"
                  >
                    <Download className="h-3 w-3" />
                    <span>Scarica .onnx</span>
                  </button>
                  <button
                    type="button"
                    onClick={onOpenPlayer}
                    className="inline-flex h-8 items-center gap-1 rounded-lg border border-emerald-300 bg-white px-2.5 text-[11px] font-medium text-emerald-900 dark:border-emerald-800 dark:bg-slate-900 dark:text-emerald-200"
                  >
                    <Play className="h-3 w-3" />
                    <span>Prova nel Player</span>
                  </button>
                  <button
                    type="button"
                    onClick={onOpenInspector}
                    className="inline-flex h-8 items-center gap-1 rounded-lg border border-emerald-300 bg-white px-2.5 text-[11px] font-medium text-emerald-900 dark:border-emerald-800 dark:bg-slate-900 dark:text-emerald-200"
                  >
                    <Network className="h-3 w-3" />
                    <span>Ispeziona</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
