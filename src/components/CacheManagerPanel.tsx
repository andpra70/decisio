import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  HardDrive,
  Play,
  RefreshCw,
  ScanSearch,
  Trash2,
  X,
} from 'lucide-react';
import {
  CachedModelEntry,
  clearOpfsCache,
  deleteCachedModel,
  DownloadProgressInfo,
  downloadZooModelToCache,
  getOpfsCacheStats,
  listCachedModels,
  OpfsCacheStats,
  readCachedModelBytes,
} from '../lib/opfsModelCache';
import { ONNX_MODEL_ZOO } from '../lib/onnxModelZoo';
import {
  formatBytesCompact,
  ZOO_DOWNLOAD_CATALOG,
} from '../lib/zooDownloadCatalog';
import { downloadOnnxModelBytes } from '../lib/onnxEngine';
import {
  getCachedOutputDatasetSync,
  loadOutputDataset,
  OUTPUT_DATASETS,
  type LoadedOutputDataset,
  type OutputDatasetId,
} from '../lib/zooOutputDatasets';

interface CacheManagerPanelProps {
  onCacheChanged: () => void;
  onInspectModel: (entry: CachedModelEntry) => void;
  onPlayModel: (entry: CachedModelEntry) => void;
}

const SOURCE_LABELS: Record<CachedModelEntry['source'], string> = {
  'zoo-real': 'ONNX reale (GitHub)',
  'zoo-proxy': 'Proxy WASM locale',
  preset: 'Integrato',
  trained: 'Addestrato',
  uploaded: 'Importato locale',
};

export function CacheManagerPanel({
  onCacheChanged,
  onInspectModel,
  onPlayModel,
}: CacheManagerPanelProps) {
  const [entries, setEntries] = useState<CachedModelEntry[]>([]);
  const [stats, setStats] = useState<OpfsCacheStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [dlProgress, setDlProgress] = useState<DownloadProgressInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filterMode, setFilterMode] = useState<'all' | 'recommended' | 'cached'>('all');
  const [labelDatasets, setLabelDatasets] = useState<Record<string, LoadedOutputDataset | null>>({});
  const [loadingDatasetId, setLoadingDatasetId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshDatasets = useCallback(() => {
    const next: Record<string, LoadedOutputDataset | null> = {};
    for (const id of Object.keys(OUTPUT_DATASETS) as OutputDatasetId[]) {
      if (id === 'none') continue;
      next[id] = getCachedOutputDatasetSync(id);
    }
    setLabelDatasets(next);
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [list, st] = await Promise.all([listCachedModels(), getOpfsCacheStats()]);
      setEntries(list);
      setStats(st);
      refreshDatasets();
    } finally {
      setLoading(false);
    }
  }, [refreshDatasets]);

  const handleDownloadDataset = async (datasetId: OutputDatasetId, force = false) => {
    setLoadingDatasetId(datasetId);
    setError(null);
    try {
      await loadOutputDataset(datasetId, force);
      refreshDatasets();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Errore scaricamento dataset classi.');
    } finally {
      setLoadingDatasetId(null);
    }
  };

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const cachedRealIds = useMemo(() => {
    const set = new Set<string>();
    for (const e of entries) {
      if (e.source === 'zoo-real' && e.zooId) set.add(e.zooId);
      if (e.modelId.startsWith('zoo-real:')) set.add(e.modelId.replace('zoo-real:', ''));
    }
    return set;
  }, [entries]);

  const downloadableList = useMemo(() => {
    return ONNX_MODEL_ZOO.map((m) => ({
      model: m,
      spec: ZOO_DOWNLOAD_CATALOG[m.id],
      isCached: cachedRealIds.has(m.id),
    }))
      .filter((row) => row.spec?.available)
      .filter((row) => {
        if (filterMode === 'recommended') return row.spec.recommendedForBrowser;
        if (filterMode === 'cached') return row.isCached;
        return true;
      })
      .sort((a, b) => a.spec.sizeBytes - b.spec.sizeBytes);
  }, [cachedRealIds, filterMode]);

  const handleDownload = async (zooId: string, name: string, inputShape: string, outputSummary: string) => {
    if (downloadingId) return;
    setError(null);
    setDownloadingId(zooId);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await downloadZooModelToCache(
        zooId,
        name,
        { inputShape, outputSummary },
        (info) => setDlProgress(info),
        controller.signal,
      );
      await refresh();
      onCacheChanged();
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        setError('Download annullato.');
      } else {
        setError(err instanceof Error ? err.message : 'Errore durante il download.');
      }
    } finally {
      setDownloadingId(null);
      setDlProgress(null);
      abortRef.current = null;
    }
  };

  const handleDeleteEntry = async (entry: CachedModelEntry) => {
    await deleteCachedModel(entry.modelId);
    await refresh();
    onCacheChanged();
  };

  const handleClearAll = async () => {
    await clearOpfsCache();
    await refresh();
    onCacheChanged();
  };

  const handleSaveToDisk = async (entry: CachedModelEntry) => {
    const bytes = await readCachedModelBytes(entry.modelId);
    if (!bytes) {
      setError('Impossibile leggere il file dalla cache.');
      return;
    }
    downloadOnnxModelBytes(bytes, entry.fileName.endsWith('.onnx') ? entry.fileName : `${entry.fileName}.onnx`);
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-end sm:justify-between dark:border-slate-800">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Cache modelli ONNX (OPFS)
          </h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-600 dark:text-slate-400">
            Gestisci i veri modelli <code className="font-mono text-xs">.onnx</code> scaricati da GitHub e salvati localmente nel browser (Origin Private File System). Ogni modello salvato si apre istantaneamente in <strong>Inspector</strong> e <strong>Player</strong> senza riscaricarlo.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void refresh()}
            className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Aggiorna</span>
          </button>
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={() => void handleClearAll()}
            className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border border-red-200 bg-red-50 px-3 text-xs font-medium text-red-700 hover:bg-red-100 disabled:opacity-40 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Svuota cache</span>
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <section className="grid grid-cols-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white sm:grid-cols-4 sm:divide-x sm:divide-y-0 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900">
        <div className="px-4 py-3.5">
          <p className="text-xs text-slate-500 dark:text-slate-400">Spazio cache usato</p>
          <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {formatBytesCompact(stats?.totalBytes ?? 0)}
          </p>
        </div>
        <div className="px-4 py-3.5">
          <p className="text-xs text-slate-500 dark:text-slate-400">Modelli reali scaricati</p>
          <p className="mt-0.5 font-mono text-xl font-semibold text-blue-700 tabular-nums dark:text-blue-400">
            {stats?.realModelCount ?? 0}
          </p>
        </div>
        <div className="px-4 py-3.5">
          <p className="text-xs text-slate-500 dark:text-slate-400">File totali in cache</p>
          <p className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {stats?.fileCount ?? 0}
          </p>
        </div>
        <div className="px-4 py-3.5">
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Archiviazione ({stats?.supported ? 'OPFS' : 'RAM'})
          </p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
            {stats?.quotaBytes ? `Quota ${formatBytesCompact(stats.quotaBytes)}` : stats?.supported ? 'Attivo' : 'Fallback RAM'}
          </p>
        </div>
      </section>

      {/* Active download progress bar */}
      {downloadingId && dlProgress && (
        <section className="space-y-2 rounded-xl border border-blue-200 bg-blue-50/70 px-5 py-3.5 dark:border-blue-900/50 dark:bg-blue-950/30">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-medium text-blue-950 dark:text-blue-100">
            <span>{dlProgress.stage}</span>
            <div className="flex items-center gap-3">
              <span className="font-mono text-[11px] tabular-nums">
                {formatBytesCompact(dlProgress.receivedBytes)} / {formatBytesCompact(dlProgress.totalBytes)}
                {dlProgress.speedMBps ? ` · ${dlProgress.speedMBps.toFixed(1)} MB/s` : ''}
                {` · ${Math.round(dlProgress.percent)}%`}
              </span>
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex h-6 items-center gap-1 rounded border border-red-300 bg-white px-2 text-[11px] font-medium text-red-700 hover:bg-red-50 dark:border-red-800 dark:bg-slate-900 dark:text-red-300"
              >
                <X className="h-3 w-3" />
                <span>Annulla</span>
              </button>
            </div>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-blue-200/80 dark:bg-blue-950">
            <div
              className="h-full rounded-full bg-blue-600 transition-all duration-150 dark:bg-blue-400"
              style={{ width: `${Math.max(2, Math.min(100, dlProgress.percent))}%` }}
            />
          </div>
        </section>
      )}

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
          {error}
        </div>
      )}

      {/* Cached Models Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <HardDrive className="h-4 w-4 text-slate-500" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Modelli salvati in cache ({entries.length})
            </h2>
          </div>
        </div>

        {loading ? (
          <div className="px-5 py-8 text-center text-xs text-slate-500">Lettura cache OPFS…</div>
        ) : entries.length === 0 ? (
          <div className="px-5 py-10 text-center text-xs text-slate-500 dark:text-slate-400">
            Nessun modello presente nella cache. Scarica uno dei modelli ufficiali dalla tabella qui sotto (es. <strong>MNIST 26 KB</strong>, <strong>UltraFace 1.2 MB</strong> o <strong>MobileNet v2 13.3 MB</strong>).
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Modello</th>
                  <th className="px-4 py-2.5">Origine</th>
                  <th className="px-4 py-2.5">Dimensione</th>
                  <th className="px-4 py-2.5">Opset</th>
                  <th className="px-4 py-2.5">Storage</th>
                  <th className="px-4 py-2.5">Data</th>
                  <th className="px-4 py-2.5 text-right">Azioni</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {entries.map((entry) => (
                  <tr key={entry.modelId} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-3">
                      <p className="font-semibold text-slate-900 dark:text-slate-100">
                        {entry.displayName}
                      </p>
                      <p className="font-mono text-[10px] text-slate-500">{entry.fileName}</p>
                    </td>
                    <td className="px-4 py-3 text-slate-700 dark:text-slate-300">
                      <span className={entry.source === 'zoo-real' ? 'font-semibold text-blue-700 dark:text-blue-400' : ''}>
                        {SOURCE_LABELS[entry.source]}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {formatBytesCompact(entry.sizeBytes)}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-600 dark:text-slate-400">
                      {entry.opset ?? '—'}
                    </td>
                    <td className="px-4 py-3 text-[11px] font-medium text-slate-600 dark:text-slate-400">
                      {entry.storage === 'opfs' ? 'OPFS' : 'Memoria'}
                    </td>
                    <td className="px-4 py-3 text-[11px] text-slate-500">
                      {new Date(entry.cachedAt).toLocaleString('it-IT', {
                        day: '2-digit',
                        month: '2-digit',
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex items-center justify-end gap-1.5">
                        <button
                          type="button"
                          onClick={() => onInspectModel(entry)}
                          className="inline-flex h-7 items-center gap-1 rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                        >
                          <ScanSearch className="h-3 w-3" />
                          <span>Grafo</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => onPlayModel(entry)}
                          className="btn-accent inline-flex h-7 items-center gap-1 rounded-md px-2 text-[11px] font-medium"
                        >
                          <Play className="h-3 w-3" />
                          <span>Play</span>
                        </button>
                        <button
                          type="button"
                          title="Scarica file .onnx su disco"
                          onClick={() => void handleSaveToDisk(entry)}
                          className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          title="Rimuovi dalla cache"
                          onClick={() => void handleDeleteEntry(entry)}
                          className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-red-200 bg-white text-red-600 hover:bg-red-50 dark:border-red-900/50 dark:bg-slate-800 dark:text-red-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Official GitHub Model Zoo Downloader */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Scarica modelli ufficiali da github.com/onnx/models
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Ordinati dal più leggero al più pesante. Consigliati sotto 65 MB per inferenza rapida in WebAssembly.
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            {([
              ['all', 'Tutti'],
              ['recommended', 'Consigliati'],
              ['cached', 'In cache'],
            ] as const).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilterMode(id)}
                className={`h-7 whitespace-nowrap rounded-md px-2.5 text-xs font-medium ${
                  filterMode === id
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Modello</th>
                <th className="px-4 py-2.5">Categoria</th>
                <th className="px-4 py-2.5">Input</th>
                <th className="px-4 py-2.5">Peso reale</th>
                <th className="px-4 py-2.5">Opset</th>
                <th className="px-4 py-2.5 text-right">Azione</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {downloadableList.map(({ model, spec, isCached }) => {
                const isBusy = downloadingId === model.id;
                return (
                  <tr key={model.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-2.5">
                      <p className="font-semibold text-slate-900 dark:text-slate-100">
                        {model.name}
                      </p>
                      <p className="font-mono text-[10px] text-slate-500">{spec.fileName}</p>
                    </td>
                    <td className="px-4 py-2.5 text-slate-600 dark:text-slate-400">
                      {model.categoryLabel}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                      {model.inputShape}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                      {formatBytesCompact(spec.sizeBytes)}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-500">{spec.opset}</td>
                    <td className="px-4 py-2.5 text-right">
                      {isCached ? (
                        <div className="inline-flex items-center gap-1.5">
                          <span className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                            In cache
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              onInspectModel({
                                modelId: `zoo-real:${model.id}`,
                                fileKey: `${model.id}.onnx`,
                                fileName: spec.fileName,
                                displayName: model.name,
                                source: 'zoo-real',
                                sizeBytes: spec.sizeBytes,
                                cachedAt: Date.now(),
                                zooId: model.id,
                                storage: 'opfs',
                              })
                            }
                            className="inline-flex h-7 items-center gap-1 rounded-md border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                          >
                            Grafo
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={Boolean(downloadingId)}
                          onClick={() =>
                            void handleDownload(
                              model.id,
                              model.name,
                              model.inputShape,
                              model.outputSummary,
                            )
                          }
                          className="btn-accent inline-flex h-7 items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 text-[11px] font-medium disabled:opacity-50"
                        >
                          <Download className="h-3 w-3" />
                          <span>{isBusy ? 'Download…' : 'Scarica'}</span>
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Output Class / Segmentation / Detection Label Datasets */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-200 px-5 py-3 dark:border-slate-800">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Dataset di output (classi, segmenti e tag)
          </h2>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            Etichette reali scaricate automaticamente da GitHub al primo Play e salvate nella cache locale del browser per mostrare nomi e colori esatti.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Dataset</th>
                <th className="px-4 py-2.5">Tipo</th>
                <th className="px-4 py-2.5">Anteprima etichette</th>
                <th className="px-4 py-2.5">Stato</th>
                <th className="px-4 py-2.5 text-right">Azione</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {Object.values(OUTPUT_DATASETS)
                .filter((d) => d.id !== 'none')
                .map((spec) => {
                  const loaded = labelDatasets[spec.id];
                  const isBusy = loadingDatasetId === spec.id;
                  return (
                    <tr key={spec.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                      <td className="px-4 py-2.5">
                        <p className="font-semibold text-slate-900 dark:text-slate-100">{spec.name}</p>
                        <p className="text-[10.5px] text-slate-500">{spec.sourceLabel}</p>
                      </td>
                      <td className="px-4 py-2.5 capitalize text-slate-600 dark:text-slate-400">
                        {spec.kind}
                      </td>
                      <td className="px-4 py-2.5">
                        {loaded && loaded.labels.length > 0 ? (
                          <div className="flex flex-wrap items-center gap-1">
                            {loaded.labels.slice(0, 4).map((lbl, idx) => (
                              <span
                                key={`${spec.id}-${idx}`}
                                className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                              >
                                {spec.kind === 'segmentation' && (
                                  <span
                                    className="h-2 w-2 rounded-xs"
                                    style={{ backgroundColor: loaded.colors[idx] ?? '#2563eb' }}
                                  />
                                )}
                                {lbl}
                              </span>
                            ))}
                            {loaded.labels.length > 4 && (
                              <span className="font-mono text-[10px] text-slate-400">
                                +{loaded.labels.length - 4}
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-400">Non ancora scaricato</span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px]">
                        {loaded && loaded.labels.length > 0 ? (
                          <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                            {loaded.labels.length} voci
                          </span>
                        ) : (
                          <span className="text-slate-400">{spec.expectedCount} attese</span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        {spec.remoteUrl ? (
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => void handleDownloadDataset(spec.id, Boolean(loaded))}
                            className="inline-flex h-7 items-center gap-1 whitespace-nowrap rounded-md border border-slate-200 bg-white px-2.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                          >
                            <Download className="h-3 w-3" />
                            <span>{isBusy ? 'Download…' : loaded ? 'Aggiorna' : 'Scarica'}</span>
                          </button>
                        ) : (
                          <span className="text-[10.5px] text-slate-500">Integrato</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
