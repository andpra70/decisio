import { HardDrive, Trash2 } from 'lucide-react';
import { ModelCacheOrigin, OpfsCacheStats } from '../lib/opfsModelCache';

export interface LoadProgressState {
  active: boolean;
  modelName: string;
  stage: string;
  percent: number;
  detail?: string;
  cacheOrigin?: ModelCacheOrigin;
  sizeBytes?: number;
  elapsedMs?: number;
}

export interface InferenceProgressState {
  active: boolean;
  stage: string;
  percent: number;
  current?: number;
  total?: number;
  elapsedMs?: number;
}

interface RuntimeProgressBarProps {
  loadProgress: LoadProgressState;
  inferenceProgress: InferenceProgressState;
  opfsStats: OpfsCacheStats;
  onClearOpfsCache?: () => void;
  compact?: boolean;
}

const ORIGIN_LABELS: Record<ModelCacheOrigin, string> = {
  'opfs-hit': 'Caricato da cache OPFS',
  'opfs-saved': 'Salvato in cache OPFS',
  'memory-hit': 'Caricato da memoria',
  'memory-saved': 'In memoria locale',
};

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function RuntimeProgressBar({
  loadProgress,
  inferenceProgress,
  opfsStats,
  onClearOpfsCache,
  compact = false,
}: RuntimeProgressBarProps) {
  const showActiveBars = loadProgress.active || inferenceProgress.active;

  if (!showActiveBars && compact) {
    return null;
  }

  return (
    <section
      aria-label="Stato caricamento modello e avanzamento inferenza"
      className="rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="space-y-3">
        {/* Active or latest model loading row */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex min-w-0 items-center gap-2">
              <span className="font-semibold text-slate-900 dark:text-slate-100 truncate">
                {loadProgress.active ? `Caricamento: ${loadProgress.modelName}` : `Modello attivo: ${loadProgress.modelName || '—'}`}
              </span>
              <span className="text-slate-500 dark:text-slate-400 truncate">
                {loadProgress.stage}
              </span>
            </div>

            <div className="flex items-center gap-2 font-mono text-[11px] text-slate-500 tabular-nums shrink-0 dark:text-slate-400">
              {loadProgress.cacheOrigin && (
                <span>{ORIGIN_LABELS[loadProgress.cacheOrigin]}</span>
              )}
              {typeof loadProgress.sizeBytes === 'number' && loadProgress.sizeBytes > 0 && (
                <span>· {fmtSize(loadProgress.sizeBytes)}</span>
              )}
              {typeof loadProgress.elapsedMs === 'number' && (
                <span>· {loadProgress.elapsedMs.toFixed(0)} ms</span>
              )}
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                {Math.round(loadProgress.percent)}%
              </span>
            </div>
          </div>

          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-150 ${
                loadProgress.active ? 'bg-blue-600' : 'bg-emerald-600'
              }`}
              style={{ width: `${Math.max(0, Math.min(100, loadProgress.percent))}%` }}
            />
          </div>
        </div>

        {/* Active or latest inference progress row */}
        {(inferenceProgress.active || inferenceProgress.percent > 0) && (
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex min-w-0 items-center gap-2">
                <span className="font-medium text-slate-800 dark:text-slate-200">
                  {inferenceProgress.active ? 'Inferenza in corso' : 'Ultima inferenza'}
                </span>
                <span className="text-slate-500 truncate dark:text-slate-400">
                  {inferenceProgress.stage}
                </span>
              </div>

              <div className="flex items-center gap-2 font-mono text-[11px] text-slate-500 tabular-nums shrink-0 dark:text-slate-400">
                {typeof inferenceProgress.current === 'number' &&
                  typeof inferenceProgress.total === 'number' && (
                    <span>
                      {inferenceProgress.current}/{inferenceProgress.total}
                    </span>
                  )}
                {typeof inferenceProgress.elapsedMs === 'number' && (
                  <span>· {inferenceProgress.elapsedMs.toFixed(1)} ms</span>
                )}
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  {Math.round(inferenceProgress.percent)}%
                </span>
              </div>
            </div>

            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  inferenceProgress.active ? 'bg-indigo-600' : 'bg-slate-500 dark:bg-slate-400'
                }`}
                style={{ width: `${Math.max(0, Math.min(100, inferenceProgress.percent))}%` }}
              />
            </div>
          </div>
        )}

        {/* OPFS Cache summary strip */}
        {!compact && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <div className="flex items-center gap-1.5 tabular-nums">
              <HardDrive className="h-3.5 w-3.5 shrink-0" />
              <span>
                {opfsStats.supported ? 'Cache OPFS attiva' : 'Cache in memoria (OPFS non disponibile)'} ·{' '}
                {opfsStats.fileCount} {opfsStats.fileCount === 1 ? 'modello' : 'modelli'} ·{' '}
                {fmtSize(opfsStats.totalBytes)}
              </span>
            </div>
            {onClearOpfsCache && opfsStats.fileCount > 0 && (
              <button
                type="button"
                onClick={onClearOpfsCache}
                className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100"
              >
                <Trash2 className="h-3 w-3" />
                <span>Svuota cache OPFS</span>
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
