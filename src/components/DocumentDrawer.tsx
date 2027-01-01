import { X } from 'lucide-react';
import { FEATURE_LABELS, ParsedDocument } from '../types';
import { formatFileSize } from '../lib/fileParsers';

interface DocumentDrawerProps {
  document: ParsedDocument | null;
  onClose: () => void;
}

export function DocumentDrawer({ document: doc, onClose }: DocumentDrawerProps) {
  if (!doc) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-slate-950/40 backdrop-blur-[1px]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`Dettagli ${doc.name}`}
    >
      <div
        className="flex h-full w-full max-w-lg flex-col border-l border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <div className="min-w-0">
            <h3 className="truncate text-base font-semibold text-slate-900 dark:text-slate-100">
              {doc.name}
            </h3>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {doc.kind.toUpperCase()} · {formatFileSize(doc.sizeBytes)}
              {doc.pageCount ? ` · ${doc.pageCount} pagine` : ''}
              {doc.isSample ? ' · Esempio locale' : ''}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Chiudi pannello"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
          {doc.lastInference && (
            <div className="grid grid-cols-3 gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
              <div>
                <p className="text-xs text-slate-500 dark:text-slate-400">Classe ONNX</p>
                <p className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {doc.lastInference.predictedLabel}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500 dark:text-slate-400">Confidenza</p>
                <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                  {(doc.lastInference.confidence * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500 dark:text-slate-400">Rischio</p>
                <p className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums dark:text-slate-100">
                  {(doc.lastInference.riskScore * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          )}

          {doc.thumbnailUrl && (
            <div>
              <p className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-300">
                Anteprima visiva
              </p>
              <img
                src={doc.thumbnailUrl}
                alt={doc.name}
                className="w-full rounded-lg border border-slate-200 object-cover dark:border-slate-700"
              />
              {doc.imageMetrics && (
                <div className="mt-3 grid grid-cols-2 gap-3 text-xs text-slate-600 dark:text-slate-400">
                  <div className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                    <span>Luminosità</span>
                    <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {(doc.imageMetrics.brightness * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                    <span>Contrasto</span>
                    <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {(doc.imageMetrics.contrast * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                    <span>Densità bordi</span>
                    <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {(doc.imageMetrics.edgeDensity * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                    <span>Entropia</span>
                    <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {(doc.imageMetrics.entropy * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              )}
              {doc.imageMetrics && doc.imageMetrics.dominantColors.length > 0 && (
                <div className="mt-3 flex items-center gap-2">
                  <span className="text-xs text-slate-500 dark:text-slate-400">Colori dominanti:</span>
                  {doc.imageMetrics.dominantColors.map((hex) => (
                    <span key={hex} className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                      <span
                        className="h-3 w-3 rounded-sm border border-slate-300 dark:border-slate-600"
                        style={{ backgroundColor: hex }}
                      />
                      {hex}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          <div>
            <p className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-300">
              Contenuto estratto in locale
            </p>
            <div className="max-h-48 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-700 whitespace-pre-wrap dark:border-slate-800 dark:bg-slate-950 dark:text-slate-300">
              {doc.textContent}
            </div>
            {doc.keywords.length > 0 && (
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                Parole chiave: {doc.keywords.join(' · ')}
              </p>
            )}
          </div>

          <div>
            <p className="mb-2.5 text-xs font-medium text-slate-600 dark:text-slate-300">
              Vettore di ingresso ONNX (16 feature normalizzate)
            </p>
            <div className="space-y-2">
              {doc.featureVector.map((val, idx) => (
                <div key={FEATURE_LABELS[idx] ?? idx} className="grid grid-cols-[140px_1fr_44px] items-center gap-2 text-xs">
                  <span className="truncate text-slate-600 dark:text-slate-400">
                    {FEATURE_LABELS[idx] ?? `F${idx + 1}`}
                  </span>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.min(100, Math.max(0, val * 100))}%`,
                        backgroundColor: 'var(--accent)',
                      }}
                    />
                  </div>
                  <span className="text-right font-mono text-[11px] text-slate-700 tabular-nums dark:text-slate-300">
                    {val.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
