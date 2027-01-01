import { useMemo, useState } from 'react';
import { Eye, FileSpreadsheet, FileText, Image as ImageIcon, Search, Trash2 } from 'lucide-react';
import { DocumentKind, ParsedDocument } from '../types';
import { formatFileSize } from '../lib/fileParsers';

interface DocumentsTableProps {
  documents: ParsedDocument[];
  onInspect: (doc: ParsedDocument) => void;
  onRemove: (id: string) => void;
  onClearAll: () => void;
  onLoadSamples: () => void;
  compact?: boolean;
}

const KIND_LABELS: Record<DocumentKind, string> = {
  pdf: 'PDF',
  image: 'Immagine',
  text: 'Testo',
  csv: 'CSV',
  json: 'JSON',
};

export function DocumentsTable({
  documents,
  onInspect,
  onRemove,
  onClearAll,
  onLoadSamples,
  compact = false,
}: DocumentsTableProps) {
  const [search, setSearch] = useState('');
  const [filterKind, setFilterKind] = useState<'all' | 'pdf' | 'image' | 'text'>('all');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return documents.filter((doc) => {
      if (filterKind === 'pdf' && doc.kind !== 'pdf') return false;
      if (filterKind === 'image' && doc.kind !== 'image') return false;
      if (filterKind === 'text' && doc.kind !== 'text' && doc.kind !== 'csv' && doc.kind !== 'json') {
        return false;
      }
      if (!q) return true;
      return (
        doc.name.toLowerCase().includes(q) ||
        doc.excerpt.toLowerCase().includes(q) ||
        doc.keywords.some((k) => k.includes(q))
      );
    });
  }, [documents, search, filterKind]);

  const getKindIcon = (kind: DocumentKind) => {
    if (kind === 'image') return <ImageIcon className="h-4 w-4 text-slate-500 dark:text-slate-400" />;
    if (kind === 'csv' || kind === 'json') return <FileSpreadsheet className="h-4 w-4 text-slate-500 dark:text-slate-400" />;
    return <FileText className="h-4 w-4 text-slate-500 dark:text-slate-400" />;
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Dataset locale ({documents.length})
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Documenti analizzati direttamente nel browser e pronti per interrogazioni ONNX
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filtra file…"
              aria-label="Filtra documenti"
              className="h-8 w-44 rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:placeholder:text-slate-500"
            />
          </div>

          <div className="flex items-center rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            {([
              { id: 'all', label: 'Tutti' },
              { id: 'pdf', label: 'PDF' },
              { id: 'image', label: 'Immagini' },
              { id: 'text', label: 'Testo/CSV' },
            ] as const).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilterKind(tab.id)}
                className={`whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  filterKind === tab.id
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-950 dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {documents.length > 0 && (
            <button
              type="button"
              onClick={onClearAll}
              className="whitespace-nowrap shrink-0 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-red-600 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-red-400"
            >
              Svuota
            </button>
          )}
        </div>
      </div>

      {documents.length === 0 ? (
        <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
            Nessun documento presente nel dataset
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">
            Trascina file PDF, immagini o file di testo nell’area di caricamento oppure carica un set di esempio locale per provare subito grafici e domande.
          </p>
          <button
            type="button"
            onClick={onLoadSamples}
            className="btn-accent mt-4 inline-flex h-9 items-center rounded-lg px-4 text-xs font-medium transition-colors"
          >
            Carica esempi locali
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="px-6 py-10 text-center text-xs text-slate-500 dark:text-slate-400">
          Nessun file corrisponde ai filtri selezionati.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] border-collapse text-left">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="px-5 py-2.5">Documento</th>
                <th className="px-3 py-2.5">Dettagli</th>
                <th className="px-3 py-2.5">Esito ONNX</th>
                <th className="px-3 py-2.5 text-right">Confidenza</th>
                <th className="px-3 py-2.5 text-right">Rischio</th>
                <th className="px-5 py-2.5 text-right">Azioni</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {filtered.map((doc) => (
                <tr
                  key={doc.id}
                  onClick={() => onInspect(doc)}
                  className="cursor-pointer transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/40"
                >
                  <td className={`px-5 ${compact ? 'py-2.5' : 'py-3'}`}>
                    <div className="flex items-center gap-3">
                      {doc.thumbnailUrl ? (
                        <img
                          src={doc.thumbnailUrl}
                          alt={`Anteprima ${doc.name}`}
                          className="h-9 w-12 shrink-0 rounded-md border border-slate-200 object-cover dark:border-slate-700"
                        />
                      ) : (
                        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-slate-200 bg-slate-50 dark:border-slate-700 dark:bg-slate-800">
                          {getKindIcon(doc.kind)}
                        </div>
                      )}
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-slate-900 dark:text-slate-100 max-w-[260px]">
                          {doc.name}
                        </p>
                        <p className="truncate text-xs text-slate-500 dark:text-slate-400 max-w-[300px]">
                          {KIND_LABELS[doc.kind]} · {formatFileSize(doc.sizeBytes)}
                          {doc.isSample ? ' · Esempio locale' : ''}
                        </p>
                      </div>
                    </div>
                  </td>

                  <td className="px-3 py-3 text-xs text-slate-600 dark:text-slate-400">
                    {doc.kind === 'image' && doc.imageMetrics ? (
                      <span className="font-mono tabular-nums">
                        {doc.imageMetrics.width}×{doc.imageMetrics.height}px · C {Math.round(doc.imageMetrics.contrast * 100)}%
                      </span>
                    ) : doc.kind === 'pdf' ? (
                      <span className="tabular-nums">
                        {doc.pageCount ?? 1} {doc.pageCount === 1 ? 'pag.' : 'pag.'} · {doc.wordCount} parole
                      </span>
                    ) : (
                      <span className="tabular-nums">
                        {doc.wordCount} parole · {doc.numericValues.length} valori
                      </span>
                    )}
                  </td>

                  <td className="px-3 py-3 text-xs font-medium text-slate-800 dark:text-slate-200">
                    {doc.lastInference ? doc.lastInference.predictedLabel : 'In attesa'}
                  </td>

                  <td className="px-3 py-3 text-right font-mono text-xs text-slate-700 tabular-nums dark:text-slate-300">
                    {doc.lastInference ? `${(doc.lastInference.confidence * 100).toFixed(1)}%` : '—'}
                  </td>

                  <td className="px-3 py-3 text-right font-mono text-xs tabular-nums">
                    {doc.lastInference ? (
                      <span
                        className={
                          doc.lastInference.riskScore >= 0.65
                            ? 'text-red-600 dark:text-red-400'
                            : doc.lastInference.riskScore >= 0.42
                              ? 'text-amber-600 dark:text-amber-400'
                              : 'text-emerald-700 dark:text-emerald-400'
                        }
                      >
                        {(doc.lastInference.riskScore * 100).toFixed(1)}%
                      </span>
                    ) : (
                      '—'
                    )}
                  </td>

                  <td
                    className="px-5 py-3 text-right"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <div className="inline-flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => onInspect(doc)}
                        className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-200/70 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-700 dark:hover:text-slate-100"
                        title="Ispeziona dettagli"
                        aria-label={`Ispeziona ${doc.name}`}
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemove(doc.id)}
                        className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-slate-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/50 dark:hover:text-red-400"
                        title="Rimuovi file"
                        aria-label={`Rimuovi ${doc.name}`}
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
  );
}
